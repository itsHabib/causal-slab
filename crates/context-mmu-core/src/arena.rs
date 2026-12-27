//! Physical prompt order is the cache key. Updates never mutate older blocks.
use crate::physics::CachePhysics;
use crate::{CachePhysicsProfile, CacheReceipt, Tokenizer, TokenizerConfig};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Logical block supplied by the caller (key, token count, content).
pub type Block = (String, usize, String);
pub type Physical = Arc<PromptBlock>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Tier {
    L0,
    L1,
    D,
    H,
    L3,
}

#[derive(Debug, PartialEq, Eq, Serialize, Clone)]
pub struct PromptBlock {
    pub tier: Tier,
    pub key: String,
    pub version: usize,
    pub tokens: usize,
    pub content: Arc<str>,
}

impl PromptBlock {
    fn make(tier: Tier, version: usize, (key, tokens, content): Block) -> Physical {
        Arc::new(Self {
            tier,
            key,
            version,
            tokens,
            content: content.into(),
        })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TurnReceipt {
    pub turn_index: usize,
    pub compacted: bool,
    pub compaction_reason: &'static str,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_tokens: usize,
    pub boot_tokens: usize,
    pub live_state_tokens: usize,
    pub dead_tokens: usize,
    pub history_tokens: usize,
    pub ephemeral_l3_tokens: usize,
    pub evicted_history_tokens: usize,
    pub dropped_l3_tokens: usize,
    pub cumulative_waste_pct: u128,
    pub rewrite_cost_pct: u128,
    pub blocks: Arc<[Physical]>,
    pub cache: Option<CacheReceipt>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArenaConfig {
    pub boot_blocks: Vec<Block>,
    #[serde(default = "default_ratio")]
    pub cached_ratio_pct: u8,
    #[serde(default)]
    pub hard_token_cap: Option<usize>,
    #[serde(default)]
    pub coalesce_turn_upserts: bool,
    #[serde(default)]
    pub profile: Option<CachePhysicsProfile>,
    #[serde(default)]
    pub tokenizer: Option<TokenizerConfig>,
}

fn default_ratio() -> u8 {
    10
}

impl ArenaConfig {
    pub fn new(boot_blocks: Vec<Block>) -> Self {
        Self {
            boot_blocks,
            cached_ratio_pct: default_ratio(),
            hard_token_cap: None,
            coalesce_turn_upserts: false,
            profile: None,
            tokenizer: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upsert {
    pub key: String,
    pub tokens: usize,
    pub content: String,
    #[serde(default)]
    pub lod: Option<usize>,
}

pub(crate) fn total(values: impl IntoIterator<Item = usize>) -> Result<usize, String> {
    values.into_iter().try_fold(0usize, |sum, x| {
        sum.checked_add(x)
            .ok_or_else(|| "token count overflow".to_owned())
    })
}

pub fn physical_lcp_tokens(prev: &[Physical], current: &[Physical]) -> usize {
    prev.iter()
        .zip(current)
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.tokens)
        .sum()
}

/// The latest version and the history log share immutable block data. A
/// candidate turn has private indices, and is published only on success.
#[derive(Debug, Clone)]
pub struct PromptArena {
    l0: Arc<[Physical]>,
    boot_tokens: usize,
    ratio: u8,
    cap: Option<usize>,
    coalesce: bool,
    l1: Arc<[Physical]>,
    wal: Vec<Physical>,
    latest: BTreeMap<String, (Physical, Option<usize>)>,
    pending: Vec<Upsert>,
    dead: usize,
    history: usize,
    debt: u128,
    turn: usize,
    previous: Arc<[Physical]>,
    physics: Option<CachePhysics>,
}

impl PromptArena {
    pub fn new(config: ArenaConfig) -> Result<Self, String> {
        if config.profile.is_none() && config.tokenizer.is_some() {
            return Err("tokenizer requires a cache physics profile".into());
        }
        let tokenizer = config.tokenizer.clone().unwrap_or_default().build()?;
        Self::build(config, tokenizer)
    }

    pub fn with_tokenizer(
        config: ArenaConfig,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Result<Self, String> {
        if config.profile.is_none() || config.tokenizer.is_some() {
            return Err("a custom tokenizer requires a profile and no named tokenizer".into());
        }
        Self::build(config, tokenizer)
    }
    fn build(mut config: ArenaConfig, tokenizer: Arc<dyn Tokenizer>) -> Result<Self, String> {
        let physics = config
            .profile
            .map(|p| CachePhysics::new(p, tokenizer))
            .transpose()?;
        if let Some(cache) = &physics {
            for (_, tokens, content) in &mut config.boot_blocks {
                *tokens = cache.count(content)?;
            }
        }
        if config.boot_blocks.is_empty() || config.boot_blocks.iter().any(|b| b.1 == 0) {
            return Err("L0 needs at least one block, all counts positive".into());
        }
        if !(1..=100).contains(&config.cached_ratio_pct) {
            return Err("cached_ratio_pct must be in 1..=100".into());
        }
        let boot_tokens = total(config.boot_blocks.iter().map(|b| b.1))?;
        if config.hard_token_cap.is_some_and(|cap| boot_tokens > cap) {
            return Err("boot_tokens exceeds hard_token_cap".into());
        }
        Ok(Self {
            l0: config
                .boot_blocks
                .into_iter()
                .map(|b| PromptBlock::make(Tier::L0, 0, b))
                .collect(),
            boot_tokens,
            ratio: config.cached_ratio_pct,
            cap: config.hard_token_cap,
            coalesce: config.coalesce_turn_upserts,
            l1: Arc::default(),
            wal: Vec::new(),
            latest: BTreeMap::new(),
            pending: Vec::new(),
            dead: 0,
            history: 0,
            debt: 0,
            turn: 0,
            previous: Arc::default(),
            physics,
        })
    }

    pub fn block_tokens(&self, supplied: usize, text: &str) -> Result<usize, String> {
        match &self.physics {
            Some(cache) => cache.count(text),
            None => Ok(supplied),
        }
    }
    pub(crate) fn measure_turn(
        &self,
        tokens: usize,
        text: &str,
        tail: &mut [Block],
    ) -> Result<usize, String> {
        if self.physics.is_none() {
            return Ok(tokens);
        }
        for (_, count, content) in tail {
            *count = self.block_tokens(*count, content)?;
        }
        if tokens == 0 && text.is_empty() {
            return Ok(0);
        }
        self.block_tokens(tokens, text)
    }
    /// Create the paired baseline before committing the first turn.
    pub fn in_place_baseline(&self) -> Result<crate::InPlaceMutator, String> {
        if self.turn != 0 {
            return Err("start the baseline before the first turn".into());
        }
        self.physics
            .clone()
            .map(crate::InPlaceMutator)
            .ok_or_else(|| "comparison requires a cache profile".into())
    }
    pub fn hard_token_cap(&self) -> Option<usize> {
        self.cap
    }
    pub fn dead_tokens(&self) -> usize {
        self.dead
    }
    pub fn history_tokens(&self) -> usize {
        self.history
    }
    pub fn live_state_tokens(&self) -> usize {
        self.latest.values().map(|(b, _)| b.tokens).sum()
    }
    pub fn effective_state(&self) -> impl Iterator<Item = (&str, &PromptBlock)> {
        self.latest
            .iter()
            .map(|(k, (b, _))| (k.as_str(), b.as_ref()))
    }
    pub fn active_persistent_lods(&self) -> BTreeMap<String, usize> {
        let mut lods = self
            .latest
            .iter()
            .filter_map(|(k, (_, l))| l.map(|v| (k.clone(), v)))
            .collect::<BTreeMap<_, _>>();
        for update in &self.pending {
            match update.lod {
                Some(l) => {
                    lods.insert(update.key.clone(), l);
                }
                None => {
                    lods.remove(&update.key);
                }
            }
        }
        lods
    }
    pub fn projected_persistent_live_tokens(&self, incoming: usize) -> Result<usize, String> {
        let mut sizes: BTreeMap<_, _> = self
            .latest
            .iter()
            .map(|(k, (b, _))| (k, b.tokens))
            .collect();
        for item in &self.pending {
            sizes.insert(&item.key, item.tokens);
        }
        total(
            sizes
                .into_values()
                .chain([self.boot_tokens, self.history, incoming]),
        )
    }
    pub fn stage_upsert(&mut self, mut update: Upsert) -> Result<(), String> {
        update.tokens = self.block_tokens(update.tokens, &update.content)?;
        if update.key.is_empty() || update.tokens == 0 {
            return Err("upsert requires a nonempty key and positive token count".into());
        }
        self.pending.push(update);
        Ok(())
    }
    pub fn clear_pending_upserts(&mut self) {
        self.pending.clear();
    }
    fn append_pending(&mut self) -> Result<(), String> {
        let mut staged = std::mem::take(&mut self.pending);
        if self.coalesce {
            let mut seen = BTreeSet::new();
            staged.reverse();
            staged.retain(|u| seen.insert(u.key.clone()));
            staged.reverse();
        }
        for Upsert {
            key,
            tokens,
            content,
            lod,
        } in staged
        {
            let mut version = 1;
            if let Some((old, _)) = self.latest.get(&key) {
                self.dead = total([self.dead, old.tokens])?;
                version = old.version.checked_add(1).ok_or("version overflow")?;
            }
            let block = PromptBlock::make(Tier::D, version, (key.clone(), tokens, content));
            self.latest.insert(key, (block.clone(), lod));
            self.wal.push(block);
        }
        Ok(())
    }
    fn compact(&mut self, mut excess: usize) -> usize {
        let mut snapshot = Vec::with_capacity(self.latest.len());
        for (block, _) in self.latest.values() {
            snapshot.push(Arc::new(PromptBlock {
                tier: Tier::L1,
                ..(**block).clone()
            }));
        }
        let mut evicted = 0;
        for h in self
            .l1
            .iter()
            .chain(&self.wal)
            .filter(|b| b.tier == Tier::H)
        {
            if excess > 0 {
                evicted += h.tokens;
                excess = excess.saturating_sub(h.tokens);
                continue;
            }
            snapshot.push(h.clone());
        }
        self.history -= evicted;
        self.l1 = snapshot.into();
        self.wal.clear();
        self.dead = 0;
        self.debt = 0;
        evicted
    }

    /// Failures leave even the pending batch intact for repair or retry.
    pub fn commit_turn(
        &mut self,
        tokens: usize,
        text: String,
        tail: Vec<Block>,
    ) -> Result<TurnReceipt, String> {
        self.commit_at(tokens, text, tail, None)
    }

    pub fn commit_at(
        &mut self,
        tokens: usize,
        text: String,
        mut tail: Vec<Block>,
        timestamp: Option<u64>,
    ) -> Result<TurnReceipt, String> {
        let tokens = self.measure_turn(tokens, &text, &mut tail)?;
        let mut next = self.clone();
        let receipt = next.render(tokens, text, tail, timestamp)?;
        *self = next;
        Ok(receipt)
    }

    pub(crate) fn render(
        &mut self,
        tokens: usize,
        text: String,
        tail: Vec<Block>,
        timestamp: Option<u64>,
    ) -> Result<TurnReceipt, String> {
        let (cold, read, write) = match &mut self.physics {
            Some(cache) => (
                cache.advance(timestamp)?,
                cache.profile.read_pct,
                cache.profile.write_pct,
            ),
            None if timestamp.is_some() => return Err("turn_timestamp requires a profile".into()),
            None => (false, u32::from(self.ratio), 100),
        };
        self.append_pending()?;
        let live = total(self.latest.values().map(|(b, _)| b.tokens))?;
        let cap = self.cap.unwrap_or(usize::MAX);
        if total([self.boot_tokens, live, tokens])? > cap {
            return Err("irreducible turn footprint exceeds hard_token_cap".into());
        }
        if tokens > 0 {
            self.wal.push(PromptBlock::make(
                Tier::H,
                0,
                (format!("turn:{}", self.turn), tokens, text),
            ));
            self.history = total([self.history, tokens])?;
        }
        let mut tail: Vec<_> = tail
            .into_iter()
            .filter(|b| b.1 > 0)
            .map(|b| PromptBlock::make(Tier::L3, self.turn, b))
            .collect();
        let original = total(tail.iter().map(|b| b.tokens))?;
        let mut size = total([self.boot_tokens, live, self.history, self.dead, original])?;
        let rewrite = if cold {
            0
        } else {
            (live as u128 + self.history as u128) * write as u128
        };
        let mut reason = "none";
        if self.turn > 0 && self.dead > 0 {
            self.debt += self.dead as u128 * read as u128;
            if self.debt >= rewrite {
                reason = if cold {
                    "ttl_cold_wake"
                } else {
                    "ski_rental_threshold"
                };
            }
        }
        if reason == "none" && size > cap && self.dead > 0 {
            reason = "hard_token_cap_reclaim_dead";
        }
        if reason != "none" {
            size -= self.dead;
        }
        let mut dropped = 0;
        while size > cap {
            let Some(last) = tail.pop() else { break };
            dropped += last.tokens;
            size -= last.tokens;
        }
        if size > cap && reason == "none" {
            reason = "hard_token_cap_evict_history";
        }
        let compacted = reason != "none";
        let evicted = if compacted {
            self.compact(size.saturating_sub(cap))
        } else {
            0
        };
        let blocks: Arc<[_]> = self
            .l0
            .iter()
            .chain(self.l1.iter())
            .chain(&self.wal)
            .chain(&tail)
            .cloned()
            .collect();
        let prompt_tokens = total(blocks.iter().map(|b| b.tokens))?;
        if prompt_tokens > cap || prompt_tokens != size - evicted {
            return Err("cap or accounting invariant violated".into());
        }
        let cache = self
            .physics
            .as_mut()
            .map(|p| p.record(&blocks, cold))
            .transpose()?;
        let cached_tokens = match &cache {
            Some(report) => report.cached_tokens,
            None => {
                let n = physical_lcp_tokens(&self.previous, &blocks);
                self.previous = blocks.clone();
                n
            }
        };
        let turn_index = self.turn;
        self.turn = self.turn.checked_add(1).ok_or("turn counter overflow")?;
        Ok(TurnReceipt {
            turn_index,
            compacted,
            compaction_reason: reason,
            prompt_tokens,
            cached_tokens,
            prefill_tokens: prompt_tokens - cached_tokens,
            boot_tokens: self.boot_tokens,
            live_state_tokens: live,
            dead_tokens: self.dead,
            history_tokens: self.history,
            ephemeral_l3_tokens: original - dropped,
            evicted_history_tokens: evicted,
            dropped_l3_tokens: dropped,
            cumulative_waste_pct: self.debt,
            rewrite_cost_pct: rewrite,
            blocks,
            cache,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn arena() -> PromptArena {
        let mut config = ArenaConfig::new(vec![("boot".into(), 5, "b".into())]);
        config.coalesce_turn_upserts = true;
        config.hard_token_cap = Some(20);
        PromptArena::new(config).unwrap()
    }
    fn update(key: &str, tokens: usize) -> Upsert {
        Upsert {
            key: key.into(),
            tokens,
            content: key.into(),
            lod: Some(1),
        }
    }

    #[test]
    fn retry_preserves_staging_and_coalesces_in_last_write_order() {
        let mut a = arena();
        for u in [update("a", 6), update("b", 4), update("a", 5)] {
            a.stage_upsert(u).unwrap();
        }
        assert!(a.commit_turn(7, "".into(), vec![]).is_err());
        assert_eq!(a.live_state_tokens(), 0);
        assert_eq!(a.active_persistent_lods().len(), 2);
        let r = a.commit_turn(6, "".into(), vec![]).unwrap();
        assert_eq!((r.turn_index, r.prompt_tokens, r.dead_tokens), (0, 20, 0));
        assert_eq!(r.blocks[1].key, "b");
        assert_eq!(r.blocks[2].version, 1);
    }
    #[test]
    fn reclaim_drop_and_evict_in_order() {
        let mut a = arena();
        a.stage_upsert(update("a", 4)).unwrap();
        a.commit_turn(6, "old".into(), vec![]).unwrap();
        a.stage_upsert(update("a", 5)).unwrap();
        let r = a
            .commit_turn(7, "keep".into(), vec![("e".into(), 3, "".into())])
            .unwrap();
        assert_eq!(
            (r.evicted_history_tokens, r.dropped_l3_tokens, r.dead_tokens),
            (6, 3, 0)
        );
        assert_eq!(r.blocks[2].content.as_ref(), "keep");
        assert_eq!(r.cached_tokens, 5);
        assert_eq!(r.compaction_reason, "hard_token_cap_reclaim_dead");
    }
    #[test]
    fn overflow_is_transactional() {
        let mut a = arena();
        assert!(a.commit_turn(usize::MAX, "".into(), vec![]).is_err());
        assert_eq!(a.commit_turn(1, "".into(), vec![]).unwrap().turn_index, 0);
    }

    #[test]
    fn priced_cache_expires_strictly_after_ttl_and_drops_debt() {
        let config: ArenaConfig = serde_json::from_str(
            r#"{"boot_blocks":[["boot",1,"work"]],
            "tokenizer":{"kind":"demo"},"profile":{"provider":"anthropic","min_prefix_tokens":1}}"#,
        )
        .unwrap();
        let mut a = PromptArena::new(config).unwrap();
        let mut u = update("bench", 200);
        a.stage_upsert(u.clone()).unwrap();
        let r = a.commit_at(0, String::new(), vec![], Some(0)).unwrap();
        let cache = r.cache.unwrap();
        assert_eq!(cache.raw_seam_merges, [1]);
        assert!(cache.fence_verified);
        assert_eq!(cache.billed_token_pct, 125 * r.prompt_tokens as u128);
        u.content = "new value".into();
        a.stage_upsert(u).unwrap();
        let r = a.commit_at(0, String::new(), vec![], Some(300)).unwrap();
        assert_eq!(r.cached_tokens, cache.token_ids.len());
        assert_eq!(r.rewrite_cost_pct, r.live_state_tokens as u128 * 125);
        assert!(a.commit_at(0, String::new(), vec![], Some(299)).is_err());
        let r = a.commit_at(0, String::new(), vec![], Some(601)).unwrap();
        assert_eq!(r.compaction_reason, "ttl_cold_wake");
        assert_eq!(
            (
                r.turn_index,
                r.cached_tokens,
                r.dead_tokens,
                r.rewrite_cost_pct
            ),
            (2, 0, 0, 0)
        );
        assert_eq!(r.blocks[1].content.as_ref(), "new value");
    }

    #[test]
    fn unsafe_delimiter_is_a_rollback_not_a_prediction() {
        #[derive(Debug)]
        struct CrossBlock;
        impl Tokenizer for CrossBlock {
            fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
                Ok(text
                    .replace("[/context]\n[context]", "merged")
                    .bytes()
                    .map(u32::from)
                    .collect())
            }
        }
        let mut c = ArenaConfig::new(vec![("boot".into(), 1, "b".into())]);
        c.profile = Some(CachePhysicsProfile::new(crate::Provider::VllmPaged));
        let mut a = PromptArena::with_tokenizer(c, Arc::new(CrossBlock)).unwrap();
        a.stage_upsert(update("key", 1)).unwrap();
        let err = a
            .commit_at(0, String::new(), vec![], Some(500))
            .unwrap_err();
        assert!(err.contains("delimiter"));
        assert_eq!(a.live_state_tokens(), 0);
        assert_eq!(a.active_persistent_lods()["key"], 1);
        a.clear_pending_upserts();
        assert_eq!(
            a.commit_at(0, String::new(), vec![], Some(1))
                .unwrap()
                .turn_index,
            0
        );
    }
}
