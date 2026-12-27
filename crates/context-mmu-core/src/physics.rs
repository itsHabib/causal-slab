//! Local cache predictions. No network requests and no provider billing APIs.
use crate::arena::{Physical, Tier};
use crate::markers::{optimal_breakpoints, reachable_hit};
use crate::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    VllmPaged,
    Openai,
    Gemini,
    Anthropic,
}

/// Percentages use the price of one uncached input token as 100 units.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(try_from = "ProfileInput")]
pub struct CachePhysicsProfile {
    pub provider: Provider,
    pub page_size: usize,
    pub min_prefix_tokens: usize,
    pub cache_ttl_sec: u64,
    pub read_pct: u32,
    pub write_pct: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileInput {
    provider: Provider,
    page_size: Option<usize>,
    min_prefix_tokens: Option<usize>,
    cache_ttl_sec: Option<u64>,
    read_pct: Option<u32>,
    write_pct: Option<u32>,
}

impl TryFrom<ProfileInput> for CachePhysicsProfile {
    type Error = String;
    fn try_from(p: ProfileInput) -> Result<Self, String> {
        let default = Self::new(p.provider);
        Self {
            provider: p.provider,
            page_size: p.page_size.unwrap_or(default.page_size),
            min_prefix_tokens: p.min_prefix_tokens.unwrap_or(default.min_prefix_tokens),
            cache_ttl_sec: p.cache_ttl_sec.unwrap_or(default.cache_ttl_sec),
            read_pct: p.read_pct.unwrap_or(default.read_pct),
            write_pct: p.write_pct.unwrap_or(default.write_pct),
        }
        .validate()
    }
}

impl CachePhysicsProfile {
    pub fn new(provider: Provider) -> Self {
        let (page_size, min_prefix_tokens, write_pct) = match provider {
            Provider::VllmPaged => (16, 0, 100),
            Provider::Openai => (128, 1024, 100),
            Provider::Gemini => (64, 1024, 100),
            Provider::Anthropic => (1, 1024, 125),
        };
        Self {
            provider,
            page_size,
            min_prefix_tokens,
            cache_ttl_sec: 300,
            read_pct: 10,
            write_pct,
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        if self.read_pct > 100 || self.write_pct < 100 {
            return Err("cache rates require read_pct <= 100 and write_pct >= 100".into());
        }
        if self.provider == Provider::Anthropic && self.page_size != 1 {
            return Err("Anthropic uses content block boundaries, page_size must be 1".into());
        }
        if !matches!(self.page_size, 1 | 16 | 64 | 128) {
            return Err("page_size must be 1, 16, 64 or 128".into());
        }
        Ok(self)
    }

    /// vLLM must execute the last prompt token to produce next-token logits.
    pub fn page_hit(self, lcp: usize, prompt: usize) -> Result<usize, String> {
        self.validate()?;
        if self.provider == Provider::Anthropic {
            return Err("Anthropic cache hits require prior breakpoints".into());
        }
        let upper = if self.provider == Provider::VllmPaged {
            prompt.saturating_sub(1)
        } else {
            prompt
        };
        let aligned = lcp.min(upper) / self.page_size * self.page_size;
        Ok(if aligned >= self.min_prefix_tokens {
            aligned
        } else {
            0
        })
    }
}

pub fn token_lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Framing is part of the physical input, including the budget and cap.
pub fn fenced(text: &str) -> String {
    format!("[context]\n{text}\n[/context]\n")
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheReceipt {
    pub profile: CachePhysicsProfile,
    pub token_ids: Arc<[u32]>,
    pub rendered_prompt: String,
    pub token_lcp: usize,
    pub cold_wake: bool,
    /// Zero-based index of the right-hand block of each unfenced mismatch.
    pub raw_seam_merges: Vec<usize>,
    pub fence_verified: bool,
    /// Zero-based content block positions to mark with cache_control.
    pub breakpoints: Vec<usize>,
    pub cached_tokens: usize,
    pub write_tokens: usize,
    pub uncached_tokens: usize,
    pub billed_token_pct: u128,
}

#[derive(Clone, Debug)]
pub(crate) struct CachePhysics {
    pub profile: CachePhysicsProfile,
    tokenizer: Arc<dyn Tokenizer>,
    previous: Arc<[u32]>,
    previous_markers: Vec<(usize, usize)>,
    timestamp: Option<u64>,
}

impl CachePhysics {
    pub fn new(
        profile: CachePhysicsProfile,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Result<Self, String> {
        Ok(Self {
            profile: profile.validate()?,
            tokenizer,
            previous: Arc::default(),
            previous_markers: vec![],
            timestamp: None,
        })
    }

    pub fn count(&self, text: &str) -> Result<usize, String> {
        let n = self.tokenizer.encode(&fenced(text))?.len();
        if n == 0 {
            return Err("tokenizer produced an empty framed block".into());
        }
        Ok(n)
    }

    pub fn advance(&mut self, now: Option<u64>) -> Result<bool, String> {
        let Some(t) = now else { return Ok(false) };
        let last = self.timestamp.unwrap_or(t);
        let gap = t
            .checked_sub(last)
            .ok_or("turn_timestamp moved backwards")?;
        self.timestamp = Some(t);
        Ok(gap > self.profile.cache_ttl_sec)
    }

    fn encode(&self, blocks: &[Physical]) -> Result<(String, Vec<u32>, Vec<usize>), String> {
        let mut prompt = String::new();
        let mut separate = Vec::new();
        let mut seams = Vec::new();
        let mut left = Vec::new();
        for (i, block) in blocks.iter().enumerate() {
            let frame = fenced(&block.content);
            let encoded = self.tokenizer.encode(&frame)?;
            if encoded.len() != block.tokens {
                return Err(format!("unstable token count at block {i}"));
            }
            separate.extend(encoded);
            prompt.push_str(&frame);
            let right = self.tokenizer.encode(&block.content)?;
            if i > 0 {
                let joined = self.tokenizer.encode(&format!(
                    "{}{}",
                    blocks[i - 1].content,
                    block.content
                ))?;
                if !joined.iter().eq(left.iter().chain(&right)) {
                    seams.push(i);
                }
            }
            left = right;
        }
        // A delimiter is a hypothesis, not a guarantee: verify the entire
        // string too, including regex pre-tokenization and 3+ block merges.
        let actual = self.tokenizer.encode(&prompt)?;
        if actual != separate {
            return Err("BPE merged across a delimiter fence; refusing an inexact layout".into());
        }
        Ok((prompt, actual, seams))
    }

    fn anthropic(
        &mut self,
        blocks: &[Physical],
        available: usize,
    ) -> Result<(Vec<usize>, usize, usize), String> {
        let mut ends = vec![];
        let mut survival = vec![];
        let mut n = 0;
        let mut wal = 0usize;
        for b in blocks.iter().take_while(|b| b.tier != Tier::L3) {
            n += b.tokens;
            ends.push(n);
            // Explicit one-turn forecast. WAL positions are less stable as
            // more earlier entries can move during compaction.
            let bps = match b.tier {
                Tier::L0 => 10000,
                Tier::L1 => 9700,
                _ => {
                    wal += 1;
                    9000 - 50 * wal.min(80) as u16
                }
            };
            survival.push(bps);
        }
        let previous: Vec<_> = self
            .previous_markers
            .iter()
            .filter_map(|&(i, end)| (end <= available && ends.get(i) == Some(&end)).then_some(i))
            .collect();
        let p = self.profile;
        let selected = optimal_breakpoints(
            &ends,
            &survival,
            &previous,
            p.min_prefix_tokens,
            p.read_pct,
            p.write_pct,
        )?;
        let hit = reachable_hit(&ends, &previous, &selected)?;
        let through = selected.last().map_or(0, |&i| ends[i]);
        self.previous_markers = selected.iter().map(|&i| (i, ends[i])).collect();
        Ok((selected, hit, through - hit))
    }

    pub fn record(&mut self, blocks: &[Physical], cold_wake: bool) -> Result<CacheReceipt, String> {
        let (rendered_prompt, ids, raw_seam_merges) = self.encode(blocks)?;
        let token_lcp = token_lcp(&self.previous, &ids);
        let available = if cold_wake { 0 } else { token_lcp };
        let p = self.profile;
        let (breakpoints, cached_tokens, write_tokens) = if p.provider == Provider::Anthropic {
            self.anthropic(blocks, available)?
        } else {
            let hit = p.page_hit(available, ids.len())?;
            let complete = ids.len() / p.page_size * p.page_size;
            let writes = if complete >= p.min_prefix_tokens {
                complete - hit
            } else {
                0
            };
            (vec![], hit, writes)
        };
        let uncached_tokens = ids.len() - cached_tokens - write_tokens;
        let billed_token_pct = cached_tokens as u128 * p.read_pct as u128
            + write_tokens as u128 * p.write_pct as u128
            + uncached_tokens as u128 * 100;
        self.previous = ids.into();
        Ok(CacheReceipt {
            profile: p,
            token_ids: self.previous.clone(),
            rendered_prompt,
            token_lcp,
            cold_wake,
            raw_seam_merges,
            fence_verified: true,
            breakpoints,
            cached_tokens,
            write_tokens,
            uncached_tokens,
            billed_token_pct,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aligned_hit_includes_floor_and_holds_back_last_vllm_token() {
        let p = CachePhysicsProfile::new(Provider::Openai);
        assert_eq!(p.page_hit(1023, 2048).unwrap(), 0);
        assert_eq!(p.page_hit(1151, 2048).unwrap(), 1024);
        for n in [16, 64, 128] {
            let mut v = CachePhysicsProfile::new(Provider::VllmPaged);
            v.page_size = n;
            assert_eq!(v.page_hit(2 * n, 2 * n).unwrap(), n);
            assert_eq!(v.page_hit(2 * n, 2 * n + 1).unwrap(), 2 * n);
        }
        assert!(
            serde_json::from_str::<CachePhysicsProfile>(r#"{"provider":"openai","page_size":0}"#)
                .is_err()
        );
    }
}
