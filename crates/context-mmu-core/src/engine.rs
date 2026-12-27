//! Composition of immutable indexes with a private transactional session.
use crate::arena::{Block, total};
use crate::stream::StreamVerdict;
use crate::{
    ArenaConfig, ContextAtom, IntervalRule, MipmapDAG, Numeric, PackingPlan, PatternRule,
    PromptArena, ReflexRouter, Solver, StreamConfig, SurpriseStreamGate, TurnReceipt, Upsert,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    pub arena: ArenaConfig,
    #[serde(default)]
    pub atoms: Vec<ContextAtom>,
    #[serde(default)]
    pub tag_weights: BTreeMap<String, f64>,
    #[serde(default)]
    pub patterns: Vec<PatternRule>,
    #[serde(default)]
    pub intervals: Vec<IntervalRule>,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default)]
    pub stream: StreamConfig,
    #[serde(default = "default_budget")]
    pub l3_budget_tokens: usize,
    #[serde(default)]
    pub solver: Solver,
}

fn default_budget() -> usize {
    512
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Turn {
    pub upserts: Vec<Upsert>,
    pub event_text: String,
    pub turn_tokens: usize,
    pub turn_timestamp: Option<u64>,
    pub metrics: BTreeMap<String, Numeric>,
    pub extra_ephemeral: Vec<Block>,
    pub l3_budget_override: Option<usize>,
    /// Telemetry is classified in order and committed with the same turn.
    pub observations: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveStepResult {
    pub receipt: TurnReceipt,
    pub packing: PackingPlan,
    pub reflex_scores: BTreeMap<String, f64>,
    pub reflex_reasons: BTreeMap<String, Vec<String>>,
    pub stream: Vec<StreamVerdict>,
}

pub struct ContextMMU {
    arena: PromptArena,
    mipmap: MipmapDAG,
    reflex: ReflexRouter,
    stream: SurpriseStreamGate,
    budget: usize,
    solver: Solver,
}

impl ContextMMU {
    pub fn new(config: EngineConfig) -> Result<Self, String> {
        let arena = PromptArena::new(config.arena)?;
        let mut atoms = config.atoms;
        for atom in &mut atoms {
            for lod in &mut atom.lods {
                lod.tokens = arena.block_tokens(lod.tokens, &lod.content)?;
            }
        }
        Ok(Self {
            arena,
            mipmap: MipmapDAG::new(atoms, config.tag_weights)?,
            reflex: ReflexRouter::new(config.patterns, config.intervals, config.case_sensitive)?,
            stream: SurpriseStreamGate::new(config.stream)?,
            budget: config.l3_budget_tokens,
            solver: config.solver,
        })
    }

    pub fn arena(&self) -> &PromptArena {
        &self.arena
    }
    pub fn mipmap(&self) -> &MipmapDAG {
        &self.mipmap
    }
    pub fn reflex(&self) -> &ReflexRouter {
        &self.reflex
    }
    pub fn stream(&self) -> &SurpriseStreamGate {
        &self.stream
    }
    pub fn stage_state_delta(&mut self, upsert: Upsert) -> Result<(), String> {
        self.arena.stage_upsert(upsert)
    }
    pub fn clear_pending_upserts(&mut self) {
        self.arena.clear_pending_upserts();
    }

    pub fn step(&mut self, mut turn: Turn) -> Result<LiveStepResult, String> {
        let mut arena = self.arena.clone();
        for u in turn.upserts {
            arena.stage_upsert(u)?;
        }
        let mut gate = self.stream.clone();
        let stream = turn
            .observations
            .into_iter()
            .map(|x| gate.observe(x))
            .collect::<Result<_, _>>()?;
        let (reflex_scores, reflex_reasons) = self.reflex.route(&turn.event_text, &turn.metrics)?;
        turn.turn_tokens = arena.measure_turn(
            turn.turn_tokens,
            &turn.event_text,
            &mut turn.extra_ephemeral,
        )?;
        let extra = total(turn.extra_ephemeral.iter().map(|e| e.1))?;
        let mut budget = turn
            .l3_budget_override
            .unwrap_or(self.budget)
            .saturating_sub(extra);
        // Tail shedding precedes history eviction. Only promise slices that
        // survive that ordering, including when history alone exceeds the cap.
        if let Some(cap) = arena.hard_token_cap() {
            let minimum = arena.projected_persistent_live_tokens(turn.turn_tokens)?;
            budget = budget.min(cap.saturating_sub(minimum).saturating_sub(extra));
        }
        let packing = self.mipmap.pack(
            budget,
            &reflex_scores,
            &arena.active_persistent_lods(),
            self.solver,
        )?;
        let tail = packing
            .slices
            .iter()
            .map(|s| {
                (
                    format!("{}@L{}", s.atom_id, s.level),
                    s.tokens,
                    s.content.clone(),
                )
            })
            .chain(turn.extra_ephemeral)
            .collect();
        let receipt = arena.render(turn.turn_tokens, turn.event_text, tail, turn.turn_timestamp)?;
        if receipt.ephemeral_l3_tokens < packing.total_tokens {
            return Err("physical tail lost a selected slice".into());
        }
        self.arena = arena;
        self.stream = gate;
        Ok(LiveStepResult {
            receipt,
            packing,
            reflex_scores,
            reflex_reasons,
            stream,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejected_step_leaves_no_observations_or_staged_deltas() {
        let mut mmu = ContextMMU::new(
            serde_json::from_str(r#"{"arena":{"boot_blocks":[["b",3,"B"]],"hard_token_cap":7}}"#)
                .unwrap(),
        )
        .unwrap();
        let bad = Turn {
            observations: vec![123.0],
            turn_tokens: 3,
            upserts: vec![Upsert {
                key: "x".into(),
                tokens: 2,
                content: "state".into(),
                lod: Some(1),
            }],
            ..Turn::default()
        };
        assert!(mmu.step(bad).is_err());
        assert!(mmu.arena().active_persistent_lods().is_empty());
        assert_eq!(mmu.stream().window().tick(), 0);
        let r = mmu
            .step(Turn {
                turn_tokens: 4,
                ..Turn::default()
            })
            .unwrap();
        assert_eq!(r.receipt.prompt_tokens, 7);
    }
}
