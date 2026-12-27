//! Paired in-place baseline. Both arms receive the same live records,
//! retained history and selected slices, with independent reuse state.
use crate::TurnReceipt;
use crate::arena::{Physical, Tier};
use crate::physics::{CachePhysics, CacheReceipt};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize)]
pub struct InPlaceReceipt {
    pub blocks: Vec<Physical>,
    pub cache: CacheReceipt,
}

pub struct InPlaceMutator(pub(crate) CachePhysics);

impl InPlaceMutator {
    pub fn observe(
        &mut self,
        receipt: &TurnReceipt,
        timestamp: Option<u64>,
    ) -> Result<InPlaceReceipt, String> {
        let mut blocks = Vec::new();
        let mut states = BTreeMap::new();
        let mut rest = Vec::new();
        for b in receipt.blocks.iter() {
            match b.tier {
                Tier::L0 => blocks.push(b.clone()),
                Tier::L1 | Tier::D => {
                    states.insert(&b.key, b.clone());
                }
                Tier::H | Tier::L3 => rest.push(b.clone()),
            }
        }
        // State is always a single in-place snapshot, even immediately
        // after the append-only arm has mixed an L1 snapshot with new D blocks.
        blocks.extend(states.into_values().map(|mut block| {
            std::sync::Arc::make_mut(&mut block).tier = Tier::L1;
            block
        }));
        blocks.extend(rest);
        let mut next = self.0.clone();
        let cold = next.advance(timestamp)?;
        let cache = next.record(&blocks, cold)?;
        self.0 = next;
        Ok(InPlaceReceipt { blocks, cache })
    }
}
