//! Context selection and transactional prompt memory.
#![forbid(unsafe_code)]
pub mod arena;
pub mod engine;
pub mod mipmap;
pub mod reflex;
pub mod stream;

pub use arena::{ArenaConfig, PromptArena, PromptBlock, TurnReceipt, Upsert};
pub use engine::{ContextMMU, EngineConfig, LiveStepResult, Turn};
pub use mipmap::{ContextAtom, LODSlice, MipmapDAG, PackingPlan, Solver};
pub use reflex::{IntervalRule, Numeric, PatternRule, ReflexRouter};
pub use stream::{DGIMWindow, StreamConfig, SurpriseStreamGate};
pub mod markers;
pub mod physics;
pub mod tokenizer;
pub use physics::{CachePhysicsProfile, CacheReceipt, Provider, token_lcp};
pub use tokenizer::{Tokenizer, TokenizerConfig};
pub mod comparison;
pub use comparison::{InPlaceMutator, InPlaceReceipt};
