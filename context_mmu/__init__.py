"""ContextMMU: OS-style Virtual Memory Manager for Live Agent Context Injection."""

from .arena import PromptArena, PromptBlock, TurnReceipt, simulate_arena_trace
from .mipmap import ContextAtom, LODSlice, MipmapDAG, PackedSlice, PackingPlan
from .physics import CachePhysicsProfile, CacheReceipt, fenced, token_lcp
from .tokenizer import ByteTokenizer, DemoBPE, Tokenizer, build_tokenizer
from .markers import optimal_breakpoints
from .binding import Engine
from .cascade import CascadeEscalationMMU, CascadeDecision, CascadeReceipt, Tier3Request
from .mmu import ContextMMU, LiveStepResult
from .reflex import (
    AhoCorasickAutomaton,
    IntervalRule,
    NumericIntervalIndex,
    PatternRule,
    ReflexHit,
    ReflexRouter,
)
from .stream import DGIMWindow, StreamVerdict, SurpriseStreamGate
from .shared import Fact, Packet, SharedContext
from .signals import Delivery, ResyncRequired, Signal
from .epistemic import (
    CLAIM_STALE,
    CLAIM_VALID,
    HYPOTHESIS_CONFIRMED,
    HYPOTHESIS_FALSIFIED,
    HYPOTHESIS_OPEN,
    DerivedClaimNode,
    EpistemicGraph,
    FactNode,
    HypothesisNode,
    InvalidationReceipt,
    InvariantNode,
    content_hash,
)
from .prefix_slab import (
    PageSlot,
    PrefixStableSlab,
    SlabTurnReceipt,
    compare_slab_vs_naive_repack,
)
from .handover import (
    HandoverCapsule,
    NextFalsifiableProbe,
    compile_handover_capsule,
)

__all__ = [
    "CascadeEscalationMMU", "CascadeDecision", "CascadeReceipt", "Tier3Request",
    "CachePhysicsProfile", "CacheReceipt", "fenced", "token_lcp",
    "ByteTokenizer", "DemoBPE", "Tokenizer", "build_tokenizer", "optimal_breakpoints",
    "AhoCorasickAutomaton",
    "CLAIM_STALE",
    "CLAIM_VALID",
    "ContextAtom",
    "ContextMMU",
    "DGIMWindow",
    "Delivery",
    "DerivedClaimNode",
    "Engine",
    "EpistemicGraph",
    "Fact",
    "FactNode",
    "HYPOTHESIS_CONFIRMED",
    "HYPOTHESIS_FALSIFIED",
    "HYPOTHESIS_OPEN",
    "HandoverCapsule",
    "HypothesisNode",
    "IntervalRule",
    "InvalidationReceipt",
    "InvariantNode",
    "LODSlice",
    "LiveStepResult",
    "MipmapDAG",
    "NextFalsifiableProbe",
    "NumericIntervalIndex",
    "PackedSlice",
    "Packet",
    "PackingPlan",
    "PageSlot",
    "PatternRule",
    "PrefixStableSlab",
    "PromptArena",
    "PromptBlock",
    "ReflexHit",
    "ReflexRouter",
    "ResyncRequired",
    "SharedContext",
    "Signal",
    "SlabTurnReceipt",
    "StreamVerdict",
    "SurpriseStreamGate",
    "TurnReceipt",
    "compare_slab_vs_naive_repack",
    "compile_handover_capsule",
    "content_hash",
    "simulate_arena_trace",
]
