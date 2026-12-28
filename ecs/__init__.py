"""ECS — Epistemic Causal Slab.

A developer SDK over ``context_mmu``'s EpistemicGraph, PrefixStableSlab and
HandoverCapsule, plus compute primitives that map them onto KV-cache blocks and
batched re-verification. ``import context_mmu`` keeps working unchanged.
"""

from .adapters import to_anthropic_messages, to_gemini_contents, to_openai_messages, to_vllm_granite_request
from .cluster import InvalidationGossip, PrefixAffinityRouter, ShardReplica, StaleClaimError, StaleEpochError
from .compute import (
    DEFAULT_MODEL,
    AsyncMipmapPipeline,
    CallableBackend,
    ComputeVerificationReceipt,
    ECSComputeEngine,
    KVBlockPlan,
    KVBlockTablePlanner,
    LocalParallelBackend,
    SpeculativeSubgraphVerifier,
    VLLMOpenAIBatchBackend,
    build_lod_slices,
    kv_bytes_per_token,
    stale_cone,
    stale_waves,
)
from .native import (
    DEFAULT_KERNEL,
    NativeECSKernel,
    NativeKVPlanResult,
    PackedBitsetDAG,
    StaleBitsetResult,
    benchmark_native_vs_python,
    ecs_plan_kv_blocks,
    ecs_stale_cone_bitset,
)
from .tokenizer import ByteTokenizer, CodeTokenizer, TiktokenBPE, Tokenizer
from .persistence import InvalidSnapshot, StoreConflict
from .sdk import ECS, ECSTurnBundle, FactObservationResult, tool
from .repo_bridge import record_test, sync_files, sync_repo
from .autograph import autograph_sync, derive_auto_claim
from .studio import export_studio

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_KERNEL",
    "DEFAULT_MODEL",
    "ECS",
    "CodeTokenizer",
    "ByteTokenizer",
    "TiktokenBPE",
    "Tokenizer",
    "InvalidSnapshot",
    "StoreConflict",
    "ECSTurnBundle",
    "FactObservationResult",
    "InvalidationGossip",
    "PrefixAffinityRouter",
    "ShardReplica",
    "StaleClaimError",
    "StaleEpochError",
    "NativeECSKernel",
    "NativeKVPlanResult",
    "PackedBitsetDAG",
    "StaleBitsetResult",
    "benchmark_native_vs_python",
    "ecs_plan_kv_blocks",
    "ecs_stale_cone_bitset",
    "tool",
    "record_test",
    "sync_files",
    "sync_repo",
    "autograph_sync",
    "derive_auto_claim",
    "export_studio",
    "AsyncMipmapPipeline",
    "CallableBackend",
    "ComputeVerificationReceipt",
    "ECSComputeEngine",
    "KVBlockPlan",
    "KVBlockTablePlanner",
    "LocalParallelBackend",
    "SpeculativeSubgraphVerifier",
    "VLLMOpenAIBatchBackend",
    "build_lod_slices",
    "kv_bytes_per_token",
    "stale_cone",
    "stale_waves",
    "to_anthropic_messages",
    "to_gemini_contents",
    "to_openai_messages",
    "to_vllm_granite_request",
]
