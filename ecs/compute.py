"""ECS compute primitives: pair the context data structures with inference infrastructure.

Three primitives:

* ``KVBlockTablePlanner`` maps a rendered prompt onto chained SHA-256 block IDs, the
  same shape PagedAttention prefix caches use (``H_i = sha256(H_{i-1} || block_i)``),
  and reports which physical KV blocks a server could keep, reuse or must compute.
* ``SpeculativeSubgraphVerifier`` takes the STALE cone left by a fact mutation, builds one
  shared fact/invariant prefix plus one short suffix per stale claim, sends them to a
  pluggable batch backend, and applies the verdicts in topological waves.
* ``AsyncMipmapPipeline`` distils raw blobs into strictly increasing L0/L1/L2 slices on a
  background thread pool, off the foreground agent's latency path.

Nothing here measures GPU time. The planner and verifier count blocks and calls exactly;
wall-clock speedups depend on the serving stack and are measured separately.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import struct
from threading import RLock
from typing import Callable, Mapping, Protocol, Sequence
import urllib.request

from context_mmu.epistemic import (
    CLAIM_STALE,
    DerivedClaimNode,
    EpistemicGraph,
)
from context_mmu.mipmap import LODSlice

from .tokenizer import ByteTokenizer, CodeTokenizer, Tokenizer, checked_token_ids
from .native import (
    DEFAULT_KERNEL,
    ECS_MAX_BLOCK_SIZE,
    ECS_MAX_NODES,
    ecs_plan_kv_blocks,
    graph_stale_cone_and_waves,
)

DEFAULT_MODEL = "ibm-granite/granite-4.2-3b"


# --------------------------------------------------------------------------------------
# 1. KV block table planner
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KVBlockPlan:
    """Physical KV block accounting for one rendered prompt."""

    block_size: int
    total_tokens: int
    block_hashes: tuple[str, ...]
    partial_tail_tokens: int
    pinned_vram_blocks: int
    reused_vram_blocks: int
    newly_allocated_blocks: int
    fragmentation_ratio: float = 0.0

    @property
    def total_blocks(self) -> int:
        return len(self.block_hashes) + (1 if self.partial_tail_tokens else 0)

    @property
    def reuse_pct(self) -> float:
        total = self.total_blocks
        return round(100.0 * self.reused_vram_blocks / total, 2) if total else 0.0

    def kv_vram_bytes_estimate(
        self,
        *,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        dtype_bytes: int = 2,
        blocks: int | None = None,
    ) -> int:
        """Bytes of K and V for ``blocks`` (default: all blocks) of ``block_size`` tokens."""
        count = self.total_blocks if blocks is None else int(blocks)
        return kv_bytes_per_token(num_layers, num_kv_heads, head_dim, dtype_bytes) * self.block_size * count

    def to_dict(self) -> dict[str, object]:
        return {
            "block_size": self.block_size,
            "total_tokens": self.total_tokens,
            "total_blocks": self.total_blocks,
            "block_hashes": list(self.block_hashes),
            "partial_tail_tokens": self.partial_tail_tokens,
            "pinned_vram_blocks": self.pinned_vram_blocks,
            "reused_vram_blocks": self.reused_vram_blocks,
            "newly_allocated_blocks": self.newly_allocated_blocks,
            "reuse_pct": self.reuse_pct,
            "fragmentation_ratio": self.fragmentation_ratio,
        }


def kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int) -> int:
    for name, value in (
        ("num_layers", num_layers),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("dtype_bytes", dtype_bytes),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive int")
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes


class KVBlockTablePlanner:
    """Chained SHA-256 block IDs over token IDs, as prefix-caching servers compute them.

    ``H_-1 = sha256("ecs-kv-root" + salt)``; ``H_i = sha256(hex(H_{i-1}) || uint32le(token_ids_i))``.
    The Node SDK uses the same encoding, so both produce identical block IDs.

    Only full blocks are hashed and reusable; a trailing partial block is always newly
    computed. ``pinned_vram_blocks`` are blocks inside the frozen prefix boundary that the
    previous plan already held at the same position; ``reused_vram_blocks`` is the length
    of the common hash prefix with the previous plan (a later mismatch breaks the chain).
    """

    def __init__(self, *, block_size: int = 64, tokenizer: Tokenizer | None = None, cache_salt: str = "") -> None:
        if type(block_size) is not int or not (1 <= block_size <= ECS_MAX_BLOCK_SIZE):
            raise ValueError(f"block_size must be a positive int <= {ECS_MAX_BLOCK_SIZE}")
        self.block_size = block_size
        self.tokenizer = tokenizer if tokenizer is not None else CodeTokenizer()
        self.cache_salt = str(cache_salt)
        self._previous: tuple[str, ...] = ()
        self._previous_packed: bytes = b""
        self._lock = RLock()

    def root_hash(self) -> str:
        return hashlib.sha256(f"ecs-kv-root{self.cache_salt}".encode("utf-8")).hexdigest()

    def hash_blocks(self, token_ids: Sequence[int]) -> tuple[tuple[str, ...], int]:
        token_ids = checked_token_ids(token_ids)
        if DEFAULT_KERNEL.active:
            try:
                res = ecs_plan_kv_blocks(
                    token_ids,
                    block_size=self.block_size,
                    cache_salt=self.cache_salt,
                    kernel=DEFAULT_KERNEL,
                )
                return res.block_hashes, res.partial_tail_tokens
            except (OverflowError, TypeError):
                return self._hash_blocks_python(token_ids)
        return self._hash_blocks_python(token_ids)

    def _hash_blocks_python(self, token_ids: Sequence[int]) -> tuple[tuple[str, ...], int]:
        hashes: list[str] = []
        parent = self.root_hash()
        full = len(token_ids) // self.block_size
        for i in range(full):
            block = token_ids[i * self.block_size : (i + 1) * self.block_size]
            # Shared with bindings/node/ecs.mjs: hex(parent) as ASCII, then token IDs as uint32 LE.
            parent = hashlib.sha256(parent.encode("ascii") + struct.pack(f"<{len(block)}I", *block)).hexdigest()
            hashes.append(parent)
        return tuple(hashes), len(token_ids) - full * self.block_size

    def plan(
        self,
        prompt: str | Sequence[int],
        *,
        frozen_prefix_tokens: int = 0,
        previous: Sequence[str] | None = None,
        remember: bool = True,
    ) -> KVBlockPlan:
        # Only the byte codec can pass strings straight to the native UTF-8 path.
        if isinstance(prompt, str):
            if type(self.tokenizer) is not ByteTokenizer:
                prompt = checked_token_ids(self.tokenizer.encode(prompt))
        else:
            prompt = checked_token_ids(prompt)
        if DEFAULT_KERNEL.active:
            with self._lock:
                prev_arg: Sequence[str] | bytes = (
                    tuple(previous) if previous is not None else self._previous_packed
                )
                try:
                    res = ecs_plan_kv_blocks(
                        prompt,
                        block_size=self.block_size,
                        cache_salt=self.cache_salt,
                        prev_hashes=prev_arg,
                        frozen_prefix_tokens=frozen_prefix_tokens,
                        kernel=DEFAULT_KERNEL,
                    )
                    if remember:
                        self._previous = res.block_hashes
                        self._previous_packed = res.packed_hashes_ascii
                    return KVBlockPlan(
                        block_size=res.block_size,
                        total_tokens=res.total_tokens,
                        block_hashes=res.block_hashes,
                        partial_tail_tokens=res.partial_tail_tokens,
                        pinned_vram_blocks=res.pinned_vram_blocks,
                        reused_vram_blocks=res.reused_vram_blocks,
                        newly_allocated_blocks=res.newly_allocated_blocks,
                        fragmentation_ratio=res.fragmentation_ratio,
                    )
                except (OverflowError, TypeError):
                    return self._plan_python(
                        prompt,
                        frozen_prefix_tokens=frozen_prefix_tokens,
                        previous=previous,
                        remember=remember,
                    )
        return self._plan_python(
            prompt,
            frozen_prefix_tokens=frozen_prefix_tokens,
            previous=previous,
            remember=remember,
        )

    def _plan_python(
        self,
        prompt: str | Sequence[int],
        *,
        frozen_prefix_tokens: int = 0,
        previous: Sequence[str] | None = None,
        remember: bool = True,
    ) -> KVBlockPlan:
        token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        hashes, tail = self._hash_blocks_python(token_ids)
        with self._lock:
            prior = tuple(previous) if previous is not None else self._previous
            reused = 0
            for mine, theirs in zip(hashes, prior):
                if mine != theirs:
                    break
                reused += 1
            frozen_blocks = max(0, int(frozen_prefix_tokens)) // self.block_size
            pinned = min(reused, frozen_blocks)
            total_blocks = len(hashes) + (1 if tail else 0)
            n_prev = len(prior)
            broken_prior = (n_prev - reused) if n_prev > reused else 0
            denom_tokens = (total_blocks + broken_prior) * self.block_size
            if denom_tokens > 0:
                internal_slack = total_blocks * self.block_size - len(token_ids)
                wasted_tokens = internal_slack + broken_prior * self.block_size
                frag_ratio = int((10000.0 * wasted_tokens) / denom_tokens + 0.5) / 10000.0
            else:
                frag_ratio = 0.0
            plan = KVBlockPlan(
                block_size=self.block_size,
                total_tokens=len(token_ids),
                block_hashes=hashes,
                partial_tail_tokens=tail,
                pinned_vram_blocks=pinned,
                reused_vram_blocks=reused,
                newly_allocated_blocks=total_blocks - reused,
                fragmentation_ratio=frag_ratio,
            )
            if remember:
                self._previous = hashes
                self._previous_packed = "".join(hashes).encode("ascii")
            return plan


# --------------------------------------------------------------------------------------
# 2. Speculative stale-subgraph verifier
# --------------------------------------------------------------------------------------

BatchFn = Callable[[str, list[str]], Sequence[object]]


class ComputeBackend(Protocol):
    name: str

    def verify_batch(self, shared_prefix: str, claim_prompts: list[str]) -> list[tuple[bool, str]]: ...


def _normalise_verdict(raw: object, index: int) -> tuple[bool, str]:
    if isinstance(raw, bool):
        return raw, ""
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], bool):
        return raw[0], str(raw[1])
    raise ValueError(f"verifier result {index} must be bool or (bool, reason), got {raw!r}")


class CallableBackend:
    """Wraps ``fn(shared_prefix, claim_prompts) -> [bool | (bool, reason)]``."""

    def __init__(self, fn: BatchFn, *, name: str = "callable") -> None:
        self.fn = fn
        self.name = name
        self.calls = 0

    def verify_batch(self, shared_prefix: str, claim_prompts: list[str]) -> list[tuple[bool, str]]:
        self.calls += 1
        raw = list(self.fn(shared_prefix, claim_prompts))
        if len(raw) != len(claim_prompts):
            raise ValueError(f"backend returned {len(raw)} verdicts for {len(claim_prompts)} prompts")
        return [_normalise_verdict(r, i) for i, r in enumerate(raw)]


class LocalParallelBackend:
    """Runs a per-claim verifier ``fn(shared_prefix, claim_prompt)`` on a thread pool.

    One ``verify_batch`` call is one logical batch; this backend is for local checks
    (tests, linters, deterministic tools), not GPU inference.
    """

    def __init__(self, fn: Callable[[str, str], object], *, max_workers: int = 8) -> None:
        self.fn = fn
        self.max_workers = max_workers
        self.name = "local-parallel"
        self.calls = 0

    def verify_batch(self, shared_prefix: str, claim_prompts: list[str]) -> list[tuple[bool, str]]:
        self.calls += 1
        if not claim_prompts:
            return []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(claim_prompts))) as pool:
            raw = list(pool.map(lambda p: self.fn(shared_prefix, p), claim_prompts))
        return [_normalise_verdict(r, i) for i, r in enumerate(raw)]


class VLLMOpenAIBatchBackend:
    """Sends one completions request with K prompts that share a byte-identical prefix.

    vLLM's automatic prefix caching computes the shared prefix's KV blocks once and reuses
    them for every suffix in the batch. The model must answer ``VALID`` or ``FALSIFIED``
    on the first line. Network I/O only happens when ``verify_batch`` is called.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        max_tokens: int = 24,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.name = f"vllm-openai:{model}"
        self.calls = 0

    def build_payload(self, shared_prefix: str, claim_prompts: list[str]) -> dict[str, object]:
        return {
            "model": self.model,
            "prompt": [shared_prefix + suffix for suffix in claim_prompts],
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
        }

    def verify_batch(self, shared_prefix: str, claim_prompts: list[str]) -> list[tuple[bool, str]]:
        self.calls += 1
        body = json.dumps(self.build_payload(shared_prefix, claim_prompts)).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/completions", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = sorted(data.get("choices", []), key=lambda c: int(c.get("index", 0)))
        if len(choices) != len(claim_prompts):
            raise ValueError(f"server returned {len(choices)} choices for {len(claim_prompts)} prompts")
        out: list[tuple[bool, str]] = []
        for choice in choices:
            text = str(choice.get("text", "")).strip()
            first = text.splitlines()[0].strip().upper() if text else ""
            if first.startswith("VALID"):
                out.append((True, text))
            elif first.startswith("FALSIFIED"):
                out.append((False, text))
            else:
                raise ValueError(f"unparseable verifier answer {text!r}")
        return out


@dataclass(frozen=True)
class ComputeVerificationReceipt:
    """What the speculative sweep did, in exact counts."""

    total_claims: int
    stale_cone: tuple[str, ...]
    pruned_valid_claims: int
    waves: tuple[tuple[str, ...], ...]
    verified: tuple[str, ...]
    falsified: tuple[str, ...]
    reasons: Mapping[str, str]
    backend: str
    batch_calls: int
    shared_prefix_tokens: int
    suffix_tokens: tuple[int, ...]

    @property
    def sequential_calls_avoided(self) -> int:
        return max(0, len(self.stale_cone) - self.batch_calls)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_claims": self.total_claims,
            "stale_cone": list(self.stale_cone),
            "stale_count": len(self.stale_cone),
            "pruned_valid_claims": self.pruned_valid_claims,
            "waves": [list(w) for w in self.waves],
            "verified": list(self.verified),
            "falsified": list(self.falsified),
            "reasons": dict(self.reasons),
            "backend": self.backend,
            "batch_calls": self.batch_calls,
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "suffix_tokens": list(self.suffix_tokens),
        }


def _stale_cone_python(graph: EpistemicGraph) -> tuple[str, ...]:
    """Pure-Python reference topological STALE claim order."""
    stale = {c.id: c for c in graph.claims() if c.status == CLAIM_STALE}
    order: list[str] = []
    placed: set[str] = set()
    remaining = sorted(stale)
    while remaining:
        progressed = False
        for cid in list(remaining):
            deps = {d for d, _ in stale[cid].requires if d in stale}
            if deps <= placed:
                order.append(cid)
                placed.add(cid)
                remaining.remove(cid)
                progressed = True
        if not progressed:
            raise ValueError(f"cycle among stale claims: {remaining}")
    return tuple(order)


def _stale_waves_python(graph: EpistemicGraph) -> tuple[tuple[str, ...], ...]:
    """Pure-Python reference wave frontiers."""
    stale = {c.id: c for c in graph.claims() if c.status == CLAIM_STALE}
    depth: dict[str, int] = {}
    for cid in _stale_cone_python(graph):
        deps = [depth[d] for d, _ in stale[cid].requires if d in stale]
        depth[cid] = 1 + max(deps) if deps else 0
    waves: dict[int, list[str]] = {}
    for cid, d in depth.items():
        waves.setdefault(d, []).append(cid)
    return tuple(tuple(sorted(waves[d])) for d in sorted(waves))


def stale_cone(graph: EpistemicGraph) -> tuple[str, ...]:
    """STALE claim IDs in topological order (a claim follows every stale claim it requires)."""
    if DEFAULT_KERNEL.active:
        n_est = len(graph.claims()) + len(graph.facts()) + len(graph.invariants()) + len(graph.hypotheses())
        if n_est <= ECS_MAX_NODES:
            cone, _ = graph_stale_cone_and_waves(graph, kernel=DEFAULT_KERNEL)
            return cone
    return _stale_cone_python(graph)


def stale_waves(graph: EpistemicGraph) -> tuple[tuple[str, ...], ...]:
    """Group the stale cone into waves; wave n depends only on facts and waves < n."""
    if DEFAULT_KERNEL.active:
        n_est = len(graph.claims()) + len(graph.facts()) + len(graph.invariants()) + len(graph.hypotheses())
        if n_est <= ECS_MAX_NODES:
            _, waves = graph_stale_cone_and_waves(graph, kernel=DEFAULT_KERNEL)
            return waves
    return _stale_waves_python(graph)


class SpeculativeSubgraphVerifier:
    """Re-verify only the STALE cone, one shared-prefix batch per topological wave."""

    def __init__(self, backend: ComputeBackend | BatchFn, *, tokenizer: Tokenizer | None = None) -> None:
        self.backend: ComputeBackend = backend if hasattr(backend, "verify_batch") else CallableBackend(backend)  # type: ignore[arg-type]
        self.tokenizer = tokenizer if tokenizer is not None else CodeTokenizer()

    @staticmethod
    def shared_prefix(graph: EpistemicGraph) -> str:
        lines = ["[ECS_VERIFY] Answer VALID or FALSIFIED for the claim after the facts.", "[INVARIANTS]"]
        lines += [inv.render() for inv in graph.invariants()]
        lines.append("[FACTS]")
        for fact in sorted(graph.facts(), key=lambda f: f.id):
            lines.append(f"FACT {fact.id}@r{fact.rev}: {fact.full_content}")
        lines.append("[CLAIM]")
        return "\n".join(lines) + "\n"

    @staticmethod
    def claim_suffix(graph: EpistemicGraph, claim: DerivedClaimNode) -> str:
        deps = ", ".join(f"{d}@r{graph.current_revision(d)}" for d, _ in claim.requires)
        return f"{claim.id}: {claim.claim}\nDEPENDS_ON: {deps}\nANSWER:"

    def verify(self, graph: EpistemicGraph) -> ComputeVerificationReceipt:
        total = len(graph.claims())
        cone = stale_cone(graph)
        waves = stale_waves(graph)
        verified: list[str] = []
        falsified: list[str] = []
        reasons: dict[str, str] = {}
        batch_calls = 0
        suffix_tokens: list[int] = []
        prefix = self.shared_prefix(graph)
        quarantined: set[str] = set()
        for wave in waves:
            ready: list[DerivedClaimNode] = []
            for cid in wave:
                claim = graph.get_claim(cid)
                if claim is None:
                    raise KeyError(f"claim {cid!r} disappeared during verification")
                blocked = [d for d, _ in claim.requires if d in quarantined]
                dead = [d for d, _ in claim.requires if graph.current_revision(d) is None or graph.is_ruled_out(d)]
                if blocked or dead:
                    quarantined.add(cid)
                    falsified.append(cid)
                    why = [f"upstream falsified: {', '.join(blocked)}"] if blocked else []
                    why += [f"dependency removed or ruled out: {', '.join(dead)}"] if dead else []
                    reasons[cid] = "; ".join(why)
                    continue
                ready.append(claim)
            if not ready:
                continue
            suffixes = [self.claim_suffix(graph, c) for c in ready]
            suffix_tokens.extend(len(self.tokenizer.encode(s)) for s in suffixes)
            verdicts = self.backend.verify_batch(prefix, suffixes)
            batch_calls += 1
            if len(verdicts) != len(ready):
                raise ValueError(f"backend returned {len(verdicts)} verdicts for {len(ready)} claims")
            for claim, (ok, reason) in zip(ready, verdicts):
                if ok:
                    fresh_requires = tuple((d, graph.current_revision(d)) for d, _ in claim.requires)
                    graph.reverify_claim(claim.id, claim.claim, fresh_requires)  # type: ignore[arg-type]
                    verified.append(claim.id)
                else:
                    quarantined.add(claim.id)
                    falsified.append(claim.id)
                if reason:
                    reasons[claim.id] = reason
        return ComputeVerificationReceipt(
            total_claims=total,
            stale_cone=cone,
            pruned_valid_claims=total - len(cone),
            waves=waves,
            verified=tuple(verified),
            falsified=tuple(falsified),
            reasons=reasons,
            backend=getattr(self.backend, "name", type(self.backend).__name__),
            batch_calls=batch_calls,
            shared_prefix_tokens=len(self.tokenizer.encode(prefix)),
            suffix_tokens=tuple(suffix_tokens),
        )


# --------------------------------------------------------------------------------------
# 3. Async mipmap pipeline
# --------------------------------------------------------------------------------------


def build_lod_slices(
    content: str,
    *,
    summary: str | None = None,
    contract_slice: str | None = None,
    tokenizer: Tokenizer | None = None,
) -> tuple[LODSlice, ...]:
    """Contiguous 0..k-1 slices with strictly increasing token counts, ending at full content.

    Candidates that are not strictly smaller than the next level are dropped, so short
    strings collapse to a single level instead of failing validation.
    """
    if type(content) is not str or not content:
        raise ValueError("content must be a non-empty string")
    codec = tokenizer if tokenizer is not None else CodeTokenizer()
    auto_summary = content.strip().splitlines()[0][:96] if content.strip() else content
    candidates = [summary if summary is not None else auto_summary, contract_slice, content]
    chosen: list[tuple[str, int]] = []
    for text in reversed(candidates):
        if not text:
            continue
        n = max(1, len(codec.encode(text)))
        if not chosen or n < chosen[-1][1]:
            chosen.append((text, n))
    chosen.reverse()
    full = chosen[-1][1]
    return tuple(
        LODSlice(level=i, tokens=n, scale=1.0 if i == len(chosen) - 1 else n / full, content=text)
        for i, (text, n) in enumerate(chosen)
    )


def structural_distill(raw_text: str) -> tuple[str, str]:
    """Deterministic distiller: first line as L0, signature-like lines as L1."""
    lines = [ln.rstrip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return raw_text, raw_text
    sig = [ln for ln in lines if ln.lstrip().startswith(("def ", "class ", "async def ", "function ", "export ", "fn ", "pub ", "CREATE ", "interface "))]
    return lines[0][:96], "\n".join(sig) if sig else "\n".join(lines[:8])


@dataclass
class _Job:
    fact_id: str
    future: Future = field(repr=False)


class AsyncMipmapPipeline:
    """Distil raw blobs into LOD slices on background threads (lazily spawned on first submit)."""

    def __init__(
        self,
        *,
        max_workers: int = 4,
        tokenizer: Tokenizer | None = None,
        distiller: Callable[[str], tuple[str, str]] | None = None,
    ) -> None:
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive int")
        self._max_workers = max_workers
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False
        self.tokenizer = tokenizer if tokenizer is not None else CodeTokenizer()
        self.distiller = distiller if distiller is not None else structural_distill
        self._jobs: list[_Job] = []
        self._ready: dict[str, tuple[LODSlice, ...]] = {}
        self._errors: dict[str, BaseException] = {}
        self._lock = RLock()

    def _ensure_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncMipmapPipeline is closed")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="ecs-mipmap")
            return self._pool

    def _work(self, raw_text: str) -> tuple[LODSlice, ...]:
        l0, l1 = self.distiller(raw_text)
        return build_lod_slices(raw_text, summary=l0, contract_slice=l1, tokenizer=self.tokenizer)

    def submit_blob(self, fact_id: str, raw_text: str) -> Future:
        with self._lock:
            pool = self._ensure_pool()
            fut = pool.submit(self._work, raw_text)
            self._jobs.append(_Job(fact_id, fut))
            return fut

    def get_ready(self) -> dict[str, tuple[LODSlice, ...]]:
        """Collect finished jobs without blocking. Failed jobs are kept in ``errors``."""
        with self._lock:
            pending: list[_Job] = []
            for job in self._jobs:
                if not job.future.done():
                    pending.append(job)
                    continue
                exc = job.future.exception()
                if exc is not None:
                    self._errors[job.fact_id] = exc
                else:
                    self._ready[job.fact_id] = job.future.result()
            self._jobs = pending
            return dict(self._ready)

    def drain(self, timeout: float | None = None) -> dict[str, tuple[LODSlice, ...]]:
        with self._lock:
            jobs = list(self._jobs)
        for job in jobs:
            job.future.exception(timeout=timeout)
        return self.get_ready()

    @property
    def errors(self) -> dict[str, BaseException]:
        with self._lock:
            return dict(self._errors)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=True)


@dataclass
class ECSComputeEngine:
    """Bundle of the three compute primitives an ``ECS`` instance can attach."""

    backend: ComputeBackend | BatchFn | None = None
    block_size: int = 64
    tokenizer: Tokenizer | None = None
    cache_salt: str = ""
    planner: KVBlockTablePlanner = field(init=False)
    mipmap: AsyncMipmapPipeline = field(init=False)

    def __post_init__(self) -> None:
        if self.tokenizer is None:
            self.tokenizer = CodeTokenizer()
        self.planner = KVBlockTablePlanner(block_size=self.block_size, tokenizer=self.tokenizer, cache_salt=self.cache_salt)
        self.mipmap = AsyncMipmapPipeline(tokenizer=self.tokenizer)

    def verifier(self, backend: ComputeBackend | BatchFn | None = None) -> SpeculativeSubgraphVerifier:
        chosen = backend if backend is not None else self.backend
        if chosen is None:
            raise ValueError("no compute backend attached: pass verifier_fn or ECSComputeEngine(backend=...)")
        return SpeculativeSubgraphVerifier(chosen, tokenizer=self.tokenizer)
