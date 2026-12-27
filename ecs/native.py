"""Native C (`libecs_native.dylib` / `libecs_native.so`) ctypes bridge with transparent Python fallback.

Accelerates ECS's two hot compute loops:
  1. ``ecs_stale_cone_bitset``: 64-bit packed bitset transitive stale-cone propagation
     and parallel speculative verification wave frontiers (``N <= 4096``).
  2. ``ecs_plan_kv_blocks``: SIMD-widened chained SHA-256 KV block-table hashing,
     longest-common-prefix reuse scoring, 64-bit rolling fingerprint, and fragmentation ratio.
"""

from __future__ import annotations

import array
import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import sys
from threading import RLock
import time
from typing import Iterable, Sequence

from context_mmu.epistemic import CLAIM_STALE, EpistemicGraph

ECS_MAX_NODES = 4096
ECS_MAX_BLOCK_SIZE = 65536
ECS_MAX_KV_TOKENS = 0xFFFFFFFF
ECS_DIR = Path(__file__).resolve().parent
C_SOURCE_PATH = ECS_DIR / "_native_ecs.c"


def default_library_path() -> Path:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    return ECS_DIR / f"libecs_native{ext}"


def _resolve_c_compiler(preferred: str = "clang") -> str:
    candidates: list[str] = []
    if preferred and preferred != "auto":
        candidates.append(preferred)
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        candidates.append(env_cc.split()[0])
    for fallback in ("clang", "cc", "gcc"):
        if fallback not in candidates:
            candidates.append(fallback)
    for cand in candidates:
        if shutil.which(cand):
            return cand
    return preferred or "clang"


def _arch_tune_flags() -> list[str]:
    mach = platform.machine().lower()
    if mach in {"arm64", "aarch64"}:
        return ["-mcpu=native"]
    if mach in {"x86_64", "amd64"}:
        return ["-march=native"]
    return []


def compile_native_library(output_path: Path | None = None, *, compiler: str = "clang") -> Path:
    """Compile ``ecs/_native_ecs.c`` with ``-std=c11 -O3 -shared -fPIC`` (plus arch tuning when supported)."""
    target = output_path if output_path is not None else default_library_path()
    cc = _resolve_c_compiler(compiler)
    tune = _arch_tune_flags()
    attempts = [
        [cc, "-std=c11", "-O3", *tune, "-shared", "-fPIC", str(C_SOURCE_PATH), "-o", str(target)],
    ]
    if tune:
        attempts.append([cc, "-std=c11", "-O3", "-shared", "-fPIC", str(C_SOURCE_PATH), "-o", str(target)])
    last_err: subprocess.CalledProcessError | None = None
    for cmd in attempts:
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return target
        except subprocess.CalledProcessError as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


class _CKVPlanMetrics(ctypes.Structure):
    _fields_ = [
        ("block_size", ctypes.c_uint32),
        ("total_tokens", ctypes.c_uint32),
        ("full_blocks", ctypes.c_uint32),
        ("total_blocks", ctypes.c_uint32),
        ("partial_tail_tokens", ctypes.c_uint32),
        ("pinned_vram_blocks", ctypes.c_uint32),
        ("reused_vram_blocks", ctypes.c_uint32),
        ("newly_allocated_blocks", ctypes.c_uint32),
        ("rolling_fingerprint", ctypes.c_uint64),
        ("reuse_pct", ctypes.c_double),
        ("fragmentation_ratio", ctypes.c_double),
    ]


@dataclass(frozen=True)
class StaleBitsetResult:
    """Bit-exact result of ``ecs_stale_cone_bitset``."""

    stale_mask_words: tuple[int, ...]
    topo_cone: tuple[int, ...]
    waves: tuple[tuple[int, ...], ...]
    backend: str


@dataclass(frozen=True)
class NativeKVPlanResult:
    """Bit-exact result of ``ecs_plan_kv_blocks``."""

    block_size: int
    total_tokens: int
    full_blocks: int
    total_blocks: int
    block_hashes: tuple[str, ...]
    partial_tail_tokens: int
    pinned_vram_blocks: int
    reused_vram_blocks: int
    newly_allocated_blocks: int
    rolling_fingerprint: int
    reuse_pct: float
    fragmentation_ratio: float
    packed_hashes_ascii: bytes
    backend: str


class NativeECSKernel:
    """Loads ``libecs_native`` via ctypes or transparently falls back to pure Python."""

    def __init__(
        self,
        lib_path: str | Path | None = None,
        *,
        force_python: bool = False,
    ) -> None:
        self.force_python = bool(force_python)
        self.lib_path: Path | None = None
        self._lib: ctypes.CDLL | None = None
        self.load_error: str | None = None

        if self.force_python or os.environ.get("ECS_DISABLE_NATIVE") == "1":
            return

        candidate = Path(lib_path) if lib_path is not None else default_library_path()
        if not candidate.is_file():
            self.load_error = f"native library not found at {candidate}"
            return

        try:
            lib = ctypes.CDLL(str(candidate))
            u64_p = ctypes.POINTER(ctypes.c_uint64)
            u16_p = ctypes.POINTER(ctypes.c_uint16)
            u32_p = ctypes.POINTER(ctypes.c_uint32)
            u8_p = ctypes.c_char_p

            lib.ecs_stale_cone_bitset.argtypes = [
                ctypes.c_uint32,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u16_p,
                u16_p,
                u16_p,
                u16_p,
                u16_p,
            ]
            lib.ecs_stale_cone_bitset.restype = ctypes.c_int

            lib.ecs_plan_kv_blocks_u32.argtypes = [
                u32_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                u8_p,
                ctypes.c_size_t,
                u8_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(_CKVPlanMetrics),
            ]
            lib.ecs_plan_kv_blocks_u32.restype = ctypes.c_int

            lib.ecs_plan_kv_blocks_utf8.argtypes = [
                u8_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                u8_p,
                ctypes.c_size_t,
                u8_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(_CKVPlanMetrics),
            ]
            lib.ecs_plan_kv_blocks_utf8.restype = ctypes.c_int

            lib.ecs_sha256_portable.argtypes = [u8_p, ctypes.c_size_t, ctypes.c_char_p]
            lib.ecs_sha256_portable.restype = None

            lib.ecs_bench_stale_cone_batch_ns.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u64_p,
                u32_p,
            ]
            lib.ecs_bench_stale_cone_batch_ns.restype = ctypes.c_int64

            self._lib = lib
            self.lib_path = candidate
        except OSError as exc:
            self.load_error = str(exc)
            self._lib = None

    @property
    def active(self) -> bool:
        return self._lib is not None

    @property
    def backend_name(self) -> str:
        return "native-c" if self._lib is not None else "pure-python"

    def status_dict(self) -> dict[str, object]:
        return {
            "active": self.active,
            "backend": self.backend_name,
            "library": str(self.lib_path) if self.lib_path else None,
            "arch": platform.machine(),
            "max_dag_nodes": ECS_MAX_NODES,
            "fallback_reason": self.load_error if not self.active else None,
        }


DEFAULT_KERNEL = NativeECSKernel()
PYTHON_FALLBACK_KERNEL = NativeECSKernel(force_python=True)


# ---------------------------------------------------------------------------
# 1. Packed 64-bit Bitset Epistemic DAG & Stale-Cone Propagation
# ---------------------------------------------------------------------------


def _indices_to_words(indices: Iterable[int], n_nodes: int, n_words: int) -> list[int]:
    words = [0] * n_words
    for idx in indices:
        if type(idx) is not int or not 0 <= idx < n_nodes:
            raise ValueError(f"node index {idx!r} out of range [0, {n_nodes})")
        words[idx >> 6] |= 1 << (idx & 63)
    return words


def _iter_set_bits(words: Sequence[int]) -> list[int]:
    out: list[int] = []
    for w_idx, word in enumerate(words):
        base = w_idx << 6
        cur = word
        while cur:
            low = cur & -cur
            out.append(base + (low.bit_length() - 1))
            cur ^= low
    return out


class PackedBitsetDAG:
    """Pre-packed 64-bit adjacency matrix representation of an N-node epistemic DAG (``N <= 4096``)."""

    def __init__(
        self,
        n_nodes: int,
        edges: Iterable[tuple[int, int]],
        *,
        claim_indices: Iterable[int] | None = None,
        node_ids: Sequence[str] | None = None,
    ) -> None:
        if type(n_nodes) is not int or not 0 <= n_nodes <= ECS_MAX_NODES:
            raise ValueError(f"n_nodes must be an int in [0, {ECS_MAX_NODES}]")
        self.n_nodes = n_nodes
        self.n_words = (n_nodes + 63) >> 6
        self.node_ids: tuple[str, ...] = (
            tuple(node_ids) if node_ids is not None else tuple(f"node:{i}" for i in range(n_nodes))
        )
        if len(self.node_ids) != n_nodes:
            raise ValueError("node_ids length must match n_nodes")
        self.index_by_id: dict[str, int] = {nid: i for i, nid in enumerate(self.node_ids)}

        nw = self.n_words
        out_py = [0] * (n_nodes * nw)
        in_py = [0] * (n_nodes * nw)
        for src, dst in edges:
            if type(src) is not int or type(dst) is not int:
                raise ValueError("edge endpoints must be ints")
            if not (0 <= src < n_nodes and 0 <= dst < n_nodes):
                raise ValueError(f"edge ({src}, {dst}) out of range for n_nodes={n_nodes}")
            out_py[src * nw + (dst >> 6)] |= 1 << (dst & 63)
            in_py[dst * nw + (src >> 6)] |= 1 << (src & 63)

        claims_iter = range(n_nodes) if claim_indices is None else claim_indices
        claim_py = _indices_to_words(claims_iter, n_nodes, nw)

        self._out_py = tuple(out_py)
        self._in_py = tuple(in_py)
        self._claim_py = tuple(claim_py)

        # Pre-allocated ctypes arrays for sub-microsecond C invocations
        self._c_out = (ctypes.c_uint64 * max(1, len(out_py)))(*out_py)
        self._c_in = (ctypes.c_uint64 * max(1, len(in_py)))(*in_py)
        self._c_claim = (ctypes.c_uint64 * max(1, nw))(*claim_py)
        self._c_mut = (ctypes.c_uint64 * max(1, nw))()
        self._c_init_stale = (ctypes.c_uint64 * max(1, nw))()
        self._c_out_stale = (ctypes.c_uint64 * max(1, nw))()
        self._c_topo = (ctypes.c_uint16 * max(1, n_nodes))()
        self._c_cone_len = ctypes.c_uint16(0)
        self._c_wave_nodes = (ctypes.c_uint16 * max(1, n_nodes))()
        self._c_wave_offsets = (ctypes.c_uint16 * (n_nodes + 1))()
        self._c_num_waves = ctypes.c_uint16(0)
        self._lock = RLock()

    @classmethod
    def from_epistemic_graph(cls, graph: EpistemicGraph) -> tuple["PackedBitsetDAG", tuple[int, ...]]:
        """Compile an ``EpistemicGraph`` into a ``PackedBitsetDAG`` and initial stale indices.

        Claims are placed in sorted ``claim.id`` order so bit index order matches
        lexicographical ``claim.id`` order 1-to-1.
        """
        claims = graph.claims()  # already sorted by claim.id
        roots: list[str] = []
        root_seen: set[str] = set()
        for inv in graph.invariants():
            root_seen.add(inv.id)
            roots.append(inv.id)
        for fact in graph.facts():
            if fact.id not in root_seen:
                root_seen.add(fact.id)
                roots.append(fact.id)
        for hyp in graph.hypotheses():
            if hyp.id not in root_seen:
                root_seen.add(hyp.id)
                roots.append(hyp.id)

        claim_ids = [c.id for c in claims]
        node_ids = claim_ids + roots
        if len(node_ids) > ECS_MAX_NODES:
            raise ValueError(f"graph has {len(node_ids)} nodes, exceeding native bitset cap {ECS_MAX_NODES}")
        idx_map = {nid: i for i, nid in enumerate(node_ids)}

        edges: list[tuple[int, int]] = []
        initial_stale: list[int] = []
        for c_idx, claim in enumerate(claims):
            if claim.status == CLAIM_STALE:
                initial_stale.append(c_idx)
            for dep_id, _req_rev in claim.requires:
                dep_idx = idx_map.get(dep_id)
                if dep_idx is not None:
                    edges.append((dep_idx, c_idx))

        dag = cls(
            len(node_ids),
            edges,
            claim_indices=range(len(claims)),
            node_ids=node_ids,
        )
        return dag, tuple(initial_stale)

    def _propagate_python(self, mut_words: Sequence[int], init_words: Sequence[int]) -> StaleBitsetResult:
        n = self.n_nodes
        if n == 0:
            return StaleBitsetResult((), (), (), "pure-python")
        nw = self.n_words
        tail_bits = n & 63
        last_mask = ((1 << tail_bits) - 1) if tail_bits else ((1 << 64) - 1)

        valid_claims = [
            self._claim_py[w] & (last_mask if w + 1 == nw else ((1 << 64) - 1))
            for w in range(nw)
        ]
        stale = [(init_words[w] | mut_words[w]) & valid_claims[w] for w in range(nw)]
        frontier = [
            (mut_words[w] & (last_mask if w + 1 == nw else ((1 << 64) - 1))) | stale[w]
            for w in range(nw)
        ]

        while any(frontier):
            for w in range(nw):
                fword = frontier[w]
                if not fword:
                    continue
                frontier[w] = 0
                base = w << 6
                while fword:
                    low = fword & -fword
                    u = base + (low.bit_length() - 1)
                    fword ^= low
                    row_off = u * nw
                    for dw in range(nw):
                        newly = self._out_py[row_off + dw] & valid_claims[dw] & ~stale[dw]
                        if newly:
                            stale[dw] |= newly
                            frontier[dw] |= newly

        stale_indices = _iter_set_bits(stale)
        if not stale_indices:
            return StaleBitsetResult(tuple(stale), (), (), "pure-python")

        deg_cone: dict[int, int] = {}
        deg_wave: dict[int, int] = {}
        for v in stale_indices:
            in_off = v * nw
            d = sum((self._in_py[in_off + iw] & stale[iw]).bit_count() for iw in range(nw))
            deg_cone[v] = d
            deg_wave[v] = d

        # Pass 1: exact stale_cone order (immediate placement within ascending pass)
        rem_cone = list(stale)
        cone_order: list[int] = []
        total_stale = len(stale_indices)
        while len(cone_order) < total_stale:
            progressed = False
            for w in range(nw):
                word = rem_cone[w]
                base = w << 6
                while word:
                    low = word & -word
                    word ^= low
                    u = base + (low.bit_length() - 1)
                    if deg_cone[u] == 0:
                        rem_cone[w] &= ~low
                        cone_order.append(u)
                        progressed = True
                        out_off = u * nw
                        for dw in range(nw):
                            dep_word = self._out_py[out_off + dw] & rem_cone[dw]
                            dbase = dw << 6
                            while dep_word:
                                dlow = dep_word & -dep_word
                                dep_word ^= dlow
                                deg_cone[dbase + (dlow.bit_length() - 1)] -= 1
            if not progressed:
                remaining_ids = [self.node_ids[i] for i in _iter_set_bits(rem_cone)]
                raise ValueError(f"cycle among stale claims: {remaining_ids}")

        # Pass 2: exact Kahn wave frontiers
        cur_wave = sorted(u for u in stale_indices if deg_wave[u] == 0)
        waves: list[tuple[int, ...]] = []
        emitted = 0
        while emitted < total_stale:
            if not cur_wave:
                raise ValueError("cycle among stale claims")
            waves.append(tuple(cur_wave))
            emitted += len(cur_wave)
            next_wave: list[int] = []
            for u in cur_wave:
                out_off = u * nw
                for dw in range(nw):
                    dep_word = self._out_py[out_off + dw] & stale[dw]
                    dbase = dw << 6
                    while dep_word:
                        dlow = dep_word & -dep_word
                        dep_word ^= dlow
                        v = dbase + (dlow.bit_length() - 1)
                        deg_wave[v] -= 1
                        if deg_wave[v] == 0:
                            next_wave.append(v)
            cur_wave = sorted(next_wave)

        return StaleBitsetResult(tuple(stale), tuple(cone_order), tuple(waves), "pure-python")

    def propagate_masks(
        self,
        mutated_mask_words: Sequence[int] = (),
        initial_stale_words: Sequence[int] = (),
        *,
        kernel: NativeECSKernel | None = None,
    ) -> StaleBitsetResult:
        chosen = kernel if kernel is not None else DEFAULT_KERNEL
        nw = self.n_words
        mut = [int(mutated_mask_words[w]) if w < len(mutated_mask_words) else 0 for w in range(nw)]
        init = [int(initial_stale_words[w]) if w < len(initial_stale_words) else 0 for w in range(nw)]

        if not chosen.active or chosen._lib is None:
            return self._propagate_python(mut, init)

        if self.n_nodes == 0:
            return StaleBitsetResult((), (), (), "native-c")

        with self._lock:
            for w in range(nw):
                self._c_mut[w] = mut[w] & 0xFFFFFFFFFFFFFFFF
                self._c_init_stale[w] = init[w] & 0xFFFFFFFFFFFFFFFF

            rc = chosen._lib.ecs_stale_cone_bitset(
                self.n_nodes,
                self._c_out,
                self._c_in,
                self._c_claim,
                self._c_mut,
                self._c_init_stale,
                self._c_out_stale,
                self._c_topo,
                ctypes.byref(self._c_cone_len),
                self._c_wave_nodes,
                self._c_wave_offsets,
                ctypes.byref(self._c_num_waves),
            )
            if rc == -2:
                # Delegate to Python path to surface the exact remaining node list in ValueError
                return self._propagate_python(mut, init)
            if rc != 0:
                raise RuntimeError(f"ecs_stale_cone_bitset failed with status {rc}")

            stale_words = tuple(self._c_out_stale[:nw])
            cone_len = int(self._c_cone_len.value)
            topo = tuple(self._c_topo[:cone_len])
            num_waves = int(self._c_num_waves.value)
            if num_waves == 0:
                return StaleBitsetResult(stale_words, topo, (), "native-c")
            offs = self._c_wave_offsets[: num_waves + 1]
            flat = self._c_wave_nodes[: offs[num_waves]]
            waves = tuple(tuple(flat[offs[w_idx] : offs[w_idx + 1]]) for w_idx in range(num_waves))
            return StaleBitsetResult(stale_words, topo, waves, "native-c")

    def propagate(
        self,
        mutated_indices: Iterable[int] = (),
        initial_stale_indices: Iterable[int] = (),
        *,
        kernel: NativeECSKernel | None = None,
    ) -> StaleBitsetResult:
        mut = _indices_to_words(mutated_indices, self.n_nodes, self.n_words)
        init = _indices_to_words(initial_stale_indices, self.n_nodes, self.n_words)
        return self.propagate_masks(mut, init, kernel=kernel)


def ecs_stale_cone_bitset(
    dag: PackedBitsetDAG,
    *,
    mutated_indices: Iterable[int] = (),
    initial_stale_indices: Iterable[int] = (),
    kernel: NativeECSKernel | None = None,
) -> StaleBitsetResult:
    """Compute exact topological stale cone and parallel verification waves via 64-bit bitsets."""
    return dag.propagate(mutated_indices, initial_stale_indices, kernel=kernel)


def graph_stale_cone_and_waves(
    graph: EpistemicGraph,
    *,
    mutated_ids: Sequence[str] = (),
    kernel: NativeECSKernel | None = None,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Compute ``(stale_cone_ids, stale_waves_ids)`` for an ``EpistemicGraph``."""
    dag, initial_stale = PackedBitsetDAG.from_epistemic_graph(graph)
    mut_indices = [dag.index_by_id[mid] for mid in mutated_ids if mid in dag.index_by_id]
    res = dag.propagate(mut_indices, initial_stale, kernel=kernel)
    cone_ids = tuple(dag.node_ids[i] for i in res.topo_cone)
    wave_ids = tuple(tuple(dag.node_ids[i] for i in wave) for wave in res.waves)
    return cone_ids, wave_ids


# ---------------------------------------------------------------------------
# 2. SIMD/Fast Chained KV Block-Table Planner & Prefix Reuse Scorer
# ---------------------------------------------------------------------------


def _pack_prev_hashes(prev_hashes: Sequence[str] | bytes) -> tuple[bytes, int]:
    if isinstance(prev_hashes, (bytes, bytearray)):
        raw = bytes(prev_hashes)
        if len(raw) % 64 != 0:
            raise ValueError("packed prev_hashes byte buffer must be a multiple of 64 ASCII bytes")
        return raw, len(raw) // 64
    items = tuple(prev_hashes)
    if not items:
        return b"", 0
    for h in items:
        if type(h) is not str or len(h) != 64:
            raise ValueError("each previous block hash must be a 64-char hex digest")
    return "".join(items).encode("ascii"), len(items)


def _python_plan_kv_blocks(
    token_ids: Sequence[int],
    *,
    block_size: int,
    cache_salt: str,
    prev_packed: bytes,
    n_prev_blocks: int,
    frozen_prefix_tokens: int,
) -> NativeKVPlanResult:
    parent = hashlib.sha256(f"ecs-kv-root{cache_salt}".encode("utf-8")).hexdigest()
    n_tokens = len(token_ids)
    full_blocks = n_tokens // block_size
    hashes: list[str] = []
    rolling_fp = 0xCBF29CE484222325
    reused = 0
    lcp_open = n_prev_blocks > 0

    for i in range(full_blocks):
        block = token_ids[i * block_size : (i + 1) * block_size]
        digest = hashlib.sha256(parent.encode("ascii") + struct.pack(f"<{block_size}I", *block)).digest()
        parent = digest.hex()
        hashes.append(parent)
        d64 = int.from_bytes(digest[:8], "little", signed=False)
        rolling_fp = ((rolling_fp ^ d64) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        if lcp_open:
            prev_slice = prev_packed[i * 64 : (i + 1) * 64].decode("ascii") if i < n_prev_blocks else ""
            if i < n_prev_blocks and parent == prev_slice:
                reused += 1
            else:
                lcp_open = False

    tail = n_tokens - full_blocks * block_size
    total_blocks = full_blocks + (1 if tail else 0)
    frozen_blocks = max(0, int(frozen_prefix_tokens)) // block_size
    pinned = min(reused, frozen_blocks)
    newly_alloc = total_blocks - reused
    reuse_pct = int((10000.0 * reused) / total_blocks + 0.5) / 100.0 if total_blocks else 0.0

    broken_prior = (n_prev_blocks - reused) if n_prev_blocks > reused else 0
    denom_tokens = (total_blocks + broken_prior) * block_size
    if denom_tokens > 0:
        internal_slack = total_blocks * block_size - n_tokens
        wasted_tokens = internal_slack + broken_prior * block_size
        frag_ratio = int((10000.0 * wasted_tokens) / denom_tokens + 0.5) / 10000.0
    else:
        frag_ratio = 0.0

    packed = "".join(hashes).encode("ascii")
    return NativeKVPlanResult(
        block_size=block_size,
        total_tokens=n_tokens,
        full_blocks=full_blocks,
        total_blocks=total_blocks,
        block_hashes=tuple(hashes),
        partial_tail_tokens=tail,
        pinned_vram_blocks=pinned,
        reused_vram_blocks=reused,
        newly_allocated_blocks=newly_alloc,
        rolling_fingerprint=rolling_fp,
        reuse_pct=reuse_pct,
        fragmentation_ratio=frag_ratio,
        packed_hashes_ascii=packed,
        backend="pure-python",
    )


def ecs_plan_kv_blocks(
    prompt_or_tokens: str | bytes | Sequence[int],
    *,
    block_size: int = 64,
    cache_salt: str = "",
    prev_hashes: Sequence[str] | bytes = (),
    frozen_prefix_tokens: int = 0,
    kernel: NativeECSKernel | None = None,
) -> NativeKVPlanResult:
    """Hash slab blocks and score exact KV prefix reuse + fragmentation in Native C (or Python fallback)."""
    if type(block_size) is not int or not (1 <= block_size <= ECS_MAX_BLOCK_SIZE):
        raise ValueError(f"block_size must be an int in [1, {ECS_MAX_BLOCK_SIZE}]")
    if type(frozen_prefix_tokens) is not int:
        raise ValueError("frozen_prefix_tokens must be an int")
    frozen = min(max(0, frozen_prefix_tokens), ECS_MAX_KV_TOKENS)
    chosen = kernel if kernel is not None else DEFAULT_KERNEL
    prev_packed, n_prev = _pack_prev_hashes(prev_hashes)
    if n_prev > ECS_MAX_KV_TOKENS:
        raise ValueError("prev_hashes exceeds uint32 block limit")
    salt_bytes = str(cache_salt).encode("utf-8")

    if not chosen.active or chosen._lib is None:
        if isinstance(prompt_or_tokens, str):
            tok_seq: Sequence[int] = list(prompt_or_tokens.encode("utf-8"))
        elif isinstance(prompt_or_tokens, (bytes, bytearray)):
            tok_seq = list(prompt_or_tokens)
        else:
            tok_seq = list(prompt_or_tokens)
        if len(tok_seq) > ECS_MAX_KV_TOKENS:
            raise ValueError("token count exceeds uint32 limit")
        return _python_plan_kv_blocks(
            tok_seq,
            block_size=block_size,
            cache_salt=str(cache_salt),
            prev_packed=prev_packed,
            n_prev_blocks=n_prev,
            frozen_prefix_tokens=frozen,
        )

    metrics = _CKVPlanMetrics()
    prev_ptr = prev_packed if n_prev > 0 else None

    if isinstance(prompt_or_tokens, (str, bytes, bytearray)):
        utf8_bytes = (
            prompt_or_tokens.encode("utf-8")
            if isinstance(prompt_or_tokens, str)
            else bytes(prompt_or_tokens)
        )
        n_tok = len(utf8_bytes)
        if n_tok > ECS_MAX_KV_TOKENS:
            raise ValueError("UTF-8 byte length exceeds uint32 token limit")
        full_blocks = n_tok // block_size
        out_cap = max(1, full_blocks * 64)
        out_buf = ctypes.create_string_buffer(out_cap)
        rc = chosen._lib.ecs_plan_kv_blocks_utf8(
            utf8_bytes,
            n_tok,
            block_size,
            salt_bytes,
            len(salt_bytes),
            prev_ptr,
            n_prev,
            frozen,
            out_buf,
            out_cap,
            ctypes.byref(metrics),
        )
    else:
        arr = array.array("I", prompt_or_tokens)
        n_tok = len(arr)
        if n_tok > ECS_MAX_KV_TOKENS:
            raise ValueError("token count exceeds uint32 limit")
        full_blocks = n_tok // block_size
        out_cap = max(1, full_blocks * 64)
        out_buf = ctypes.create_string_buffer(out_cap)
        buf_addr, _ = arr.buffer_info()
        u32_ptr = ctypes.cast(buf_addr, ctypes.POINTER(ctypes.c_uint32)) if n_tok > 0 else None
        rc = chosen._lib.ecs_plan_kv_blocks_u32(
            u32_ptr,
            n_tok,
            block_size,
            salt_bytes,
            len(salt_bytes),
            prev_ptr,
            n_prev,
            frozen,
            out_buf,
            out_cap,
            ctypes.byref(metrics),
        )

    if rc != 0:
        raise RuntimeError(f"ecs_plan_kv_blocks native call failed with status {rc}")

    raw_hashes = out_buf.raw[: full_blocks * 64]
    ascii_hashes = raw_hashes.decode("ascii")
    hashes = tuple(ascii_hashes[i * 64 : (i + 1) * 64] for i in range(full_blocks))
    return NativeKVPlanResult(
        block_size=int(metrics.block_size),
        total_tokens=int(metrics.total_tokens),
        full_blocks=int(metrics.full_blocks),
        total_blocks=int(metrics.total_blocks),
        block_hashes=hashes,
        partial_tail_tokens=int(metrics.partial_tail_tokens),
        pinned_vram_blocks=int(metrics.pinned_vram_blocks),
        reused_vram_blocks=int(metrics.reused_vram_blocks),
        newly_allocated_blocks=int(metrics.newly_allocated_blocks),
        rolling_fingerprint=int(metrics.rolling_fingerprint),
        reuse_pct=float(metrics.reuse_pct),
        fragmentation_ratio=float(metrics.fragmentation_ratio),
        packed_hashes_ascii=raw_hashes,
        backend="native-c",
    )


# ---------------------------------------------------------------------------
# 3. 10,000-Iteration Native C vs Pure Python Parity & Speedup Benchmark
# ---------------------------------------------------------------------------


def benchmark_native_vs_python(
    *,
    dag_iterations: int = 10_000,
    kv_iterations: int = 10_000,
    n_claims: int = 256,
    n_facts: int = 16,
    prompt_bytes: int = 4096,
    seed: int = 20261225,
) -> dict[str, object]:
    """Benchmark 10,000 DAG invalidations + 10,000 KV block plans and assert 100% bit-exact parity."""
    native_kernel = DEFAULT_KERNEL
    if not native_kernel.active:
        raise RuntimeError(f"Native C kernel is not active: {native_kernel.load_error}")
    py_kernel = PYTHON_FALLBACK_KERNEL

    rng = random.Random(seed)
    total_nodes = n_claims + n_facts
    edges: list[tuple[int, int]] = []
    # Build a rich multi-wave causal DAG: claims 0..n_claims-1, facts n_claims..total_nodes-1
    for c in range(n_claims):
        f1 = n_claims + (c % n_facts)
        edges.append((f1, c))
        if c >= n_facts:
            parent_c = rng.randrange(0, c)
            edges.append((parent_c, c))
        if c >= n_facts * 2 and c % 3 == 0:
            parent_c2 = rng.randrange(0, c)
            edges.append((parent_c2, c))

    dag = PackedBitsetDAG(total_nodes, edges, claim_indices=range(n_claims))
    nw = dag.n_words
    dag_mutations: list[tuple[list[int], list[int]]] = []
    for _ in range(dag_iterations):
        f_idx = n_claims + rng.randrange(0, n_facts)
        mut = _indices_to_words([f_idx], total_nodes, nw)
        extra = [rng.randrange(0, n_claims)] if rng.random() < 0.25 else []
        init = _indices_to_words(extra, total_nodes, nw)
        dag_mutations.append((mut, init))

    # Measure pure in-C kernel latency (zero Python loop overhead) across all 10,000 mutations
    flat_mut = (ctypes.c_uint64 * (dag_iterations * nw))(
        *[w & 0xFFFFFFFFFFFFFFFF for m, _ in dag_mutations for w in m]
    )
    flat_ini = (ctypes.c_uint64 * (dag_iterations * nw))(
        *[w & 0xFFFFFFFFFFFFFFFF for _, ini in dag_mutations for w in ini]
    )
    acc_out = ctypes.c_uint32(0)
    pure_c_dag_ns = int(
        native_kernel._lib.ecs_bench_stale_cone_batch_ns(  # type: ignore[union-attr]
            dag_iterations,
            total_nodes,
            dag._c_out,
            dag._c_in,
            dag._c_claim,
            flat_mut,
            flat_ini,
            ctypes.byref(acc_out),
        )
    )
    if pure_c_dag_ns < 0:
        raise RuntimeError(f"ecs_bench_stale_cone_batch_ns failed: {pure_c_dag_ns}")

    # Time Native C DAG propagation via Python ctypes bridge
    t0 = time.perf_counter_ns()
    c_dag_results = [dag.propagate_masks(m, ini, kernel=native_kernel) for m, ini in dag_mutations]
    c_dag_ns = time.perf_counter_ns() - t0

    # Time Pure Python bitset fallback DAG propagation
    t0 = time.perf_counter_ns()
    py_dag_results = [dag.propagate_masks(m, ini, kernel=py_kernel) for m, ini in dag_mutations]
    py_dag_ns = time.perf_counter_ns() - t0

    # Also measure classic Python dict/set graph topological sort (ecs/compute.py reference) on 1,000 samples
    sample_n = min(1000, dag_iterations)
    adj_reqs: dict[int, tuple[int, ...]] = {
        c: tuple(src for src, dst in edges if dst == c and src < n_claims)
        for c in range(n_claims)
    }
    t0 = time.perf_counter_ns()
    for s_idx in range(sample_n):
        stale_set = set(py_dag_results[s_idx].topo_cone)
        placed: set[int] = set()
        rem = sorted(stale_set)
        while rem:
            for cid in list(rem):
                if all(d in placed for d in adj_reqs[cid] if d in stale_set):
                    placed.add(cid)
                    rem.remove(cid)
    classic_py_est_ns = int((time.perf_counter_ns() - t0) * (dag_iterations / max(1, sample_n)))

    for idx, (c_res, py_res) in enumerate(zip(c_dag_results, py_dag_results)):
        if (
            c_res.stale_mask_words != py_res.stale_mask_words
            or c_res.topo_cone != py_res.topo_cone
            or c_res.waves != py_res.waves
        ):
            raise AssertionError(f"DAG bit-exact parity mismatch at iteration {idx}")

    # Build multi-turn KV slab workloads across block sizes 16, 64, 128
    base_prefix = ("INVARIANT auth_token_verified: all routes enforce HMAC.\n" * 64)[: (prompt_bytes * 3) // 4]
    block_sizes = (16, 64, 128)
    kv_cases: list[tuple[str, int, str, bytes, int]] = []
    prev_by_bs: dict[int, bytes] = {16: b"", 64: b"", 128: b""}
    for i in range(kv_iterations):
        bs = block_sizes[i % 3]
        if i % 11 == 9:
            # Mid-prefix mutation (simulates compaction or naive repack)
            prompt = f"COMPACTED_REV_{i}\n" + base_prefix + f"\nDELTA_{i}: ok\n"
        else:
            # Prefix-stable append turn
            prompt = base_prefix + f"\nSUPERSEDES mod:{i % 8}@r{i} -> r{i + 1}\nreturn {i}\n"
        salt = "bench-session"
        kv_cases.append((prompt, bs, salt, prev_by_bs[bs], len(base_prefix)))
        # Seed previous hashes deterministically from native planner for multi-turn chaining
        if i < 6 or i % 7 == 0:
            seeded = ecs_plan_kv_blocks(prompt, block_size=bs, cache_salt=salt, kernel=native_kernel)
            prev_by_bs[bs] = seeded.packed_hashes_ascii

    # Time Native C KV block planning
    t0 = time.perf_counter_ns()
    c_kv_results = [
        ecs_plan_kv_blocks(
            p,
            block_size=bs,
            cache_salt=salt,
            prev_hashes=prev,
            frozen_prefix_tokens=froz,
            kernel=native_kernel,
        )
        for p, bs, salt, prev, froz in kv_cases
    ]
    c_kv_ns = time.perf_counter_ns() - t0

    # Time Pure Python KV block planning
    t0 = time.perf_counter_ns()
    py_kv_results = [
        ecs_plan_kv_blocks(
            p,
            block_size=bs,
            cache_salt=salt,
            prev_hashes=prev,
            frozen_prefix_tokens=froz,
            kernel=py_kernel,
        )
        for p, bs, salt, prev, froz in kv_cases
    ]
    py_kv_ns = time.perf_counter_ns() - t0

    for idx, (c_kv, py_kv) in enumerate(zip(c_kv_results, py_kv_results)):
        if (
            c_kv.block_hashes != py_kv.block_hashes
            or c_kv.partial_tail_tokens != py_kv.partial_tail_tokens
            or c_kv.pinned_vram_blocks != py_kv.pinned_vram_blocks
            or c_kv.reused_vram_blocks != py_kv.reused_vram_blocks
            or c_kv.newly_allocated_blocks != py_kv.newly_allocated_blocks
            or c_kv.rolling_fingerprint != py_kv.rolling_fingerprint
            or c_kv.reuse_pct != py_kv.reuse_pct
            or c_kv.fragmentation_ratio != py_kv.fragmentation_ratio
        ):
            raise AssertionError(f"KV planner bit-exact parity mismatch at iteration {idx}")

    return {
        "parity_verified": True,
        "total_parity_assertions": dag_iterations + kv_iterations,
        "dag_stale_cone_bitset": {
            "iterations": dag_iterations,
            "dag_nodes": total_nodes,
            "dag_claims": n_claims,
            "pure_c_kernel_total_ms": round(pure_c_dag_ns / 1_000_000.0, 3),
            "pure_c_kernel_ns_per_op": round(pure_c_dag_ns / dag_iterations, 1),
            "native_ctypes_total_ms": round(c_dag_ns / 1_000_000.0, 2),
            "native_ctypes_us_per_op": round(c_dag_ns / (dag_iterations * 1000.0), 3),
            "python_bitset_total_ms": round(py_dag_ns / 1_000_000.0, 2),
            "python_bitset_us_per_op": round(py_dag_ns / (dag_iterations * 1000.0), 3),
            "python_dict_set_us_per_op": round(classic_py_est_ns / (dag_iterations * 1000.0), 3),
            "speedup_pure_c_vs_python_dict_x": round(classic_py_est_ns / max(1, pure_c_dag_ns), 1),
            "speedup_ctypes_vs_python_bitset_x": round(py_dag_ns / max(1, c_dag_ns), 2),
            "speedup_ctypes_vs_python_dict_x": round(classic_py_est_ns / max(1, c_dag_ns), 2),
        },
        "kv_block_planner": {
            "iterations": kv_iterations,
            "prompt_bytes_avg": prompt_bytes,
            "block_sizes_tested": list(block_sizes),
            "native_c_total_ms": round(c_kv_ns / 1_000_000.0, 2),
            "python_total_ms": round(py_kv_ns / 1_000_000.0, 2),
            "native_c_us_per_op": round(c_kv_ns / (kv_iterations * 1000.0), 3),
            "python_us_per_op": round(py_kv_ns / (kv_iterations * 1000.0), 3),
            "speedup_x": round(py_kv_ns / max(1, c_kv_ns), 2),
        },
    }
