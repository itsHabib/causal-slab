"""Multi-Resolution Context Mipmap DAG + Precedence-Closed CELF & Star-Hub Packer."""

from __future__ import annotations

from dataclasses import dataclass, replace
import heapq
import math
from typing import Mapping, Sequence


@dataclass(frozen=True)
class LODSlice:
    """Single Level-of-Detail representation of a ContextAtom."""

    level: int
    tokens: int
    scale: float
    content: str

    def __post_init__(self) -> None:
        if type(self.level) is not int or self.level < 0:
            raise ValueError("LODSlice.level must be a non-negative int")
        if type(self.tokens) is not int or self.tokens < 1:
            raise ValueError("LODSlice.tokens must be a positive int")
        if isinstance(self.scale, bool) or not isinstance(self.scale, (int, float)) or not (0.0 < float(self.scale) <= 1.0):
            raise ValueError("LODSlice.scale must be in (0.0, 1.0]")
        if not isinstance(self.content, str):
            raise ValueError("LODSlice.content must be a string")


@dataclass(frozen=True)
class ContextAtom:
    """Knowledge, symbol, rule, or episode node stored at progressive Mipmap LODs."""

    atom_id: str
    lods: tuple[LODSlice, ...]
    tags: frozenset[str] = frozenset()
    base_prior: float = 0.0
    requires: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.atom_id, str) or not self.atom_id:
            raise ValueError("ContextAtom.atom_id must be a non-empty string")
        if not self.lods:
            raise ValueError(f"ContextAtom {self.atom_id!r} must define at least one LODSlice")
        ordered = tuple(sorted(self.lods, key=lambda s: s.level))
        if tuple(s.level for s in ordered) != tuple(range(len(ordered))):
            raise ValueError(f"ContextAtom {self.atom_id!r} LOD levels must be contiguous 0..k-1")
        for a, b in zip(ordered, ordered[1:]):
            if b.tokens <= a.tokens:
                raise ValueError(f"ContextAtom {self.atom_id!r} LOD tokens must strictly increase")
            if b.scale <= a.scale:
                raise ValueError(f"ContextAtom {self.atom_id!r} LOD scale must strictly increase")
        if isinstance(self.base_prior, bool) or not isinstance(self.base_prior, (int, float)) or float(self.base_prior) < 0.0 or not math.isfinite(self.base_prior):
            raise ValueError("ContextAtom.base_prior must be a finite non-negative number")
        object.__setattr__(self, "lods", ordered)
        object.__setattr__(self, "tags", frozenset(str(t) for t in self.tags))
        clean_reqs = tuple((str(dep), int(lvl)) for dep, lvl in self.requires)
        object.__setattr__(self, "requires", clean_reqs)


@dataclass(frozen=True)
class PackedSlice:
    """Single selected atom + LOD slice emitted into L3."""

    atom_id: str
    level: int
    tokens: int
    content: str
    pulled_as_prerequisite: bool = False


@dataclass(frozen=True)
class PackingPlan:
    """Result of precedence-closed submodular knapsack packing."""

    slices: tuple[PackedSlice, ...]
    total_tokens: int
    budget_tokens: int
    objective_value: float
    heap_pops: int
    recomputations: int
    diagnostics: dict | None = None


class MipmapDAG:
    """Precedence-closed multi-resolution context graph packed via CELF + Star-Hub Superbundles.

    Mathematical structure:
      - Objective `F(L)` is monotone submodular over LOD levels.
      - Because directed `requires` prerequisites impose set-union precedence costs (Precedence-
        Constrained Submodular Knapsack), naive single-leaf density greedy can undervalue a
        high-cost shared foundation hub required by many cheap high-value children.
      - `pack()` therefore compares three candidates and returns the best feasible closed plan:
          1. Dense CELF lazy-greedy pass with exact reverse-dependency AND self-higher-LOD refresh,
          2. Best single-target feasible closure bundle, and
          3. Star-Hub Superbundle pass (amortizing each shared prerequisite hub across its
             highest-density feasible dependent fan-out, then finishing residual budget via CELF).
      - Physical L3 token accounting: upgrading an atom already satisfied in persistent `L1/L2`
        emits the full replacement slice into `L3`, so `pack()` charges the full physical `L3`
        slice tokens (`sum(s.tokens) == plan.total_tokens <= budget_tokens` always holds).
      - Cycle checks and topological emission use iterative Kahn's algorithm (safe on deep chains
        and transitive `A -> B -> C` dependencies even when `B` is pre-satisfied in `L1/L2`).
    """

    def __init__(
        self,
        atoms: Sequence[ContextAtom],
        *,
        tag_weights: Mapping[str, float] | None = None,
    ) -> None:
        self._atoms: dict[str, ContextAtom] = {}
        for atom in atoms:
            if atom.atom_id in self._atoms:
                raise ValueError(f"Duplicate atom_id {atom.atom_id!r}")
            self._atoms[atom.atom_id] = atom

        self._ordered_ids: tuple[str, ...] = tuple(sorted(self._atoms))
        self._id_to_idx: dict[str, int] = {aid: i for i, aid in enumerate(self._ordered_ids)}
        n = len(self._ordered_ids)

        raw_tag_w = {str(k): float(v) for k, v in (tag_weights or {}).items() if float(v) > 0.0}
        all_tags: set[str] = set()
        for atom in self._atoms.values():
            all_tags.update(atom.tags)
        self._ordered_tags: tuple[str, ...] = tuple(sorted(all_tags))
        tag_to_idx = {t: i for i, t in enumerate(self._ordered_tags)}
        self._tag_w: tuple[float, ...] = tuple(raw_tag_w.get(t, 1.0) for t in self._ordered_tags)

        for atom in self._atoms.values():
            for dep_id, min_lod in atom.requires:
                if dep_id not in self._atoms:
                    raise ValueError(f"Atom {atom.atom_id!r} requires unknown atom {dep_id!r}")
                if min_lod < 0 or min_lod >= len(self._atoms[dep_id].lods):
                    raise ValueError(
                        f"Atom {atom.atom_id!r} requires invalid LOD {min_lod} on {dep_id!r}"
                    )

        # Iterative Kahn topological sort (dep -> dependent) so prerequisites come first, zero recursion limit!
        in_degree = [0] * n
        dependents_direct: list[list[int]] = [[] for _ in range(n)]
        for i, aid in enumerate(self._ordered_ids):
            seen_deps: set[int] = set()
            for dep_id, _ in self._atoms[aid].requires:
                d_idx = self._id_to_idx[dep_id]
                if d_idx == i:
                    raise ValueError(f"Self-dependency cycle on {aid!r}")
                if d_idx not in seen_deps:
                    seen_deps.add(d_idx)
                    dependents_direct[d_idx].append(i)
                    in_degree[i] += 1

        heap_ready = [i for i in range(n) if in_degree[i] == 0]
        heapq.heapify(heap_ready)
        topo_order: list[int] = []
        while heap_ready:
            u = heapq.heappop(heap_ready)
            topo_order.append(u)
            for v in dependents_direct[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    heapq.heappush(heap_ready, v)

        if len(topo_order) != n:
            raise ValueError("Dependency cycle detected in MipmapDAG")

        self._topo_order: tuple[int, ...] = tuple(topo_order)
        self._topo_rank: tuple[int, ...] = tuple(
            rank for _, rank in sorted((idx, r) for r, idx in enumerate(topo_order))
        )

        self._lod_tokens: tuple[tuple[int, ...], ...] = tuple(
            tuple(s.tokens for s in self._atoms[aid].lods) for aid in self._ordered_ids
        )
        self._lod_scales: tuple[tuple[float, ...], ...] = tuple(
            tuple(float(s.scale) for s in self._atoms[aid].lods) for aid in self._ordered_ids
        )
        self._base_priors: tuple[float, ...] = tuple(
            float(self._atoms[aid].base_prior) for aid in self._ordered_ids
        )
        self._atom_tags: tuple[tuple[int, ...], ...] = tuple(
            tuple(tag_to_idx[t] for t in sorted(self._atoms[aid].tags)) for aid in self._ordered_ids
        )

        # Build transitive prerequisites dynamically in topological order (prerequisites already finalized!).
        closure_reqs: list[tuple[tuple[int, int], ...]] = [() for _ in range(n)]
        dependents_trans: list[set[int]] = [set() for _ in range(n)]
        for i in self._topo_order:
            aid = self._ordered_ids[i]
            req_map: dict[int, int] = {}
            for dep_id, min_lvl in self._atoms[aid].requires:
                d_idx = self._id_to_idx[dep_id]
                if min_lvl > req_map.get(d_idx, -1):
                    req_map[d_idx] = min_lvl
                for trans_idx, trans_lvl in closure_reqs[d_idx]:
                    if trans_lvl > req_map.get(trans_idx, -1):
                        req_map[trans_idx] = trans_lvl
            closure_reqs[i] = tuple(sorted(req_map.items()))
            for d_idx in req_map:
                dependents_trans[d_idx].add(i)

        self._closure_reqs: tuple[tuple[tuple[int, int], ...], ...] = tuple(closure_reqs)
        self._dependents_idx: tuple[tuple[int, ...], ...] = tuple(
            tuple(sorted(s)) for s in dependents_trans
        )

    @property
    def atoms(self) -> Mapping[str, ContextAtom]:
        return self._atoms

    def reprice(self, measure) -> "MipmapDAG":
        """Compile once with measured L3 costs, preserving all policy inputs."""
        atoms = [
            replace(atom, lods=tuple(replace(sl, tokens=measure(sl.tokens, sl.content))
                                     for sl in atom.lods))
            for atom in self._atoms.values()
        ]
        if atoms == list(self._atoms.values()):
            return self
        return MipmapDAG(atoms, tag_weights=dict(zip(self._ordered_tags, self._tag_w)))

    def transitive_closure(
        self,
        atom_id: str,
        target_lod: int,
        current_lods: Mapping[str, int],
    ) -> dict[str, int]:
        idx = self._id_to_idx[atom_id]
        if target_lod < 0 or target_lod >= len(self._lod_tokens[idx]):
            raise ValueError(f"Invalid target_lod {target_lod} for {atom_id!r}")
        if current_lods.get(atom_id, -1) >= target_lod:
            return {}
        out = {atom_id: target_lod}
        for d_idx, min_lvl in self._closure_reqs[idx]:
            d_aid = self._ordered_ids[d_idx]
            if current_lods.get(d_aid, -1) < min_lvl:
                out[d_aid] = min_lvl
        return out

    def evaluate_objective(
        self,
        active_lods: Mapping[str, int],
        reflex_scores: Mapping[str, float],
    ) -> float:
        total = 0.0
        tag_cov = [0.0] * len(self._tag_w)
        for aid, lod in active_lods.items():
            idx = self._id_to_idx.get(aid)
            if idx is None or lod < 0:
                continue
            scale = self._lod_scales[idx][lod]
            rel = self._base_priors[idx] + float(reflex_scores.get(aid, 0.0))
            total += scale * rel
            for t_idx in self._atom_tags[idx]:
                if scale > tag_cov[t_idx]:
                    tag_cov[t_idx] = scale
        for t_idx, cov in enumerate(tag_cov):
            if cov > 0.0:
                total += self._tag_w[t_idx] * cov
        return total

    def _l3_marginal_cost(self, u_idx: int, new_lvl: int, cur_lods: list[int], base_lods: list[int]) -> int:
        """Exact physical L3 token delta for upgrading `u_idx` to `new_lvl`."""
        old_lvl = cur_lods[u_idx]
        # If u_idx was NOT yet placed into L3 (old_lvl == base_lods[u_idx]), emitting new_lvl into L3
        # appends the FULL physical slice `lod_tokens[new_lvl]`. If u_idx was ALREADY placed in L3
        # (old_lvl > base_lods[u_idx]), upgrading replaces that L3 slice in place before rendering.
        already_in_l3_tok = 0 if old_lvl <= base_lods[u_idx] else self._lod_tokens[u_idx][old_lvl]
        return self._lod_tokens[u_idx][new_lvl] - already_in_l3_tok

    def _eval_upgrades(
        self,
        upgrades: Sequence[tuple[int, int]],
        cur_lods: list[int],
        base_lods: list[int],
        tag_cov: list[float],
        rel_vec: list[float],
    ) -> tuple[float, int]:
        gain = 0.0
        cost_delta = 0
        tag_best: dict[int, float] = {}
        for u_idx, new_lvl in upgrades:
            old_lvl = cur_lods[u_idx]
            if new_lvl <= old_lvl:
                continue
            cost_delta += self._l3_marginal_cost(u_idx, new_lvl, cur_lods, base_lods)
            old_sc = 0.0 if old_lvl < 0 else self._lod_scales[u_idx][old_lvl]
            new_sc = self._lod_scales[u_idx][new_lvl]
            gain += (new_sc - old_sc) * rel_vec[u_idx]
            for t_idx in self._atom_tags[u_idx]:
                cur_c = tag_cov[t_idx]
                if new_sc > cur_c:
                    inc = new_sc - cur_c
                    if inc > tag_best.get(t_idx, 0.0):
                        tag_best[t_idx] = inc
        for t_idx, inc in tag_best.items():
            gain += self._tag_w[t_idx] * inc
        return gain, cost_delta

    def _eval_idx_bundle(
        self,
        idx: int,
        target_lod: int,
        cur_lods: list[int],
        base_lods: list[int],
        tag_cov: list[float],
        rel_vec: list[float],
    ) -> tuple[float, int, list[tuple[int, int]]]:
        upgrades: list[tuple[int, int]] = [(idx, target_lod)]
        for d_idx, min_lvl in self._closure_reqs[idx]:
            if cur_lods[d_idx] < min_lvl:
                upgrades.append((d_idx, min_lvl))
        gain, cost_delta = self._eval_upgrades(upgrades, cur_lods, base_lods, tag_cov, rel_vec)
        return gain, cost_delta, upgrades

    def _celf_fill(
        self,
        *,
        budget_tokens: int,
        base_lods: list[int],
        init_lods: list[int],
        init_tag_cov: list[float],
        init_obj: float,
        init_used: int,
        init_targets: set[int],
        rel_vec: list[float],
    ) -> tuple[list[int], set[int], int, float, int, int, tuple[float, int, list[tuple[int, int]], int] | None]:
        n = len(self._ordered_ids)
        cur_lods = list(init_lods)
        tag_cov = list(init_tag_cov)
        cur_obj = init_obj
        used_tokens = init_used
        explicit_targets = set(init_targets)
        recomputations = 0
        heap_pops = 0

        best_singleton: tuple[float, int, list[tuple[int, int]], int] | None = None
        epochs = [[0] * len(self._lod_tokens[i]) for i in range(n)]
        heap: list[tuple[float, float, int, int, int, int]] = []

        def push_cand(idx: int, lvl: int, step_id: int, *, record_single: bool = False) -> None:
            nonlocal recomputations, best_singleton
            if cur_lods[idx] >= lvl:
                return
            gain, delta_tok, upgrades = self._eval_idx_bundle(idx, lvl, cur_lods, base_lods, tag_cov, rel_vec)
            recomputations += 1
            if delta_tok <= 0 or used_tokens + delta_tok > budget_tokens or gain <= 0.0:
                return
            if record_single and (best_singleton is None or gain > best_singleton[0]):
                best_singleton = (gain, delta_tok, upgrades, idx)
            ep = epochs[idx][lvl] + 1
            epochs[idx][lvl] = ep
            heapq.heappush(heap, (-(gain / delta_tok), -gain, idx, lvl, step_id, ep))

        step = 0
        is_fresh = (init_used == 0)
        for i in range(n):
            for lvl in range(cur_lods[i] + 1, len(self._lod_tokens[i])):
                push_cand(i, lvl, 0, record_single=is_fresh)

        while heap and used_tokens < budget_tokens:
            _neg_ratio, _neg_gain, idx, lvl, eval_step, ep = heapq.heappop(heap)
            heap_pops += 1
            if epochs[idx][lvl] != ep or cur_lods[idx] >= lvl:
                continue
            if eval_step == step:
                gain, delta_tok, upgrades = self._eval_idx_bundle(idx, lvl, cur_lods, base_lods, tag_cov, rel_vec)
                if delta_tok <= 0 or used_tokens + delta_tok > budget_tokens:
                    continue
                used_tokens += delta_tok
                cur_obj += gain
                explicit_targets.add(idx)
                to_refresh: set[int] = set()
                for u_idx, new_lvl in upgrades:
                    cur_lods[u_idx] = new_lvl
                    sc = self._lod_scales[u_idx][new_lvl]
                    for t_idx in self._atom_tags[u_idx]:
                        if sc > tag_cov[t_idx]:
                            tag_cov[t_idx] = sc
                    # Refresh BOTH transitive dependents AND higher LODs of u_idx itself!
                    to_refresh.add(u_idx)
                    to_refresh.update(self._dependents_idx[u_idx])
                step += 1
                for owner in sorted(to_refresh):
                    for d_lvl in range(cur_lods[owner] + 1, len(self._lod_tokens[owner])):
                        push_cand(owner, d_lvl, step)
            else:
                push_cand(idx, lvl, step)

        return cur_lods, explicit_targets, used_tokens, cur_obj, heap_pops, recomputations, best_singleton

    def pack(
        self,
        budget_tokens: int,
        reflex_scores: Mapping[str, float] | None = None,
        *,
        satisfied_lods: Mapping[str, int] | None = None,
        solver: str | None = None,
    ) -> PackingPlan:
        """Pack Mipmap slices <= `budget_tokens` via CELF + Singleton + Star-Hub Superbundles."""
        if type(budget_tokens) is not int or budget_tokens < 0:
            raise ValueError("budget_tokens must be a non-negative int")
        if solver is not None:
            from .optimal import refine

            celf = self.pack(budget_tokens, reflex_scores, satisfied_lods=satisfied_lods)
            return refine(self, celf, reflex_scores or {}, satisfied_lods or {}, solver)
        n = len(self._ordered_ids)
        r_scores = reflex_scores or {}
        sat = satisfied_lods or {}

        base_lods = [-1] * n
        base_tag_cov = [0.0] * len(self._tag_w)
        base_obj = 0.0
        rel_vec = [self._base_priors[i] + float(r_scores.get(self._ordered_ids[i], 0.0)) for i in range(n)]

        for k, v in sat.items():
            idx = self._id_to_idx.get(str(k))
            lvl = int(v)
            if idx is not None and 0 <= lvl < len(self._lod_tokens[idx]):
                base_lods[idx] = lvl
                sc = self._lod_scales[idx][lvl]
                base_obj += sc * rel_vec[idx]
                for t_idx in self._atom_tags[idx]:
                    if sc > base_tag_cov[t_idx]:
                        base_tag_cov[t_idx] = sc
        for t_idx, cov in enumerate(base_tag_cov):
            if cov > 0.0:
                base_obj += self._tag_w[t_idx] * cov

        if not math.isfinite(base_obj):
            raise ValueError("base objective overflow")
        if budget_tokens == 0 or n == 0:
            return PackingPlan((), 0, budget_tokens, base_obj, 0, 0)

        # Arm 1: Standard CELF ratio pass (+ Arm 2: Best feasible single closure)
        best_lods, best_targets, best_used, best_obj, total_pops, total_rec, singleton = self._celf_fill(
            budget_tokens=budget_tokens,
            base_lods=base_lods,
            init_lods=base_lods,
            init_tag_cov=base_tag_cov,
            init_obj=base_obj,
            init_used=0,
            init_targets=set(),
            rel_vec=rel_vec,
        )

        if singleton is not None and (base_obj + singleton[0] > best_obj + 1e-12):
            s_gain, s_cost, s_upgrades, s_idx = singleton
            s_lods = list(base_lods)
            for u_idx, new_lvl in s_upgrades:
                s_lods[u_idx] = new_lvl
            best_lods = s_lods
            best_targets = {s_idx}
            best_used = s_cost
            best_obj = base_obj + s_gain

        # Arm 3: Shared-Prerequisite Star-Hub Superbundle pass!
        # For every foundation prerequisite hub `h_idx` with >= 2 unsatisfied dependents, test
        # seeding `{h_idx @ min_needed_lod}` (+ h_idx's own closure) and running CELF over the rest!
        for h_idx in range(n):
            deps = self._dependents_idx[h_idx]
            if len(deps) < 2 or base_lods[h_idx] >= 0:
                continue
            # Check if seeding h_idx@0 fits in budget and has positive dependent potential
            seed_gain, seed_cost, seed_upgrades = self._eval_idx_bundle(
                h_idx, 0, base_lods, base_lods, base_tag_cov, rel_vec
            )
            if seed_cost <= 0 or seed_cost >= budget_tokens:
                continue
            # Quick optimistic upper-bound filter: skip hubs whose dependents have zero relevance/tags
            if all(rel_vec[d] <= 0.0 and not self._atom_tags[d] for d in deps):
                continue

            h_lods = list(base_lods)
            h_tag_cov = list(base_tag_cov)
            for u_idx, new_lvl in seed_upgrades:
                h_lods[u_idx] = new_lvl
                sc = self._lod_scales[u_idx][new_lvl]
                for t_idx in self._atom_tags[u_idx]:
                    if sc > h_tag_cov[t_idx]:
                        h_tag_cov[t_idx] = sc

            cand_lods, cand_targets, cand_used, cand_obj, p2, r2, _ = self._celf_fill(
                budget_tokens=budget_tokens,
                base_lods=base_lods,
                init_lods=h_lods,
                init_tag_cov=h_tag_cov,
                init_obj=base_obj + seed_gain,
                init_used=seed_cost,
                init_targets=set(),
                rel_vec=rel_vec,
            )
            total_pops += p2
            total_rec += r2
            # Only keep hub-seeded plan if at least one dependent of h_idx was actually packed
            # (never leave a stranded 0-value prerequisite hub if no child fit!).
            hub_used_by_child = any(cand_lods[d] > base_lods[d] for d in deps) or (h_idx in cand_targets) or (seed_gain > 0.0)
            if hub_used_by_child and cand_obj > best_obj + 1e-12:
                best_lods = cand_lods
                best_targets = cand_targets
                best_used = cand_used
                best_obj = cand_obj

        # Order chosen slices strictly by global Kahn topological rank (handles transitive A->B->C even when B is pre-satisfied!).
        chosen_indices = sorted(
            (i for i in range(n) if best_lods[i] > base_lods[i]),
            key=lambda i: (self._topo_rank[i], i),
        )

        slices: list[PackedSlice] = []
        total_emitted_tokens = 0
        for i in chosen_indices:
            aid = self._ordered_ids[i]
            lvl = best_lods[i]
            sl = self._atoms[aid].lods[lvl]
            total_emitted_tokens += sl.tokens
            slices.append(
                PackedSlice(
                    atom_id=aid,
                    level=lvl,
                    tokens=sl.tokens,
                    content=sl.content,
                    pulled_as_prerequisite=(i not in best_targets),
                )
            )

        if total_emitted_tokens != best_used or best_used > budget_tokens:
            raise AssertionError("packed and emitted slice costs disagree")
        if not math.isfinite(best_obj):
            raise ValueError("packing objective overflow")
        return PackingPlan(
            slices=tuple(slices),
            total_tokens=total_emitted_tokens,
            budget_tokens=budget_tokens,
            objective_value=best_obj,
            heap_pops=total_pops,
            recomputations=total_rec,
        )
