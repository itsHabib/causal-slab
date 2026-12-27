"""Independent bounded search used by the Python binding when Rust is absent."""

from dataclasses import replace
import math

from .mipmap import PackedSlice


def refine(dag, celf, scores, persistent, solver, node_limit=200_000):
    if solver not in ("auto", "exact", "celf"):
        raise ValueError(f"unknown solver: {solver}")
    ids = dag._ordered_ids
    base = [persistent.get(name, -1) for name in ids]
    for i, level in enumerate(base):
        if not 0 <= level < len(dag._lod_tokens[i]):
            base[i] = -1
    relevance = [dag._base_priors[i] + scores.get(name, 0.0) for i, name in enumerate(ids)]
    if any(not math.isfinite(r) or r < 0 for r in relevance):
        raise ValueError("invalid relevance")
    coverage = [0.0] * len(dag._tag_w)
    for i, level in enumerate(base):
        if level >= 0:
            for tag in dag._atom_tags[i]:
                coverage[tag] = max(coverage[tag], dag._lod_scales[i][level])
    budget = celf.budget_tokens
    highest = base.copy()
    for i, tokens in enumerate(dag._lod_tokens):
        if base[i] + 1 == len(tokens) or tokens[base[i] + 1] > budget:
            continue
        needed = [(j, l) for j, l in dag._closure_reqs[i] if base[j] < l]
        cost = sum(dag._lod_tokens[j][l] for j, l in needed)
        for level in range(len(tokens) - 1, base[i], -1):
            if tokens[level] + cost > budget:
                continue
            sc = dag._lod_scales[i][level]
            if relevance[i] or any(sc > coverage[tag] for tag in dag._atom_tags[i]):
                highest[i] = max(highest[i], level)
                for j, min_lod in needed:
                    highest[j] = max(highest[j], min_lod)
            break
    active = [i for i in dag._topo_order if highest[i] > base[i]]
    diag = dict(
        solver="celf",
        active_atoms=len(active),
        search_nodes=0,
        celf_objective=celf.objective_value,
        exact_objective=None,
        optimality_gap=None,
        fallback=None,
    )

    def fallback(reason):
        return replace(celf, diagnostics={**diag, "fallback": reason})

    if solver == "celf":
        return fallback(None)
    if len(active) > 64:
        return fallback("active_atom_limit")
    if sum(highest[i] - base[i] for i in active) > 4096:
        return fallback("choice_limit")

    # A suffix multiple-choice knapsack ignores precedence and counts
    # overlapping tags separately. Rounding costs down only loosens its
    # upper bound. A second table bounds relevance without tag credit.
    unit = max(1, (budget + 4095) // 4096)
    width = budget // unit + 1
    utility = [[0.0] * width for _ in range(len(active) + 1)]
    weighted = [[0.0] * width for _ in range(len(active) + 1)]
    options = [[] for _ in active]
    union = coverage.copy()
    for pos in reversed(range(len(active))):
        i = active[pos]
        start = dag._lod_scales[i][base[i]] if base[i] >= 0 else 0.0
        for tag in dag._atom_tags[i]:
            union[tag] = max(union[tag], dag._lod_scales[i][highest[i]])
        utility[pos] = utility[pos + 1].copy()
        weighted[pos] = weighted[pos + 1].copy()
        for lvl in range(base[i] + 1, highest[i] + 1):
            scale = dag._lod_scales[i][lvl]
            weight = (scale - start) * relevance[i]
            value = weight
            for tag in dag._atom_tags[i]:
                value += max(0, scale - coverage[tag]) * dag._tag_w[tag]
            cost = dag._lod_tokens[i][lvl]
            options[pos].append((lvl, cost, value, weight))
            slots = cost // unit
            for b in range(slots, width):
                utility[pos][b] = max(utility[pos][b], value + utility[pos + 1][b - slots])
                weighted[pos][b] = max(weighted[pos][b], weight + weighted[pos + 1][b - slots])
    tag_ceiling = 0.0
    for tag, scale in enumerate(union):
        tag_ceiling += (scale - coverage[tag]) * dag._tag_w[tag]
    selected = base.copy()
    best = celf.objective_value
    optimum = None
    initial = dag.evaluate_objective({ids[i]: l for i, l in enumerate(base) if l >= 0}, scores)

    # Each unmet ancestor blocks a fixed set of later targets. At cuts
    # with no shared tags that set fully describes the available suffix.
    shared = [False] * len(active)
    thresholds = [[] for _ in active]
    positions = {i: pos for pos, i in enumerate(active)}
    seen_tag = {}
    for pos, i in enumerate(active):
        for tag in dag._atom_tags[i]:
            if tag in seen_tag:
                for j in range(seen_tag[tag] + 1, pos + 1):
                    shared[j] = True
            seen_tag[tag] = pos
        for ancestor, minimum in dag._closure_reqs[i]:
            if base[ancestor] < minimum:
                thresholds[positions[ancestor]].append((minimum, 1 << pos))
    blocked_masks = [
        {
            lvl: sum(bit for req, bit in thresholds[pos] if lvl < req)
            for lvl in range(base[i], highest[i] + 1)
        }
        for pos, i in enumerate(active)
    ]
    memo = {}

    def visit(pos, used, value, weight, blocked):
        nonlocal best, optimum
        if diag["search_nodes"] >= node_limit:
            return False
        diag["search_nodes"] += 1
        if value > best:
            best, optimum = value, selected.copy()
        if pos == len(active) or used == budget:
            return True
        left = budget - used
        slots = left // unit
        bound = min(value + utility[pos][slots], initial + weight + weighted[pos][slots] + tag_ceiling)
        if bound <= best:
            return True
        i = active[pos]
        if not shared[pos]:
            key = (pos, blocked >> pos)
            frontier = memo.setdefault(key, [])
            if any(c <= used and v >= value for c, v in frontier):
                return True
            frontier[:] = [(c, v) for c, v in frontier if c < used or v > value]
            frontier.append((used, value))
        omitted = blocked | blocked_masks[pos][base[i]]
        if blocked & (1 << pos):
            return visit(pos + 1, used, value, weight, omitted)

        # Prefer the relaxed optimum, then use ascending LOD for ties.
        choices = [(base[i], 0, 0.0, 0.0)] + [opt for opt in options[pos] if opt[1] <= left]
        preferred = max(choices, key=lambda opt: opt[2] + utility[pos + 1][(left - opt[1]) // unit])
        choices.remove(preferred)
        for level, cost, _, gain in [preferred, *choices]:
            if level == base[i]:
                if not visit(pos + 1, used, value, weight, omitted):
                    return False
                continue
            total = value + gain
            scale = dag._lod_scales[i][level]
            changes = []
            for tag in dag._atom_tags[i]:
                if scale > coverage[tag]:
                    changes.append((tag, coverage[tag]))
                    total += (scale - coverage[tag]) * dag._tag_w[tag]
                    coverage[tag] = scale
            selected[i] = level
            if not visit(
                pos + 1, used + cost, total, weight + gain, blocked | blocked_masks[pos][level]
            ):
                return False
            selected[i] = base[i]
            for tag, old in changes:
                coverage[tag] = old
        return True

    if not visit(0, 0, initial, 0.0, 0):
        return fallback("search_node_limit")
    if not math.isfinite(best):
        raise ValueError("packing objective overflow")
    diag.update(
        solver="exact",
        exact_objective=best,
        optimality_gap=(best - celf.objective_value) / best if best else 0.0,
    )
    if optimum is None:
        return replace(celf, diagnostics=diag)
    chosen = [i for i in active if optimum[i] > base[i]]
    required = {j for i in chosen for j, l in dag._closure_reqs[i] if optimum[j] == l}
    slices = []
    for i in chosen:
        lod = dag.atoms[ids[i]].lods[optimum[i]]
        slices.append(PackedSlice(ids[i], lod.level, lod.tokens, lod.content, i in required))
    return replace(
        celf,
        slices=tuple(slices),
        total_tokens=sum(s.tokens for s in slices),
        objective_value=best,
        diagnostics=diag,
    )
