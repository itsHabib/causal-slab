"""Independent integer oracle for the fixed 38-atom benchmark only.

Each handler cluster has four clones. Enumerate every detail combination within
a cluster, tracking the required foundation set. Join those choices by cost,
then add one foundation at a time, clearing the obligations. This uses the raw
edges and tag weights. It never asks either engine to search or score a plan.
"""

from collections import defaultdict
from itertools import product
import math


def cents(value):
    rounded = round(value * 100)
    if not math.isclose(rounded / 100, value, abs_tol=1e-12, rel_tol=0):
        raise ValueError("benchmark weights and scales must have at most two decimal places")
    return rounded


def utility(selection, scores, weights):
    total = 0
    coverage = {}
    for atom, lod in selection:
        scale = cents(lod.scale)
        total += scale * cents(atom.base_prior + scores.get(atom.atom_id, 0))
        for tag in atom.tags:
            coverage[tag] = max(scale, coverage.get(tag, 0))
    return total + sum(scale * cents(weights[tag]) for tag, scale in coverage.items())


def groups(atoms):
    roots = {
        name: 1 << i for i, name in enumerate(sorted(k for k, a in atoms.items() if not a.requires))
    }
    leaves = defaultdict(list)
    for atom in atoms.values():
        if atom.requires:
            leaves[atom.atom_id.rsplit("_v", 1)[0]].append(atom)
    if len(roots) != 6 or len(leaves) != 8 or any(len(g) != 4 for g in leaves.values()):
        raise ValueError("expected the original six foundations and eight four-handler clusters")
    seen = set()
    for cluster in [*leaves.values(), *([atoms[k]] for k in roots)]:
        tags = {tag for a in cluster for tag in a.tags}
        if seen & tags:
            raise ValueError("independent cluster check requires disjoint tag sets")
        seen.update(tags)
        yield cluster, roots


def optimum(atoms, scores, weights, budget):
    table = {(0, 0): 0}
    for group, roots in groups(atoms):
        options = {}
        for levels in product(*[(None, *atom.lods) for atom in group]):
            selected = [(a, s) for a, s in zip(group, levels, strict=True) if s is not None]
            cost = sum(s.tokens for _, s in selected)
            if cost > budget:
                continue
            needed = 0
            for atom, _ in selected:
                for k, level in atom.requires:
                    if level != 0 or k not in roots:
                        raise ValueError("only direct LOD-0 foundation edges are expected")
                    needed |= roots[k]
            key = needed, cost
            options[key] = max(options.get(key, 0), utility(selected, scores, weights))
        # The group is either four handlers or one foundation.
        provides = roots.get(group[0].atom_id, 0)
        combined = {}
        for (pending, spent), base in table.items():
            for (needs, cost), gain in options.items():
                if spent + cost > budget or (not cost and pending & provides):
                    continue
                key = (pending | needs) & ~provides, spent + cost
                combined[key] = max(combined.get(key, 0), base + gain)
        table = combined
    return max(v for (pending, _), v in table.items() if not pending)


def check_proof(atoms, scores, weights, packing):
    chosen = {item["atom_id"]: item["level"] for item in packing["slices"]}
    selected = [(atoms[k], atoms[k].lods[l]) for k, l in chosen.items()]
    if any(chosen.get(dep, -1) < minimum for a, _ in selected for dep, minimum in a.requires):
        raise AssertionError("unmet prerequisite")
    cost = sum(lod.tokens for _, lod in selected)
    if cost != packing["total_tokens"] or cost > packing["budget_tokens"]:
        raise AssertionError("invalid packed cost")
    value = utility(selected, scores, weights)
    if not math.isclose(value / 10000, packing["objective_value"], rel_tol=0, abs_tol=1e-10):
        raise AssertionError("independently evaluated utility disagrees")
    expected = optimum(atoms, scores, weights, packing["budget_tokens"])
    if expected != value:
        raise AssertionError(f"expected integer utility {expected}, got {value}")
