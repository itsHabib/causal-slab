"""Small-batch packing for decisions requiring several facts together."""
from fractions import Fraction
import json

from .shared import Packet


def pack(requests, rows, budget, snapshot):
    def closure(keys):
        stack = list(keys)
        seen = set()
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            if k not in rows:
                return None
            seen.add(k)
            for parent, revision in rows[k][1].requires:
                if parent not in rows or rows[parent][0] != revision:
                    return None
                stack.append(parent)
        return frozenset(seen)

    weights = {}
    for _, keys, weight in requests:
        required = closure(keys)
        if required:
            weights[required] = weights.get(required, 0) + weight
    lines = {k: json.dumps([k, fact.text], ensure_ascii=False) + "\n"
             for k, (_, fact) in rows.items()}
    costs = {k: len(line.encode()) for k, line in lines.items()}
    universe = frozenset().union(*weights)
    full = sum(costs[k] for k in universe)
    if full <= budget:
        chosen = set(universe)
        remaining = budget - full
        weights = {}
    elif len(weights) <= 14 and len(universe) <= 48:
        # With positive weights, an optimum never needs unrelated evidence.
        # Enumerate unions of whole prerequisites, counting shared keys once.
        plans = {frozenset(): 0}
        for bundle in weights:
            for current, cost in list(plans.items()):
                extra = bundle - current
                total = cost + sum(costs[k] for k in extra)
                if total <= budget:
                    plans[current | bundle] = total

        def rank(keys):
            score = sum(w for req, w in weights.items() if req <= keys)
            return -score, plans[keys], sorted(keys)

        best = min(plans, key=rank)
        chosen = set(best)
        remaining = budget - plans[best]
        weights = {}
    else:
        chosen = set()
        remaining = budget
    while weights:
        candidates = []
        for required in weights:
            missing = required - chosen
            cost = sum(costs[k] for k in missing)
            if cost > remaining:
                continue
            after = chosen | missing
            gain = sum(w for keys, w in weights.items() if keys <= after)
            candidates.append((-Fraction(gain, cost), -gain, sorted(missing), cost))
        if not candidates:
            break
        _, _, extra, cost = min(candidates)
        remaining -= cost
        chosen.update(extra)
        weights = {keys: w for keys, w in weights.items() if not keys <= chosen}
    keys = sorted(chosen, key=lambda k: (rows[k][0], k))
    return Packet("".join(lines[k] for k in keys), budget - remaining, snapshot,
                  tuple((k, rows[k][0]) for k in keys))
