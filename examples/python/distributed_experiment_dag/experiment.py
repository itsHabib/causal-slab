"""A small shuttle dispatch experiment. All data fits in slabd values."""
from __future__ import annotations

from math import ceil
from random import Random

RAW = "raw_cohort"
SEAL = "group_seal"
A, B, C = FEATURES = tuple(f"feature_matrix_{name}" for name in "ABC")
LOOKUP, GBDT, CONFORMAL = MODELS = tuple(f"model_tier_{name}" for name in ("lookup", "gbdt", "conformal"))
VERDICT = "utility_ratchet_verdict"
PARENTS = {
    RAW: (), SEAL: (RAW,),
    A: (SEAL,), B: (SEAL,), C: (SEAL,),
    LOOKUP: (A,), GBDT: (B,), CONFORMAL: (C,),
    VERDICT: MODELS,
}


def cohort():
    # Three events per venue. Views are noisy, reservations track attendance.
    rng = Random(42)
    rows = []
    for venue in range(68):
        usual = rng.randrange(100)
        for _ in range(3):
            views = rng.randrange(100)
            bookings = min(99, max(0, usual + rng.randint(-36, 36)))
            inquiries = min(99, max(0, bookings + rng.randint(-48, 48)))
            crowded = int(bookings + rng.randint(-12, 12) >= 55)
            rows.append([venue, usual, views, bookings, inquiries, crowded])
    rng.shuffle(rows)
    return rows


def seal(rows):
    # Keep a venue's events together. No holdout venue supplies training data.
    venues = sorted({row[0] for row in rows})
    Random(7).shuffle(venues)
    train, calibrate, evaluate = set(venues[:34]), set(venues[34:51]), set(venues[51:])
    return [[row for row in rows if row[0] in split] for split in (train, calibrate, evaluate)]


def lookup(rows):
    """Estimate crowd probability by decile, with one observation per class."""
    counts = [[1, 2] for _ in range(10)]
    for x, y in rows:
        counts[x // 10][0] += y
        counts[x // 10][1] += 1
    rates = [yes / n for yes, n in counts]
    return lambda x: rates[x // 10]


def boosted(rows):
    """Fit twelve depth-one regression trees to squared-error residuals."""
    xs, ys = zip(*sorted(rows))
    base = sum(ys) / len(ys)
    residuals = [y - base for y in ys]
    trees = []
    for _ in range(12):
        total = sum(residuals)
        left = 0.0
        best = 0.0
        tree = None
        for i in range(1, len(ys)):
            left += residuals[i - 1]
            if xs[i - 1] == xs[i]:
                continue
            right = total - left
            # Maximizing the sum of squared leaf means times leaf sizes
            # minimizes residual squared error. Shrink each update by 1/4.
            gain = left * left / i + right * right / (len(ys) - i)
            if gain > best:
                best = gain
                tree = (xs[i], left / i / 4, right / (len(ys) - i) / 4)
        if tree is None:
            break
        trees.append(tree)
        cut, low, high = tree
        residuals = [r - (low if x < cut else high) for x, r in zip(xs, residuals)]
    return lambda x: base + sum(low if x < cut else high for cut, low, high in trees)


def score(model, splits):
    train, calibration, holdout = splits
    predict = boosted(train) if model == GBDT else lookup(train)
    if model == CONFORMAL:
        # Split conformal scores are 1 - predicted mass of the true class.
        errors = sorted(abs(y - predict(x)) for x, y in calibration)
        cutoff = errors[ceil(.8 * (len(errors) + 1)) - 1]
        dispatch = lambda p: 1 - p <= cutoff < p  # prediction set is {crowded}
    else:
        dispatch = lambda p: p > .6  # expected value of +2 or -3 is positive
    sent = [y for x, y in holdout if dispatch(predict(x))]
    return {"sent": len(sent), "utility": 2 * sum(sent) - 3 * (len(sent) - sum(sent))}


def selector(stage, corrected):
    # Correct the B selector from page views (column 2) to reservations (3).
    return {A: 1, B: 3 if corrected else 2, C: 4}[stage]


def compute(stage, inputs, *, corrected):
    if stage == RAW:
        return cohort()
    if stage == SEAL:
        return seal(inputs[0])
    if stage in FEATURES:
        column = selector(stage, corrected)
        splits = [[[row[column], row[-1]] for row in split] for split in inputs[0]]
        return {"column": column, "splits": splits}
    if stage in MODELS:
        return score(stage, inputs[0]["splits"])
    if stage == VERDICT:
        utility = {name: result["utility"] for name, result in zip(MODELS, inputs)}
        best = max(utility, key=utility.get)
        winner = best if utility[best] >= utility[LOOKUP] + 5 else LOOKUP
        return {"winner": winner, "utility": utility}
    raise ValueError(stage)
