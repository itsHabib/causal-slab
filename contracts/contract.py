"""Read-only contract: Physical KV-Prefix Arena (L0 Boot | L1 Snapshot | L2 Unified WAL | L3 Tail).

Entry signature:
  simulate_arena_trace(boot_tokens, cached_ratio_pct, turns) -> list[dict]

Physical Transformer KV-Cache Law enforced by `ensures`:
  A prompt is an ordered sequence of immutable token blocks `(tag, payload_key, version_or_turn, tokens)`.
  - `L0`: `[("L0", 0, 0, boot_tokens)]` (never changes).
  - `L1`: sorted live key snapshot `[("L1", key_id, ver, tok), ...]` materialized at epoch compaction.
  - `L2`: unified chronological append-only WAL of state deltas `("D", key_id, ver, tok)` and
          turn records `("H", t, 0, hist_tokens)` (when `hist_tokens > 0`).
  - `L3`: single-tick ephemeral tail `[("L3", t, 0, l3_tokens)]` (when `l3_tokens > 0`), evicted after turn `t`.

  On every turn `t`, `cached_tokens` MUST equal the exact physical Longest Common Prefix (LCP)
  token sum between `prompt_blocks[t-1]` and `prompt_blocks[t]` (0 on `t == 0`).
  Ski-rental compaction triggers before rendering turn `t > 0` iff `dead > 0` and
  `waste_pct >= (live_state_tokens + cum_hist_tokens) * 100`, rewriting `L1` to sorted surviving
  key blocks + retained `("H", ...)` blocks and clearing `L2`, `dead`, and `waste_pct`.
"""
ENTRY = "simulate_arena_trace"
SEED = 9187
CASES = 1000
MIN_WITNESSES = 80
FIXTURE_FORBIDDEN_LITERALS = ("mmu-trace-edge-01", "9187")

EXAMPLES = {
    "mmu-trace-edge-01": (
        (
            100,
            50,
            [
                [[[1, 40]], 10, 25],
                [[[1, 30]], 10, 15],
                [[], 0, 5],
            ],
        ),
        [
            {
                "compacted": False,
                "prompt_tokens": 175,
                "cached_tokens": 0,
                "prefill_tokens": 175,
                "dead_tokens": 0,
                "live_keys": [[1, 40]],
            },
            {
                "compacted": False,
                "prompt_tokens": 205,
                "cached_tokens": 150,
                "prefill_tokens": 55,
                "dead_tokens": 40,
                "live_keys": [[1, 30]],
            },
            {
                "compacted": False,
                "prompt_tokens": 195,
                "cached_tokens": 190,
                "prefill_tokens": 5,
                "dead_tokens": 40,
                "live_keys": [[1, 30]],
            },
        ],
    )
}


def requires(x):
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        return False
    boot, ratio, turns = x
    if type(boot) is not int or boot < 1 or boot > 2000:
        return False
    if type(ratio) is not int or not (5 <= ratio <= 100):
        return False
    if not isinstance(turns, list) or not (1 <= len(turns) <= 24):
        return False
    for turn in turns:
        if not isinstance(turn, (list, tuple)) or len(turn) != 3:
            return False
        upserts, hist, l3 = turn
        if type(hist) is not int or hist < 0 or type(l3) is not int or l3 < 0:
            return False
        if not isinstance(upserts, list) or len(upserts) > 8:
            return False
        for item in upserts:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return False
            k, tok = item
            if type(k) is not int or k < 0 or type(tok) is not int or tok < 1:
                return False
    return True


def _physical_lcp_tokens(prev_blocks, cur_blocks):
    if prev_blocks is None:
        return 0
    acc = 0
    for a, b in zip(prev_blocks, cur_blocks):
        if a != b:
            break
        acc += a[3]
    return acc


def ensures(x, y):
    boot, ratio, turns = x
    if not isinstance(y, list) or len(y) != len(turns):
        return False

    l0 = [("L0", 0, 0, boot)]
    l1 = []
    l2 = []
    latest = {}  # key -> (ver, tok)
    dead = 0
    waste_pct = 0
    cum_hist = 0
    prev_blocks = None

    for t, (upserts, hist, l3) in enumerate(turns):
        for k, tok in upserts:
            if k in latest:
                old_ver, old_tok = latest[k]
                dead += old_tok
                ver = old_ver + 1
            else:
                ver = 1
            latest[k] = (ver, tok)
            l2.append(("D", k, ver, tok))
        if hist > 0:
            l2.append(("H", t, 0, hist))
            cum_hist += hist

        live = sum(tok for _, tok in latest.values())
        compacted = False
        if t > 0 and dead > 0:
            waste_pct += dead * ratio
            rewrite_pct = (live + cum_hist) * 100
            if waste_pct >= rewrite_pct:
                compacted = True
                kept_hist = [blk for blk in (l1 + l2) if blk[0] == "H"]
                l1 = [("L1", k, latest[k][0], latest[k][1]) for k in sorted(latest)] + kept_hist
                l2 = []
                dead = 0
                waste_pct = 0

        tail = [("L3", t, 0, l3)] if l3 > 0 else []
        cur_blocks = l0 + l1 + l2 + tail
        prompt_tok = sum(b[3] for b in cur_blocks)
        cached_tok = _physical_lcp_tokens(prev_blocks, cur_blocks)
        prefill_tok = prompt_tok - cached_tok
        expected_keys = [[k, latest[k][1]] for k in sorted(latest)]

        row = y[t]
        if not isinstance(row, dict):
            return False
        if row.get("compacted") is not compacted:
            return False
        if row.get("prompt_tokens") != prompt_tok:
            return False
        if row.get("cached_tokens") != cached_tok:
            return False
        if row.get("prefill_tokens") != prefill_tok:
            return False
        if row.get("dead_tokens") != dead:
            return False
        if row.get("live_keys") != expected_keys:
            return False

        prev_blocks = cur_blocks
    return True


def generate_case(rng, i):
    boot = rng.below(120)  # boot == 0 exercises requires rejection
    ratio = 5 + rng.below(96)
    n_turns = 1 + rng.below(2 + (i % 14))
    turns = []
    n_keys = 1 + (i % 4)
    for _ in range(n_turns):
        u_len = rng.below(4)
        upserts = [[rng.below(n_keys), 10 + rng.below(50)] for _ in range(u_len)]
        hist = rng.below(25)
        l3 = rng.below(40)
        turns.append([upserts, hist, l3])
    return (boot, ratio, turns)


def _mutant_sim(
    boot,
    ratio,
    turns,
    *,
    split_l2_ahead_of_history=False,
    leak_l3=False,
    strict_gt=False,
    forget_hist_cost=False,
):
    l0 = [("L0", 0, 0, boot)]
    l1 = []
    l2 = []
    hist_blocks = []
    latest = {}
    dead = 0
    waste_pct = 0
    cum_hist = 0
    prev_blocks = None
    out = []

    for t, (upserts, hist, l3) in enumerate(turns):
        for k, tok in upserts:
            if k in latest:
                old_ver, old_tok = latest[k]
                dead += old_tok
                ver = old_ver + 1
            else:
                ver = 1
            latest[k] = (ver, tok)
            l2.append(("D", k, ver, tok))
        if hist > 0:
            if split_l2_ahead_of_history:
                hist_blocks.append(("H", t, 0, hist))
            else:
                l2.append(("H", t, 0, hist))
            cum_hist += hist
        if leak_l3 and l3 > 0:
            l2.append(("L3", t, 0, l3))

        live = sum(tok for _, tok in latest.values())
        compacted = False
        if t > 0 and dead > 0:
            waste_pct += dead * ratio
            rewrite_pct = (live + (0 if forget_hist_cost else cum_hist)) * 100
            trig = (waste_pct > rewrite_pct) if strict_gt else (waste_pct >= rewrite_pct)
            if trig:
                compacted = True
                kept_hist = hist_blocks if split_l2_ahead_of_history else [b for b in (l1 + l2) if b[0] == "H"]
                l1 = [("L1", k, latest[k][0], latest[k][1]) for k in sorted(latest)] + (
                    [] if split_l2_ahead_of_history else kept_hist
                )
                l2 = []
                dead = 0
                waste_pct = 0

        tail = [] if leak_l3 else ([("L3", t, 0, l3)] if l3 > 0 else [])
        cur_blocks = (l0 + l1 + l2 + hist_blocks + tail) if split_l2_ahead_of_history else (l0 + l1 + l2 + tail)
        prompt_tok = sum(b[3] for b in cur_blocks)
        cached_tok = _physical_lcp_tokens(prev_blocks, cur_blocks)
        out.append({
            "compacted": compacted,
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "prefill_tokens": prompt_tok - cached_tok,
            "dead_tokens": dead,
            "live_keys": [[k, latest[k][1]] for k in sorted(latest)],
        })
        prev_blocks = cur_blocks
    return out


MUTANTS = {
    "split_l2_before_history_shifts_kv": lambda *x: _mutant_sim(*x, split_l2_ahead_of_history=True),
    "l3_leaks_into_persistent_wal": lambda *x: _mutant_sim(*x, leak_l3=True),
    "skirental_boundary_off_by_one": lambda *x: _mutant_sim(*x, strict_gt=True),
    "skirental_ignores_history_rewrite_cost": lambda *x: _mutant_sim(*x, forget_hist_cost=True),
}
