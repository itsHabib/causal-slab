#!/usr/bin/env python3
"""Cross-language hot-path benchmark: Python 3 vs Node.js (V8) vs Go vs Rust.

Runs the identical mulberry32-seeded 256-pattern whole-token Aho-Corasick + 512-atom CELF Mipmap +
Ski-Rental Arena kernel across all 4 runtimes and asserts 100% per-turn FNV-1a 64-bit trace parity!
"""

from __future__ import annotations

from collections import deque
import heapq
import json
from pathlib import Path
import subprocess
import tempfile
import time


class Rng:
    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFF

    def u32(self) -> int:
        self.s = (self.s + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def below(self, n: int) -> int:
        return self.u32() % n


def _char_code(ch: str) -> int:
    o = ord(ch)
    if 97 <= o <= 122:
        return o - 97
    if 65 <= o <= 90:
        return o - 65
    if 48 <= o <= 57:
        return 26 + (o - 48)
    if o == 95:
        return 36
    return 37


def run_python_kernel() -> dict[str, object]:
    n_atoms = 512
    n_tags = 64
    lod_tok = (16, 54, 140)
    lod_sc = (0.40, 0.78, 1.00)

    atom_tags = [(i % n_tags, (i * 7 + 3) % n_tags) for i in range(n_atoms)]
    closure_reqs: list[list[tuple[int, int]]] = [[] for _ in range(n_atoms)]
    dependents: list[list[int]] = [[] for _ in range(n_atoms)]
    patterns: list[tuple[str, int, float]] = []

    for i in range(n_atoms):
        if i >= 32:
            d1 = i % 32
            d2 = (i * 5 + 1) % 32
            closure_reqs[i].append((d1, 0))
            dependents[d1].append(i)
            if d2 != d1:
                closure_reqs[i].append((d2, 0))
                dependents[d2].append(i)
        if i < 256:
            patterns.append((f"err_code_{i}", i + 32, 3.5))

    nxt = [[-1] * 38]
    fail = [0]
    out_link = [0]
    outputs: list[list[tuple[int, int, float]]] = [[]]
    for pat, aid, w in patterns:
        st = 0
        for ch in pat:
            c = _char_code(ch)
            if nxt[st][c] < 0:
                nid = len(nxt)
                nxt[st][c] = nid
                nxt.append([-1] * 38)
                fail.append(0)
                out_link.append(0)
                outputs.append([])
            st = nxt[st][c]
        outputs[st].append((len(pat), aid, w))

    q: deque[int] = deque()
    for c in range(38):
        if nxt[0][c] >= 0:
            q.append(nxt[0][c])
        else:
            nxt[0][c] = 0
    while q:
        u = q.popleft()
        for c in range(38):
            v = nxt[u][c]
            if v >= 0:
                q.append(v)
                ft = nxt[fail[u]][c]
                fail[v] = ft
                out_link[v] = ft if outputs[ft] else out_link[ft]
            else:
                nxt[u][c] = nxt[fail[u]][c]

    rng = Rng(20261221)
    turn_codes: list[list[int]] = []
    turn_upserts: list[tuple[int, int]] = []
    for t in range(1000):
        a = rng.below(256)
        b = rng.below(256)
        c = rng.below(256)
        text = f"tick {t} observed err_code_{a} err_code_{b} and err_code_{c} in pipeline"
        turn_codes.append([_char_code(ch) for ch in text])
        turn_upserts.append((rng.below(16), 80 + rng.below(60)))

    latest = [0] * 16
    dead_tok = 0
    raw_l1_l2 = 0
    waste_pct = 0
    cum_hist = 0
    prev_persist = 0
    total_cached = 0
    total_prefill = 0
    compactions = 0
    total_packed = 0
    boot_tok = 600
    ratio_pct = 10
    fnv = 0xCBF29CE484222325

    step_ns: list[int] = []
    t_start = time.perf_counter_ns()

    for t in range(1000):
        s0 = time.perf_counter_ns()
        scores = [0.0] * n_atoms
        st = 0
        codes = turn_codes[t]
        nc = len(codes)
        for idx_c, code in enumerate(codes):
            st = nxt[st][code]
            cur = st if outputs[st] else out_link[st]
            while cur != 0:
                for plen, aid, w in outputs[cur]:
                    start = idx_c + 1 - plen
                    left_bad = start > 0 and codes[start - 1] < 37 and codes[start] < 37
                    right_bad = (idx_c + 1 < nc) and codes[idx_c] < 37 and codes[idx_c + 1] < 37
                    if not left_bad and not right_bad:
                        scores[aid] += w
                cur = out_link[cur]

        cur_lods = [-1] * n_atoms
        tag_cov = [0.0] * n_tags
        epochs = [[0, 0, 0] for _ in range(n_atoms)]
        heap: list[tuple[float, float, int, int, int, int]] = []
        budget = 320
        used = 0
        step = 0

        def eval_bundle(idx: int, lvl: int) -> tuple[float, int]:
            cl = cur_lods[idx]
            old_tok = 0 if cl < 0 else lod_tok[cl]
            old_sc = 0.0 if cl < 0 else lod_sc[cl]
            cost = lod_tok[lvl] - old_tok
            new_sc = lod_sc[lvl]
            gain = (new_sc - old_sc) * scores[idx]
            tg0, tg1 = atom_tags[idx]
            if new_sc > tag_cov[tg0]:
                gain += 2.0 * (new_sc - tag_cov[tg0])
            if tg1 != tg0 and new_sc > tag_cov[tg1]:
                gain += 2.0 * (new_sc - tag_cov[tg1])
            for d_idx, min_l in closure_reqs[idx]:
                dcl = cur_lods[d_idx]
                if dcl < min_l:
                    do_tok = 0 if dcl < 0 else lod_tok[dcl]
                    do_sc = 0.0 if dcl < 0 else lod_sc[dcl]
                    dn_sc = lod_sc[min_l]
                    cost += lod_tok[min_l] - do_tok
                    gain += (dn_sc - do_sc) * scores[d_idx]
                    dt0, dt1 = atom_tags[d_idx]
                    if dn_sc > tag_cov[dt0]:
                        gain += 2.0 * (dn_sc - tag_cov[dt0])
                    if dt1 != dt0 and dn_sc > tag_cov[dt1]:
                        gain += 2.0 * (dn_sc - tag_cov[dt1])
            return gain, cost

        for i in range(n_atoms):
            if scores[i] <= 0.0 and i >= 32:
                continue
            for lvl in range(3):
                g, c = eval_bundle(i, lvl)
                if 0 < c <= budget and g > 0.0:
                    epochs[i][lvl] += 1
                    heapq.heappush(heap, (-(g / c), -g, i, lvl, 0, epochs[i][lvl]))

        while heap and used < budget:
            _nr, _ng, idx, lvl, eval_step, ep = heapq.heappop(heap)
            if epochs[idx][lvl] != ep or cur_lods[idx] >= lvl:
                continue
            if eval_step == step:
                _g, c = eval_bundle(idx, lvl)
                if c <= 0 or used + c > budget:
                    continue
                used += c
                cur_lods[idx] = lvl
                nsc = lod_sc[lvl]
                for tg in atom_tags[idx]:
                    if nsc > tag_cov[tg]:
                        tag_cov[tg] = nsc
                step += 1
                for d_idx, min_l in closure_reqs[idx]:
                    if cur_lods[d_idx] < min_l:
                        cur_lods[d_idx] = min_l
                        dsc = lod_sc[min_l]
                        for tg in atom_tags[d_idx]:
                            if dsc > tag_cov[tg]:
                                tag_cov[tg] = dsc
                        for owner in dependents[d_idx]:
                            if scores[owner] <= 0.0:
                                continue
                            for dl in range(cur_lods[owner] + 1, 3):
                                dg, dc = eval_bundle(owner, dl)
                                if 0 < dc and used + dc <= budget and dg > 0.0:
                                    epochs[owner][dl] += 1
                                    heapq.heappush(heap, (-(dg / dc), -dg, owner, dl, step, epochs[owner][dl]))
            else:
                g, c = eval_bundle(idx, lvl)
                if 0 < c and used + c <= budget and g > 0.0:
                    epochs[idx][lvl] += 1
                    heapq.heappush(heap, (-(g / c), -g, idx, lvl, step, epochs[idx][lvl]))

        total_packed += used
        k, tok = turn_upserts[t]
        if latest[k] > 0:
            dead_tok += latest[k]
        latest[k] = tok
        raw_l1_l2 += tok
        cum_hist += 30
        live = sum(latest)
        compacted = False
        if t > 0 and dead_tok > 0:
            waste_pct += dead_tok * ratio_pct
            if waste_pct >= (live + cum_hist) * 100:
                compacted = True
                compactions += 1
                raw_l1_l2 = live
                dead_tok = 0
                waste_pct = 0
        prompt_tok = boot_tok + raw_l1_l2 + cum_hist + used
        cached = 0 if t == 0 else (boot_tok if compacted else prev_persist)
        prefill = prompt_tok - cached
        total_cached += cached
        total_prefill += prefill
        prev_persist = boot_tok + raw_l1_l2 + cum_hist

        line = f"{t}:{cached}:{prefill}:{used}:{1 if compacted else 0}\n".encode("ascii")
        for b in line:
            fnv ^= b
            fnv = (fnv * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        step_ns.append(time.perf_counter_ns() - s0)

    total_us = (time.perf_counter_ns() - t_start) / 1000.0
    step_ns.sort()
    return {
        "lang": "python3",
        "turns": 1000,
        "mean_us": round(total_us / 1000.0, 2),
        "p50_us": round(step_ns[500] / 1000.0, 2),
        "p99_us": round(step_ns[990] / 1000.0, 2),
        "total_ms": round(total_us / 1000.0, 2),
        "cached_tokens": total_cached,
        "prefill_tokens": total_prefill,
        "packed_l3_tokens": total_packed,
        "compactions": compactions,
        "trace_fnv64": f"{fnv:016x}",
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    py_res = run_python_kernel()

    node_out = subprocess.check_output(["node", str(here / "kernel.mjs")], text=True).strip()
    node_res = json.loads(node_out)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        go_bin = tmp_path / "kernel_go"
        rs_bin = tmp_path / "kernel_rs"

        subprocess.run(
            ["go", "build", "-o", str(go_bin), str(here / "kernel.go")],
            check=True,
            env={"HOME": str(Path.home()), "PATH": "/opt/homebrew/bin:/usr/bin:/bin", "GOCACHE": str(tmp_path / "gocache")},
        )
        go_res = json.loads(subprocess.check_output([str(go_bin)], text=True).strip())

        subprocess.run(
            ["rustc", "-C", "opt-level=3", "-o", str(rs_bin), str(here / "kernel.rs")],
            check=True,
        )
        rs_res = json.loads(subprocess.check_output([str(rs_bin)], text=True).strip())

    # Assert 100% per-turn FNV-1a 64-bit trace parity across Python 3, Node/V8, Go, and Rust!
    for field in ("cached_tokens", "prefill_tokens", "packed_l3_tokens", "compactions", "trace_fnv64"):
        vals = (py_res[field], node_res[field], go_res[field], rs_res[field])
        if len(set(vals)) != 1:
            raise AssertionError(f"Parity mismatch on {field}: py={vals[0]} node={vals[1]} go={vals[2]} rs={vals[3]}")

    report = {
        "workload": "1,000 turns | 256 whole-token Aho-Corasick triggers | 512 Mipmap DAG atoms | CELF closure + Ski-Rental Arena",
        "per_turn_fnv64_parity": py_res["trace_fnv64"],
        "python3": py_res,
        "node_v8": node_res,
        "go": go_res,
        "rust": rs_res,
        "speedup_vs_python": {
            "node_v8_x": round(float(py_res["mean_us"]) / max(0.01, float(node_res["mean_us"])), 1),
            "go_x": round(float(py_res["mean_us"]) / max(0.01, float(go_res["mean_us"])), 1),
            "rust_x": round(float(py_res["mean_us"]) / max(0.01, float(rs_res["mean_us"])), 1),
        },
    }
    out_dir = here.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "polyglot_bench.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
