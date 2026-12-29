#!/usr/bin/env python3
"""Build a portable replay from the swarm benchmark. Requires Python 3.10+.

Run from any directory. --sample-fallback is for previewing the layout before
the two inputs exist. Sample values can never populate the guide.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "benchmarks/swarm_16_agents"
GUIDE = ROOT / "docs/REAL-WORLD-PROBLEMS.md"
DEFAULT_OUT = ROOT / "build" / "swarm" / "index.html"
START = "<!-- SWARM_16_BENCHMARK_TABLE_START -->"
END = "<!-- SWARM_16_BENCHMARK_TABLE_END -->"
NAMES = {"naive": "Naive Shared Context", "full_reverify": "Full Cache-Bust",
         "causal_slab": "Causal Slab"}
SERVICES = ["Auth", "Billing", "Checkout", "Search", "Cache", "Queue", "Deploy", "Telemetry"]


def sample():
    """Use the runner's file format, with a small deterministic example graph."""
    rows = {}
    for key, stale, cost, p50, p99, rss in [
        ("naive", 600, 0, 0.25, 1.20, 190),
        ("full_reverify", 0, 288000, 0.90, 3.20, 230),
        ("causal_slab", 0, 43200, 0.45, 1.80, 210),
    ]:
        rows[key] = dict(total_ops=10000, go_workers=8, python_workers=8,
                         stale_actions_executed=stale, stale_action_rate_pct=stale / 40,
                         nodes_recomputed=cost, latency_p50_ms=p50, latency_p99_ms=p99,
                         peak_total_rss_mb=rss)

    nodes = []
    for layer, kind in enumerate(("fact", "claim", "claim", "action")):
        for i in range(64):
            number = i + 64 if layer == 2 else i
            deps = [] if not layer else [64 * (layer-1) + i]
            if layer == 1 and i % 8:
                deps.append(i - i % 8)
            nodes.append(dict(id=f"{kind}:{number:03}", service=SERVICES[i//8], requires=deps))
    events = []
    workers = {k: [dict(worker=w, timeline=[]) for w in range(16)] for k in NAMES}
    for seq in range(60):
        group, phase = divmod(seq, 6)
        n = 8 * ((group * 3) % 8)
        worker = seq * 7 % 16
        kind = ["observe", "execute", "derive", "rule_out", "retry", "execute"][phase]
        target = [nodes[n]["id"], nodes[n+192]["id"], nodes[n+65]["id"],
                  f"fix:{group:03}", f"fix:{group:03}", nodes[n+192]["id"]][phase]
        e = dict(worker=worker, seq=seq, epoch=group, kind=kind, target=target)
        for key in NAMES:
            stale = phase == 1
            count = 192 if key == "full_reverify" and stale else 0
            if key == "causal_slab":
                count = {1: 3, 2: 1}.get(phase, 0)
            e[key] = dict(stale=stale, blocked=stale and key != "naive",
                          ruled_out=phase == 4, recomputed=count)
            workers[key][worker]["timeline"].append(dict(seq=seq, clock=group*2+1+(phase>=3)))
        events.append(e)
    return dict(baselines=rows, workers=workers), dict(topology={"nodes": nodes}, timeline=events)


def scoreboard(results):
    output = {}
    for key in NAMES:
        raw = results["baselines"][key]
        row = {k: raw[k] for k in ("stale_actions_executed", "stale_action_rate_pct",
                                    "nodes_recomputed", "latency_p50_ms", "latency_p99_ms",
                                    "peak_total_rss_mb", "total_ops")}
        for field, x in row.items():
            if field == "peak_total_rss_mb" and x is None:
                continue  # No usable OS memory sample.
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"invalid {key}.{field}")
        if row["stale_action_rate_pct"] > 100 or row["latency_p50_ms"] > row["latency_p99_ms"]:
            raise ValueError(f"inconsistent rate or percentiles for {key}")
        if (raw["go_workers"], raw["python_workers"]) != (8, 8):
            raise ValueError("expected eight Go and eight Python workers")
        # The runner documents *_mb as MiB. Use decimal MB on the page and in the guide.
        mib = row.pop("peak_total_rss_mb")
        row["rss_mb"] = None if mib is None else mib * (1024 ** 2) / 1_000_000
        output[key] = row
    if len({row["total_ops"] for row in output.values()}) != 1:
        raise ValueError("baseline operation counts differ")
    full = output["full_reverify"]["nodes_recomputed"]
    if not full:
        raise ValueError("full_reverify must have a positive recomputation count")
    for row in output.values():
        row["saved"] = 100 * (1 - row["nodes_recomputed"] / full)
    return output


def outcome(kind, mode, decision):
    if kind == "retry" and decision["ruled_out"]:
        return "RETRIED" if mode == "naive" else "RULED OUT SKIPPED"
    if kind == "rule_out":
        return "RULED OUT"
    if mode == "full_reverify" and decision["recomputed"]:
        return "FULL BUST"
    if decision["blocked"]:
        return "BLOCKED STALE"
    if decision["stale"]:
        return "STALE EXECUTED!"
    return "SAFE"


def replay(results, trace):
    """Project a real dependency chain through each target, never a guessed edit."""
    for field in ("seed", "transport", "baselines"):
        if field in trace and trace[field] != results.get(field):
            raise ValueError(f"trace and results disagree on {field}")
    nodes = trace["topology"]["nodes"]
    if len(nodes) != 256 or not trace["timeline"]:
        raise ValueError("expected 256 nodes and a nonempty replay timeline")
    ids = [n["id"] for n in nodes]
    names = list(dict.fromkeys(n["service"] for n in nodes))
    if len(names) != 8 or len(set(ids)) != 256:
        raise ValueError("expected eight services and unique node IDs")
    # The runner numbers all prerequisites before their consumers. Keep one
    # longest path in each direction, plus the full cones for probe changes.
    parents = [n["requires"] for n in nodes]
    children = [[] for _ in nodes]
    upstream, ancestors = [], []
    for i, deps in enumerate(parents):
        if any(p < 0 or p >= i for p in deps):
            raise ValueError(f"invalid edge into {ids[i]}")
        for p in deps:
            children[p].append(i)
        upstream.append(max((upstream[p] for p in deps), key=len, default=[]) + [i])
        ancestors.append({i}.union(*(ancestors[p] for p in deps)))
    downstream = [[] for _ in nodes]
    for i in reversed(range(len(nodes))):
        downstream[i] = [i] + max((downstream[c] for c in children[i]), key=len, default=[])

    # The curated timeline omits machine-specific clock values. Join them
    # from worker samples, keeping each policy's actual ticks separate.
    clocks = {(mode, report["worker"], t["seq"]): t["clock"]
              for mode, reports in results.get("workers", {}).items()
              for report in reports for t in report.get("timeline", []) if "clock" in t}
    ops = {"observe": "probe_update", "derive": "derive_claim", "execute": "execute_action",
           "rule_out": "rule_out", "retry": "retry"}
    events = []
    for e in trace["timeline"]:
        worker, target, kind = e["worker"], e["target"], e["kind"]
        if not 0 <= worker < 16:
            raise ValueError(f"worker {worker} out of range")
        service, path, cone, required = None, [target], [], []
        if kind not in ("rule_out", "retry"):
            i = ids.index(target)
            service = names.index(nodes[i]["service"])
            path = [ids[j] for j in upstream[i] + downstream[i][1:]]
            required = [ids[j] for j in sorted(ancestors[i]) if j >= 64]
            if kind == "observe":
                cone = [ids[j] for j in range(64, 256) if i in ancestors[j]]
        modes = {}
        for mode in NAMES:
            d = e[mode]
            clock = clocks.get((mode, worker, e["seq"]), d.get("clock", e.get("clock")))
            count = d["recomputed"]
            # A count alone does not identify individual dirty parents. A
            # selective rebuild always covers the target and may cover all pins.
            checked = []
            if mode == "causal_slab" and count:
                checked = required if count == len(required) else [target]
            modes[mode] = dict(outcome=outcome(kind, mode, d), count=count, clock=clock,
                               cone=cone if kind == "observe" else [target] if d["stale"] else [],
                               checked=checked)
        events.append(dict(worker=worker+1, op=ops[kind], target=target, service=service,
                           path=path, modes=modes))
    # Group by recorded service, retaining the four topological layers.
    groups = []
    for name in names:
        indices = [i for i, n in enumerate(nodes) if n["service"] == name]
        if len(indices) != 32:
            raise ValueError(f"expected 32 nodes in {name}")
        groups.append(dict(ids=[ids[i] for i in indices],
                           path=[ids[i] for i in upstream[indices[-1]]]))
    return dict(names=names, groups=groups, events=events)


def update_guide(source, rows, runbook):
    if source.count(START) != 1 or source.count(END) != 1 or source.index(START) >= source.index(END):
        raise ValueError("guide must have one ordered pair of benchmark markers")
    lines = [START, f'{rows["causal_slab"]["total_ops"]:,} operations per strategy. '
             'Peak resident memory includes the 16 workers and `slabd`, converted from MiB to decimal MB.', '',
             '| Strategy | Stale actions | Nodes recomputed | Saved vs full | p50 / p99 (ms) | Peak RSS (MB) |',
             '|---|---:|---:|---:|---:|---:|']
    for key, title in NAMES.items():
        r = rows[key]
        saved = "—" if key == "naive" else f'{r["saved"]:.1f}%'
        rss = f'{r["rss_mb"]:.2f}' if r["rss_mb"] is not None else "unavailable"
        lines.append(f'| {title} | {r["stale_actions_executed"]:,} ({r["stale_action_rate_pct"]:.2f}%) '
                     f'| {r["nodes_recomputed"]:,} | {saved} | {r["latency_p50_ms"]:.2f} / '
                     f'{r["latency_p99_ms"]:.2f} | {rss} |')
    lines += ["", f"[runbook]: {runbook}", END]
    return source.split(START)[0] + "\n".join(lines) + source.split(END)[1]


def digest(text):
    return base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def build(results, trace, is_sample):
    data = dict(rows=scoreboard(results), labels=NAMES, sample=is_sample,
                smoke=results.get("transport") == "stdio", **replay(results, trace))
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    script = "const run = " + payload.replace("<", r"\u003c") + ";\n" + JS
    warning = ""
    if is_sample:
        warning = "Sample data only · The scoreboard and timeline illustrate the controls. No worker measurements are loaded."
    elif data["smoke"]:
        warning = "Smoke test only · These workers used standard streams. Live HTTP latency and memory are unavailable."
    banner = f'<p class="alert" id="sample">{warning}</p>' if warning else ""
    stale = data["rows"]["causal_slab"]["stale_actions_executed"]
    headline = f"{stale:,}" if stale else "Zero"
    return (PAGE.replace("@banner@", banner).replace("@stale@", headline)
            .replace("@styleHash@", digest(CSS)).replace("@scriptHash@", digest(script))
            .replace("@style@", CSS).replace("@script@", script))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="standalone HTML file")
    parser.add_argument("--sample-fallback", action="store_true", help="use labeled examples if inputs are missing")
    parser.add_argument("--update-doc", action="store_true", help="refresh the measured table in the guide")
    args = parser.parse_args()
    paths = [RUN / "results.json", RUN / "replay_trace.json"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing and (not args.sample_fallback or args.update_doc):
        parser.error("Missing " + ", ".join(missing) + ". Sample data cannot update the guide.")
    if args.out.resolve() in [GUIDE, *paths, Path(__file__).resolve()]:
        parser.error("output would overwrite an input")
    try:
        results, trace = sample() if missing else [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        if args.update_doc and results.get("transport") != "http":
            parser.error("only the live HTTP run can update the guide")
        html = build(results, trace, bool(missing))
        if args.update_doc:
            link = "../benchmarks/swarm_16_agents/README.md" if (RUN / "README.md").is_file() else "#reproduce-the-swarm"
            guide = update_guide(GUIDE.read_text(encoding="utf-8"), scoreboard(results), link)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(html, encoding="utf-8")
        if args.update_doc:
            GUIDE.write_text(guide, encoding="utf-8")
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        parser.error(f"Cannot build swarm showcase: {exc}")
    label = "SAMPLE DATA ONLY" if missing else "Benchmark replay"
    print(f"{label} · {args.out}")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; img-src data:; style-src 'sha256-@styleHash@'; script-src 'sha256-@scriptHash@'">
<link rel="icon" href="data:,">
<title>Swarm &amp; Patterns · Causal Slab</title>
<style>@style@</style>
</head>
<body>
<header><div class="mast">
  <div class="brand"><svg viewBox="0 0 36 36" aria-hidden="true"><path d="M3 10l15-7 15 7-15 7zm0 8 15 7 15-7M3 26l15 7 15-7" fill="none" stroke="currentColor" stroke-width="3" stroke-linejoin="round"/></svg>Causal Slab</div>
  <nav aria-label="Showcases">
    <a href="#top" aria-current="page">Swarm &amp; Patterns</a>
    <a href="#v11">v1.1 WAL &amp; SDKs</a>
    <a href="#v12">v1.2 Replication</a>
    <a href="flight-recorder.html">Flight Recorder</a>
    <a href="workers.html">Two-Worker Cache Replay</a>
  </nav>
  <span class="offline"><i></i>Offline replay</span>
</div></header>
<main id="top">
  <noscript>Enable JavaScript to read this local replay. No network is needed.</noscript>
  <section aria-labelledby="headline">
    @banner@
    <div class="eyebrow">01 &nbsp; / &nbsp; The benchmark</div>
    <h1 id="headline"><span class="number">16</span> Concurrent Agents. <em id="result">@stale@ Stale Actions.</em></h1>
    <p class="lede" id="subtitle"></p>
    <div class="kpis sheet" id="kpis"></div>
    <div class="sheet score">
      <div class="between"><h2>Three ways to handle an edit</h2><span class="note">Shorter bars mean fewer errors or less work.</span></div>
      <table aria-label="Three-baseline comparison">
        <thead><tr><th>Strategy</th><th>Stale actions</th><th>Stale-action rate</th><th>Nodes recomputed</th><th>p50 / p99 · ms</th></tr></thead>
        <tbody id="scores"></tbody>
      </table>
    </div>
    <p class="aside">An action is stale if its inputs changed after it was queued. Skipping every check can make recomputation look free.</p>
  </section>
  <section id="replay" aria-labelledby="replayTitle">
    <div class="eyebrow">02 &nbsp; / &nbsp; The replay</div>
    <h2 class="display" id="replayTitle">What happens when a probe changes?</h2>
    <p class="lede">Step through the same decisions under each policy. Select a subsystem or event to follow its evidence.</p>
    <div class="sheet transport">
      <div class="between">
        <div class="switch" role="group" aria-label="Replay policy" id="modes">
          <button data-mode="causal_slab" aria-pressed="true">Causal Slab</button>
          <button data-mode="naive" aria-pressed="false">Naive Append-Only</button>
          <button data-mode="full_reverify" aria-pressed="false">Full Cache-Bust</button>
        </div>
        <span id="policy"></span>
      </div>
      <div class="controls">
        <button id="play">Play</button><button id="prev">Prev</button><button id="next">Next</button>
        <input type="range" min="1" value="1" step="1" id="timeline" aria-label="Replay step">
        <output for="timeline" id="step"></output>
      </div>
    </div>
    <div class="workspace">
      <div class="left">
        <div class="sheet map">
          <div class="between"><h3>Stale-cone matrix</h3><span class="mono" id="matrixCount">256 nodes</span></div>
          <div class="key">
            <span><i></i>Clean</span><span><i class="stale"></i>Stale cone</span>
            <span><i class="verified"></i>Re-verified</span><span><i class="bust"></i>Full bust</span>
            <span><i class="danger"></i>Stale execution</span>
          </div>
          <div class="axis" aria-hidden="true"><span>Subsystem</span><span>Fact</span><span>Diagnosis</span><span>Readiness</span><span>Action</span></div>
          <div id="matrix"></div>
          <p class="note" id="matrixNote"></p>
        </div>
        <div class="sheet inspector" id="inspector" aria-live="polite" aria-atomic="true">
          <div class="between"><h3 id="focusTitle">Causal path</h3><span id="decision"></span></div>
          <div id="path"></div>
          <p id="reason"></p>
        </div>
        <div class="sheet history">
          <div class="between"><h3>Recent events</h3><span class="note">Newest first</span></div>
          <div id="feed"></div>
        </div>
      </div>
      <div class="sheet workers">
        <div class="between"><h3>Worker lanes</h3><span class="mono">8 Go · 8 Python</span></div>
        <p class="note">Last recorded operation per worker, with its clock tick. A dash means no event yet.</p>
        <div id="lanes"></div>
      </div>
    </div>
    <p class="aside" id="source"></p>
  </section>
  <section id="patterns" aria-labelledby="patternsTitle">
    <div class="eyebrow">03 &nbsp; / &nbsp; Field guide</div>
    <h2 class="display" id="patternsTitle">How to Spot a Causal Slab Problem</h2>
    <p class="lede">Pick the decision you need to protect. Trace it back to the observation that could change your mind.</p>
    <div class="tabs" role="tablist" aria-label="Architecture patterns">
      <button role="tab" id="p0" aria-controls="pattern">01 &nbsp; Agent queues</button>
      <button role="tab" id="p1" aria-controls="pattern">02 &nbsp; Event shields</button>
      <button role="tab" id="p2" aria-controls="pattern">03 &nbsp; Shared swarms</button>
      <button role="tab" id="p3" aria-controls="pattern">04 &nbsp; Release gates</button>
    </div>
    <div id="pattern" class="sheet" role="tabpanel" tabindex="0">
      <h3 class="display" id="patternTitle"></h3>
      <p class="lede" id="problem"></p>
      <div class="diagram">
        <svg class="wide" viewBox="0 0 600 144" role="img" aria-labelledby="architecture">
          <title id="architecture"></title>
          <defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8Z" fill="currentColor"/></marker></defs>
          <g fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#arrow)">
            <path d="M149 47H208"/><path d="M383 47H444"/>
            <path d="M297 79V114H444" stroke-dasharray="5 5"/>
          </g>
          <rect x="1" y="15" width="148" height="64" rx="9" class="changed"/>
          <rect x="211" y="15" width="172" height="64" rx="9" class="sweep"/>
          <rect x="447" y="15" width="152" height="64" rx="9" class="kept"/>
          <rect x="447" y="92" width="152" height="44" rx="9" class="other"/>
          <g text-anchor="middle">
            <text x="75" y="40" class="tag">Fact changed</text><text x="75" y="64" id="fact"></text>
            <text x="297" y="40" class="tag">Bitset sweep</text><text x="297" y="64" id="cone"></text>
            <text x="523" y="40" class="tag">Recheck</text><text x="523" y="64" id="action"></text>
            <text x="523" y="120" id="keep"></text><text x="214" y="120" class="tag">Still valid</text>
          </g>
        </svg>
        <svg class="narrow" viewBox="0 0 320 227" role="img" aria-labelledby="mobileArchitecture">
          <title id="mobileArchitecture"></title>
          <path d="M77 64V82M77 146V164M154 115H174" stroke="currentColor" stroke-width="2" fill="none"/>
          <path d="M72 76h10l-5 6zM72 158h10l-5 6zM168 110v10l6-5z" fill="currentColor"/>
          <rect class="changed" x="1" y="1" width="152" height="63" rx="9"/>
          <rect class="sweep" x="1" y="83" width="152" height="63" rx="9"/>
          <rect class="kept" x="1" y="165" width="152" height="61" rx="9"/>
          <rect class="other" x="175" y="83" width="144" height="63" rx="9"/>
          <g text-anchor="middle">
            <text class="tag" x="77" y="24">Fact changed</text><text id="mFact" x="77" y="47"></text>
            <text class="tag" x="77" y="106">Bitset sweep</text><text id="mCone" x="77" y="129"></text>
            <text class="tag" x="77" y="188">Recheck</text><text id="mAction" x="77" y="211"></text>
            <text class="tag" x="247" y="106">Still valid</text><text id="mKeep" x="247" y="129"></text>
          </g>
        </svg>
        <p id="evidence"></p>
      </div>
      <div id="tradeoffs"></div>
      <p id="skip"></p>
    </div>
    <div class="spotter">
      <h3 class="display">4-Signal Problem Spotter</h3>
      <p class="lede">Select what is true for your system. The recommendation follows the pattern above.</p>
      <div id="signals" role="group" aria-label="Problem signals">
        <button aria-pressed="false">Facts change before the work finishes.</button>
        <button aria-pressed="false">Repeating every check is expensive.</button>
        <button aria-pressed="false">A stale decision has a real cost.</button>
        <button aria-pressed="false">Workers or turns share assumptions.</button>
      </div>
      <div id="fit" role="status"></div>
    </div>
  </section>
  <section id="v11" aria-labelledby="v11Title">
    <div class="eyebrow">04 &nbsp; / &nbsp; v1.1 Crash-Durable WAL &amp; Guarded SDKs</div>
    <h2 class="display" id="v11Title">Survive Hard Kills. <em>Fence Every Restart.</em></h2>
    <p class="lede">With <code>--wal</code> and optional <code>--snapshot</code>, <code>slabd</code> frames mutations in CRC32C barriers, truncates torn tails on startup, and advances <code>boot_gen</code> + <code>instance_id</code> so pre-crash worker observations never overwrite post-restart state.</p>
    <div class="kpis sheet">
      <div>
        <strong>0</strong>
        <span>Stale commits accepted</span>
        <small>534 stale rejected (40 boot-fenced) across 3,200 decisions</small>
      </div>
      <div>
        <strong>4.27 ms</strong>
        <span>Worst WAL recovery</span>
        <small>5× SIGKILL + 1–37 B torn tails &amp; 3 atomic compactions (3.80 ms always)</small>
      </div>
      <div>
        <strong>123 µs</strong>
        <span>Go SDK stale rejection</span>
        <small>122.6 µs pipe / 112.9 µs live-TCP round trip · 14 / 16 CI jobs reused</small>
      </div>
      <div>
        <strong>3,317 / 0</strong>
        <span>Acked mutations / lost acks</span>
        <small>4 Go + 4 Python workers · independent CRC32C WAL witness</small>
      </div>
    </div>
    <div class="quickstarts">
      <div class="sheet codecard">
        <div class="between"><h3>Python SDK · <code>causal_slab.Client</code></h3><span class="badge py">stdlib only</span></div>
        <p class="note">Starts a private <code>slabd --stdio</code> process (or pass a daemon URL for shared TCP) and rejects a late <code>PASS</code> after <code>limit</code> changes.</p>
        <pre class="codeblock"><code>from causal_slab import Client, StaleObservation

with Client.start("./slabd") as c:
    c.register("limit")
    c.register("test", "limit")

    old = c.observe("test")
    c.invalidate("limit")
    now = c.observe("test")
    c.commit_if_fresh(now, "FAIL")

    try:
        c.commit_if_fresh(old, "PASS")
    except StaleObservation:
        print("Blocked stale PASS")

    print(c.observe("test").value)  # FAIL</code></pre>
      </div>
      <div class="sheet codecard">
        <div class="between"><h3>Go SDK · <code>sdk/go/causalslab</code></h3><span class="badge">stdlib only</span></div>
        <p class="note">Zero external modules. Reads reconnect on transport loss; writes never resend and return <code>ErrUnknownOutcome</code> if a reply drops.</p>
        <pre class="codeblock"><code>ctx := context.Background()
c, err := slab.Start(ctx, "../../slabd")
check(err)
defer c.Close()
_, _ = c.Register(ctx, "limit")
_, _ = c.Register(ctx, "test", "limit")

old, _ := c.Observe(ctx, "test")
_, _ = c.Invalidate(ctx, "limit")
now, _ := c.Observe(ctx, "test")
_, _ = c.CommitIfFresh(ctx, now, "FAIL")

if _, err = c.CommitIfFresh(ctx, old, "PASS"); errors.Is(err, slab.ErrStale) {
    fmt.Println("Blocked stale PASS")
}
res, _ := c.Observe(ctx, "test")
fmt.Println(res.Value) // FAIL</code></pre>
      </div>
    </div>
    <p class="aside">Reproduce locally: <code>(cd sdk/go &amp;&amp; CGO_ENABLED=0 go build -o ../../slabd ./cmd/slabd)</code> · <code>python3 -B scripts/check_quickstarts.py</code> · <code>python3 -B benchmarks/crash_torture_swarm.py</code>.</p>
  </section>
  <section id="v12" aria-labelledby="v12Title">
    <div class="eyebrow">05 &nbsp; / &nbsp; v1.2 Streaming WAL Replication &amp; Live-TCP Failover</div>
    <h2 class="display" id="v12Title">Stream Every Barrier. <em>Fence Every Zombie Primary.</em></h2>
    <p class="lede">Primary-to-standby <code>CSW1</code> WAL streaming ships group-aligned CRC32C barriers and compacted base checkpoints over HTTP or pipes. Explicit promotion reserves <code>leader_term + 1</code> in a shared durable witness and syncs a <code>TERM_PROMOTE</code> barrier so restarted primaries fail closed into standby while Go and Python multi-endpoint sessions enforce monotonic <code>(history_id, leader_term, applied_lsn)</code> watermarks.</p>
    <div class="kpis sheet">
      <div>
        <strong>0 / 56</strong>
        <span>Stale or zombie writes</span>
        <small>32 held pins + 12 stale controls + 12 zombie primaries rejected across 5 terms</small>
      </div>
      <div>
        <strong>3,200 / 3,200</strong>
        <span>Live-TCP sync commits</span>
        <small>0 lost commits across 4× SIGKILL failovers (terms 1→5) &amp; 10 disk CRC32C audits</small>
      </div>
      <div>
        <strong>12,872 / 0</strong>
        <span>Monotonic watermarks</span>
        <small>0 (leader_term, applied_lsn) regressions across 4 Go + 4 Python live-TCP workers</small>
      </div>
      <div>
        <strong>100% (6 / 9)</strong>
        <span>Untouched DAG cache reuse</span>
        <small>6-worker live-TCP edit + primary kill (52.9 ms failover) · only dirty B→GBDT→verdict rebuilt</small>
      </div>
    </div>
    <div class="quickstarts">
      <div class="sheet codecard">
        <div class="between"><h3>Python Multi-Endpoint · <code>Client([a, b])</code></h3><span class="badge py">monotone session</span></div>
        <p class="note">Pins <code>history_id</code> and monotonic <code>(leader_term, applied_lsn)</code> across failovers; late pre-promotion pins fail closed and ambiguous writes never replay.</p>
        <pre class="codeblock"><code>from causal_slab import Client, StaleObservation

# Pass configured primary + standby roots from sys.argv[1:]
with Client(endpoints) as c:
    c.register("source")
    c.register("build", "source")
    c.commit_if_fresh(c.observe("build"), "FAIL")
    old_pin = c.observe("build")

    # After primary SIGKILL + Client(endpoints[1]).promote(2):
    try:
        c.commit_if_fresh(old_pin, "PASS")
    except StaleObservation:
        print("Fenced pre-failover pin")

    now = c.observe("build")
    assert (now.leader_term, now.value) == (2, "FAIL")</code></pre>
      </div>
      <div class="sheet codecard">
        <div class="between"><h3>Go Multi-Endpoint · <code>slab.NewMultiClient</code></h3><span class="badge">stdlib only</span></div>
        <p class="note">Probes candidate authority before mutating, never follows untrusted redirect hints, and blocks shorter logs even at a higher term.</p>
        <pre class="codeblock"><code>ctx := context.Background()
// Pass configured primary + standby roots from os.Args[1:]
c, err := slab.NewMultiClient(endpoints, nil)
check(err)
defer c.Close()

_, _ = c.Register(ctx, "source")
_, _ = c.Register(ctx, "build", "source")
pin, _ := c.Observe(ctx, "build")
_, _ = c.CommitIfFresh(ctx, pin, "FAIL")
oldPin, _ := c.Observe(ctx, "build")

// After primary kill + direct standby Promote(ctx, 2):
if _, err = c.CommitIfFresh(ctx, oldPin, "PASS"); errors.Is(err, slab.ErrStale) {
    fmt.Println("Fenced pre-failover pin")
}</code></pre>
      </div>
    </div>
    <p class="aside">Reproduce live-TCP failover &amp; DAG reuse: <code>python3 -B benchmarks/failover_chaos_swarm.py --tcp --rounds 5 --race</code> · <code>python3 -B benchmarks/failover_chaos_swarm.py --tcp --race</code> · <code>python3 -B examples/python/distributed_experiment_dag/main.py --tcp --race</code>.</p>
  </section>
  <footer><span>Causal Slab v1.2 · Swarm, WAL, Replication &amp; Patterns</span><a href="#top">Back to top ↑</a></footer>
</main>
<script>@script@</script>
</body>
</html>
"""

CSS = r""":root {
  color-scheme: light;
  --paper: #FAF8F4; --sheet: #fffefa; --ink: #242e2b; --muted: #5e6964; --line: #dcdad1;
  --pine: #116254; --mint: #e5f2ec; --rust: #a93f21; --peach: #fff0e8; --red: #a3193e;
  --mono: ui-monospace, "SFMono-Regular", Consolas, monospace;
  font: 16px/1.48 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink); background: var(--paper); font-variant-numeric: tabular-nums;
  -webkit-text-size-adjust: 100%;
}
* {box-sizing: border-box}
body, h1, h2, h3, p {margin: 0}
main, .mast {width: min(92%, 1240px); margin: 0 auto}
header {border-bottom: 1px solid var(--line)}
a {color: var(--pine); text-underline-offset: 4px; display: inline-flex; align-items: center}
button, input, a {min-width: 44px; min-height: 44px; font: inherit; touch-action: manipulation; cursor: pointer}
button {color: var(--ink); background: var(--sheet); border: 1px solid var(--line); border-radius: 9px; padding: 8px 14px; font-size: 14px; font-weight: 550}
button:disabled {opacity: .5; cursor: default}
button:enabled:hover, nav a:hover {border-color: var(--pine); background: var(--mint); color: var(--pine)}
:focus-visible {outline: 3px solid var(--rust); outline-offset: 2px; position: relative; z-index: 1}
.mast, .brand, nav, .offline, .between, .key, .key span, .controls, .switch, #path, footer {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap
}
.mast {min-height: 72px; gap: 24px}
.brand {font-weight: 700; font-size: 18px; letter-spacing: -.03em}
.brand svg {width: 29px; color: var(--pine)}
nav {gap: 4px}
nav a {font-size: 14px; font-weight: 540; color: var(--muted); text-decoration: none; padding: 7px 14px; border-radius: 24px}
nav a[aria-current] {color: var(--pine); background: var(--mint)}
.offline, .eyebrow, .mono, .pill, output, .badge, .tick, .worker, .laneOp, #path, .metrics, .number,
td, #fit span, .feedTime, #evidence, .axis, .kpis strong, .alert {font-family: var(--mono)}
.offline {margin-left: auto; font-size: 12px; color: var(--pine)}
.offline i {width: 8px; height: 8px; border-radius: 50%; background: var(--pine); box-shadow: 0 0 0 4px #19725a17}
section {padding: 38px 0 42px; border-bottom: 1px solid var(--line)}
.eyebrow {font-size: 12px; color: var(--pine); text-transform: uppercase; letter-spacing: .12em; margin-bottom: 10px}
h1, .display {font: 500 clamp(38px, 4.4vw, 60px)/1.1 Georgia, serif; letter-spacing: -.047em; text-wrap: balance}
em {font-style: normal; color: var(--pine)}
em.bad {color: var(--red)}
h2.display {font-size: clamp(33px, 3.5vw, 46px)}
h3.display {font-size: clamp(28px, 3vw, 36px)}
.lede {font-size: 17px; color: var(--muted); margin: 11px 0 24px; max-width: 75ch}
h2, h3 {font-size: 19px; font-weight: 640; letter-spacing: -.025em; line-height: 1.3}
.note, .aside, .kpis small, .mono {font-size: 13px; color: var(--muted)}
.aside {margin-top: 12px}
.sheet {background: var(--sheet); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 3px 7px #232f2604; padding: 21px; min-width: 0}
.between, footer {justify-content: space-between}
.alert {color: var(--rust); background: var(--peach); border: 1px solid #deb09d; border-radius: 9px; font-size: 14px; padding: 12px 16px; margin: -12px 0 22px}
.kpis {display: grid; grid-template-columns: 1fr 1.15fr 1.25fr 1fr; padding: 20px 0; margin-bottom: 14px}
.kpis div {padding: 0 21px; display: grid; gap: 4px; align-content: start}
.kpis div + div {border-left: 1px solid var(--line)}
.kpis strong {font-weight: 530; color: var(--pine); font-size: clamp(24px, 2.12vw, 32px); letter-spacing: -.06em; white-space: nowrap}
.kpis span {font-weight: 620; font-size: 15px}
.score {padding-bottom: 10px}
table {border-collapse: collapse; width: 100%; margin-top: 12px; text-align: left; font-size: 14px}
th, td {padding: 12px 10px; border-top: 1px solid var(--line)}
thead th {color: var(--muted); font-size: 13px; font-weight: 500; border-top: 0; padding-top: 4px}
th:first-child {padding-left: 0}
tbody th {font-weight: 600}
tr > :last-child {text-align: right}
tbody tr:last-child {color: var(--pine)}
.meter {display: grid; grid-template-columns: minmax(44px, 1fr) 9ch; align-items: center; gap: 10px; text-align: right}
progress {width: 100%; height: 9px; border: 0; border-radius: 5px; background: #eeece4; accent-color: var(--pine); appearance: none; -webkit-appearance: none}
progress::-webkit-progress-bar {background: #eeece4; border-radius: 5px}
progress::-webkit-progress-value {background: var(--pine); border-radius: 5px}
progress::-moz-progress-bar {background: var(--pine); border-radius: 5px}
.rate progress::-webkit-progress-value {background: var(--rust)}
.rate progress::-moz-progress-bar {background: var(--rust)}
.transport {margin: 20px 0 14px}
.switch, .tabs {gap: 6px}
.switch button, .tabs button {border-radius: 24px}
.switch [aria-pressed=true], .tabs [aria-selected=true], #play {background: var(--pine); color: white; border-color: var(--pine)}
#policy {font-size: 14px; color: var(--muted)}
.controls {margin-top: 15px; gap: 8px}
#play {min-width: 83px}
#play:hover {background: #094d40}
input[type=range] {flex: 1; width: 100%; margin: 0 8px; accent-color: var(--pine)}
output {min-width: 14ch; text-align: right; font-size: 14px}
.workspace {display: grid; grid-template-columns: minmax(0, 1.24fr) minmax(435px, 1fr); gap: 14px; align-items: start}
.left {min-width: 0; display: grid; gap: 14px}
.key {margin: 13px 0 16px; gap: 6px 13px; font-size: 12px; color: var(--muted)}
.key span {gap: 5px}
.key i, .cells i {display: block; background: #b8d9ca; border: 1px solid #8ebdaf; width: 100%; aspect-ratio: 1; border-radius: 3px; max-height: 19px}
.key i {width: 12px}
i.stale {background: #efae90; border-color: var(--rust)}
i.verified {border: 2px solid var(--pine); border-radius: 50%; background: var(--mint)}
i.bust {background: repeating-linear-gradient(135deg,#d3cbb9,#d3cbb9 2px,#faf8f4 2px,#faf8f4 4px); border-color: #786e5d}
i.danger {background: var(--red); border-color: var(--red); border-radius: 50%}
.axis, .subsystem {display: grid; grid-template-columns: 88px repeat(4,minmax(0,1fr)); align-items: center; gap: 8px; padding: 0 8px}
.axis {font-size: 11px; color: var(--muted); text-align: center; margin-bottom: 5px}
.axis span:first-child {text-align: left}
.subsystem {width: 100%; text-align: left; border: 1px solid transparent; background: transparent; font-size: 13px; overflow-wrap: anywhere}
.subsystem[aria-pressed=true], .event[aria-pressed=true] {background: var(--mint); color: var(--pine); border-color: #9cc6b7}
.cells {display: grid; grid-template-columns: repeat(8,minmax(0,1fr)); gap: 3px}
.map .note {margin-top: 12px}
.inspector {border-left: 4px solid var(--pine)}
#path {gap: 7px; font-size: 13px; margin: 14px 0; color: var(--muted); overflow-wrap: anywhere}
#path span {background: var(--mint); border: 1px solid #badbd0; padding: 6px 8px; border-radius: 6px; color: var(--pine)}
#path span.target {background: var(--peach); border-color: #ebc2ac; color: var(--rust)}
#reason, #skip {font-size: 15px; line-height: 1.55}
#lanes, #feed {margin-top: 14px; display: grid; gap: 2px}
.workers .note {margin-top: 7px}
.lane, .event {display: grid; gap: 7px; align-items: center; text-align: left; width: 100%; padding: 8px 5px; border: 1px solid transparent; border-top-color: var(--line); border-radius: 0}
.lane {grid-template-columns: 34px 55px minmax(0,1fr) auto; min-height: 57px}
.lane.current {background: var(--mint); border-radius: 7px; border-color: #a9cdbf}
.worker {font-size: 14px; font-weight: 600}
.badge {color: #275548; background: #edf3ec; font-size: 12px; border-radius: 5px; padding: 4px 5px; text-align: center}
.badge.py {background: #f1eae0; color: #685137}
.laneOp, .tick, .feedTime {font-size: 12px; overflow-wrap: anywhere}
.tick {display: block; color: var(--muted)}
.pill {font-size: 12px; background: var(--mint); color: var(--pine); font-weight: 600; line-height: 1.35; padding: 5px 7px; border-radius: 6px; max-width: 17ch; overflow-wrap: anywhere; text-align: center; justify-self: end}
.pill.stop {background: var(--peach); color: var(--rust)}
.pill.bad {background: var(--red); color: white}
.pill.gray {background: #efebe2; color: #524f49}
.event {grid-template-columns: 68px minmax(0,1fr) auto; border-radius: 6px; padding: 10px 8px; overflow-wrap: anywhere}
.feedTime {color: var(--muted)}
.tabs, #signals {display: grid; grid-template-columns: repeat(4,minmax(0,1fr))}
#pattern {padding: clamp(18px,3vw,34px); margin: 14px 0 36px}
.diagram {display: grid; grid-template-columns: 1.65fr 1fr; align-items: center; gap: 25px; border-block: 1px solid var(--line); padding: 20px 0}
.diagram svg {width: 100%; color: var(--pine); display: block}
.diagram rect {stroke-width: 1.25}
.changed {fill: var(--peach); stroke: var(--rust)}
.sweep {fill: var(--mint); stroke: var(--pine)}
.kept {fill: var(--pine); stroke: var(--pine)}
.other {fill: var(--paper); stroke: var(--line)}
.diagram text {font-size: 17px; font-weight: 550; fill: var(--ink)}
.diagram .tag {font-size: 15px; font-weight: 400}
.diagram text:nth-child(5), #action, #mAction {fill: white}
.diagram .narrow {display: none}
#evidence {font-size: 16px; color: var(--pine); line-height: 1.6; background: var(--mint); padding: 18px; border-radius: 10px}
#tradeoffs {display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 26px; margin: 24px 0}
#tradeoffs strong {display: block; margin-bottom: 6px; color: var(--ink)}
#tradeoffs p {color: var(--muted)}
#tradeoffs p:last-child strong {color: var(--pine)}
#skip {border-top: 1px solid var(--line); padding-top: 17px}
#signals {gap: 10px}
#signals button {text-align: left; padding: 18px; font-size: 16px; min-height: 102px; display: flex; gap: 12px; align-items: center}
#signals button::before {content: ""; display: grid; place-items: center; flex: none; width: 22px; height: 22px; border: 1px solid #888f89; border-radius: 6px}
#signals button[aria-pressed=true] {color: var(--pine); border-color: var(--pine); background: var(--mint)}
#signals button[aria-pressed=true]::before {content: "✓"; color: white; background: var(--pine); border-color: var(--pine)}
#fit {margin-top: 15px; padding: 19px; background: var(--ink); color: white; border-radius: 11px; font-size: 18px}
#fit span {margin-right: 14px; color: #b8ddcf; font-size: 15px}
code {font-family: var(--mono); font-size: .92em}
.quickstarts {display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 14px; margin-top: 14px}
.codecard {display: grid; gap: 10px; align-content: start}
.codeblock {margin: 0; padding: 14px; background: var(--paper); border: 1px solid var(--line); border-radius: 10px; font: 13px/1.5 var(--mono); color: var(--ink); overflow-x: auto; max-width: 100%; -webkit-overflow-scrolling: touch}
.aside code {background: var(--sheet); border: 1px solid var(--line); border-radius: 5px; padding: 2px 6px; overflow-wrap: anywhere}
footer {min-height: 92px; font-size: 14px; color: var(--muted)}
@media(max-width: 1100px) {
  .workspace {grid-template-columns: minmax(0,1fr)}
  #lanes {grid-template-columns: repeat(2,minmax(0,1fr)); column-gap: 16px}
  .kpis {grid-template-columns: repeat(2,minmax(0,1fr)); gap: 18px 0}
  .kpis div:nth-child(3) {border: 0}
  .meter {grid-template-columns: 1fr; gap: 4px; text-align: left}
  .tabs, #signals {grid-template-columns: repeat(2,minmax(0,1fr))}
  .diagram {grid-template-columns: 1fr}
  .diagram svg {max-width: 680px; margin: auto}
}
@media(max-width: 940px) {
  .mast {gap: 8px; padding: 14px 0 10px}
  nav {order: 3; width: 100%}
  #lanes, .quickstarts {grid-template-columns: minmax(0,1fr)}
  #tradeoffs {grid-template-columns: 1fr; gap: 15px}
}
@media(max-width: 760px) {
  section {padding: 28px 0}
  .sheet {padding: 16px}
  .score table, .score tbody, .score tr, .score td, .score th {display: block}
  thead {position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%)}
  tbody tr {border-top: 1px solid var(--line); padding: 10px 0}
  tbody th, td {border: 0; padding: 5px 0; text-align: left}
  tbody th {font-size: 16px}
  tbody td {display: grid !important; grid-template-columns: 44% minmax(0,1fr); gap: 10px; text-align: right}
  td::before {content: attr(data-label); font: 14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color: var(--muted); text-align: left}
  .meter {grid-template-columns: 1fr 9ch; text-align: right}
  .switch {width: 100%; display: grid; grid-template-columns: repeat(3,minmax(0,1fr))}
  .switch button, .tabs button {padding: 7px; border-radius: 10px}
  .controls {gap: 6px}
  .controls button {padding: 8px 11px}
  input[type=range] {order: 5; flex: auto; margin: 0}
  output {min-width: 0; margin-left: auto; font-size: 13px}
  .axis {display: none}
  .subsystem {grid-template-columns: 78px repeat(2,minmax(0,1fr)); gap: 4px 10px; padding: 7px 4px; min-height: 50px}
  .subsystem strong {grid-row: span 2}
  .cells i {max-height: 16px}
  .diagram {gap: 12px}
  .diagram .tag {font-size: 14px}
  .diagram text {font-size: 16px}
  .diagram .wide {display: none}
  .diagram .narrow {display: block; max-width: 365px}
}
@media(max-width: 600px) {
  h1 em {display: block}
  .lede {font-size: 16px; margin-bottom: 18px}
  nav {display: grid; grid-template-columns: 1fr 1fr; gap: 2px}
  nav a {justify-content: center; padding: 6px 4px; border: 1px solid var(--line); font-size: 14px}
  nav a:last-child:nth-child(odd) {grid-column: 1/-1}
  .kpis, #signals, .tabs {grid-template-columns: minmax(0,1fr); gap: 8px}
  .kpis div {padding: 4px 0; gap: 0}
  .kpis div + div, .kpis div:nth-child(3) {border-left: 0; border-top: 1px solid var(--line); padding-top: 12px}
  .kpis strong {font-size: 28px}
  #signals button {min-height: 65px; padding: 13px}
  #fit span {display: block; margin: 0 0 6px}
  .lane {grid-template-columns: 36px 56px minmax(0,1fr); gap: 4px 8px; padding: 8px}
  .lane .pill {grid-column: 3; justify-self: start; max-width: none}
  .event {grid-template-columns: 1fr auto; gap: 4px 8px}
  .event .feedTime {grid-column: 1}
  .event .pill {grid-column: 2; grid-row: 1/3}
  .event .laneOp {grid-column: 1; grid-row: 2}
  #evidence {font-size: 14px; padding: 14px}
  footer {padding: 16px 0}
}
@media(max-width: 385px) {
  .offline {font-size: 11px}
  .switch {grid-template-columns: 1fr}
  .controls output {width: 100%; text-align: left}
  .meter {grid-template-columns: 1fr}
  .event .pill {max-width: 12ch}
  .subsystem {grid-template-columns: 70px repeat(2,minmax(0,1fr))}
}
"""

JS = r"""
'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const fmt = x => x.toLocaleString('en-US');
const pad = (x, n=2) => String(x).padStart(n,'0');
const workerName = w => 'W' + pad(w);
const serviceName = e => names[e.service] ?? 'Fix ledger';
const put = (id, text) => { $(id).textContent = text; };
function el(tag, content='', cls='') {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.textContent = content;
  return node;
}
const {rows, events, names, labels} = run;
const slab = rows.causal_slab;
const saved = slab.saved.toFixed(1) + '%';
const timing = r => r.latency_p50_ms.toFixed(2) + ' / ' + r.latency_p99_ms.toFixed(2);
const policyNames = {
  causal_slab: 'Recheck only stale inputs needed by the action.',
  full_reverify: 'Recheck all 192 claims and actions after a change.',
  naive: 'Append the update and keep the original queue.'
};

function score() {
  if (slab.stale_actions_executed) {
    $('result').classList.add('bad');
  }
  const number = x => el('span',fmt(x),'number');
  $('subtitle').replaceChildren(run.sample ? 'In this sample, ' : run.smoke ? 'In this smoke test, ' : 'In this benchmark, ',
    number(8),' Go and ',number(8),' Python processes share updates through slabd and check queued actions across ',
    number(256),' nodes during ',number(slab.total_ops),' operations.');
  const stats = [
    [fmt(slab.stale_actions_executed), 'Stale actions executed', 'vs ' + fmt(rows.naive.stale_actions_executed) + ' with naive sharing'],
    [saved, 'Redundant recomputation saved', 'vs full cache-bust'],
    [timing(slab).replace(' / ', ' ms / ') + ' ms', 'slabd latency · p50 / p99', 'Median and 99th percentile'],
    [slab.rss_mb == null ? 'Unavailable' : fmt(Math.round(slab.rss_mb)) + ' MB', 'Peak total RSS', '16 workers + slabd · MiB converted to MB']
  ];
  for (const [value,label,note] of stats) {
    const card = el('div');
    card.append(el('strong',value), el('span',label), el('small',note));
    $('kpis').append(card);
  }
  for (const [key,r] of Object.entries(rows)) {
    const tr = el('tr');
    const th = el('th',labels[key]);
    th.scope = 'row';
    tr.append(th);
    function cell(label,text,metric) {
      const td = el('td');
      td.dataset.label = label;
      if (!metric) td.textContent = text;
      else {
        const box = el('div','','meter' + (metric === 'stale_action_rate_pct' ? ' rate' : ''));
        const bar = el('progress');
        bar.setAttribute('aria-label',label + ' · ' + labels[key]);
        bar.max = Math.max(1,...Object.values(rows).map(row => row[metric]));
        bar.value = r[metric];
        box.append(bar,el('span',text));
        td.append(box);
      }
      tr.append(td);
    }
    cell('Stale actions',fmt(r.stale_actions_executed));
    cell('Stale-action rate',r.stale_action_rate_pct.toFixed(2) + '%','stale_action_rate_pct');
    cell('Nodes recomputed',fmt(r.nodes_recomputed),'nodes_recomputed');
    cell('p50 / p99 · ms',timing(r));
    $('scores').append(tr);
  }
  put('source',run.sample ? 'Illustrative replay · Run the benchmark to replace these steps.' :
    'Source · results.json covers the whole run. replay_trace.json contains the selected steps shown here.');
}

let mode = 'causal_slab', step = 0, playing = null, selected = 0;
const isBust = d => mode === 'full_reverify' && d.count === 192;
const isDanger = d => d.outcome === 'STALE EXECUTED!';
function pill(d) {
  const label = d.outcome;
  const tone = isDanger(d) ? 'bad' : isBust(d) ? 'gray' :
    /BLOCK|SKIP|RULED|RETRY|RETRIED/.test(label) ? 'stop' : '';
  return el('span',label,'pill ' + tone);
}
function explain(e,d) {
  if (isDanger(d)) return 'A fact changed after this action was queued. The worker kept its old approval and executed it. Causal Slab checks the pinned revisions before dispatch.';
  if (d.outcome === 'FULL BUST') return 'The worker drops its cached decisions and rechecks every claim and action. Unrelated services pay the same cost as the affected service.';
  if (d.outcome === 'RULED OUT SKIPPED') return 'A failure is already on file for this fix. The worker skips the retry.' +
    (isBust(d) ? ' Refreshing its snapshot also triggered a full recheck.' : '');
  if (d.outcome === 'RETRIED') return 'The append-only queue tries the same failed fix again. A shared rejection record would let the next worker skip it.';
  if (d.outcome === 'BLOCKED STALE') return 'The queued action relied on an older observation. The worker held it, rechecked the affected prerequisites and pinned the action to the new revisions.';
  if (e.op === 'probe_update' && mode === 'full_reverify') return 'Peach marks the dependent nodes. When a worker next reads the updated facts, it will recheck every claim and action, including those outside this set.';
  if (e.op === 'probe_update') return mode === 'naive' ?
    'The worker appends the new observation. Dependent tickets stay in the queue with their earlier approvals.' :
    'The new observation invalidates the claims reachable along these arrows. Independent work keeps its original evidence.';
  if (e.op === 'derive_claim') return 'The worker records which revisions support this claim. A later edit to one of them can put the claim back on the checklist.';
  if (e.op === 'rule_out') return 'The worker records why a fix failed so that another worker can skip it.';
  return mode === 'naive' ? 'The queue proceeds without checking for changed inputs.' :
    'The recorded action can proceed. A later change to a fact on this path would require another check.';
}
function drawPath(path,target) {
  $('path').replaceChildren();
  for (const [n,id] of path.entries()) {
    if (n) $('path').append(' → ');
    $('path').append(el('span',id,id === target ? 'target' : ''));
  }
}
function inspect(i) {
  selected = i;
  const e = events[i], d = e.modes[mode];
  put('focusTitle',serviceName(e) + ' · ' + workerName(e.worker) + ' · step ' + (i+1));
  $('decision').replaceChildren(pill(d));
  drawPath(e.path,e.target);
  const note = e.path.length > 1 ? ' The diagram shows one path through the selected node. ' : ' ';
  $('reason').replaceChildren(explain(e,d) + note,el('strong',fmt(d.count),'mono'),' nodes recomputed at this step.');
  all('.event').forEach(b => b.setAttribute('aria-pressed',Number(b.dataset.index) === i));
  all('.subsystem').forEach(b => b.setAttribute('aria-pressed',Number(b.dataset.service) === e.service));
}

// Cells stay in the DOM so keyboard focus survives a policy or time change.
const cells = new Map(), groups = [];
function matrix() {
  names.forEach((name,s) => {
    const row = el('button','','subsystem');
    row.dataset.service = s;
    row.append(el('strong',name));
    for (let offset=0; offset<32; offset+=8) {
      const block = el('span','','cells');
      for (let n=0; n<8; n++) {
        const id = run.groups[s].ids[offset+n];
        const cell = el('i');
        cell.setAttribute('aria-hidden','true');
        cells.set(id,{cell,service:s});
        block.append(cell);
      }
      row.append(block);
    }
    row.onclick = () => {
      stop();
      let i = step;
      while (i >= 0 && events[i].service !== s) i--;
      if (i < 0) i = events.findIndex(e => e.service === s);
      if (i >= 0) seek(i);
      else {
        put('focusTitle',name);
        $('decision').replaceChildren();
        drawPath(run.groups[s].path);
        groups.forEach((b,j) => b.setAttribute('aria-pressed',j===s));
        all('.event').forEach(b => b.setAttribute('aria-pressed',false));
        put('reason','This path comes from the graph. No event for this subsystem appears in the recorded steps.');
      }
    };
    groups.push(row);
    $('matrix').append(row);
  });
}
function paint(e) {
  const d = e.modes[mode];
  const dirty = new Set(d.cone), verified = new Set(d.checked);
  let count = 0;
  const activity = names.map(() => 0);
  for (const [id,{cell,service}] of cells) {
    let state = '';
    if (dirty.has(id)) state = 'stale';
    if (mode === 'causal_slab' && verified.has(id)) state = 'verified';
    if (isBust(d) && !id.startsWith('fact:')) state = 'bust';
    if (isDanger(d) && id === e.target) state = 'danger';
    if (state) {
      count++;
      activity[service]++;
    }
    cell.className = state;
    cell.title = id + ' · ' + (state || 'clean');
  }
  groups.forEach((b,i) => b.setAttribute('aria-label',names[i] + ', ' + activity[i] + ' highlighted nodes. Inspect nearest event.'));
  put('matrixCount',count + ' / 256 highlighted');
  put('matrixNote', 'Rows group facts, diagnoses, readiness claims and actions in eights. ' +
    (d.count > d.checked.length && mode === 'causal_slab' ?
      'Only the rechecked target is known. The trace counts additional checks without naming them.' :
      'Choose a row to jump to its latest event or first appearance.'));
}
function lanes() {
  const latest = new Map();
  for (let i=step; i>=0 && latest.size<16; i--) {
    const e = events[i];
    if (!latest.has(e.worker)) latest.set(e.worker,e);
  }
  $('lanes').replaceChildren();
  for (let w=1; w<=16; w++) {
    const e = latest.get(w);
    const lane = el('div','','lane' + (w===events[step].worker ? ' current' : ''));
    const op = el('span',e ? e.op : 'Waiting','laneOp');
    op.append(el('span',e && e.modes[mode].clock != null ? 'tick ' + e.modes[mode].clock : '—','tick'));
    lane.append(el('span',workerName(w),'worker'),el('span',w<=8 ? 'Go' : 'Python',w<=8 ? 'badge' : 'badge py'),
                op,e ? pill(e.modes[mode]) : el('span','—','tick'));
    $('lanes').append(lane);
  }
}
function feed() {
  $('feed').replaceChildren();
  for (let i=step; i>=Math.max(step-4,0); i--) {
    const e = events[i], b = el('button','','event');
    b.dataset.index = i;
    b.append(el('span','#'+pad(i+1)+' '+workerName(e.worker),'feedTime'),
             el('span',serviceName(e)+' · '+e.op,'laneOp'),pill(e.modes[mode]));
    b.onclick = () => {stop();inspect(i);};
    $('feed').append(b);
  }
}
function seek(i,focus=i) {
  step = Math.min(events.length-1,Math.max(i,0));
  $('timeline').value = step+1;
  put('step','Step ' + (step+1) + ' / ' + events.length);
  $('prev').disabled = step === 0;
  $('next').disabled = step === events.length-1;
  if ($('next').disabled) stop();
  put('policy',policyNames[mode]);
  paint(events[step]);
  lanes();
  feed();
  inspect(Math.min(step,Math.max(0,focus)));
}
function stop() {
  clearInterval(playing);
  playing = null;
  put('play','Play');
}
$('timeline').max = events.length;
$('play').disabled = events.length < 2;
$('timeline').oninput = ev => {stop(); seek(Number(ev.target.value)-1);};
$('prev').onclick = () => {stop();seek(step-1);};
$('next').onclick = () => {stop();seek(step+1);};
$('play').onclick = () => {
  if (playing) return stop();
  if (events.length < 2) return;
  if (step === events.length-1) seek(0);
  playing = setInterval(() => seek(step+1),1150);
  put('play','Pause');
};
document.addEventListener('visibilitychange',() => {if (document.hidden) stop();});
all('[data-mode]').forEach(button => button.onclick = () => {
  stop();
  mode = button.dataset.mode;
  all('[data-mode]').forEach(b => b.setAttribute('aria-pressed',b === button));
  seek(step,selected);
});

const patterns = [
  {
    title:'Multi-Step AI Agents & Tool Queues',
    problem:'An agent queues an upload. Someone changes the writer before the tool runs.',
    flow:['Writer edit','Safe to save?','Upload','Retry test'],
    trade:['Keep the old plan and risk uploading a partial file.',
           'Rewrite the prompt and lose reuse past the first changed token.',
           'Append SUPERSEDES, fence the upload and consult RuledOut before retrying a failed patch.'],
    evidence:'94.18% prefix reuse over 100 simulated turns · 0 repeated dead ends in the handoff · 78.4 ns for a separate 17-node C11 sweep.',
    skip:'For a one-turn request with no queued action, send the current file.'
  },
  {
    title:'Low-Latency Market / Event Shields',
    problem:'A price feed moves while two quotes are still open. Only one of them uses that feed.',
    flow:['Feed tick','Linked quotes','Cancel A','Quote B'],
    trade:['Leave a stale quote open long enough to fill.',
           'Pull every quote and surrender queue position on unaffected orders.',
           'Sweep the packed driver graph, fence affected IDs and wait for cancellation acknowledgments.'],
    evidence:'Maker Shield replay · 42–83 ns per C11 sweep · 400 quotes canceled · 185 adverse stale fills prevented in replay. Network time is separate.',
    skip:'If the same feed invalidates every order, a single cancellation group is simpler.'
  },
  {
    title:'Multi-Agent Swarms & Shared Blackboards',
    problem:'One worker discovers a failed probe. Another still has a rollout queued against the earlier result.',
    flow:['Probe edit','Stale claims','Rollout','Search'],
    trade:['Append the failure and let old tickets execute.',
           'Recheck the full graph on every change, including unrelated services.',
           'Pass the slabd clock as min_clock, follow changed pins locally and skip a fix another worker ruled out.'],
    evidence:(run.sample ? 'Sample only · ' : run.smoke ? 'Smoke test · ' : '16-worker run · ') + fmt(slab.stale_actions_executed) +
      ' stale actions vs ' + fmt(rows.naive.stale_actions_executed) + ' naive · ' + saved +
      ' fewer nodes recomputed vs full · ' + timing(slab) + ' ms p50 / p99.',
    skip:'For a single owner passing along one decision, write a short HANDOFF.md.'
  },
  {
    title:'Incremental Build, Verification & Release Readiness Graphs',
    problem:'A library changes after sign-off. Which approval still covers the build you want to release?',
    flow:['Library edit','Affected tests','Approval','Docs check'],
    trade:['Ship with a green result earned against an older revision.',
           'Run every suite and ask every reviewer to sign off again.',
           'Use Autograph to find affected tests, then check the build, result and approval in order.'],
    evidence:'9.3 µs for a reported C11 launch-gate sweep across 39 dependencies. The test runs themselves are separate.',
    skip:'If every change touches every gate, run the complete checklist.'
  }
];
let pattern = 0;
const tabs = all('[role=tab]'), toggles = all('#signals button');
function recommend() {
  const n = toggles.filter(b => b.getAttribute('aria-pressed') === 'true').length;
  const message = n < 2 ? 'Plain note/script is enough' : n < 4 ? 'Borderline — start simple' :
    'Strong Causal Slab fit — use Pattern ' + (pattern+1) + ' · ' + patterns[pattern].title;
  $('fit').replaceChildren(el('span',n+' / 4 signals'),message);
}
function showPattern(index) {
  pattern = index;
  const p = patterns[index];
  tabs.forEach((tab,i) => {
    tab.tabIndex = i === index ? 0 : -1;
    tab.setAttribute('aria-selected',i === index);
  });
  $('pattern').setAttribute('aria-labelledby',tabs[index].id);
  put('patternTitle',p.title);
  put('problem',p.problem);
  ['fact','cone','action','keep'].forEach((id,i) => put(id,p.flow[i]));
  put('architecture',p.flow.slice(0,3).join(' → ') + '. Still valid · ' + p.flow[3]);
  ['mFact','mCone','mAction','mKeep'].forEach((id,i) => put(id,p.flow[i]));
  put('mobileArchitecture',$('architecture').textContent);
  put('evidence',p.evidence);
  $('tradeoffs').replaceChildren();
  p.trade.forEach((text,i) => {
    const item = el('p');
    item.append(el('strong',['Ignore the change','Start over','Causal Slab'][i]),text);
    $('tradeoffs').append(item);
  });
  $('skip').replaceChildren(el('strong','When to skip it. '),p.skip);
  recommend();
}
tabs.forEach((tab,i) => {
  tab.onclick = () => showPattern(i);
  tab.onkeydown = e => {
    const dest = {ArrowLeft:(i+3)%4,ArrowRight:(i+1)%4,Home:0,End:3}[e.key];
    if (dest === undefined) return;
    e.preventDefault();
    showPattern(dest);
    tabs[dest].focus();
  };
});
toggles.forEach(b => b.onclick = () => {
  b.setAttribute('aria-pressed',b.getAttribute('aria-pressed') !== 'true');
  recommend();
});
score();
matrix();
// Open at a consequential choice with some worker history already visible.
const active = new Set();
const blocked = e => e.modes.causal_slab.outcome === 'BLOCKED STALE';
const contrast = e => blocked(e) && e.modes.full_reverify.outcome === 'FULL BUST';
const opening = events.findIndex((e,i) => {
  active.add(e.worker);
  return active.size === 16 && contrast(e) && i < events.length-2;
});
const comparison = events.findIndex(contrast);
seek(opening >= 0 ? opening : comparison >= 0 ? comparison : Math.max(0,events.findIndex(blocked)));
showPattern(0);
"""

if __name__ == "__main__":
    main()
