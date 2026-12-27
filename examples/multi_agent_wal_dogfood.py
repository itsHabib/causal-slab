"""Replay a selector CLI regression with three local MCP clients and one SQLite WAL.

A short stdout write can leave callers with a truncated prompt and a success
status. The Lead Architect records the tested contract. During the Builder's
turn an upstream edit breaks it. The Verifier uses the saved counterexample to
skip a repeated patch and tests the repair. The roles are scripted. Reuse
measures matching complete blocks in consecutive plans. No GPU is involved.

Run from the checkout with python3 -B examples/multi_agent_wal_dogfood.py.
Only temporary copies change. Two sessions exercise the facts adapter and
the files/tests bridge against the same task. Count physical lines in each
adapter (including its definition), excluding blanks and comment-only lines.
Both measurements omit common setup, test execution and MCP transport.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
CLI = "context_mmu/__main__.py"
TEST = "tests/test_query_cli.py"
CHECK = "tests.test_query_cli.AgentTrial.test_incomplete_output_is_a_failure"
ORIGINAL = "if stream.write(data) != len(data):"
TRUTHY = "if not stream.write(data):"
EXACT = "written = stream.write(data)\n    if written != len(data):"


@contextmanager
def worker(db, session, role):
    """Start a fresh stdio server for this role. The database carries its memory."""
    command = [sys.executable, "-B", "-m", "ecs", "mcp", "--db", str(db), "--session", session]
    with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
        seq = 0

        def request(method, **params):
            nonlocal seq
            seq += 1
            message = dict(jsonrpc="2.0", method=method, params=params)
            if method != "notifications/initialized":
                message["id"] = seq
            print(json.dumps(message), file=proc.stdin, flush=True)
            if "id" in message:
                reply = json.loads(proc.stdout.readline())
                if reply.get("jsonrpc") != "2.0" or reply.get("id") != seq or "error" in reply:
                    raise RuntimeError(reply)
                return reply["result"]

        def call(name, **arguments):
            result = request("tools/call", name=name, arguments=arguments)
            if result["isError"]:
                raise RuntimeError(result["content"])
            return result["structuredContent"]

        request("initialize", protocolVersion="2025-11-25", capabilities={},
                clientInfo={"name": role, "version": "1"})
        request("notifications/initialized")
        yield call
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError(f"{role} MCP exited with {proc.returncode}")


# Count both adapters from the same inputs through the returned pack. The old
# MCP tools need a separate ledger write and cannot attach test evidence refs.
def manual(call, files, tests, **options):
    def digest(text):
        return "sha256:" + sha256(text.encode("utf-8")).hexdigest()

    facts = [{"id": "repo:file:" + quote(path), "content": digest(text)}
             for path, text in sorted(files.items())]
    for test in tests:
        outcome = "passed"
        if not test["passed"]:
            outcome = "failed " + digest(test["trace"])
            call("handover_capsule", ruled_out=[{
                "id": test["hypothesis_id"], "description": test["description"],
                "falsifying_trace": test["trace"],
            }])
        facts.append({"id": "test:" + quote(test["name"]), "content": outcome})
    return call("slab_pack", facts=facts, **options)


def bridge(call, files, tests, **options):
    return call("slab_pack", files=files, tests=tests, **options)


def lines(adapter):
    return sum(bool(line.strip()) and not line.lstrip().startswith("#")
               for line in inspect.getsource(adapter).splitlines())


def check(work):
    """Only the expected assertion falsifies the patch. An import error must stop the trial."""
    command = [sys.executable, "-B", "-m", "unittest", CHECK]
    run = subprocess.run(command, cwd=work, text=True, capture_output=True, timeout=30)
    if run.returncode == 0 and "Ran 1 test " in run.stderr and run.stderr.rstrip().endswith("\nOK"):
        return {"name": CHECK, "passed": True}
    trace = " | ".join(line for line in run.stderr.splitlines()
                       if line.startswith(("FAIL: ", "AssertionError:")))
    if (run.returncode != 1 or "written=5" not in trace or "OSError not raised" not in trace
            or "FAILED (failures=1)" not in run.stderr):
        raise RuntimeError(run.stderr)
    return {"name": CHECK, "passed": False, "trace": trace, "hypothesis_id": "truthy-write",
            "description": "A positive write count guarantees complete output"}


def kv_report(turns):
    """Recount common prefixes directly from the plans' chained digests."""
    size = turns[0][1]["kv"]["block_size"]
    previous = []
    rows = []
    for role, pack in turns:
        plan = pack["kv"]
        hashes = plan["block_hashes"]
        hits = 0
        for before, after in zip(previous, hashes):
            if before != after:
                break
            hits += 1
        full, tail = divmod(plan["total_tokens"], size)
        if (size != plan["block_size"] or hits != plan["reused_vram_blocks"] or full != len(hashes)
                or tail != plan["partial_tail_tokens"] or full + bool(tail) != plan["total_blocks"]):
            raise RuntimeError(f"Inconsistent KV plan for {role}")
        rows.append(dict(role=role, reusable=hits, complete=full, tail_tokens=tail,
                         total_blocks=plan["total_blocks"]))
        previous = hashes
    columns = ("reusable", "complete", "tail_tokens", "total_blocks")
    totals = {key: sum(row[key] for row in rows) for key in columns}
    return {"block_size": size, "calls": rows, **totals}


def replay(work, db, adapter, *, explain=False):
    source = work / CLI
    original = (ROOT / CLI).read_text(encoding="utf-8")
    if original.count(ORIGINAL) != 1:
        raise RuntimeError("Selector write check changed. Review this example's patches.")
    source.write_text(original, encoding="utf-8")
    turns = []
    results = []
    session = adapter.__name__

    def pack(role, call, result=None, **options):
        files = {path: (work / path).read_text(encoding="utf-8") for path in (CLI, TEST)}
        reply = adapter(call, files, [result] if result else [], **options)
        turns.append((role, reply))
        if result:
            results.append({"passed": result["passed"], "revision": reply["fact_revisions"]["test:" + CHECK]})
        return reply

    claims = [
        dict(id="detect-short", claim="Short writes raise OSError", depends_on=["repo:file:" + CLI]),
        dict(id="safe-output", claim="Truncation fails the CLI", depends_on=["detect-short", "test:" + CHECK]),
        dict(id="coverage", claim="The suite exercises partial writes", depends_on=["repo:file:" + TEST]),
    ]
    with worker(db, session, "Lead Architect") as lead:
        baseline = check(work)
        if not baseline["passed"]:
            raise RuntimeError("Expected a clean selector before the edit")
        pack("Lead Architect", lead, baseline, claims=claims, query="Review stdout handling",
             invariants=[dict(id="complete", predicate="Never report success for truncated output")])

    with worker(db, session, "Builder") as builder:
        incoming = builder("handover_capsule")
        if {c["id"] for c in incoming["valid_claims"]} != {c["id"] for c in claims}:
            raise RuntimeError("Builder did not inherit the tested contract")
        source.write_text(original.replace(ORIGINAL, TRUTHY), encoding="utf-8")
        edited = pack("Builder", builder, expected_revision=incoming["store_revision"],
                      query="What changed before the test reran?")
        stale = edited["stale_claim_ids"]
        if set(stale) != {"detect-short", "safe-output"} or edited["valid_claim_ids"] != ["coverage"]:
            raise RuntimeError("Expected only the two output assumptions to go stale")
        failure = check(work)
        if failure["passed"]:
            raise RuntimeError("Regression escaped the existing selector test")
        pack("Builder", builder, failure, query="Hand off this counterexample")

    with worker(db, session, "Verifier") as verifier:
        handoff = verifier("handover_capsule")
        if set(handoff["stale_invalidated_ids"]) != set(stale):
            raise RuntimeError("Verifier lost the stale claims")
        ruled = {item["id"] for item in handoff["ruled_out"]}
        skipped, tried = [], []
        for candidate, patch in [("truthy-write", TRUTHY), ("exact-count", EXACT)]:
            if candidate in ruled:
                skipped.append(candidate)
                continue
            tried.append(candidate)
            source.write_text(original.replace(ORIGINAL, patch), encoding="utf-8")
            result = check(work)
            if not result["passed"]:
                raise RuntimeError(f"{candidate} failed verification")
            final = pack("Verifier", verifier, result, claims=claims[:2], query="Verify the fix",
                         expected_revision=handoff["store_revision"])
            break
        else:
            raise RuntimeError("No untried repair")
        closed = verifier("handover_capsule")
        if final["stale_claim_ids"] or closed["ruled_out"] != handoff["ruled_out"]:
            raise RuntimeError("Repair lost the counterexample or left stale claims")
        rejected, = closed["ruled_out"]
        if rejected["falsifying_trace"] != failure["trace"]:
            raise RuntimeError("Wrong counterexample in the handoff")
        if adapter is bridge and rejected["evidence_refs"] != [["test:" + CHECK, 2]]:
            raise RuntimeError("Missing revision pin on failed test")
    decisions = {
        "command": f"python3 -B -m unittest {CHECK}", "test_results": results,
        "failure_trace": rejected["falsifying_trace"],
        "source_revisions": [turn["fact_revisions"]["repo:file:" + CLI] for _, turn in turns],
        "stale_assumptions_caught": len(stale), "stale_before_retest": stale,
        "still_valid": edited["valid_claim_ids"], "valid_after_repair": final["valid_claim_ids"],
        "retries_prevented": len(skipped), "skipped": skipped, "tried": tried,
    }
    plans = kv_report(turns)
    if explain:
        # Expose only this controlled replay. An application prompt can contain private evidence.
        plans["before_edit"], plans["after_edit"] = [
            {"prompt": turn["prompt"], "full_blocks": turn["kv"]["block_hashes"]}
            for _, turn in turns[:2]
        ]
        plans["verifier_input"] = {
            "valid_claims": [item["id"] for item in handoff["valid_claims"]],
            "ruled_out": handoff["ruled_out"],
            "stale_invalidated_ids": handoff["stale_invalidated_ids"],
        }
    return decisions, plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explain", action="store_true",
                        help="Include the first two packed prompts, their block hashes and verifier evidence")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        db = work / "handoffs.db"
        for folder in ("context_mmu", "examples/dispatch/pkg", "tests"):
            (work / folder).mkdir(parents=True)
        for folder in ("context_mmu", "examples/dispatch/pkg"):
            for path in (ROOT / folder).glob("*.py"):
                if not path.name.startswith("."):
                    shutil.copyfile(path, work / folder / path.name)
        for path in ("tests/__init__.py", TEST):
            shutil.copyfile(ROOT / path, work / path)
        baseline, _ = replay(work, db, manual)
        report, plans = replay(work, db, bridge, explain=args.explain)
        if report != baseline:
            raise RuntimeError("The adapters produced different outcomes")
    old, new = lines(manual), lines(bridge)
    report["adapter_lines"] = dict(manual=old, bridge=new, eliminated=old - new)
    report["bridge_kv_plan"] = plans
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
