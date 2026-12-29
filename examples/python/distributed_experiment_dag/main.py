"""Can a corrected shuttle forecast survive late results and a dead primary?"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from causal_slab import StaleObservation
from examples.python.distributed_experiment_dag.experiment import (
    A, B, C, FEATURES, GBDT, LOOKUP, MODELS, PARENTS, RAW, SEAL, VERDICT, compute, selector,
)

PREPARE = ((RAW,), (SEAL,), FEATURES)
EVALUATE = (MODELS, (VERDICT,))
CHANGED = {B, GBDT, VERDICT}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def worker():
    from benchmarks.replica_group import worker_client

    # Control messages use stdin/stdout. Each process has its own slabd client.
    with worker_client() as client:
        for line in sys.stdin:
            job = json.loads(line)
            stage, prefix = job["stage"], job["prefix"]
            target, *parents = client.batch_observe(
                prefix + stage, *(prefix + name for name in PARENTS[stage]))
            require(all(p.fresh for p in parents), f"unready input to {stage}")
            result = {"stage": stage, "pid": os.getpid(), "term": target.leader_term}
            # The selected column is part of the cached feature definition.
            hit = target.fresh and not job["pause"]
            if hit and stage in FEATURES:
                hit = json.loads(target.value)["column"] == selector(stage, job["corrected"])
            if hit:
                print(json.dumps(dict(result, status="hit")), flush=True)
                continue
            inputs = [json.loads(p.value) for p in parents]
            value = json.dumps(compute(stage, inputs, corrected=job["corrected"]), separators=(",", ":"))
            if job["pause"]:
                # Pause at publication with the exact bytes and the original pin.
                print(json.dumps(dict(result, status="held", inputs=dict(target.inputs),
                                      epoch=target.causal_epoch, value=value)), flush=True)
                if sys.stdin.readline() != "publish\n":
                    return
            try:
                client.commit_if_fresh(target, value)
                result["status"] = "committed"
            except StaleObservation:
                result["status"] = "stale"
            print(json.dumps(result), flush=True)


class Worker:
    def __init__(self, pair, stack):
        self.child = pair.spawn([sys.executable, "-B", str(Path(__file__).resolve()), "--worker"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        stack.callback(self.close)

    def start(self, stage, *, prefix="", corrected=True, pause=False):
        job = dict(stage=stage, corrected=corrected, prefix=prefix, pause=pause)
        print(json.dumps(job), file=self.child.stdin, flush=True)

    def read(self):
        if not select.select([self.child.stdout], [], [], 30)[0]:
            raise TimeoutError(f"worker {self.child.pid} did not reply")
        line = self.child.stdout.readline()
        require(line, f"unexpected EOF from worker {self.child.pid}")
        return json.loads(line)

    def release(self):
        print("publish", file=self.child.stdin, flush=True)
        reply = self.read()
        require(reply["status"] == "stale", f"late write escaped: {reply}")
        return reply["stage"]

    def close(self):
        try:
            self.child.stdin.close()
            code = self.child.wait(timeout=10)
            if code:
                raise subprocess.CalledProcessError(code, self.child.args)
        finally:
            if self.child.poll() is None:
                self.child.kill()
                self.child.wait()
            self.child.stdout.close()


def run_waves(workers, waves, *, prefix="", corrected=True):
    """Each wave runs ready stages concurrently. Measure completed work only."""
    start = perf_counter()
    results = {}
    for wave in waves:
        active = [workers[(len(results) + i) % len(workers)] for i in range(len(wave))]
        for proc, stage in zip(active, wave):
            proc.start(stage, prefix=prefix, corrected=corrected)
        for proc, stage in zip(active, wave):
            report = proc.read()
            require(report["stage"] == stage and report["status"] in ("hit", "committed"), report)
            results[stage] = report
    return results, (perf_counter() - start) * 1000


def snapshot(client, prefix=""):
    observations = client.batch_observe(*(prefix + stage for stage in PARENTS))
    cut = dict(zip(PARENTS, observations))
    for stage, parents in PARENTS.items():
        expected = {prefix + name: cut[name].causal_epoch for name in parents}
        require(cut[stage].inputs == expected, f"wrong input epochs at {stage}")
    return cut


def state(o):
    # Process identity changes on promotion. These durable fields must survive.
    return o.causal_epoch, o.commits, o.fresh, o.value, o.inputs


def check_retained(before, current):
    for stage in PARENTS.keys() - CHANGED:
        require(current[stage].fresh and state(before[stage]) == state(current[stage]),
                f"unexpected recomputation or invalidation of {stage}")


def held(proc, stage, cut):
    reply = proc.read()
    target = cut[stage]
    require(reply["status"] == "held" and reply["stage"] == stage and
            reply["term"] == target.leader_term and reply["epoch"] == target.causal_epoch and
            reply["inputs"] == target.inputs, f"wrong pin for {stage}")
    return reply["value"]


def run(pair):
    with pair.client() as client, ExitStack() as stack:
        workers = [Worker(pair, stack) for _ in range(6)]
        for prefix in ("", "cold:"):
            for stage, parents in PARENTS.items():
                client.register(prefix + stage, *(prefix + p for p in parents))

        seed, _ = run_waves(workers, PREPARE + EVALUATE, corrected=False)
        worker_count = len({job["pid"] for job in seed.values() if job["status"] == "committed"})
        require(worker_count == 6, "all six workers must contribute to the initial run")
        old = snapshot(client)
        old_verdict = json.loads(old[VERDICT].value)
        require(old_verdict["winner"] == LOOKUP, old_verdict)

        # Two speculative retries hold old outputs. The other four workers
        # process the edited input and visit the unaffected cache entries.
        start = perf_counter()
        model, verdict = workers[4:]
        model.start(GBDT, pause=True)
        verdict.start(VERDICT, pause=True)
        require(held(model, GBDT, old) == old[GBDT].value, "wrong candidate model")
        require(held(verdict, VERDICT, old) == old[VERDICT].value, "wrong candidate verdict")
        prep, prep_ms = run_waves(workers[:4], PREPARE)
        edited = snapshot(client)
        check_retained(old, edited)
        require(edited[B].fresh and edited[B].value != old[B].value, "B did not change")
        for stage in (GBDT, VERDICT):
            require(not edited[stage].fresh and not edited[stage].value and
                    edited[stage].causal_epoch == old[stage].causal_epoch + 1,
                    f"missed downstream invalidation at {stage}")
        edit_blocks = [model.release(), verdict.release()]
        require(edit_blocks == [GBDT, VERDICT], edit_blocks)
        require(snapshot(client) == edited, "rejected candidates changed state")

        # Now hold a *corrected* result across promotion. Its inputs stay fixed.
        model.start(GBDT, pause=True)
        corrected_model = held(model, GBDT, edited)
        prior = client.info()
        kill = perf_counter()
        promoted = pair.failover()
        failover_ms = (perf_counter() - kill) * 1000
        require(promoted.leader_term == prior.leader_term + 1 and
                promoted.instance_id != prior.instance_id and promoted.history_id == prior.history_id and
                promoted.applied_lsn > prior.applied_lsn, "promotion did not advance the fence")
        promotion_block = model.release()
        require(promotion_block == GBDT, promotion_block)
        restored = snapshot(client)
        for stage in PARENTS:
            require(restored[stage].leader_term == promoted.leader_term and
                    state(restored[stage]) == state(edited[stage]), f"lost state at {stage}")

        scores, score_ms = run_waves(workers, EVALUATE)
        incident_ms = (perf_counter() - start) * 1000
        final = snapshot(client)
        check_retained(old, final)
        require(final[GBDT].value == corrected_model, "recomputed model disagrees")
        warm = prep | scores
        rebuilt = [stage for stage, job in warm.items() if job["status"] == "committed"]
        require(set(rebuilt) == CHANGED, f"unexpected rebuild: {rebuilt}")

        # Repeating the correction must leave B and all its consumers cached.
        repeat, _ = run_waves(workers, PREPARE + EVALUATE)
        require(all(job["status"] == "hit" for job in repeat.values()) and
                snapshot(client) == final, "repeated run unexpectedly published work")

        # Same workers, same corrected selector, different empty cache namespace.
        cold, cold_ms = run_waves(workers, PREPARE + EVALUATE, prefix="cold:")
        oracle = snapshot(client, "cold:")
        for stage in PARENTS:
            require(cold[stage]["status"] == "committed" and oracle[stage].commits == 1 and
                    oracle[stage].fresh and final[stage].fresh and oracle[stage].value == final[stage].value and
                    final[stage].commits == old[stage].commits + int(stage in CHANGED),
                    f"cold comparison failed at {stage}")
        result = json.loads(final[VERDICT].value)
        require(result["winner"] == GBDT, result)
        warm_ms = prep_ms + score_ms
        rejected_units = len(edit_blocks) + int(promotion_block == GBDT)
        incident_units = len(rebuilt) + rejected_units
        return dict(workers=worker_count, blocked_by_edit=edit_blocks, blocked_by_promotion=promotion_block,
                    term_before=prior.leader_term, term_after=promoted.leader_term,
                    failover_ms=failover_ms, incident_ms=incident_ms,
                    retained_commits={s: final[s].commits for s in (SEAL, A, C)},
                    reused=[s for s, job in warm.items() if job["status"] == "hit"], rebuilt=rebuilt,
                    cold_units=len(cold), warm_units=len(rebuilt), cold_ms=cold_ms, warm_ms=warm_ms,
                    rejected_units=rejected_units, incident_units=incident_units,
                    saved_ms=cold_ms - warm_ms, incident_saved_ms=cold_ms - incident_ms,
                    before=old_verdict, after=result)


def main():
    from benchmarks.replica_group import ReplicaGroup

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcp", action="store_true", help="use loopback HTTP instead of pipes")
    parser.add_argument("--race", action="store_true", help="enable Go's race detector")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="experiment-") as tmp:
        with ReplicaGroup(Path(tmp), tcp=args.tcp, race=args.race) as pair:
            r = run(pair)
    if args.json:
        print(json.dumps(r))
        return
    print(f"{r['workers']} workers. Editing B blocked the old model and verdict. "
          f"Promotion blocked the corrected model's old pin (term {r['term_before']} → {r['term_after']}).")
    print(f"100% reuse of {SEAL}, {A} and {C}. Rebuilt {', '.join(r['rebuilt'])}.")
    print(f"Verdict {r['before']['winner']} → {r['after']['winner']}. "
          f"Every result matched the cold rebuild. Final utilities {r['after']['utility']}.")
    print(f"Scheduled repair saved {r['cold_units'] - r['warm_units']}/{r['cold_units']} stage evaluations "
          f"and {r['saved_ms']:+.2f} ms (cold {r['cold_ms']:.2f}, repair {r['warm_ms']:.2f}).")
    print(f"Whole incident used {r['incident_units']} evaluations including {r['rejected_units']} rejected. "
          f"Saved {r['cold_units'] - r['incident_units']}/{r['cold_units']} evaluations "
          f"and {r['incident_saved_ms']:+.2f} ms against cold. "
          f"Total {r['incident_ms']:.2f} ms including {r['failover_ms']:.2f} ms for failover and rejoin.")


if __name__ == "__main__":
    worker() if sys.argv[1:] == ["--worker"] else main()
