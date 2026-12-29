"""Reproducible checks for the mixed-process benchmark, including socket-free CI."""
from collections import Counter, deque
import json
import os
from pathlib import Path
from unittest.mock import patch
import shutil
import socket
import sys
import tempfile
import unittest

import ecs
from ecs.native import PYTHON_FALLBACK_KERNEL, compile_native_library
from benchmarks.swarm_16_agents import run_benchmark as bench
from benchmarks.swarm_16_agents.topology import MODES, SERVICES, build_topology, generate_workload, packed_cones
from benchmarks.swarm_16_agents.worker_py import COUNTERS, Worker, RuledOut


class Swarm16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = build_topology()
        cls.jobs = bench.shards(cls.graph)

    def test_topology(self):
        graph = self.graph
        self.assertEqual(graph, build_topology(20261229))
        self.assertEqual(graph, json.loads(json.dumps(graph)))
        self.assertNotEqual(graph["edges"], build_topology(9)["edges"])
        nodes = graph["nodes"]
        self.assertEqual(len(nodes), 256)
        self.assertEqual(Counter(n["service"] for n in nodes[:64]).most_common(),
                         [(name, 8) for name in SERVICES])
        roots = []
        for i, n in enumerate(nodes):
            parents = n["requires"]
            self.assertTrue(all(0 <= p < i for p in parents))
            if i < 64:
                self.assertEqual(n["id"], f"fact:{i:03}")
                self.assertEqual(parents, [])
                roots.append({i})
                continue
            roots.append(set.union(*(roots[p] for p in parents)))
            if i < 192:
                self.assertEqual(n["id"], f"claim:{i - 64:03}")
                if i < 128:
                    self.assertIn(len(parents), (1, 2))
                    for p in parents:
                        self.assertLess(p, 64)
                        self.assertEqual(n["service"], nodes[p]["service"])
                else:
                    self.assertIn(sum(64 <= p < 128 for p in parents), (1, 2))
                    self.assertTrue(all(p < 128 for p in parents))
            else:
                self.assertEqual(n["id"], f"action:{i - 192:03}")
                self.assertIn(len(parents), (1, 2))
                self.assertTrue(all(128 <= p < 192 for p in parents))
                self.assertTrue(2 <= len(roots[i]) <= 5)
        self.assertEqual(Counter(map(len, graph["cones"].values())), {6: 56, 27: 8})

    def test_bfs_and_bitsets(self):
        g = self.graph
        self.assertEqual(packed_cones(g["nodes"], g["edges"], PYTHON_FALLBACK_KERNEL),
                         (g["masks"], g["cones"]))
        for root in range(64):
            name = g["nodes"][root]["id"]
            q = deque([root])
            reached = set()
            while q:
                for child in g["reverse"][g["nodes"][q.popleft()]["id"]]:
                    if child not in reached:
                        reached.add(child)
                        q.append(child)
            mask = sum(word << (64 * i) for i, word in enumerate(g["masks"][name]))
            self.assertEqual(mask, sum(1 << i for i in reached))
            self.assertEqual(sorted(reached), g["cones"][name])

    def test_native_parity(self):
        if os.environ.get("ECS_DISABLE_NATIVE") == "1":
            self.skipTest("native kernel disabled")
        with tempfile.TemporaryDirectory(dir=bench.LOCAL) as tmp:
            kernel = ecs.DEFAULT_KERNEL
            if not kernel.active:
                if not any(shutil.which(cc) for cc in ("clang", "cc", "gcc")):
                    self.skipTest("no C compiler or installed kernel")
                ext = ".dylib" if sys.platform == "darwin" else ".so"
                kernel = ecs.NativeECSKernel(compile_native_library(Path(tmp) / ("ecs" + ext)))
            self.assertTrue(kernel.active, kernel.load_error)
            g = self.graph
            self.assertEqual(packed_cones(g["nodes"], g["edges"], kernel),
                             packed_cones(g["nodes"], g["edges"], PYTHON_FALLBACK_KERNEL))

    def test_workload(self):
        jobs = generate_workload()
        self.assertEqual(jobs, generate_workload())
        self.assertEqual(list(map(len, jobs)), [625] * 16)
        all_ops = sorted((op["seq"], i, op) for i, job in enumerate(jobs) for op in job)
        self.assertEqual([seq for seq, _, _ in all_ops], list(range(10000)))
        self.assertEqual(Counter(op["op"] for _, _, op in all_ops),
                         dict(probe_update=1500, derive_claim=3500, execute_action=4000,
                              competing_or_rule_out=1000))
        ids = {n["id"] for n in self.graph["nodes"]}
        ruled = {}
        for _, i, op in all_ops:
            target = op["target"]
            if op["kind"] == "rule_out":
                ruled[target] = i
            elif op["kind"] == "retry":
                self.assertNotEqual(ruled.pop(target), i)
            else:
                self.assertIn(target, ids)
        self.assertFalse(ruled)

    def test_minimal_repair_and_independent_stale_oracle(self):
        for corrupt in (False, True):
            rpc = bench.MemoryNode()
            bench.seed(rpc, self.graph["nodes"])
            worker = Worker(self.jobs[0], "causal_slab", rpc)
            if corrupt:
                worker.cones[0] = 0
            rpc("observe", dict(id="fact:000", content="changed"))
            action = dict(kind="execute", target="action:000", seq=1)
            worker.step(action)
            count = worker.report["nodes_recomputed"]
            self.assertEqual(worker.report["stale_actions_executed"], int(corrupt))
            if not corrupt:
                self.assertEqual(count, 6)  # three diagnoses, two readiness checks and one action
                self.assertEqual(worker.dirty.bit_count(), 27 - 6)
                worker.step(action)
                self.assertEqual(worker.report["nodes_recomputed"], count)

    def test_full_rebuild_never_counts_a_clean_skip(self):
        rpc = bench.MemoryNode()
        bench.seed(rpc, self.graph["nodes"])
        worker = Worker(self.jobs[0], "full_reverify", rpc)
        rpc("observe", dict(id="fact:063", content="changed"))
        action = dict(kind="execute", target="action:000", seq=2)
        worker.step(action)
        self.assertEqual(worker.report["nodes_recomputed"], 192)
        self.assertEqual(worker.report["nodes_skipped_clean"], 0)
        worker.step(action)
        self.assertEqual(worker.report["nodes_skipped_clean"], 1)

    def test_rss_uses_complete_simultaneous_samples(self):
        with patch.object(bench.subprocess, "run") as ps:
            ps.return_value.stdout = "  3072 13\n  1024 11\n  2048 12\n"
            self.assertEqual(bench.rss_sample([11, 12, 13]), [1, 2, 3])
            ps.return_value.stdout = "  3072 13\n"
            ps.return_value.returncode = 0
            self.assertIsNone(bench.rss_sample([11, 12, 13]))

    def test_fences_and_tombstones(self):
        rpc = bench.MemoryNode()
        with self.assertRaisesRegex(ValueError, "behind fence"):
            rpc("state", {"min_clock": {"swarm": 1}})
        rpc("rule_out", dict(id="fix", description="failed fix", falsifying_trace="probe failed"))
        with self.assertRaises(RuledOut):
            rpc("observe", dict(id="fix", content="retry"))

    def test_three_baselines_and_replay(self):
        runs = {mode: bench.simulate(self.jobs, mode) for mode in MODES}
        results = {mode: bench.metrics(reports, 1.0) for mode, reports in runs.items()}
        bench.compare(results)
        naive, full, causal = (results[m] for m in MODES)
        self.assertGreater(naive["stale_actions_executed"], 0)
        self.assertEqual(naive["nodes_recomputed"], 0)
        self.assertEqual(naive["ruled_out_retries"], 250)
        for protected in (full, causal):
            self.assertEqual(protected["stale_actions_executed"], 0)
            self.assertEqual(protected["ruled_out_retries"], 0)
            self.assertEqual(protected["ruled_out_prevented"], 250)
        self.assertEqual(full["nodes_recomputed"], 32 * 16 * 192)
        self.assertTrue(70 <= causal["recompute_saved_vs_full_pct"] <= 95)
        self.assertGreater(causal["stale_actions_blocked"], 0)
        trace = bench.replay(self.graph, runs, results)["timeline"]
        self.assertEqual(len(trace), 60)
        self.assertEqual({e["worker"] for e in trace}, set(range(16)))
        self.assertEqual([e["seq"] for e in trace], sorted({e["seq"] for e in trace}))
        self.assertEqual([e["kind"] for e in trace if e["target"] == "fix:000"], ["rule_out", "retry"])

    def test_wal(self):
        self.assertTrue(bench.persistence()["store_conflict"])

    def check_processes(self, offline):
        if not shutil.which("go"):
            self.skipTest("Go not installed")
        jobs = bench.shards(self.graph, 512)
        with tempfile.TemporaryDirectory(dir=bench.LOCAL) as tmp:
            bench.build(Path(tmp), wal=False)
            for mode in MODES:
                actual, stats = bench.run_mode(jobs, mode, Path(tmp), offline=offline)
                self.assertEqual((stats["go_workers"], stats["python_workers"]), (8, 8))
                self.assertEqual(stats["total_ops"], 512)
                if not offline:
                    self.assertGreater(stats["peak_total_rss_mb"], 0)
                for a, b in zip(actual, bench.simulate(jobs, mode)):
                    self.assertEqual(a.keys(), b.keys())
                    for key in COUNTERS:
                        self.assertEqual(a[key], b[key], (mode, a["worker"], key))
                    for result in (a, b):
                        for event in result["timeline"]:
                            event.pop("clock")  # competing writes may complete in either order
                    self.assertEqual(a["timeline"], b["timeline"])

    def test_mixed_processes_over_pipes(self):
        self.check_processes(offline=True)

    def test_mixed_processes_live(self):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", 0))
            except PermissionError as exc:
                self.skipTest(f"loopback unavailable: {exc}")
        self.check_processes(offline=False)


if __name__ == "__main__":
    unittest.main()
