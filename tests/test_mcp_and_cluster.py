"""Exercise the public stdio protocol and the same WSGI path used in the benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import ecs
from bench.distributed_multigpu_cluster_bench import WorkerCache, exercise_gossip, request, simulate

ROOT = Path(__file__).resolve().parents[1]
INIT = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
    "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "pipe-test", "version": "1"},
}}
READY = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def rpc(rid, method, **params):
    return {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}


def call(rid, name, **arguments):
    return rpc(rid, "tools/call", name=name, arguments=arguments)


def pipe(*messages, legacy=False):
    lines = [msg if isinstance(msg, bytes) else json.dumps(msg, ensure_ascii=False).encode() for msg in messages]
    proc = subprocess.run([sys.executable, "-B", "-S", "-m", "ecs", "mcp", *(["--tokenizer", "byte"] if legacy else [])], cwd=ROOT, check=True,
                          input=b"\n".join(lines) + b"\n", capture_output=True, timeout=15)
    if proc.stderr:
        raise AssertionError(proc.stderr.decode())
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    for reply in replies:
        if reply["jsonrpc"] != "2.0":
            raise AssertionError(reply)
    return replies


class MCPTests(unittest.TestCase):
    def test_session_through_stdio(self):
        workers = ["gpu-a", "gpu-b", "gpu-c"]
        dead_end = {"id": "cache", "description": "cached 404", "falsifying_trace": "Cold request also failed"}
        replies = pipe(
            INIT, READY, rpc(1, "tools/list"),
            call(2, "slab_pack", invariants=[{"id": "rule", "predicate": "Read only"}],
                 facts=[{"id": "router", "content": "v1\ncafé"}, {"id": "docs", "content": "published"}],
                 claims=[{"id": "a", "claim": "v1 endpoint", "depends_on": [["router", 1]]},
                         {"id": "b", "claim": "old client works", "depends_on": ["a"]},
                         {"id": "c", "claim": "docs available", "depends_on": ["docs"]}], query="Inspect"),
            call(3, "prefix_route", workers=workers),
            call(4, "belief_invalidate", fact_id="router", content="v2", expected_rev=1),
            call(5, "handover_capsule", ruled_out=[dead_end], budget_tokens=1024, next_action="Read the diff"),
            call(6, "slab_pack", query="Retry"),
            call(7, "prefix_route", workers=workers),
            call(8, "belief_invalidate", fact_id="router", content="v2", expected_rev=2),
            call(9, "handover_capsule"),
        )
        self.assertEqual([r["id"] for r in replies], list(range(10)))
        init, listing, *tools = [r["result"] for r in replies]
        self.assertEqual(init["protocolVersion"], "2025-11-25")
        self.assertEqual(init["serverInfo"]["version"], "1.0.0")
        self.assertIn("tools", init["capabilities"])
        self.assertEqual({t["name"] for t in listing["tools"]},
                         {"slab_pack", "belief_invalidate", "handover_capsule", "prefix_route"})
        for tool in listing["tools"]:
            self.assertEqual(tool["inputSchema"]["type"], "object")
        for result in tools:
            self.assertFalse(result["isError"], result["content"])
            self.assertEqual(json.loads(result["content"][0]["text"]), result["structuredContent"])
        packed, route, invalid, cap, again, rerouted, unchanged, last = [r["structuredContent"] for r in tools]
        self.assertEqual(packed["kv"]["total_tokens"], len(ecs.ECS().tokenizer.encode(packed["prompt"])))
        self.assertEqual(packed["kv"]["reused_vram_blocks"], 0)
        self.assertEqual(route["worker"], ecs.PrefixAffinityRouter(workers).route(packed["prefix_hashes"]))
        self.assertGreater(route["prefix_blocks"], 0)
        self.assertEqual(invalid["stale_cone"], ["a", "b"])
        self.assertEqual(invalid["waves"], [["a"], ["b"]])
        self.assertEqual(invalid["rev"], 2)
        self.assertEqual(cap["ruled_out"][0]["falsifying_trace"], dead_end["falsifying_trace"])
        self.assertEqual(cap["invariants"][0]["id"], "rule")
        self.assertEqual(cap["stale_invalidated_ids"], ["a", "b"])
        self.assertEqual([c["id"] for c in cap["valid_claims"]], ["c"])
        self.assertNotIn("old client works", cap["rendered_prompt"])
        self.assertIn("Read the diff", cap["rendered_prompt"])
        self.assertLessEqual(cap["total_tokens"], 1024)
        self.assertEqual(again["valid_claim_ids"], ["c"])
        self.assertIn("SUPERSEDES", again["prompt"])
        self.assertEqual(again["prefix_hashes"], packed["prefix_hashes"])
        self.assertEqual(route, rerouted)
        self.assertFalse(unchanged["changed"])
        self.assertEqual(last["ruled_out"], cap["ruled_out"])

    def test_budget_forces_compaction_before_rejecting_a_fitting_revision(self):
        old, new = "A" * 512, "B" * 512
        replies = pipe(INIT, READY,
                       call(1, "slab_pack", facts=[{"id": "x", "content": old}], budget_tokens=1024),
                       call(2, "belief_invalidate", fact_id="x", content=new, expected_rev=1),
                       call(3, "slab_pack", budget_tokens=1024),
                       call(4, "slab_pack", budget_tokens=1024), legacy=True)
        for r in replies[1:]:
            self.assertFalse(r["result"]["isError"], r)
        first, _, change, last = [r["result"]["structuredContent"] for r in replies[1:]]
        self.assertEqual(change["fact_revisions"], {"x": 2})
        self.assertIn(new, change["prompt"])
        self.assertNotIn(old, change["prompt"])
        self.assertLessEqual(change["kv"]["total_tokens"], 1024)
        common = 0
        for a, b in zip(first["kv"]["block_hashes"], change["kv"]["block_hashes"]):
            if a != b:
                break
            common += 1
        self.assertEqual(change["kv"]["reused_vram_blocks"], common)
        self.assertEqual(last["kv"]["reused_vram_blocks"], len(change["kv"]["block_hashes"]))

    def test_aligned_rebuild_cannot_block_subsequent_packs(self):
        # The 256-byte snapshot plus its 46-byte edit fits. An automatic
        # rebuild would pad the 257-byte live snapshot to 320 bytes.
        replies = pipe(INIT, READY,
                       call(1, "slab_pack", budget_tokens=310,
                            facts=[{"id": "a", "content": "x"}, {"id": "b", "content": "y" * 63}]),
                       call(2, "belief_invalidate", fact_id="a", content="xx"),
                       *(call(i, "slab_pack", budget_tokens=310) for i in range(3, 52)), legacy=True)
        self.assertEqual(len(replies), 52)
        for reply in replies[3:]:
            self.assertFalse(reply["result"]["isError"], reply)
            data = reply["result"]["structuredContent"]
            self.assertLessEqual(data["kv"]["total_tokens"], 310)
            self.assertEqual(data["fact_revisions"], {"a": 2, "b": 1})
            self.assertIn("xx", data["prompt"])
            self.assertIn("y" * 63, data["prompt"])
        final = replies[-1]["result"]["structuredContent"]
        self.assertEqual(final["kv"]["total_tokens"], 257)
        self.assertEqual(len(final["prefix_hashes"]), 4)
        self.assertEqual(final["kv"]["reused_vram_blocks"], 4)

    def test_rejected_batch_rolls_back_facts_claims_plan_and_ruled_out(self):
        failed = {"id": "failed", "description": "lost", "falsifying_trace": "retained only if committed"}
        replies = pipe(
            INIT, READY,
            call(1, "slab_pack", facts=[{"id": "x", "content": "original"}],
                 claims=[{"id": "c", "claim": "correct", "depends_on": ["x"]}]),
            call(2, "slab_pack", facts=[{"id": "x", "content": "changed"}],
                 claims=[{"id": "bad", "claim": "wrong", "depends_on": [["x", 1]]}]),
            call(3, "slab_pack", facts=[{"id": "x", "content": "new" * 100}], budget_tokens=25),
            call(4, "handover_capsule", ruled_out=[failed], budget_tokens=1),
            call(5, "belief_invalidate", fact_id="x", content="changed", expected_rev=3),
            call(6, "slab_pack"),
            call(7, "handover_capsule"),
        )
        for reply in replies[2:6]:
            self.assertTrue(reply["result"]["isError"])
        first = replies[1]["result"]["structuredContent"]
        last = replies[6]["result"]["structuredContent"]
        self.assertEqual(first["prompt"], last["prompt"])
        self.assertEqual(last["kv"]["reused_vram_blocks"], len(first["kv"]["block_hashes"]))
        self.assertEqual(last["fact_revisions"], {"x": 1})
        self.assertEqual(last["valid_claim_ids"], ["c"])
        self.assertEqual(replies[7]["result"]["structuredContent"]["ruled_out"], [])
        independent = pipe(INIT, READY, call(1, "handover_capsule"))
        self.assertEqual(independent[-1]["result"]["structuredContent"]["live_facts"], [])

    def test_protocol_errors_notifications_and_older_clients(self):
        init = rpc(1, "initialize", protocolVersion="2024-11-05", capabilities={}, clientInfo={"name": "old", "version": "1"})
        replies = pipe(b"{", b"\xff", [], rpc("early", "tools/list"), init, READY,
                       {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9}},
                       rpc(2, "unknown"), call(3, "missing"), rpc(4, "tools/call", name="slab_pack", arguments=[]),
                       call(5, "slab_pack", facts=[{"id": "bad", "content": False}]),
                       call(6, "prefix_route", workers=["a", "b"], loads={"a": 3}, prefix_hashes=["0" * 64]),
                       b"x" * (2**20 + 1), rpc("live", "ping"))
        self.assertEqual([r["id"] for r in replies], [None, None, None, "early", 1, 2, 3, 4, 5, 6, None, "live"])
        self.assertEqual([r["error"]["code"] for r in replies if "error" in r],
                         [-32700, -32700, -32600, -32002, -32601, -32602, -32602, -32600])
        self.assertEqual(replies[4]["result"]["protocolVersion"], "2024-11-05")
        self.assertTrue(replies[8]["result"]["isError"])
        routed = replies[9]["result"]
        self.assertNotIn("structuredContent", routed)
        self.assertEqual(json.loads(routed["content"][0]["text"])["worker"], "b")
        self.assertEqual(replies[-1]["result"], {})

    def test_invariant_and_fact_cannot_share_a_slab_record(self):
        rule = {"id": "policy", "predicate": "retain the rule"}
        fact = {"id": "inv:policy", "content": "ordinary fact"}
        replies = pipe(INIT, READY,
                       call(1, "slab_pack", invariants=[rule], facts=[fact]),
                       call(2, "slab_pack", facts=[fact]),
                       call(3, "slab_pack", invariants=[rule]),
                       call(4, "slab_pack"))
        self.assertTrue(replies[1]["result"]["isError"])
        self.assertTrue(replies[3]["result"]["isError"])
        for i in (2, 4):
            self.assertEqual(replies[i]["result"]["structuredContent"]["fact_revisions"], {"inv:policy": 1})
        first_rule = pipe(INIT, READY, call(1, "slab_pack", invariants=[rule]),
                          call(2, "slab_pack", facts=[fact]), call(3, "slab_pack"))
        self.assertTrue(first_rule[2]["result"]["isError"])
        self.assertIn("retain the rule", first_rule[3]["result"]["structuredContent"]["prompt"])

    def test_invalid_input_never_dispatches_or_mutates(self):
        responses = pipe(
            INIT, READY, call(1, "slab_pack", budget_tokens=True),
            call(2, "slab_pack", unexpected="parameter"),
            call(3, "slab_pack", claims=[{"id": "x", "claim": "foo", "depends_on": [["f", True]]}]),
            call(4, "prefix_route", workers=["a", "b"]),
            call(5, "prefix_route", workers=["a", "b"], prefix_hashes=["z" * 64]),
            call(6, "belief_invalidate", fact_id="missing", content="changed"),
        )
        for reply in responses[1:]:
            self.assertTrue(reply["result"]["isError"])
        self.assertEqual(len(responses), 7)


class ClusterIntegrationTests(unittest.TestCase):
    def test_gossip_through_wsgi(self):
        self.assertEqual(exercise_gossip(), {
            "readers": 7, "epoch": 1, "lagging_reads_rejected": 14, "invalidated_reads_rejected": 7,
            "unaffected_reads_served": 7, "stale_leaks": 0,
        })

    def test_reject_mismatched_and_incomplete_packets(self):
        mem = ecs.ECS()
        mem.observe_fact("root", "initial")
        mem.derive_claim("a", "check", depends_on=["root"])
        mem.derive_claim("b", "result", depends_on=["a"])
        peer = ecs.ShardReplica("s", mem.graph)
        writer = ecs.ShardReplica("s", mem.graph, writer=True)
        packet = writer.invalidate("root").to_dict()
        peer.fence(1)
        for change in ({"slab_id": "elsewhere"}, {"words": ["0000000000000005"]},
                       {"graph_hash": "0" * 64}, {"words": []}, {"epoch": True}):
            self.assertEqual(request(peer, "POST", "/v1/slabs/s/gossip", {**packet, **change})[0], 400)
            self.assertEqual(peer.epoch, 0)
            self.assertEqual(request(peer, "GET", "/v1/slabs/s/claims/b")[1]["error"], "stale_epoch")
        self.assertEqual(request(peer, "POST", "/v1/slabs/s/gossip", packet)[0], 200)
        self.assertEqual(request(peer, "GET", "/v1/slabs/s/claims/b")[1]["error"], "stale_claim")

    def test_cache_requires_contiguous_local_hits_and_charges_tails(self):
        from context_mmu.tokenizer import ByteTokenizer
        planner = ecs.KVBlockTablePlanner(block_size=4, tokenizer=ByteTokenizer())
        a = planner.plan("aaaaBBBB!")
        b = planner.plan("aaaaCCCC!")
        cache = WorkerCache(3)
        self.assertEqual(cache.serve([a]), 0)
        self.assertEqual(cache.serve([a]), 2)
        self.assertEqual(cache.serve([b]), 1)
        self.assertEqual(cache.serve([a]), 1)
        cache.pages.pop(a.block_hashes[0])
        self.assertEqual(cache.serve([a]), 0)
        self.assertEqual(WorkerCache(3).serve([a]), 0)
        with self.assertRaises(ValueError):
            cache.serve([a, b])

    def test_overflow_reuse_with_sdk_default_load_factor(self):
        # A first-fit-only ring lost affinity here as arrival order changed.
        report = simulate(agents=37, trials=1, capacity_factor=1.25)
        self.assertGreaterEqual(report["affinity"]["hit_pct"], 85)
        self.assertLessEqual(report["affinity"]["peak_in_flight"], 6)

    def test_simulated_locality_and_load(self):
        for size in (32, 64):
            with self.subTest(agents=size):
                report = simulate(agents=size)
                self.assertEqual(report["requests"], size * report["turns"] * report["trials"])
                self.assertEqual(report["max_in_flight_per_worker"], size // 8)
                self.assertGreaterEqual(report["affinity"]["hit_pct"], 85)
                self.assertAlmostEqual(report["round_robin"]["hit_pct"], 12.5, delta=3)
                for policy in ("affinity", "round_robin"):
                    self.assertLessEqual(report[policy]["peak_in_flight"], report["max_in_flight_per_worker"])
                    self.assertAlmostEqual(report[policy]["hit_pct"],
                                           100 * report[policy]["hit_pages"] / report["requested_pages"], places=3)


if __name__ == "__main__":
    unittest.main()
