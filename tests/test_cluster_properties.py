"""Reproducible hot-prefix and remote invalidation checks without sockets."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
import math
import random
import unittest

from ecs import ECS, KVBlockTablePlanner
from ecs.cluster import (
    InvalidationGossip,
    PrefixAffinityRouter,
    ShardReplica,
    StaleClaimError,
    StaleEpochError,
)


SEED = 2026122701


class RoutingTests(unittest.TestCase):
    def test_hot_prefix_never_exceeds_capacity(self):
        rng = random.Random(SEED)
        planner = KVBlockTablePlanner(block_size=16)
        for case in range(66):
            n, agents = 4 + case % 13, 32 + case % 33
            factor = rng.choice([1.0, 1.125, 1.25, 1.5])
            batch = agents if case % 2 else None
            router = PrefixAffinityRouter(
                [f"gpu-{i}" for i in range(n)], capacity_factor=factor, concurrent_agents=batch,
            )
            prefix = planner.plan(f"invariant {case}: " * 12).block_hashes
            workers = []
            for k in range(1, agents + 1):
                workers.append(router.reserve(prefix))
                limit = math.ceil((batch or k) * factor / n)
                self.assertLessEqual(max(router.loads.values()), limit, (case, k))
            self.assertEqual(sum(router.loads.values()), agents)
            rng.shuffle(workers)
            for worker in workers:
                router.release(worker)
            self.assertFalse(any(router.loads.values()))

    def test_parallel_reservations_and_external_loads(self):
        router = PrefixAffinityRouter(list("dcba"), capacity_factor=1, concurrent_agents=64)
        prefix = KVBlockTablePlanner().plan("x" * 256).block_hashes
        home = router.route(prefix)
        self.assertNotEqual(home, router.route(prefix, loads={home: 16}))
        self.assertEqual(router.route([], loads={"a": 3}), "b")
        with ThreadPoolExecutor(max_workers=16) as pool:
            workers = list(pool.map(router.reserve, [prefix] * 64))
            self.assertEqual(router.loads, dict.fromkeys("abcd", 16))
            with self.assertRaises(ValueError):
                router.reserve(prefix)
            list(pool.map(router.release, workers))
        self.assertEqual(router.route(prefix), home)
        with self.assertRaises(ValueError):
            router.release(home)

    def test_shuffled_turn_keeps_the_worker_that_served_an_overflow(self):
        # Distinct keys sharing a home must not swap places on every turn.
        router = PrefixAffinityRouter(["a", "b"], capacity_factor=1, concurrent_agents=2)
        first, second = [f"{1:064x}"], [f"{2:064x}"]
        home = router.route(first)
        self.assertEqual(router.route(second), home)
        self.assertEqual(router.reserve(first), home)
        overflow = router.reserve(second)
        self.assertNotEqual(home, overflow)
        router.release(home)
        router.release(overflow)
        self.assertEqual(router.reserve(second), overflow)
        self.assertEqual(router.reserve(first), home)
        self.assertEqual(router.route(second, loads={overflow: 1}), home)

    def test_consistent_ring_and_frozen_prefix(self):
        old = PrefixAffinityRouter(list("abcd"))
        same = PrefixAffinityRouter(list("dcba"))
        joined = PrefixAffinityRouter(list("ecbda"))
        planner = KVBlockTablePlanner(block_size=16)
        moved = 0
        for i in range(256):
            prefix = planner.plan(f"topic {i}: " * 16).block_hashes
            home = old.route(prefix)
            self.assertEqual(home, same.route(prefix))
            new_home = joined.route(prefix)
            if home != new_home:
                self.assertEqual(new_home, "e")
                moved += 1
        self.assertTrue(0 < moved < 256)
        mem = ECS(page_size=16)
        mem.pin_invariant("rule", "retain references")
        mem.observe_fact("facts", "trace " * 40)
        mem.slab.commit_turn(force_compact=True)
        prefixes = []
        for query in ("agent alpha" * 10, "agent beta" * 10):
            b = mem.step_prompt(query=query)
            prefixes.append(b.kv.block_hashes[:b.slab.frozen_prefix_tokens // b.kv.block_size])
        self.assertGreater(len(prefixes[0]), 1)
        self.assertEqual(*prefixes)
        self.assertEqual(old.route(prefixes[0]), old.route(prefixes[1]))

    def test_reject_bad_counters_and_digests(self):
        for workers in ([], ["a", "a"], ["  "]):
            with self.assertRaises(ValueError):
                PrefixAffinityRouter(workers)
        for factor in (False, 0.25, math.inf, math.nan):
            with self.assertRaises(ValueError):
                PrefixAffinityRouter(["a"], capacity_factor=factor)
        router = PrefixAffinityRouter(["a"])
        for loads in ({"a": True}, {"b": 0}, {"a": -1}):
            with self.assertRaises(ValueError):
                router.route([], loads=loads)
        for prefix in (["raw text"], ["0" * 63], ["A" * 64], ["0" * 64, "z" * 64]):
            with self.assertRaises(ValueError):
                router.reserve(prefix)
        self.assertEqual(router.loads, {"a": 0})


def graph_fixture() -> ECS:
    mem = ECS()
    mem.observe_fact("f", "first")
    mem.observe_fact("g", "second")
    mem.derive_claim("a", "a depends on f", depends_on=["f"])
    mem.derive_claim("b", "b depends on a", depends_on=["a"])
    mem.derive_claim("c", "c depends on g", depends_on=["g"])
    return mem


class ReplicaTests(unittest.TestCase):
    def test_seeded_replication_matches_local_causal_dag(self):
        rng = random.Random(SEED)
        for size in range(1, 257):
            mem = ECS()
            mem.observe_fact("changed", "v1")
            lanes = [["changed"], ["control"]]
            if size > 1:
                mem.observe_fact("control", "v1")
            # Reverse lexical order, with an independent branch and fan-in.
            for i in range(size - 2):
                lane = lanes[i % 2]
                parents = sorted({lane[-1], rng.choice(lane)})
                node = f"claim-{size - i:03}"
                mem.derive_claim(node, node, depends_on=parents)
                lane.append(node)
            writer = ShardReplica("s", mem.graph, writer=True)
            peer = ShardReplica("s", mem.graph)
            packet = writer.invalidate("changed")
            self.assertEqual(len(packet.words), math.ceil(size / 64))
            peer.fence(packet.epoch)
            if size > 2:
                with self.assertRaises(StaleEpochError):
                    peer.read_claim(lanes[0][-1])
            wire = json.loads(json.dumps(packet.to_dict()))
            self.assertTrue(peer.apply(InvalidationGossip.from_dict(wire)))
            stale = set(mem.observe_fact("changed", "v2").receipt.invalidated_claim_ids)
            self.assertEqual(stale, set(lanes[0][1:]))
            for claim in mem.graph.claims():
                if claim.id in stale:
                    with self.assertRaises(StaleClaimError):
                        peer.read_claim(claim.id)
                else:
                    read = peer.read_claim(claim.id, min_epoch=1)
                    self.assertEqual(read["claim"]["claim"], claim.claim)

    def test_claim_reads_include_detached_revision_pins(self):
        peer = ShardReplica("s", graph_fixture().graph)
        claim = peer.read_claim("b")["claim"]
        self.assertEqual(claim["requires"], [["a", 1]])
        claim["requires"][0][0] = "other"
        self.assertEqual(peer.read_claim("b")["claim"]["requires"], [["a", 1]])

    def test_lost_reordered_and_duplicate_gossip(self):
        graph = graph_fixture().graph
        writer = ShardReplica("s", graph, writer=True)
        peer = ShardReplica("s", graph)
        self.assertEqual(peer.read_claim("b")["epoch"], 0)
        first = writer.invalidate("f")
        second = writer.invalidate("g")
        with self.assertRaises(StaleEpochError):
            peer.read_claim("b", min_epoch=1)
        peer.fence(2)
        peer.fence(1)
        self.assertTrue(peer.apply(first))
        with self.assertRaises(StaleEpochError):
            peer.read_claim("c")
        self.assertTrue(peer.apply(second))
        self.assertFalse(peer.apply(second))
        self.assertFalse(peer.apply(first))
        other = ShardReplica("s", graph)
        self.assertTrue(other.apply(second))
        for replica in (writer, peer, other):
            self.assertEqual(replica.epoch, 2)
            for claim in "abc":
                with self.assertRaises(StaleClaimError):
                    replica.read_claim(claim)
        with self.assertRaises(ValueError):
            peer.invalidate("f")

    def test_wrong_snapshot_and_incomplete_packets_fail_atomically(self):
        mem = graph_fixture()
        for bad_slab in ("", " ", ".", "..", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                ShardReplica(bad_slab, mem.graph)
        writer = ShardReplica("s", mem.graph, writer=True)
        peer = ShardReplica("s", mem.graph)
        packet = writer.invalidate("f")
        self.assertEqual(packet.words, (0b01011,))  # a, b and f
        for bits in (0, 0b01001, 0b01111, 0b11011, 1 << 63):
            with self.assertRaises(ValueError):
                peer.apply(replace(packet, words=(bits,)))
        for bad in ({"words": ["00"]}, {"epoch": True}, {"epoch": -1}, {"epoch": 1 << 64}):
            with self.assertRaises(ValueError):
                InvalidationGossip.from_dict(packet.to_dict() | bad)
        mem.observe_fact("f", "new")
        newer = ShardReplica("s", mem.graph)
        with self.assertRaises(ValueError):
            newer.apply(packet)
        with self.assertRaises(StaleClaimError):
            newer.read_claim("b")
        self.assertEqual(peer.read_claim("b")["epoch"], 0)
        self.assertTrue(peer.apply(packet))
        for epoch in (1, 2):
            with self.assertRaises(ValueError):
                peer.apply(replace(packet, words=(0b10100,), epoch=epoch))
        self.assertEqual(peer.read_claim("c")["epoch"], 1)

    def test_internal_wsgi_rejects_bad_input_and_reports_fence(self):
        mem = graph_fixture()
        mem.derive_claim("λ", "unicode", depends_on=["f"])
        peer = ShardReplica("s", mem.graph)

        def request(method, path, epoch="0", data=b""):
            status = []
            body = peer({
                "REQUEST_METHOD": method, "PATH_INFO": f"/v1/slabs/s/{path}".encode().decode("latin-1"),
                "HTTP_X_ECS_MIN_EPOCH": epoch, "CONTENT_LENGTH": str(len(data)), "wsgi.input": io.BytesIO(data),
            }, lambda code, headers: status.append(int(code.split()[0])))
            return status[0], json.loads(b"".join(body))

        self.assertEqual(request("GET", "claims/λ")[0], 200)
        self.assertEqual(request("GET", "claims/λ", epoch="-1")[0], 400)
        self.assertEqual(request("POST", "gossip", data=b'{"words":[]}')[0], 400)
        self.assertEqual(request("GET", "claims/missing")[0], 404)
        peer.fence(3)
        self.assertEqual(request("GET", "claims/a"), (
            409, {"error": "stale_epoch", "slab_id": "s", "epoch": 0, "required_epoch": 3},
        ))
