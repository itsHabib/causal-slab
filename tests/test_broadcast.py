from unittest import TestCase
from context_mmu.shared import Fact, SharedContext
from bench.decisions import trial


class SharedPromptTests(TestCase):
    def test_decisions(self):
        self.assertEqual(trial(), ((24, 8), (48, 24), (48, 24)))

    def test_entire_audience_and_dependencies(self):
        db = SharedContext()
        both = frozenset("ab")
        db.publish([Fact("x", "one", "hidden", frozenset("a")), Fact("y", "one", "é", both)])
        db.publish([Fact("z", "two", "visible?", both, requires=(("x", 1),))])
        requests = [("a", ["z"], 9), ("b", ["y"], 1)]
        self.assertEqual(db.broadcast(requests, 100).sources, (("y", 1),))
        self.assertFalse(db.broadcast(requests, 11).prompt)
        single = db.broadcast(requests[:1], 100)
        self.assertEqual(single.sources, (("x", 1), ("z", 2)))
        self.assertFalse(db.broadcast(requests[:1], single.cost-1).prompt)
        db.publish([Fact("x", "one", "ok", both)])
        self.assertFalse(db.broadcast(requests[:1], 100).prompt)

    def test_repeated_need_and_ties(self):
        db = SharedContext()
        db.publish([Fact(k, "x", "1", frozenset("a")) for k in "abc"])
        needs = [("a", ["b"], 1), ("a", ["c"], 1), ("a", ["c"], 1)]
        self.assertEqual(db.broadcast(needs, 11).sources, (("c", 1),))
        self.assertEqual(db.broadcast(needs[::-1], 11), db.broadcast(needs, 11))
        with self.assertRaises(ValueError):
            db.broadcast([("a", ["b"], -1)], 100)

    def test_high_density_singleton_fragments_remaining_space(self):
        self.assertEqual(trial(7), ((28, 8), (48, 24), (48, 24)))

    def test_full_and_greedy_paths(self):
        db = SharedContext()
        db.publish([Fact(k, "x", "v", frozenset("a")) for k in "abcdefghijklmnop"])
        needs = [("a", [k], i+1) for i, k in enumerate("abcdefghijklmnop")]
        self.assertEqual(db.broadcast(needs, 11).sources, (("p", 1),))
        self.assertEqual(len(db.broadcast(needs, 1000).sources), 16)

    def test_random_against_all_subsets(self):
        import random
        import json
        from itertools import combinations
        rng = random.Random(1138)
        keys = "abcdefg"
        for _ in range(100):
            db = SharedContext()
            facts = [Fact(k, "one", "ü"*rng.randint(1, 4), frozenset("a")) for k in keys]
            db.publish(facts)
            costs = {f.key: len((json.dumps([f.key, f.text], ensure_ascii=False)+"\n").encode())
                     for f in facts}
            needs = [("a", set(rng.sample(keys, rng.randint(1, 4))), rng.randint(1, 8))
                     for _ in range(10)]
            budget = rng.randint(8, 100)
            result = db.broadcast(needs, budget)
            def score(chosen):
                return sum(w for _, req, w in needs if req <= chosen)
            best = max(score(set(c)) for n in range(8) for c in combinations(keys,n)
                       if sum(costs[k] for k in c) <= budget)
            self.assertEqual(score(set(dict(result.sources))), best)
            self.assertEqual(result.cost, len(result.prompt.encode()))
            self.assertLessEqual(result.cost, budget)
