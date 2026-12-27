import json
import unittest

from context_mmu.shared import Fact, SharedContext


class SharedTests(unittest.TestCase):
    def setUp(self):
        self.store = SharedContext()
        self.both = frozenset(["a", "b"])
        self.one = frozenset(["a"])
        self.source = Fact("s", "raw", "first 🚲", self.one)
        self.store.publish([self.source])
        self.store.publish([Fact("d", "derived", "hidden", self.both, requires=(("s", 1),))])
        self.store.publish([Fact("f", "final", "conclusion", self.both, requires=(("d", 2),))])

    def view(self, actor="a", budget=200):
        return self.store.read(actor, ["final"], budget)

    def test_indirect_visibility_and_reinsert(self):
        self.assertEqual(self.view("b").prompt, "")
        self.assertEqual(self.view().sources, (("s", 1), ("d", 2), ("f", 3)))
        self.store.publish([], remove=["s"])
        self.assertEqual(self.view().prompt, "")
        self.store.publish([self.source])
        self.assertEqual(self.view().prompt, "")

    def test_atomic_and_stale(self):
        before = self.view()
        with self.assertRaises(ValueError):
            self.store.publish([self.source], expected=2)
        with self.assertRaises(ValueError):
            self.store.publish([self.source, Fact("z", "y", "x", self.one, requires=(("s", 1),))])
        self.assertEqual(before, self.view())
        self.store.publish([Fact("s", "new", "changed", self.both)], expected=3)
        self.assertFalse(self.store.read("a", ["raw", "final"], 1000).prompt)

    def test_exact_budget_and_no_partial_dependencies(self):
        view = self.view()
        self.assertEqual(view.cost, len(view.prompt.encode()))
        self.assertEqual(self.view(budget=view.cost), view)
        self.assertEqual(self.view(budget=view.cost - 1).prompt, "")
        self.assertEqual(self.view(budget=0).cost, 0)

    def test_shared_dependency_and_skip(self):
        self.store.publish([Fact("g", "final", "other", self.one, 3, (("s", 1),)),
                            Fact("h", "final", "x"*500, self.one, 4)])
        self.assertEqual([json.loads(l)[0] for l in self.view().prompt.splitlines()], ["s","g","d","f"])

    def test_concurrent_update_during_packing(self):
        store = self.store
        class Codec:
            def encode(self, text):
                store.publish([], remove=["s"])
                return [0]
        result = store.read("a", ["final"], 1, tokenizer=Codec())
        self.assertEqual(result.snapshot, 3)
        self.assertEqual(result.cost, 1)
        self.assertFalse(self.view().prompt)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Fact("a","b","c","ab")
        with self.assertRaises(ValueError):
            self.store.read("a", "topic", 3)
        with self.assertRaises(ValueError):
            self.store.publish([self.source, self.source])

    def test_cached_page_revocation_and_move(self):
        first = self.store.read("a", ["raw"], 100)
        self.assertTrue(self.store.current(first))
        self.assertFalse(self.store.read("b", ["raw"], 100).prompt)
        self.store.publish([Fact("s", "raw", "redacted", frozenset(["b"]))])
        self.assertFalse(self.store.current(first))
        self.assertFalse(self.store.read("a", ["raw"], 100).prompt)
        self.assertIn("redacted", self.store.read("b", ["raw"], 100).prompt)
        self.store.publish([Fact("s", "moved", "fresh", self.both)])
        self.assertFalse(self.store.read("b", ["raw"], 100).prompt)

    def test_overlong_chain(self):
        for i in range(1200):
            deps = ((str(i-1), i+3),) if i else ()
            self.store.publish([Fact(str(i), "chain", "value", self.one, i, deps)])
        self.assertEqual(self.store.read("a", ["chain"], 0).prompt, "")
        self.assertEqual(self.store.read("a", ["chain"], 20).sources, (("0", 4),))

    def test_fanout(self):
        full, denied, tiny = self.store.fanout([
            ("a", ["final"], 1024), ("b", ["final"], 1024), ("a", ["raw"], 1)])
        self.assertTrue(full.prompt)
        self.assertFalse(denied.prompt or tiny.prompt)
        self.assertEqual({x.snapshot for x in (full, denied, tiny)}, {3})

    def test_fanout_under_updates(self):
        from concurrent.futures import ThreadPoolExecutor
        def write():
            for i in range(300):
                self.store.publish([Fact("v", "raw", str(i), self.both)])
        def read():
            for _ in range(200):
                packets = self.store.fanout((r, ["raw"], 300) for r in ("a", "b"))
                self.assertEqual(packets[0].snapshot, packets[1].snapshot)
                visible = tuple(x for x in packets[0].sources if x[0] == "v")
                self.assertEqual(visible, packets[1].sources)
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(fn) for fn in (read, write, read)]
            for task in tasks:
                task.result()

    def test_restored_text_does_not_restore_an_old_conclusion(self):
        self.assertTrue(self.view().prompt)
        self.store.publish([Fact("s", "raw", "other", self.one)])
        self.store.publish([self.source])
        self.assertEqual(self.view().sources, ())

    def test_stale_and_fresh_competitors(self):
        v = self.store.publish([Fact("s", "raw", "updated", self.both)])
        rev = self.store.publish([Fact("new", "final", "valid", self.both,
                                      requires=(("s", v),))])
        self.assertEqual(self.view().sources, (("s", v), ("new", rev)))

    def test_cross_reader_budget_boundary_with_framing(self):
        store = SharedContext()
        store.publish([Fact("E", "evidence", "é", self.one)])
        store.publish([Fact("R", "report", "R", self.both, requires=(("E", 1),))])
        expected = '["E", "é"]\n["R", "R"]\n'
        size = len(expected.encode("utf-8"))
        self.assertEqual([p.prompt for p in store.fanout(
            [(r, ["report"], b) for r, b in (("a", size), ("b", size),
                                              ("a", size), ("a", size-1))])],
                         [expected, "", expected, ""])
