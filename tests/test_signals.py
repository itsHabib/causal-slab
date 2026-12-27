import unittest

from context_mmu.signals import Signal, ResyncRequired


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.s = Signal(frozenset(["fast", "slow"]), capacity=2)

    def test_sleeping_reader(self):
        slow = self.s.cursor("slow")
        self.s.change("A", None, "waiting")
        fast = self.s.read("fast", 0, 100).cursor
        for i in range(100_000):
            self.s.change("B", str(i-1) if i else None, str(i))
            response = self.s.read("fast", fast, 100)
            self.assertEqual(response.prompt, f'["B", "{i}"]\n')
            fast = response.cursor
        for i in range(1_000_000):
            self.s.change(str(i), "ready", "ready")
        self.assertEqual(fast, 100001)
        self.assertEqual(self.s.read("fast", fast, 100).prompt, "")
        a = self.s.read("slow", slow, 17)
        self.assertEqual(a.prompt, '["A", "waiting"]\n')
        self.assertTrue(a.pending)
        b = self.s.read("slow", a.cursor, 17)
        self.assertEqual(b.prompt, '["B", "99999"]\n')
        self.assertFalse(b.pending)
        self.assertEqual(b.cursor, fast)

    def test_backpressure_and_replay(self):
        self.s.change("A", None, "é")
        self.s.change("B", None, "b")
        short = self.s.read("slow", 0, 11)
        self.assertEqual((short.prompt, short.cursor, short.pending), ("", 0, True))
        result = self.s.read("slow", 0, 12)
        self.assertEqual(result.prompt, '["A", "é"]\n')
        self.assertEqual(self.s.read("slow", 0, 12), result)

    def test_eviction_deletion_and_authorization(self):
        for k in "ABC":
            self.s.change(k, None, "ok")
        with self.assertRaises(ResyncRequired):
            self.s.read("slow", 0, 100)
        self.assertEqual(self.s.read("fast", 1, 100).cursor, 3)
        self.s.change("C", "ok", None)
        with self.assertRaises(ResyncRequired):
            self.s.read("fast", 3, 100)
        with self.assertRaises(PermissionError):
            self.s.read("unknown", 0, 100)
        self.assertEqual(self.s.read("slow", self.s.cursor("slow"), 100).prompt, "")
