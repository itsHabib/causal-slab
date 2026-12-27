import json
from random import Random
from unittest import TestCase

from context_mmu.shared import Fact, SharedContext


class BlockTest(TestCase):
    def test_moving_permissions(self):
        rng = Random(851)
        index = SharedContext()
        records = {}

        def fact(key, priority):
            return Fact(str(key), "x", "é" * rng.randint(1, 20),
                        frozenset(rng.choice(["A", "B", "AB"])), priority)

        initial = [fact(i, i % 7) for i in range(1024)]
        index.publish(initial)
        records.update({f.key: (1, f) for f in initial})
        index.fanout([("A", ["x"], 80), ("B", ["x"], 80)])
        for i in range(100):
            changes = [fact(2000+i*4+j, 3) for j in range(4)]
            changes.append(fact(7, rng.choice([-1, 10, 3])))
            remove = [str(i*8+j) for j in range(8) if i*8+j != 7]
            rev = index.publish(changes, remove=remove)
            for k in remove:
                records.pop(k)
            records.update({f.key: (rev, f) for f in changes})
            ordered = sorted(records.values(), key=lambda item: (-item[1].priority, item[1].key))
            for reader in "AB":
                budget = rng.choice([11, 22, 64, 65, 200, 5000])
                remaining = budget
                expected = []
                for version, f in ordered:
                    if reader not in f.readers:
                        continue
                    size = len((json.dumps([f.key, f.text], ensure_ascii=False)+"\n").encode())
                    if size <= remaining:
                        expected.append((f.key, version))
                        remaining -= size
                packet = index.read(reader, ["x"], budget)
                self.assertEqual(packet.sources, tuple(expected))
                self.assertEqual(packet.cost, budget-remaining)
