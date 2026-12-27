"""Compare marker optimization with explicit scoring of each possible placement."""
from itertools import combinations
from random import Random
import unittest

from context_mmu.markers import optimal_breakpoints, reachable_hit


def brute_force(ends, forecasts, previous, minimum, read, write):
    allowed = [i for i, end in enumerate(ends) if end >= minimum]
    best, plan = 0, []
    # Ascending count and then combinations order implement the two tie breaks.
    for count in range(1, 5):
        for markers in combinations(allowed, count):
            hit_indices = [i for i in previous if any(i <= j < i + 20 for j in markers)]
            hit = max((ends[k] for k in hit_indices), default=0)
            value = 10_000 * (hit * (write - read) - ends[markers[-1]] * (write - 100))
            prefix = 0
            for j in markers:
                value += (ends[j] - prefix) * forecasts[j] * (100 - read)
                prefix = ends[j]
            if value > best:
                best, plan = value, list(markers)
    return plan


class MarkerTests(unittest.TestCase):
    def test_empty_floor_premium_and_hit(self):
        self.assertEqual(optimal_breakpoints([], [], [], 1024, 10, 125), [])
        self.assertEqual(optimal_breakpoints([1023], [10_000], [], 1024, 10, 125), [])
        self.assertEqual(optimal_breakpoints([1024], [10_000], [], 1024, 10, 125), [0])
        self.assertEqual(optimal_breakpoints([1024], [0], [], 1024, 10, 125), [])
        self.assertEqual(optimal_breakpoints([1024], [0], [0], 1024, 10, 125), [0])
        self.assertEqual(optimal_breakpoints([1024], [2500], [], 1024, 0, 125), [])
        self.assertEqual(optimal_breakpoints([1024], [2501], [], 1024, 0, 125), [0])
        self.assertEqual(reachable_hit([1024], [], [0]), 0)
        self.assertEqual(reachable_hit([1024], [0], []), 0)

    def test_twenty_positions_count_the_current_block(self):
        ends = list(range(1024, 1045))
        self.assertEqual(reachable_hit(ends, [0], [19]), 1024)
        self.assertEqual(reachable_hit(ends, [0], [20]), 0)
        self.assertEqual(reachable_hit(ends, [0, 1, 5], [1, 20]), 1029)
        self.assertEqual(optimal_breakpoints(ends[:-1], [10_000]*20, [0], 1024, 10, 125), [19])
        self.assertEqual(optimal_breakpoints(ends, [10_000]*21, [0], 1024, 10, 125), [0, 20])

    def test_four_markers_and_ties(self):
        ends = [100, 200, 300, 400, 500]
        survival = [10_000, 9800, 9600, 9400, 9200]
        self.assertEqual(optimal_breakpoints(ends, survival, [], 0, 10, 125), [0, 1, 2, 4])
        self.assertEqual(optimal_breakpoints(ends, [10_000]*5, [], 0, 10, 100), [4])
        self.assertEqual(optimal_breakpoints(ends, [10_000]*5, [4], 0, 100, 100), [])

    def test_large_exact_costs(self):
        end = (1 << 64) - 1
        write = (1 << 32) - 1
        self.assertEqual(optimal_breakpoints([end], [10_000], [], 0, 0, write), [])
        self.assertEqual(optimal_breakpoints([end], [10_000], [0], 0, 0, write), [0])

    def test_agrees_with_exhaustive_oracle(self):
        r = Random(4037)
        for _ in range(800):
            n = r.randrange(1, 12)
            ends = sorted(r.sample(range(1, 80), n))
            survival = sorted([r.randrange(11)*1000 for _ in ends], reverse=True)
            minimum = r.randrange(20)
            eligible = [j for j, end in enumerate(ends) if end >= minimum]
            previous = sorted(r.sample(eligible, r.randrange(min(4, len(eligible)) + 1)))
            args = ends, survival, previous, minimum, r.randrange(101), r.randrange(100, 201)
            self.assertEqual(optimal_breakpoints(*args), brute_force(*args), args)
        # Deliberately wide gaps exercise expiration inside the DP.
        for previous in ([0, 2, 5, 8], [2], [0, 5, 17, 22]):
            args = list(range(1, 26)), [10_000 - i*200 for i in range(25)], previous, 1, 10, 125
            self.assertEqual(optimal_breakpoints(*args), brute_force(*args), args)

    def test_rejects_malformed_inputs(self):
        invalid = [
            ([1], [], [], 1, 10, 125),
            ([0], [1000], [], 1, 10, 125),
            ([2, 2], [1000, 500], [], 1, 10, 125),
            ([1, 2], [1000, 1001], [], 1, 10, 125),
            ([1], [10_001], [], 1, 10, 125),
            ([1], [0], [0], 2, 10, 125),
            ([1], [0], [1], 1, 10, 125),
            ([1], [0], [0, 0], 1, 10, 125),
            ([1], [0], [], 1, 101, 125),
            ([1], [0], [], 1, 10, 99),
            ([1], [True], [], 1, 10, 125),
            ([1], [0], [], -1, 10, 125),
            ([1], [0], [], 1, 10, 1 << 32),
            ([1 << 64], [0], [], 1, 10, 125),
        ]
        for args in invalid:
            with self.assertRaises(ValueError, msg=str(args)):
                optimal_breakpoints(*args)
        with self.assertRaises(ValueError):
            reachable_hit([1, 2], [1], [1, 0])
        with self.assertRaises(ValueError):
            reachable_hit([1, 2, 3, 4, 5], [0, 1, 2, 3, 4], [])
