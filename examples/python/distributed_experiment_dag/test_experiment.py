"""Independent fixture checks. The main program exercises the live workers."""
import json
import unittest

from examples.python.distributed_experiment_dag.experiment import (
    B, CONFORMAL, GBDT, LOOKUP, PARENTS, VERDICT, cohort, compute, seal,
)


class ExperimentTests(unittest.TestCase):
    def test_split_keeps_every_event_and_separates_venues(self):
        rows = cohort()
        splits = seal(rows)
        self.assertCountEqual(rows, [row for split in splits for row in split])
        venues = [{row[0] for row in split} for split in splits]
        self.assertEqual(list(map(len, venues)), [34, 17, 17])
        self.assertEqual(sum(map(len, venues)), len(set.union(*venues)))

    def test_correction_changes_the_decision_and_only_its_branch(self):
        def run(corrected):
            values = {}
            for stage, parents in PARENTS.items():
                value = compute(stage, [values[p] for p in parents], corrected=corrected)
                self.assertLessEqual(len(json.dumps(value, separators=(",", ":")).encode()), 4096)
                values[stage] = value
            return values

        old, new = run(False), run(True)
        self.assertEqual({s for s in old if old[s] != new[s]}, {B, GBDT, VERDICT})
        self.assertEqual(old[VERDICT], {"winner": LOOKUP, "utility": {LOOKUP: 10, GBDT: -37, CONFORMAL: 12}})
        self.assertEqual(new[VERDICT], {"winner": GBDT, "utility": {LOOKUP: 10, GBDT: 30, CONFORMAL: 12}})

    def test_promotion_requires_five_points_of_gain(self):
        for gain, expected in ((4, LOOKUP), (5, GBDT)):
            inputs = [{"utility": 12}, {"utility": 12 + gain}, {"utility": 0}]
            self.assertEqual(compute(VERDICT, inputs, corrected=True)["winner"], expected)
