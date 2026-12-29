# Can a late model result reverse a corrected decision?

An events team is choosing when to send an extra shuttle. One experiment used page views where it needed reservations. Two workers still have the old results in hand when a third corrects that input. Then the primary daemon dies. This example checks whether the team can trust the final decision and how much work it can reuse.

Run from the repository root with Python 3.10+ and Go 1.22+ on a supported Unix system. The default uses pipes, six Python worker processes and two temporary `slabd` processes. No data download or external Python package is required.

```sh
python3 -B examples/python/distributed_experiment_dag/main.py
```

Add `--json` for the evidence, `--race` for Go's race detector, or `--tcp` for loopback HTTP.

## What the workers compute

The synthetic cohort contains 204 events at 68 venues. The group seal assigns each venue to exactly one split, so training, calibration and evaluation use different venues. Each stage saves its complete result in the graph. Workers read their target and all direct inputs together before computing.

| Matrix | Input | Model |
| --- | --- | --- |
| A | Typical attendance | Lookup table by decile |
| B | Page views, corrected to reservations | Twelve gradient-boosted decision stumps |
| C | Inquiries | Lookup table with a split conformal prediction set |

Sending a shuttle earns two points at a crowded event and costs three at a quiet one. Staying put earns zero. The first two models send when estimated crowd probability exceeds 60%. The third sends only when its prediction set contains just the crowded class. The verdict replaces the lookup policy only for a gain of at least five points on the evaluation split. The fixed fixture changes the boosted model's score from −37 to 30 while the lookup policy scores 10. These scores illustrate a cache correction on synthetic data.

## What has to pass

1. The boosted model and final verdict pause before publishing. Editing B clears both results. Both attempted commits must receive `StaleObservation` **before** failover.
2. A corrected model pauses across a primary kill, standby promotion and rejoin. Even with unchanged inputs its original pin must fail. All nine stages must preserve their values, freshness, epochs, input versions and commit counts across promotion.
3. Only B, the boosted model and the verdict run again. The group seal and matrices A and C each retain their original value and single commit. Repeating the corrected run must hit every cache entry.
4. The same workers rebuild the corrected graph in a separate empty namespace. All nine values must agree byte for byte.

One compute unit is one stage evaluation. Stages have different costs. The scheduled repair computes three of nine stages, saving six. The whole incident computes six, including three rejected results, saving three against a cold rebuild. The incremental and cold wall times cover the scheduled stages, including cache reads and commits. The incident time also includes the three deliberately rejected jobs, checks during the incident, failover and rejoin. Process startup and initial registration are outside these timers. A negative time saving means the incremental run was slower.

For the fixture, split and decision checks alone, run `python3 -B -m unittest discover -s examples/python/distributed_experiment_dag -v`.
