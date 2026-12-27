"""Requires an installed in-process Rust extension. Never skips missing builds."""
from fractions import Fraction
import unittest

from context_mmu import Engine
from scripts.differential import trace


class NativeTests(unittest.TestCase):
    def test_reference_and_native(self):
        for i in range(100):
            config, turns = trace(288, i)
            config["solver"] = ("auto", "celf")[i%2]
            rust = Engine(config,backend="rust")
            python = Engine(config,backend="python")
            for j,turn in enumerate(turns):
                with self.subTest(i=i,turn=j):
                    self.assertEqual(rust.step(turn),python.step(turn))

    def test_native_auto_exact_matches_fallback_and_rollback(self):
        wide = 2**100 + 5
        cfg = dict(arena=dict(boot_blocks=[["boot",1,"work"]], hard_token_cap=200,
                              profile=dict(provider="anthropic",min_prefix_tokens=1),
                              tokenizer=dict(kind="demo")),
                   atoms=[dict(atom_id="fix", lods=[dict(level=0,tokens=1,scale=1.0,content="local")])],
                   intervals=[dict(metric="id",lo=wide,hi=wide,atom_id="fix"),
                              dict(metric="ratio",lo="1/3",hi="1/3",atom_id="fix")])
        reference = Engine(cfg, backend="python")
        native = Engine(cfg)
        self.assertEqual(native.backend,"rust")
        for engine in (native,reference):
            self.assertEqual(engine.pack(50,{"fix":1.})["slices"][0]["content"],"local")
            with self.assertRaises(ValueError):
                engine.step(dict(upserts=[dict(key="x",tokens=1,content="x"*201)],
                                 observations=[2],turn_timestamp=100))
        for now in (1,301,602):
            turn = dict(metrics={"id":wide,"ratio":Fraction(1,3)}, event_text="bench",
                        turn_timestamp=now, observations=[4])
            got = native.step(turn)
            self.assertIn("fix",got["reflex_scores"])
            self.assertEqual(got,reference.step(turn))
            self.assertEqual(got["receipt"]["cache"]["cold_wake"],now==602)
