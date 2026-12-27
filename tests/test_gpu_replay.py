"""Exercise measurement failures without representing fixtures as GPU observations."""

import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import unittest

from bench.gpu_replay import (
    ARMS,
    BLOCK,
    TURNS,
    Trial,
    VLLM_VERSION,
    validate_device,
    preflight,
    read_counters,
    resident_hits,
    verify_row,
)


class CacheMeasurementTests(unittest.TestCase):
    def test_final_token_and_all_prior_pages(self):
        prompt = list(range(32))
        other = [-1] + prompt[1:]
        self.assertEqual(
            list(
                resident_hits(
                    [prompt, prompt, prompt + [1], other, prompt + [2], prompt[:16], prompt[:17]], BLOCK
                )
            ),
            [0, 16, 32, 0, 32, 0, 16],
        )

    def test_previous_only_estimate_rejected_on_resurrection(self):
        traces = {}
        for arm in ARMS:
            entries = []
            for i in range(TURNS):
                value = 1 if i == 2 else i + 1
                entries.append(Trial(arm, i + 1, (value,) * 33, 0, 0, False))
            traces[arm] = entries
        with self.assertRaisesRegex(AssertionError, "turn 3.*all-prior=32"):
            preflight(traces)

    def test_real_counter_required_even_if_latency_looks_good(self):
        trial = Trial(ARMS[0], 2, tuple(range(32)), 16, 32, False)
        output = SimpleNamespace(
            finished=True,
            outputs=[SimpleNamespace(token_ids=[1])],
            prompt_token_ids=trial.ids,
            metrics=SimpleNamespace(first_token_latency=0.012),
        )
        with self.assertRaisesRegex(RuntimeError, "num_cached_tokens"):
            read_counters(trial, output, 20)
        output.num_cached_tokens = 0
        row = read_counters(trial, output, 20)
        self.assertEqual(row["ttft_ms"], 12)
        with self.assertRaisesRegex(AssertionError, "mismatch"):
            verify_row(row)
        output.num_cached_tokens = 16
        verify_row(read_counters(trial, output, 20))
        for invalid in (0, None, float("nan"), float("inf")):
            output.metrics.first_token_latency = invalid
            with self.assertRaisesRegex(RuntimeError, "first_token_latency"):
                read_counters(trial, output, 20)
        with self.assertRaisesRegex(AssertionError, "prompt"):
            read_counters(replace(trial, ids=trial.ids[1:]), output, 20)
        output.outputs = []
        with self.assertRaisesRegex(AssertionError, "one generated token"):
            read_counters(trial, output, 20)

    def test_missed_warmup_is_retained_and_never_creates_a_success_report(self):
        class NoCache:
            def generate(self, prompts, params, use_tqdm):
                return [
                    SimpleNamespace(
                        prompt_token_ids=prompts[0]["prompt_token_ids"],
                        finished=True,
                        outputs=[SimpleNamespace(token_ids=[11])],
                        num_cached_tokens=0,
                        metrics=SimpleNamespace(first_token_latency=0.012),
                    )
                ]

        vllm = SimpleNamespace(
            __version__=VLLM_VERSION, LLM=lambda **kw: NoCache(), SamplingParams=lambda **kw: kw
        )
        torch = SimpleNamespace(
            __version__="test",
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda: (7, 5),
                get_device_name=lambda device: "test fixture",
            ),
        )
        sample = Trial(ARMS[0], 1, tuple(range(64)), 0, 0, False)
        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ),
            patch.dict(sys.modules, torch=torch, vllm=vllm),
        ):
            dest = Path(folder)
            with self.assertRaisesRegex(AssertionError, "paged prefix mismatch"):
                validate_device({ARMS[0]: [sample]}, dest)
            self.assertFalse((dest / "gpu.json").exists())
            self.assertFalse((dest / "turns.csv").exists())
            with (dest / "probes.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["num_cached_tokens"] for r in rows], ["0", "0"])
            self.assertEqual(rows[-1]["predicted_cached_tokens"], "16")

    def test_plot_cannot_use_a_previous_audit(self):
        notebook = Path(__file__).resolve().parents[1] / "notebooks/colab_vllm_kv_parity.ipynb"
        source = next(
            c["source"] for c in json.loads(notebook.read_text())["cells"] if c["id"] == "plot"
        )
        with TemporaryDirectory() as folder:
            state = {"results": Path(folder), "audited": Path(folder) / "previous", "rows": []}
            with self.assertRaisesRegex(RuntimeError, "audit"):
                exec("".join(source), state)
            self.assertFalse((Path(folder) / "parity.png").exists())
