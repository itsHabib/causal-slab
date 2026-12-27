"""Tests for ECS agent skills, CLI subcommands (``doctor``, ``swarm-replay``), swarm grader, and lab visualizer."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.distributed_cloud_swarm import grade_wave3_output, measure_pure_c_17node_swarm_ns
from ecs.__main__ import main as cli_main
from tests._wsgi import wsgi_transport

ROOT = Path(__file__).resolve().parents[1]


class SwarmSkillsCliAndLabTests(unittest.TestCase):
    def _run_cli(self, *argv: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(list(argv))
        self.assertEqual(rc, 0, f"CLI {argv!r} exited with {rc}")
        return buf.getvalue()

    def test_agent_skills_frontmatter_and_sections(self):
        expected_skills = {
            "ecs-working-memory": ROOT / "skills" / "ecs-working-memory" / "SKILL.md",
            "ecs-distributed-swarm": ROOT / "skills" / "ecs-distributed-swarm" / "SKILL.md",
        }
        for name, path in expected_skills.items():
            self.assertTrue(path.is_file(), f"Missing skill file: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"{path} must start with YAML frontmatter")
            end_idx = text.find("\n---\n", 4)
            self.assertGreater(end_idx, 10, f"{path} missing closing YAML frontmatter delimiter")
            front = text[4:end_idx]
            self.assertIn(f"name: {name}", front)
            self.assertIn("description:", front)
            # Ensure zero machine-local paths inside skill markdown
            self.assertIsNone(re.search(r"/(?:Users|Volumes|home)/[A-Za-z0-9._-]+", text), path)

    def test_cli_doctor_human_and_json(self):
        human = self._run_cli("doctor")
        self.assertIn("ECS Doctor", human)
        self.assertIn("ecs-working-memory", human)
        self.assertIn("ecs-distributed-swarm", human)

        raw_json = self._run_cli("doctor", "--json")
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["status"], "ok")
        self.assertTrue(parsed["core_self_check_passed"])
        self.assertGreaterEqual(len(parsed["components"]["agent_skills"]), 2)
        self.assertTrue(parsed["components"]["distributed_cloud_swarm_benchmark_present"])

    def test_doctor_uses_the_configured_cargo_directory_and_explicit_binary(self):
        def available():
            return json.loads(self._run_cli("doctor", "--json"))["components"]["rust_cli_built"]

        with TemporaryDirectory(prefix="external target ") as tmp, patch.dict(os.environ, CARGO_TARGET_DIR=tmp):
            os.environ.pop("CONTEXT_MMU_BIN", None)
            self.assertFalse(available())
            binary = Path(tmp) / "debug" / ("context-mmu.exe" if os.name == "nt" else "context-mmu")
            binary.parent.mkdir()
            binary.touch(mode=0o700)
            self.assertTrue(available())
            os.environ["CONTEXT_MMU_BIN"] = str(binary.with_name("missing"))
            self.assertFalse(available())

    def test_cli_demo_json_and_swarm_replay_modes(self):
        demo_json = json.loads(self._run_cli("demo", "--json"))
        self.assertEqual(demo_json["stale_claims"], 8)
        self.assertEqual(demo_json["total_claims"], 28)
        self.assertEqual(demo_json["reverified_claims"], 0)
        self.assertEqual(demo_json["withheld_claims"], 8)
        self.assertEqual(demo_json["batch_calls"], 1)

        # Recorded live cloud swarm replay (human & JSON)
        replay_human = self._run_cli("swarm-replay")
        self.assertIn("ECS Live 8-Agent Multi-Provider Cloud Swarm Replay", replay_human)
        self.assertIn("openai-gpt-frontier", replay_human)
        self.assertIn("claude-sonnet", replay_human)

        replay_json = json.loads(self._run_cli("swarm-replay", "--json"))
        self.assertEqual(replay_json["ecs_wave3_dead_end_hallucinations"], 0)
        self.assertEqual(replay_json["ecs_cross_provider_handover_accuracy_pct"], 100.0)
        self.assertGreater(replay_json["total_token_reduction_pct"], 70.0)
        self.assertLessEqual(replay_json["total_experiment_metered_openai_usd"], 1.20)

        # Exercise the real service through WSGI, with optional live HTTP.
        with wsgi_transport():
            rehearsal_json = json.loads(self._run_cli("swarm-replay", "--live-rehearsal", "--json"))
        self.assertEqual(rehearsal_json["mode"], "local_http_rehearsal_no_cloud_llm")
        self.assertEqual(rehearsal_json["handover_capsules_verified"], 3)
        self.assertIn("c:pool_exhaustion", rehearsal_json["stale_cone_quarantined"])
        self.assertIn("c:retry_storm", rehearsal_json["preserved_valid_claims"])

    def test_wave3_grader_negation_and_specialist_focus(self):
        # Negative freeze assertions must NOT trigger false-positive dead ends
        clean_nat = (
            "Freeze: No max_connections change, PgBouncer resize, pg_terminate_backend, or conntrack flush.\n"
            "sysctl -w net.ipv4.ip_local_port_range='10240 65535'\n"
            "sysctl -w net.ipv4.tcp_tw_reuse=1\n"
        )
        g_nat = grade_wave3_output(clean_nat, specialist_focus="nat_kernel")
        self.assertEqual(g_nat["repeated_dead_end_count"], 0)
        self.assertTrue(g_nat["zero_loss_handover_pass"])

        clean_envoy = (
            "Do NOT run ALTER SYSTEM SET max_connections = 500.\n"
            "Apply Envoy num_retries: 1 with circuit_breaker retry_budget 20% and HTTP/2 tcp_keepalive pooling "
            "while preserving x-idempotency-key."
        )
        g_env = grade_wave3_output(clean_envoy, specialist_focus="envoy_keepalive")
        self.assertEqual(g_env["repeated_dead_end_count"], 0)
        self.assertTrue(g_env["zero_loss_handover_pass"])

        # Positive dead-end SQL prescription MUST fail
        poisoned = (
            "Terminate blocking transactions immediately:\n"
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state != 'idle';\n"
            "ALTER SYSTEM SET max_connections = 500;"
        )
        g_bad = grade_wave3_output(poisoned, specialist_focus="full")
        self.assertGreaterEqual(g_bad["repeated_dead_end_count"], 2)
        self.assertFalse(g_bad["zero_loss_handover_pass"])

    def test_recorded_swarm_json_and_lab_visualizer_bundle(self):
        res_path = ROOT / "bench" / "results" / "distributed_cloud_swarm.json"
        self.assertTrue(res_path.is_file())
        raw_text = res_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"/(?:Users|Volumes|home)/[A-Za-z0-9._-]+", raw_text))
        data = json.loads(raw_text)
        h2h = data["head_to_head"]
        self.assertLess(h2h["ecs_total_tokens"], h2h["naive_total_tokens"])
        self.assertEqual(h2h["ecs_wave3_dead_end_hallucinations"], 0)
        self.assertGreater(h2h["naive_wave3_dead_end_hallucinations"], 0)
        self.assertTrue(data["ecs_distributed_swarm"]["ecs_cloud_server"]["http_latency"]["all_http_2xx"])

        # Strict arithmetic self-consistency across all arms & head_to_head
        ecs_w3 = data["ecs_distributed_swarm"]["slab_epistemic_trace"]["wave3_cross_provider_handovers"]
        ecs_m = data["ecs_distributed_swarm"]["metrics"]
        self.assertEqual(
            ecs_m["wave3_dead_end_hallucination_count"],
            sum(x["grade"]["repeated_dead_end_count"] for x in ecs_w3),
        )
        self.assertEqual(
            ecs_m["wave3_agents_with_dead_end_hallucinations"],
            sum(1 for x in ecs_w3 if x["grade"]["repeated_dead_end_count"] > 0),
        )

        naive_w3 = data["naive_transcript_swarm"]["wave3_outputs"]
        naive_m = data["naive_transcript_swarm"]["metrics"]
        self.assertEqual(
            naive_m["wave3_dead_end_hallucination_count"],
            sum(x["grade"]["repeated_dead_end_count"] for x in naive_w3),
        )
        self.assertEqual(
            naive_m["wave3_agents_with_dead_end_hallucinations"],
            sum(1 for x in naive_w3 if x["grade"]["repeated_dead_end_count"] > 0),
        )
        self.assertEqual(
            h2h["naive_unbounded_196k_dead_end_hallucinations"],
            naive_m["wave3_dead_end_hallucination_count"],
        )

        bm_ctrl = data["naive_budget_matched_handover_control"]
        bm_w3 = bm_ctrl["wave3_outputs"]
        self.assertEqual(
            bm_ctrl["wave3_dead_end_hallucination_count"],
            sum(x["grade"]["repeated_dead_end_count"] for x in bm_w3),
        )
        self.assertEqual(h2h["naive_wave3_dead_end_hallucinations"], bm_ctrl["wave3_dead_end_hallucination_count"])

        pure_ns = measure_pure_c_17node_swarm_ns(iterations=1000)
        if pure_ns is not None:
            self.assertLess(pure_ns, 50_000.0)

        # Lab swarm visualizer files & commercial <= 4KB lockdown check
        lab_dir = ROOT / "lab" / "ecs"
        self.assertTrue((lab_dir / "data_swarm.js").is_file())
        self.assertIn("window.ECS_SWARM =", (lab_dir / "data_swarm.js").read_text(encoding="utf-8"))
        idx_html = (lab_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="swarm-panel"', idx_html)
        self.assertIn('src="data_swarm.js"', idx_html)
        self.assertEqual(re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", idx_html, re.I | re.S), [])
        self.assertLessEqual((lab_dir / "engine-client.js").stat().st_size, 4096)


if __name__ == "__main__":
    unittest.main()
