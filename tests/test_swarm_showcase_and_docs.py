"""Exercise the offline build without depending on a completed benchmark."""
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts import build_swarm_showcase as showcase
from scripts.prepare_public_repo import FORBIDDEN_TOKEN_SHA256_16


class SwarmShowcaseTests(unittest.TestCase):
    def test_guide(self):
        guide = showcase.GUIDE.read_text(encoding="utf-8")
        for title in ("The 4-Signal Litmus Test", "Multi-Step AI Agents & Tool Queues",
                      "Low-Latency Market / Event Shields", "Multi-Agent Swarms & Shared Blackboards",
                      "Incremental Build, Verification & Release Readiness Graphs",
                      "When NOT to Use Causal Slab", "Quick Start Decision Map"):
            self.assertIn(title, guide)
        # Follow the public-repo scanner's convention for private vocabulary.
        excluded = FORBIDDEN_TOKEN_SHA256_16 | {
            "039d6add7ee0b6cf", "77471fa8a1acf066", "32bb6c683453cf80", "b42af83cf8fd6302",
            "06c8aaa93d80a768", "e2916a10b9a9c4a0", "707a3c64c7c00e52", "46ab93e26a005f56",
            "2afe5e26e9c8cbec", "8efdf55724c97710", "ac22ed1d06fe7b0c", "b035102d1606b070",
            "004e10cac0e5269f", "7f27fbfd9e241df1", "29b7ed6da42cbfb7", "fc6483bf47262029",
            "9957ca4a11ef9af3",
        }
        words = set(re.findall(r"[a-z0-9_-]+", guide.lower()))
        for word in words.union(re.findall(r"[a-z0-9]+", guide.lower())):
            self.assertNotIn(hashlib.sha256(word.encode()).hexdigest()[:16], excluded, word)
        targets = set(re.findall(r"\]\(([^)]+)\)", guide))
        self.assertTrue({"../README.md", "slabd.md", "autograph.md", "studio.md"} <= targets)
        targets.add(re.search(r"^\[runbook\]: (\S+)", guide, re.M)[1])
        for target in targets:
            path, _, fragment = target.partition("#")
            file = showcase.GUIDE.parent / path if path else showcase.GUIDE
            self.assertTrue(file.is_file(), target)
            if fragment:
                headings = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), re.M)
                self.assertIn(fragment, [h.lower().replace(" ", "-") for h in headings])

    def test_offline_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # A copy forces missing inputs even after live reports have landed.
            (root / "scripts").mkdir()
            script = shutil.copy(showcase.__file__, root / "scripts")
            out = root / "demo.html"
            cmd = [sys.executable, "-B", script, "--out", str(out)]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            cmd.append("--sample-fallback")
            blocked = subprocess.run(cmd + ["--update-doc"], capture_output=True, text=True)
            self.assertIn("Sample data cannot update the guide", blocked.stderr)
            subprocess.run(cmd, check=True, capture_output=True)
            html = out.read_text(encoding="utf-8")
        for token in ("<!doctype html>", "#FAF8F4", "flight-recorder.html", "workers.html",
                      "Sample data only", '"sample":true', "connect-src 'none'", 'type="range"'):
            self.assertIn(token, html)
        self.assertNotRegex(html, r"(?i)https?://|(?:src|href)=[\"']//|\bfetch\(")
        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertEqual(len(scripts), 1)
        self.assertIn("script-src 'sha256-" + showcase.digest(scripts[0]) + "'", html)
        subprocess.run(["node", "--check", "-"], input=scripts[0], text=True, check=True)

    def test_projection_joins_clocks_and_keeps_outcomes_distinct(self):
        results, trace = showcase.sample()
        projection = showcase.replay(results, trace)
        self.assertEqual(len(projection["groups"]), 8)
        probe, action, _, _, retry = projection["events"][:5]
        self.assertEqual(len(probe["modes"]["causal_slab"]["cone"]), 24)
        self.assertEqual(action["path"], ["fact:000", "claim:000", "claim:064", "action:000"])
        modes = action["modes"]
        self.assertEqual(modes["causal_slab"]["clock"], 1)
        self.assertEqual(modes["causal_slab"]["outcome"], "BLOCKED STALE")
        self.assertEqual(modes["naive"]["outcome"], "STALE EXECUTED!")
        self.assertEqual(modes["full_reverify"]["count"], 192)
        self.assertEqual(retry["modes"]["causal_slab"]["outcome"], "RULED OUT SKIPPED")
        trace["seed"] = 42
        with self.assertRaisesRegex(ValueError, "disagree"):
            showcase.replay(results, trace)

    def test_table_is_bounded_and_repeatable(self):
        results, trace = showcase.sample()
        rows = showcase.scoreboard(results)
        doc = f"before\n{showcase.START}\nold\n{showcase.END}\nafter"
        link = "../benchmarks/swarm_16_agents/README.md"
        updated = showcase.update_guide(doc, rows, link)
        self.assertEqual(updated, showcase.update_guide(updated, rows, link))
        self.assertTrue(updated.startswith("before\n" + showcase.START))
        self.assertTrue(updated.endswith(showcase.END + "\nafter"))
        self.assertIn("85.0%", updated)
        self.assertIn("220.20", updated)  # 210 MiB in decimal MB
        self.assertIn(link, updated)
        results["workers"]["naive"][0]["timeline"][0]["clock"] = "</script><script>alert(1)</script>"
        self.assertEqual(showcase.build(results, trace, True).count("</script>"), 1)


if __name__ == "__main__":
    unittest.main()
