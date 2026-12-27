"""Probe directory scope, source invalidation, resource limits and parser inputs."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from context_mmu.tokenizer import ByteTokenizer
from context_mmu import workspace

SAMPLE = Path(__file__).resolve().parents[2] / "examples/dispatch"


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.root = self.parent / "source folder"
        self.root.mkdir()
        self.path = self.root / "file.py"
        self.path.write_text("def useful(): return 100\n", encoding="utf-8")
        self.ws = workspace.Workspace(self.root, ByteTokenizer())

    def test_reuse_reparse_relink_delete_even_with_same_size_and_clock(self):
        helper = self.root / "helper.py"
        helper.write_text("from file import useful\ndef caller(): return useful()\n")
        with patch.object(workspace, "parse_unit", wraps=workspace.parse_unit) as parse:
            first, text = self.ws.select("caller", 2048)
            self.assertEqual([r["atom_id"] for r in first["slices"]], ["file.py::useful", "helper.py::caller"])
            self.assertEqual(first["revision"], 1)
            self.assertEqual(self.ws.select("caller", 2048), (first, text))
            self.assertEqual(parse.call_count, 2)
            before = self.path.stat()
            self.path.write_text("def useful(): return 200\n")
            os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
            updated, body = self.ws.select("useful", 2048)
            self.assertEqual(updated["revision"], 2)
            self.assertIn("return 200", body)
            self.assertEqual(parse.call_count, 3)
            self.path.unlink()
            self.assertEqual(self.ws.select("useful", 2048)[0]["status"], "no_match")
            after = self.ws.select("caller", 2048)[0]
            self.assertEqual(after["revision"], 3)
            self.assertEqual(after["slices"][0]["requires"], [])
            self.assertEqual(parse.call_count, 3)

    def test_parse_failure_never_returns_stale_data(self):
        self.ws.select("useful", 4096)
        self.path.write_text("def unfinished(:")
        with self.assertRaises(SyntaxError):
            self.ws.select("useful", 4096)
        self.assertEqual(self.ws.revision, 1)
        self.path.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            self.ws.select("useful", 4096)
        self.path.write_text("def fixed(): return 100\n")
        self.assertEqual(self.ws.select("fixed", 4096)[0]["revision"], 2)

    def test_ignores_symlinks_generated_hidden_and_special_files(self):
        private = self.parent / "private"
        private.mkdir()
        (private / "other.py").write_text("def outside(): return 123\n")
        (self.root / "link.py").symlink_to(private / "other.py")
        (self.root / "link").symlink_to(private, target_is_directory=True)
        (self.root / ".hidden.py").write_text("def outside(): return 123\n")
        for folder in ("target", "node_modules", ".history", "venv"):
            (self.root / folder).mkdir()
            (self.root / folder / "other.py").write_text("def outside(): return 123\n")
        os.mkfifo(self.root / "pipe.py")
        self.assertEqual(self.ws.select("outside", 1024)[0]["status"], "no_match")
        self.assertEqual(self.ws.select("useful", 1024)[0]["status"], "ok")

    def test_replacing_the_root_requires_a_restart(self):
        self.ws.select("useful", 2048)
        self.root.rename(self.parent / "old")
        self.root.mkdir()
        self.path.write_text("def useful(): return 1\n")
        with self.assertRaisesRegex(ValueError, "root changed"):
            self.ws.select("useful", 2048)

    def test_git_scope_tracks_ignores_and_keeps_tracked_files(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.parent, capture_output=True, check=True)
        git("init", "-q")
        git("add", "source folder/file.py")
        hidden = self.root / "private.py"
        hidden.write_text("def ignored(): return 7\n")
        (self.parent / ".gitignore").write_text("*.py\n")
        self.assertEqual(self.ws.select("useful", 4096)[0]["status"], "ok")
        self.assertEqual(self.ws.select("ignored", 4096)[0]["status"], "no_match")
        (self.parent / ".gitignore").write_text("")
        self.assertEqual(self.ws.select("ignored", 4096)[0]["status"], "ok")

    def test_parent_scope_does_not_enter_nested_repositories(self):
        project = self.root / "project"
        project.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=project, check=True)
        (project / ".gitignore").write_text("generated.py\n")
        (project / "generated.py").write_text("def generated_only(): return 8\n")
        (project / "visible.py").write_text("def in_project(): return 9\n")
        for query in ("generated_only", "in_project"):
            self.assertEqual(self.ws.select(query, 4096)[0]["status"], "no_match")
        nested = workspace.Workspace(project, ByteTokenizer())
        self.assertEqual(nested.select("generated_only", 4096)[0]["status"], "no_match")
        self.assertEqual(nested.select("in_project", 4096)[0]["status"], "ok")

    def test_git_case_only_rename_uses_the_current_spelling(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        original = self.root / "Helpers" / "Module.py"
        original.parent.mkdir()
        original.write_text("def moved(): return 1\n")
        subprocess.run(["git", "add", "Helpers"], cwd=self.root, check=True)
        self.assertIn("return 1", self.ws.select("moved", 512)[1])
        lowered = original.with_name("module.py")
        original.rename(lowered)
        lowered.write_text("def moved(): return 2\n")
        original.parent.rename(self.root / "helpers")
        receipt, body = self.ws.select("moved", 512)
        self.assertEqual(receipt["matches"], ["helpers/module.py::moved"])
        self.assertIn("return 2", body)
        self.assertEqual(receipt["revision"], 2)

    def test_folded_names_do_not_grant_visibility_to_different_files(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        (self.root / ".gitignore").write_text("private.py\n")
        (self.root / "public.py").write_text("def public_fn(): return 7\n")
        (self.root / "private.py").write_text("def private_fn(): return 5\n")
        # Force a collision even on filesystems that do not permit both spellings.
        with patch.object(workspace, "_path_key", return_value="same"):
            self.assertEqual(self.ws.select("public_fn", 1024)[0]["status"], "ok")
            self.assertEqual(self.ws.select("private_fn", 1024)[0]["status"], "no_match")

    def test_size_limits_fail_before_serving_previous_revision(self):
        self.ws.select("useful", 2048)
        extra = self.root / "extra.py"
        extra.write_text("def other(): return 2\n")
        for name in ("MAX_FILES", "MAX_FILE", "MAX_TOTAL", "MAX_SYMBOLS", "MAX_PATTERN_BYTES"):
            with self.subTest(name=name), patch.object(workspace, name, 1):
                with self.assertRaises(ValueError):
                    self.ws.select("useful", 2048)
                self.assertEqual(self.ws.revision, 1)

    def test_mixed_tree_and_go_manifest(self):
        ws = workspace.Workspace(SAMPLE, ByteTokenizer())
        for query in ("ERR_EMPTY_BATCH", "ERR_DEBIT", "ERR_RESERVE", "ERR_PREVIEW_QUOTA"):
            receipt, text = ws.select(query, 4096)
            self.assertEqual(receipt["revision"], 1)
            self.assertIn(query, text)
            self.assertTrue(receipt["slices"][-1]["requires"])
        self.assertTrue(any("/model/limit.go::" in key for key in
                            ws.select("ERR_DEBIT", 4096)[0]["slices"][-1]["requires"]))
