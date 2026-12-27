"""Exercise the same portable receipt and snapshot contract as the Go SDK."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, PropertyMock

from ecs import ECS
from ecs.repo_bridge import record_test, sync_files, sync_repo


class RepoBridgeTests(unittest.TestCase):
    def setUp(self):
        self.mem = ECS()

    def test_shared_scenario(self):
        fixture = Path(__file__).resolve().parents[1] / "sdk/go/repobridge/testdata/parity.json"
        case = json.loads(fixture.read_text(encoding="utf-8"))
        for step in case["steps"]:
            if "claim" in step:
                self.mem.derive_claim(step["claim"], step["claim"], depends_on=step["depends_on"])
                continue
            if "test" in step:
                result = record_test(self.mem, **step["test"])
            else:
                result = sync_files(self.mem, step["files"], symbols=step.get("symbols"))
            self.assertEqual(result, step["expected"])
        g = self.mem.graph
        self.assertEqual({f.id: f.full_content for f in g.facts()}, case["facts"])
        self.assertEqual([c.id for c in g.valid_claims()], ["sibling"])
        self.assertEqual(g.get_invariant("inv:count").predicate_desc, "Preserve the input count")
        dead, = g.ruled_out_ledger()
        self.assertEqual((dead.id, dead.rev, dead.description), ("hyp:equal", 1, "The counts match"))
        self.assertEqual(dead.falsifying_trace, "assert 2 == 3")
        self.assertEqual(dead.evidence_refs, (("test:suite/a%20%5B2%5D", 1),))

    def test_scope_deletion_and_recreation(self):
        m = self.mem
        m.observe_fact("file:manual", "outside bridge")
        sync_files(m, {"a": b"", "b": b"\xff"}, symbols={"a": {"f": "v"}, "b": {"g": "v"}})
        self.assertEqual(m.graph.get_fact("repo:file:a").full_content, "sha256:" + hashlib.sha256(b"").hexdigest())
        self.assertEqual(sync_files(m, {"unknown": None})["changed"], [])
        self.assertEqual(sync_files(m, {"a": b""}, symbols={"a": {}})["changed"], [["repo:symbol:a#f", 2]])
        m.derive_claim("based-on-g", "g still present", depends_on=["repo:symbol:b#g"])
        self.assertEqual(sync_files(m, {"a": b""}, snapshot=True), {
            "changed": [["repo:file:b", 2], ["repo:symbol:b#g", 2]],
            "stale_cone": ["based-on-g"],
        })
        self.assertEqual(m.graph.get_fact("repo:symbol:b#g").full_content, "deleted")
        self.assertEqual(m.graph.get_fact("file:manual").rev, 1)
        self.assertEqual(sync_files(m, {"b": None})["changed"], [])
        self.assertEqual(sync_files(m, {"b": b"\xff"}, symbols={"b": {"g": "v"}})["changed"],
                         [["repo:file:b", 3], ["repo:symbol:b#g", 3]])
        self.assertEqual(sync_files(m, {"b": b"\x00"})["changed"], [["repo:file:b", 4], ["repo:symbol:b#g", 4]])
        self.assertEqual(m.stale_cone(), ("based-on-g",))

    def test_invalid_input_does_not_partially_apply(self):
        m = self.mem
        for path in ("", "/etc", "a//b", "a/./b", "a/../b", "C:/tmp", "a\\b", "a\nb", "a\0b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                sync_files(m, {"safe": "x", path: "x"})
        with self.assertRaises(ValueError):
            sync_files(m, {"safe": "x"}, symbols={"elsewhere": {"x": "v"}})
        with self.assertRaises(ValueError):
            sync_files(m, {"safe": None}, symbols={"safe": {"x": "v"}})
        with self.assertRaises(ValueError):
            sync_files(m, {"safe": "x"}, snapshot="false")
        m.pin_invariant("repo:file:z", "conflicting kind")
        with self.assertRaises(ValueError):
            sync_files(m, {"a": "x", "z": "x"})
        self.assertFalse(m.graph.facts())
        ignored = [".git/config", "sub/.GIT/HEAD", "logs.db-shm", "store.sqlite3-journal", "a.tmp",
                   "state.sqlite-wal", "tmp/copy", "x~", "sub/._copy", ".DS_Store"]
        ignored.extend(["state", "state-wal", "state-shm", "state-journal"])
        with patch.object(ECS, "store_path", create=True, new_callable=PropertyMock, return_value=str(Path.cwd() / "state")):
            self.assertEqual(sync_files(m, dict.fromkeys(ignored, "ignored"))["changed"], [])

    def test_receipts_and_explicit_falsification(self):
        # Run the check in the caller. The SDK sees only the receipt.
        check = subprocess.run([sys.executable, "-I", "-B", "-c", "assert 2 == 3, 'count mismatch'"],
                               capture_output=True, text=True)
        self.assertNotEqual(check.returncode, 0)
        trace = check.stderr.strip()
        self.assertIn("count mismatch", trace)
        m = self.mem
        result = record_test(m, "counts", passed=False, trace=trace)
        self.assertEqual(result["changed"], [["test:counts", 1]])
        self.assertFalse(m.graph.ruled_out_ledger())
        self.assertEqual(m.graph.get_fact("test:counts").full_content,
                         "failed sha256:" + hashlib.sha256(trace.encode()).hexdigest())
        args = dict(passed=False, trace=trace, hypothesis_id="hyp:count", description="Counts match",
                    invariants={"inv:count": "Keep duplicates"})
        self.assertEqual(record_test(m, "counts", **args)["changed"], [["hyp:count", 1], ["inv:count", 1]])
        self.assertEqual(record_test(m, "counts", **args)["changed"], [])
        m.derive_claim("policy", "duplicates preserved", depends_on=["inv:count"])
        self.assertEqual(record_test(m, "counts", passed=True, invariants={"inv:count": "Drop duplicates"}),
                         {"changed": [["inv:count", 2], ["test:counts", 2]], "stale_cone": ["policy"]})
        self.assertEqual(m.graph.get_hypothesis("hyp:count").falsifying_trace, trace)
        self.assertEqual(record_test(m, "counts", **args)["changed"],
                         [["hyp:count", 2], ["inv:count", 3], ["test:counts", 3]])
        self.assertEqual(m.graph.get_hypothesis("hyp:count").evidence_refs, (("test:counts", 3),))

    def test_bad_receipt_rolls_back(self):
        m = self.mem
        m.observe_fact("taken", "other observation")
        for bad in ({"trace": " "}, {"trace": "x", "description": "no ID"}, {"trace": "x", "hypothesis_id": "taken"},
                    {"trace": "x", "hypothesis_id": "test:check"}, {"trace": "x", "hypothesis_id": "x@r1"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                record_test(m, "check", passed=False, invariants={"inv:a": "preserve A"}, **bad)
        self.assertFalse(m.graph.invariants())
        self.assertEqual([f.id for f in m.graph.facts()], ["taken"])

    def make_repo(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name) / "repo"
        (root / "src").mkdir(parents=True)
        self.git(root, "init", "-q")
        return root

    def git(self, root, *args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})

    def test_tracked_working_tree(self):
        m = self.mem
        root = self.make_repo()
        path = root / "src/a b.py"
        path.write_bytes(b"private source")
        for name in ("keep", "cache.db", "copy.tmp", "data.sqlite-wal"):
            (root / name).write_bytes(b"file")
        self.git(root, "add", "-f", "--", "src/a b.py", "keep", "cache.db", "copy.tmp", "data.sqlite-wal")
        (root / "untracked").write_bytes(b"untracked")
        key = "repo:file:src/a%20b.py"
        self.assertEqual(sync_repo(m, root)["changed"], [["repo:file:keep", 1], [key, 1]])
        m.derive_claim("root", "source check", depends_on=[key])
        m.derive_claim("leaf", "dependent", depends_on=["root"])
        m.derive_claim("other", "unrelated", depends_on=["repo:file:keep"])
        self.assertNotIn("private source", m.step_prompt().prompt)
        path.write_bytes(b"unstaged revision")
        self.assertEqual(sync_repo(m, root), {"changed": [[key, 2]], "stale_cone": ["root", "leaf"]})
        self.assertEqual(m.graph.get_fact(key).full_content,
                         "sha256:" + hashlib.sha256(b"unstaged revision").hexdigest())
        self.assertEqual(sync_repo(m, root)["changed"], [])
        self.git(root, "mv", "src/a b.py", "src/next.py")
        self.assertEqual(sync_repo(m, root)["changed"], [[key, 3], ["repo:file:src/next.py", 1]])
        self.assertEqual(m.graph.get_fact(key).full_content, "deleted")
        (root / "src/next.py").unlink()
        self.assertEqual(sync_repo(m, root)["changed"], [["repo:file:src/next.py", 2]])
        self.assertEqual([c.id for c in m.graph.valid_claims()], ["other"])
        with self.assertRaises(ValueError):
            sync_repo(m, root / "src")
        self.assertEqual(m.graph.get_fact("repo:file:keep").rev, 1)

    def test_symlinks_are_never_read(self):
        root = self.make_repo()
        (root / "src/nested").write_text("original")
        (root / "direct").write_text("original")
        self.git(root, "add", "--", "src/nested", "direct")
        sync_repo(self.mem, root)
        outside = root.parent / "other"
        (root / "src").rename(outside)
        (outside / "nested").write_text("outside")
        (root / "direct").unlink()
        try:
            (root / "src").symlink_to(outside, target_is_directory=True)
            (root / "direct").symlink_to(outside / "nested")
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"this filesystem does not support symlinks: {error}")
        self.assertEqual(sync_repo(self.mem, root)["changed"], [["repo:file:direct", 2], ["repo:file:src/nested", 2]])
        self.assertEqual([f.full_content for f in self.mem.graph.facts()], ["deleted", "deleted"])

    def test_persisted_bridge(self):
        root = self.make_repo()
        state = root / "session"
        source = root / "src/source"
        state.touch()
        source.write_bytes(b"draft")
        self.git(root, "add", "--", "session", "src/source")
        receipt = dict(name="draft", passed=False, trace="expected final, got draft", hypothesis_id="hyp:final",
                       invariants={"inv:release": "Publish only final copies"})
        with ECS.open(state) as m:
            self.assertEqual(sync_repo(m, root)["changed"], [["repo:file:src/source", 1]])
            record_test(m, **receipt)
            self.assertEqual(m.store_revision, 2)
        with ECS.open(state) as m:
            self.assertEqual(sync_repo(m, root)["changed"], [])
            self.assertEqual(record_test(m, **receipt)["changed"], [])
            self.assertEqual(m.store_revision, 2)
            source.write_bytes(b"final")
            self.assertEqual(sync_repo(m, root)["changed"], [["repo:file:src/source", 2]])
            self.assertEqual(m.store_revision, 3)

    def test_automatic_declarations_leave_unchanged_siblings_alone(self):
        root = self.make_repo()
        path = root / "src/rule.py"
        original = ("@limit(1)\nasync def size(): return 'π'\n"
                    "class Page:\n    def size(self): return 0\n")
        path.write_bytes(original.encode())
        self.git(root, "add", "src/rule.py")
        target = "repo:symbol:src/rule.py#size"
        sibling = "repo:symbol:src/rule.py#Page.size"
        db = root / "journal.db"
        with ECS.open(db) as m:
            m.sync_repo(root, auto_symbols=True)
            wanted = hashlib.sha256("@limit(1)\nasync def size(): return 'π'".encode()).hexdigest()
            self.assertEqual(m.graph.get_fact(target).full_content, "sha256:" + wanted)
            m.derive_claim("one", "function", depends_on=[target])
            m.derive_claim("two", "caller", depends_on=["one"])
            m.derive_claim("other", "method", depends_on=[sibling])
        path.write_bytes(original.replace("@limit(1)", "@limit(2)").encode())
        with ECS.open(db) as m:
            report = m.sync_repo(root, auto_symbols=True)
            self.assertEqual(report, {"changed": [["repo:file:src/rule.py", 2], [target, 2]],
                                      "stale_cone": ["one", "two"]})
            self.assertEqual([c.id for c in m.graph.valid_claims()], ["other"])
            self.assertEqual(m.sync_files({"src/rule.py": path.read_bytes()}, auto_symbols=True)["changed"], [])
            path.write_bytes(b"def broken(")
            report = m.sync_repo(root, auto_symbols=True)
            self.assertEqual(report["unparsed"], ["src/rule.py"])
            self.assertEqual(m.graph.get_fact(sibling).full_content, "deleted")
            self.assertIn("other", report["stale_cone"])
            self.assertNotIn("@limit", m.step_prompt().prompt)
            path.write_bytes(original.encode())
            self.assertNotIn("unparsed", m.sync_repo(root, auto_symbols=True))
            self.assertEqual(m.graph.get_fact(target).rev, 4)
            self.assertIn("other", m.stale_cone())  # Reappearing is not re-verification.

    def test_unparseable_files_are_observed_and_source_is_never_executed(self):
        m = self.mem
        files = {"ok.py": "raise RuntimeError('unreachable')\ndef ok(): pass",
                 "syntax.py": "def error(", "binary.py": b"\xff", "null.py": b"\0",
                 "large.py": b" " * (2**20 + 1), "duplicate.py": "def f(): pass\ndef f(): pass",
                 "other.js": "not Python"}
        report = m.sync_files(files, auto_symbols=True)
        self.assertEqual(report["unparsed"], ["binary.py", "duplicate.py", "large.py", "null.py", "syntax.py"])
        self.assertTrue(m.graph.get_fact("repo:symbol:ok.py#ok"))
        self.assertEqual(len(m.graph.facts()), len(files) + 1)
        manual = m.sync_files({"syntax.py": "def error("}, auto_symbols=True,
                              symbols={"syntax.py": {"error": "definition"}})
        self.assertNotIn("unparsed", manual)
        self.assertEqual(manual["changed"], [["repo:symbol:syntax.py#error", 1]])
        with self.assertRaises(ValueError):
            m.sync_files({}, auto_symbols="no")
