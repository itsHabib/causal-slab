"""Read real histories, including cold restarts, corrupt rows and torn tails."""

import base64
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from causal_slab import ECS, InvalidSnapshot, export_studio
from ecs.studio import recording


def payload(html):
    return json.loads(re.search(r'<script id="recording" type="application/json">(.*?)</script>', html).group(1))


class RecorderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "project #1 ?.db"
        self.out = self.root / "flight-recorder.html"

    def history(self):
        with ECS.open(self.db) as m:
            with m.transaction():
                m.observe_fact("rule", "unexported fact " * 50)
                m.derive_claim("check", "Check the rule", depends_on=["rule"])
                m.derive_claim("summary", "Ready to retry", depends_on=["check"])
                m.step_prompt(query="private query")
            with m.transaction():
                m.rule_out("attempt", "wrong timeout",
                           falsifying_trace='</script><script>alert(0)</script> https://example.org/β\nexpected 19',
                           evidence=["rule"])
                m.observe_fact("rule", "changed " * 50)
                m.step_prompt(query="private next query")
            m.observe_fact("other", "unexported item")

    def test_standalone_html_and_exact_csp_hashes(self):
        self.history()
        before = self.db.read_bytes()
        self.assertEqual(export_studio(self.db, self.out), self.out)
        self.assertEqual(before, self.db.read_bytes())
        html = self.out.read_text()
        self.assertIn("#FAF8F4", html)
        self.assertIn("min-height: 44px", html)
        self.assertIn("min-width: 44px", html)
        self.assertIn("default-src 'none'", html)
        self.assertIn("connect-src 'none'", html)
        self.assertEqual(html.count("<script"), 2)
        for forbidden in ("unsafe-eval", "unsafe-inline", "innerHTML", "eval(", "new Function(",
                          "http://", "https://", "fetch(", "unexported", "private query", "private next query"):
            self.assertNotIn(forbidden, html)
        for tag in ("style", "script"):
            text = re.search(rf"<{tag}>(.*?)</{tag}>", html, re.S).group(1)
            digest = base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()
            self.assertIn(f"{tag}-src 'sha256-{digest}'", html)
        result = payload(html)
        self.assertEqual(result, recording(self.db))
        first, edit, last = result["frames"]
        self.assertEqual(first["revision"], 1)
        nodes = {n["id"]: n for n in edit["nodes"]}
        self.assertEqual(nodes["summary"]["requires"], [["check", 1]])
        self.assertEqual(nodes["summary"]["status"], "STALE")
        self.assertEqual(nodes["attempt"]["requires"], [["rule", 1]])
        self.assertIn("</script>", nodes["attempt"]["trace"])
        self.assertIn("β", nodes["attempt"]["trace"])
        self.assertGreaterEqual(nodes["rule"]["invalidation_ns"], 0)
        self.assertEqual([n["id"] for n in last["nodes"]], ["other"])
        self.assertNotIn("invalidation_ns", last["nodes"][0])
        self.assertEqual(last["workers"], [])
        w = edit["workers"][0]
        self.assertEqual(w["block_size"], 64)
        self.assertEqual(w["reused"] + w["invalidated"], first["workers"][0]["blocks"])
        self.assertGreater(w["invalidated"], 0)
        self.assertLessEqual(w["frozen"], w["blocks"])

    def test_session_cli_worker_samples_and_legacy_row(self):
        with ECS.open(self.db, session_id="work") as m, m.transaction():
            m.observe_fact("cluster:state", "private replication state")
            for name in ("a", "b"):
                m.observe_fact("cluster:kv:" + name, json.dumps({
                    "block_size": 64, "hashes": ["a" * 64, "b" * 64], "reused": 1, "invalidated": 3}))
        with ECS.open(self.db) as m:
            m.observe_fact("elsewhere", "private")
        subprocess.run([sys.executable, "-B", "-m", "ecs", "studio", "--db", str(self.db),
                        "--session", "work", "--out", str(self.out)], check=True, capture_output=True)
        html = self.out.read_text()
        for secret in ("private replication state", "elsewhere", "a" * 64):
            self.assertNotIn(secret, html)
        frame, = payload(html)["frames"]
        self.assertEqual(frame["nodes"], [])
        self.assertEqual([w["id"] for w in frame["workers"]], ["a", "b"])
        for w in frame["workers"]:
            self.assertEqual((w["invalidated"], w["reused"], w["frozen"]), (3, 1, 2))
        # Simulate a prior SDK with no clock sample. Never invent a duration.
        with closing(sqlite3.connect(self.db)) as db:
            row = json.loads(db.execute("SELECT snapshot FROM slab_journal WHERE session='root'").fetchone()[0])
            row["runtime"].pop("invalidation_ns")
            raw = json.dumps(row)
            db.execute("UPDATE slab_journal SET snapshot=?,sha256=? WHERE session='root'",
                       (raw, hashlib.sha256(raw.encode()).hexdigest()))
            db.commit()
        self.assertNotIn("invalidation_ns", recording(self.db)["frames"][0]["nodes"][0])

    def test_native_history_skips_only_torn_tail_and_keeps_original_output_on_error(self):
        self.history()
        native = self.root / "events.db"
        data = bytearray(b"CSLABW01")
        with closing(sqlite3.connect(self.db)) as db:
            for raw, checksum in db.execute("SELECT snapshot,sha256 FROM slab_journal ORDER BY revision"):
                blob = raw.encode()
                n = len(blob)
                data += b"SNAPSHOT" + struct.pack("<QQ", n, (1 << 64) - n - 1) + bytes.fromhex(checksum)
                data += blob + struct.pack("<Q", n) + b"SLABEND1"
        native.write_bytes(data + b"SNAPS")
        self.assertEqual(recording(native), recording(self.db))
        export_studio(native, self.out)
        before = self.out.read_bytes()
        for offset in (14, 24, 71, len(data) - 1):
            corrupt = data[:]
            corrupt[offset] ^= 1
            native.write_bytes(corrupt)
            with self.assertRaises(InvalidSnapshot):
                export_studio(native, self.out)
            self.assertEqual(before, self.out.read_bytes())

    def test_validates_earlier_revisions_and_rejects_bad_destinations(self):
        self.history()
        with self.assertRaises(ValueError):
            export_studio(self.db, self.db)
        with self.assertRaises(FileNotFoundError):
            export_studio(self.root / "missing", self.out)
        with self.assertRaises(InvalidSnapshot):
            export_studio(self.db, self.out, session="absent")
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("UPDATE slab_journal SET snapshot='{}' WHERE revision=1")
            db.commit()
        with self.assertRaisesRegex(InvalidSnapshot, "checksum"):
            export_studio(self.db, self.out)
        self.assertFalse(self.out.exists())

    def test_nested_rollback_does_not_publish_old_samples(self):
        with ECS.open(self.db) as m:
            m.observe_fact("a", "before")
            with m.transaction():
                with self.assertRaisesRegex(RuntimeError, "discard"):
                    with m.transaction():
                        m.observe_fact("a", "discarded")
                        raise RuntimeError("discard")
                m.observe_fact("b", "after")
        with closing(sqlite3.connect(self.db)) as db:
            raw = db.execute("SELECT snapshot FROM slab_journal WHERE revision=2").fetchone()[0]
        self.assertEqual(json.loads(raw)["runtime"]["invalidation_ns"], {})
