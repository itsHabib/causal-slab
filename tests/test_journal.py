"""Operational checks against local SQLite, independent Python interpreters and real MCP pipes."""
from __future__ import annotations

from contextlib import closing, contextmanager
import asyncio
import http.client
import json
import os
import queue
import re
import threading
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from causal_slab import ECS, InvalidSnapshot, StoreConflict
from ecs.service import ECSCloudService
from tests.test_ecs_native_and_service import _call_wsgi
from tests.test_mcp_and_cluster import INIT, call


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "shared team.db"

    def child(self, code, status=0):
        run = subprocess.run([sys.executable, "-B", "-c", code, str(self.path)], capture_output=True,
                             text=True, timeout=15)
        self.assertEqual(run.returncode, status, run.stderr)
        return run.stdout

    def test_cold_resume_exact_graph_plan_tags_and_unpacked_work(self):
        mem = ECS.open(self.path, page_size=16, cache_salt="team")
        with mem.transaction():
            mem.pin_invariant("policy", "Keep review", tags=["core"])
            mem.observe_fact("config", "abc\n" * 90, summary="abc", tags=["infra"], base_prior=2.0)
            mem.propose_hypothesis("cause", "old upstream", evidence=["config"])
            mem.confirm_hypothesis("cause")
            mem.derive_claim("up", "resolved", depends_on=["config", "cause"])
            mem.derive_claim("down", "available", depends_on=["up", "policy"])
            mem.derive_claim("other", "approved", depends_on=["policy"])
            mem.rule_out("bad", "retry", falsifying_trace="same error", evidence=["config"])
            mem.step_prompt(query="first")
        self.assertEqual(mem.store_revision, 1)
        mem.observe_fact("config", "xyz 📝\n" * 90, summary="xyz", tags=["infra"], base_prior=2.0)
        self.assertEqual(mem.store_revision, 2)
        with ECS.open(self.path) as peer:
            self.assertEqual(mem.graph.snapshot_dict(), peer.graph.snapshot_dict())
            self.assertEqual(peer.graph.get_fact("config").tags, {"infra"})
            self.assertEqual(peer.graph.get_fact("config").base_prior, 2.0)
            self.assertEqual(peer.graph.get_invariant("policy").tags, {"core"})
            self.assertEqual(peer.stale_cone(), ("up", "down"))
            self.assertEqual(peer.compute.planner.cache_salt, "team")
            turn = peer.step_prompt(query="resume")
            self.assertGreater(turn.kv.reused_vram_blocks, 0)
            self.assertEqual(turn.valid_claim_ids, ("other",))
            self.assertIn("SUPERSEDES config@r1 -> r2", turn.prompt)
        with ECS.open(self.path) as peer:
            again = peer.step_prompt(query="resume")
            self.assertEqual(again.kv.reused_vram_blocks, len(turn.kv.block_hashes))
            peer.reverify_stale(verifier_fn=lambda p, ss: [True for _ in ss])
        self.assertFalse(ECS.open(self.path).stale_cone())
        with self.assertRaisesRegex(ValueError, "page_size"):
            ECS.open(self.path, page_size=64)
        self.assertEqual(ECS.open(self.path, session_id="unrelated").store_revision, 0)

    def test_cross_process_conflict_and_group_rollback(self):
        with ECS.open(self.path) as a:
            a.observe_fact("f", "first")
            a.observe_fact("f", "first")
            self.assertEqual(a.store_revision, 1)
            self.child("import sys; from causal_slab import ECS; ECS.open(sys.argv[1]).observe_fact('f','second')")
            with self.assertRaises(StoreConflict):
                with a.transaction():
                    a.pin_invariant("x", "do not commit")
                    a.step_prompt(query="stale branch")
            self.assertIsNone(a.graph.get_invariant("x"))
            self.assertEqual(a.slab._turn_index, 0)
            self.assertEqual(a.store_revision, 1)
            self.assertEqual(a.refresh(), 2)
            self.assertEqual(a.graph.get_fact("f").rev, 2)
            with self.assertRaisesRegex(ValueError, "stale dependency"):
                with a.transaction():
                    a.observe_fact("partial", "no commit")
                    a.derive_claim("guess", "bad", depends_on=[("f", 1)])
            self.assertIsNone(a.graph.get_fact("partial"))
            self.assertIsNone(ECS.open(self.path).graph.get_fact("partial"))
        with self.assertRaises(RuntimeError):
            a.observe_fact("after", "close")

    def test_no_replay_of_earlier_rows_and_no_silent_recovery_of_corruption(self):
        m = ECS.open(self.path)
        m.observe_fact("f", "first")
        m.observe_fact("f", "second")
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            self.assertEqual(db.execute("pragma journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("select count(*) from slab_journal").fetchone()[0], 2)
            db.execute("update slab_journal set snapshot='broken' where revision=1")
            self.assertEqual(ECS.open(self.path).graph.get_fact("f").rev, 2)
            db.execute("update slab_journal set snapshot='broken' where revision=2")
            with self.assertRaisesRegex(InvalidSnapshot, "checksum"):
                ECS.open(self.path)

    def test_insert_ignored_or_head_overwritten_never_returns_success(self):
        mem = ECS.open(self.path)
        mem.observe_fact("x", "one")
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            db.execute("CREATE TRIGGER skip BEFORE INSERT ON slab_journal BEGIN SELECT RAISE(IGNORE); END")
            with self.assertRaisesRegex(InvalidSnapshot, "append"):
                mem.observe_fact("x", "two")
            self.assertEqual(mem.store_revision, 1)
            self.assertEqual(mem.graph.get_fact("x").full_content, "one")
            db.execute("DROP TRIGGER skip")
            db.execute("UPDATE slab_journal SET snapshot = 'bad' WHERE revision = 1")
            with self.assertRaisesRegex(InvalidSnapshot, "checksum"):
                mem.refresh()
            with self.assertRaisesRegex(InvalidSnapshot, "checksum"):
                mem.pin_invariant("y", "bad")
            self.assertIsNone(mem.graph.get_invariant("y"))

    def test_simultaneous_first_opens_have_one_winner_and_no_silent_retry(self):
        # External process barrier: both workers see revision zero before starting their writes.
        code = """
from causal_slab import ECS, StoreConflict
import sys
m = ECS.open(sys.argv[1])
print(m.store_revision, flush=True)
key = input()
try:
    m.observe_fact(key, 'present')
    print('won')
except StoreConflict:
    assert m.graph.get_fact(key) is None and m.store_revision == 0
    print('lost')
"""
        from contextlib import ExitStack
        with ExitStack() as stack:
            procs = [stack.enter_context(subprocess.Popen(
                [sys.executable, "-B", "-c", code, str(self.path)], text=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)) for _ in range(2)]
            for proc in procs:
                self.assertEqual(proc.stdout.readline().strip(), "0")
            for index, proc in enumerate(procs):
                print(f"worker-{index}", file=proc.stdin, flush=True)
            outcomes = []
            for proc in procs:
                out, err = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0, err)
                outcomes.append(out.strip())
        self.assertCountEqual(outcomes, ["won", "lost"])
        with ECS.open(self.path) as m:
            self.assertEqual(m.store_revision, 1)
            self.assertEqual([f.id for f in m.graph.facts()], ["worker-" + str(outcomes.index("won"))])

    def test_foreign_block_size_and_durable_codec(self):
        from causal_slab import CodeTokenizer, ByteTokenizer
        for codec in (CodeTokenizer(), ByteTokenizer()):
            name = type(codec).__name__
            with ECS.open(self.path, session_id=name, page_size=8, tokenizer=codec) as m:
                m.observe_fact("x", "check 32 tokens")
                turn = m.step_prompt()
            with ECS.open(self.path, session_id=name) as peer:
                self.assertIs(type(peer.tokenizer), type(codec))
                self.assertEqual(peer.compute.planner.block_size, 8)
                self.assertEqual(peer.step_prompt().kv.reused_vram_blocks, len(turn.kv.block_hashes))
        self.assertIs(type(ECS().tokenizer), CodeTokenizer)

    def test_an_unrelated_task_cannot_join_a_transaction(self):
        async def run(m):
            async def other_writer():
                m.observe_fact("second", "another writer")

            with self.assertRaisesRegex(ValueError, "discard"):
                with m.transaction():
                    m.observe_fact("first", "draft")
                    with self.assertRaisesRegex(RuntimeError, "Another task"):
                        await asyncio.create_task(other_writer())
                    raise ValueError("discard")
            await asyncio.create_task(other_writer())

        with ECS.open(self.path) as mem:
            asyncio.run(run(mem))
        with ECS.open(self.path) as mem:
            self.assertIsNone(mem.graph.get_fact("first"))
            self.assertEqual(mem.graph.get_fact("second").rev, 1)
            self.assertEqual(mem.store_revision, 1)

    def test_process_death_keeps_last_commit_and_discards_unfinished_work(self):
        self.child("""
import os, sqlite3, sys
from causal_slab import ECS
m = ECS.open(sys.argv[1])
m.observe_fact("f", "durable")
db = sqlite3.connect(sys.argv[1])
db.execute("begin immediate")
db.execute("insert into slab_journal values ('root', 2, zeroblob(3000000), 'unfinished')")
os._exit(27)
""", 27)
        with ECS.open(self.path) as m:
            self.assertEqual(m.graph.get_fact("f").full_content, "durable")
            self.assertEqual(m.store_revision, 1)
            self.assertEqual(m.observe_fact("f", "after").rev, 2)

    def rpc(self, *requests, repo=None, paths=()):
        payload = "\n".join(json.dumps(r) for r in (INIT, *requests)) + "\n"
        opts = ["--repo", str(repo)] if repo else []
        for path in paths:
            opts.extend(["--path", path])
        p = subprocess.run([sys.executable, "-B", "-m", "ecs", "mcp", "--db", str(self.path), *opts],
                           input=payload, text=True, capture_output=True, timeout=15, check=True)
        self.assertEqual(p.stderr, "")
        replies = [json.loads(row)["result"] for row in p.stdout.splitlines()]
        self.assertEqual(len(replies), 1 + len(requests))
        return replies[1:]

    def test_mcp_cross_session_visibility_cas_and_rejected_batch(self):
        first, = self.rpc(call(1, "slab_pack", facts=[dict(id="up", content="A")],
                               claims=[dict(id="down", claim="agrees", depends_on=["up"])]))
        data = first["structuredContent"]
        self.assertEqual(data["store_revision"], 1)
        bad, route, ok = self.rpc(
            call(1, "slab_pack", facts=[dict(id="partial", content="B")], budget_tokens=1),
            call(2, "prefix_route", workers=["w"]),
            call(3, "belief_invalidate", fact_id="up", content="B", expected_revision=1))
        self.assertTrue(bad["isError"])
        self.assertEqual(route["structuredContent"]["prefix_blocks"], len(data["prefix_hashes"]))
        self.assertEqual(ok["structuredContent"]["stale_cone"], ["down"])
        stale, packed = self.rpc(call(1, "slab_pack", expected_revision=1), call(2, "slab_pack"))
        self.assertTrue(stale["isError"])
        self.assertEqual(packed["structuredContent"]["fact_revisions"], {"up": 2})
        self.assertEqual(packed["structuredContent"]["store_revision"], 3)
        self.assertGreater(packed["structuredContent"]["kv"]["reused_vram_blocks"], 0)
        self.assertEqual(ECS.open(self.path).stale_cone(), ("down",))

    def test_mcp_booleans_and_file_changes_reach_the_journal(self):
        fail, invalid, unconfigured = self.rpc(
            call(1, "slab_pack", files={"x.py": "one"}, sync_repo=False,
                 claims=[dict(id="c", claim="one", depends_on=["repo:file:x.py"])],
                 tests=[dict(name="check", passed=False, trace="mismatch", hypothesis_id="fast")]),
            call(2, "slab_pack", tests=[dict(name="check", passed=1)]),
            call(3, "slab_pack", sync_repo=True))
        self.assertEqual(fail["structuredContent"]["ruled_out_ids"], ["fast"])
        self.assertTrue(invalid["isError"])
        self.assertIn("--repo", unconfigured["content"][0]["text"])
        ok, = self.rpc(call(1, "slab_pack", expected_revision=1, files={"x.py": "two"},
                            tests=[dict(name="check", passed=True)]))
        self.assertEqual(ok["structuredContent"]["stale_claim_ids"], ["c"])
        self.assertEqual(ok["structuredContent"]["fact_revisions"], {"repo:file:x.py": 2, "test:check": 2})
        self.assertEqual(ok["structuredContent"]["ruled_out_ids"], ["fast"])

    def test_service_restart_keeps_private_slab_and_no_partial_batch(self):
        def service():
            app = ECSCloudService(db_path=self.path, persist_slabs=True)
            self.addCleanup(app.close)
            return app

        app = service()
        key, wrong = (app.meter.issue_trial_key()["api_key"] for _ in range(2))
        code, created, _ = _call_wsgi(app, "POST", "/v1/slabs", api_key=key)
        self.assertEqual(code, 201)
        self.assertTrue(created["disk_prompt_persistence"])
        path = "/v1/slabs/" + created["slab_id"]
        status, _, _ = _call_wsgi(app, "POST", path + "/ingest", {
            "facts": [dict(id="f", content="A")],
            "claims": [dict(id="c", claim="version one", depends_on=[["f", 1]])]}, api_key=key)
        self.assertEqual(status, 200)
        app.close()
        restarted = service()
        self.assertEqual(_call_wsgi(restarted, "POST", path + "/compile", api_key=wrong)[0], 403)
        self.assertEqual(_call_wsgi(restarted, "POST", "/v1/slabs/root/compile", api_key=key)[0], 404)
        status, result, _ = _call_wsgi(restarted, "POST", path + "/compile", api_key=key)
        self.assertEqual(status, 200, result)
        self.assertEqual(result["valid_claim_ids"], ["c"])
        status, _, _ = _call_wsgi(restarted, "POST", path + "/ingest", {
            "facts": [dict(id="f", content="B")],
            "claims": [dict(id="bad", claim="obsolete", depends_on=[["f", 1]])]}, api_key=key)
        self.assertEqual(status, 422)
        self.assertEqual(ECS.open(self.path, session_id=created["slab_id"]).graph.get_fact("f").rev, 1)
        next_app = service()
        status, _, _ = _call_wsgi(next_app, "POST", path + "/ingest",
                                  {"facts": [dict(id="f", content="B")]}, api_key=key)
        self.assertEqual(status, 200)
        status, result, _ = _call_wsgi(restarted, "POST", path + "/compile", api_key=key)
        self.assertEqual(result["stale_claim_ids"], ["c"])
        self.assertFalse(_call_wsgi(restarted, "GET", "/v1/health")[1]["privacy_architecture"]["ephemeral_ram_only"])

    @contextmanager
    def http_service(self):
        # Use a private loopback port, disposable trial key and test database only.
        env = {k: v for k, v in os.environ.items() if not k.startswith("ECS_")}
        offline = os.environ.get("ECS_TEST_OFFLINE") == "1"
        module = "tests._wsgi" if offline else "ecs"
        with subprocess.Popen([sys.executable, "-B", "-m", module, "service", "--db", str(self.path),
                               "--host", "127.0.0.1", "--port", "0"], stdout=subprocess.PIPE,
                              stdin=subprocess.PIPE if offline else None,
                              stderr=subprocess.PIPE, text=True, env=env) as server:
            try:
                banner = queue.Queue()
                threading.Thread(target=lambda: banner.put(server.stdout.readline()), daemon=True).start()
                line = banner.get(timeout=15)
                if not line:
                    self.fail(server.stderr.read())
                match = re.search(r"http://127\.0\.0\.1:(\d+)", line)
                self.assertIsNotNone(match, line)
                self.assertIn("ephemeral_ram_only=False", line)

                def request(endpoint, data=None, key=None, *, status=200, method="POST"):
                    if offline:
                        body = (data or {}) if method == "POST" else None
                        print(json.dumps([method, "/v1/" + endpoint, body, key]), file=server.stdin, flush=True)
                        code, result = json.loads(server.stdout.readline())
                        self.assertEqual(code, status)
                        return result
                    with closing(http.client.HTTPConnection("127.0.0.1", int(match[1]), timeout=10)) as conn:
                        headers = {"Content-Type": "application/json"}
                        if key:
                            headers["X-API-Key"] = key
                        conn.request(method, "/v1/" + endpoint, json.dumps(data or {}) if method == "POST" else None,
                                     headers)
                        response = conn.getresponse()
                        result = json.loads(response.read())
                        self.assertEqual(response.status, status)
                        return result

                yield request
            finally:
                server.kill()  # No shutdown handler, checkpoint or implicit save.
                server.wait(timeout=10)

    def test_loopback_start_does_not_require_reverse_dns(self):
        from unittest.mock import patch
        from ecs.service import create_http_server

        if os.environ.get("ECS_TEST_OFFLINE") == "1":
            double = patch("socketserver.socket.socket")
            double.start().return_value.getsockname.return_value = ("127.0.0.1", 8000)
            self.addCleanup(double.stop)

        with patch("socket.getfqdn", side_effect=AssertionError("unexpected resolver call")):
            with create_http_server(lambda *_: (), host="127.0.0.1", port=0) as server:
                self.assertEqual(server.base_environ["SERVER_NAME"], "127.0.0.1")
                self.assertGreater(server.server_port, 0)
                self.assertEqual(server.base_environ["SERVER_PORT"], str(server.server_port))

    def test_http_crash_recovers_owner_prompt_and_invalidation(self):
        with self.http_service() as request:
            health = request("health", method="GET")
            self.assertTrue(health["privacy_architecture"]["disk_prompt_persistence"])
            key = request("auth/trial-key")["api_key"]
            sid = request("slabs", key=key, status=201)["slab_id"]
            path = "slabs/" + sid + "/"
            request(path + "ingest", {"facts": [dict(id="rule", content="A")],
                                      "claims": [dict(id="rule-test", claim="green", depends_on=[["rule", 1]])]},
                    key)
            self.assertEqual(request(path + "compile", key=key)["valid_claim_ids"], ["rule-test"])
        with self.http_service() as request:
            other = request("auth/trial-key")["api_key"]
            request(path + "compile", key=other, status=403)
            self.assertEqual(request(path + "compile", key=key)["valid_claim_ids"], ["rule-test"])
            request(path + "ingest", {"facts": [dict(id="rule", content="B")]}, key)
        with self.http_service() as request:
            result = request(path + "compile", key=key)
            self.assertEqual(result["stale_claim_ids"], ["rule-test"])
            self.assertEqual(result["valid_claim_ids"], [])

    def test_http_registration_and_snapshot_are_atomic(self):
        app = ECSCloudService(db_path=self.path, persist_slabs=True)
        self.addCleanup(app.close)
        key = app.meter.issue_trial_key()["api_key"]
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TRIGGER no_owner BEFORE INSERT ON http_slabs BEGIN SELECT RAISE(IGNORE); END")
            status, _, _ = _call_wsgi(app, "POST", "/v1/slabs", api_key=key)
            self.assertGreaterEqual(status, 400)
            self.assertEqual(db.execute("SELECT count(*) FROM slab_journal").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM http_slabs").fetchone()[0], 0)

    def test_mcp_repo_sees_unstaged_edits_and_does_not_keep_source(self):
        root = self.path.parent
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
        source = root / "rule.py"
        source.write_text("private_sentinel = 15\n")
        subprocess.run(["git", "add", "rule.py"], cwd=root, env=env, check=True)
        fid = "repo:file:rule.py"
        one, = self.rpc(call(1, "slab_pack", sync_repo=True,
                             claims=[dict(id="built", claim="on disk", depends_on=[fid])]), repo=root)
        self.assertEqual(one["structuredContent"]["fact_revisions"], {fid: 1})
        source.write_text("private_sentinel = 16\n")
        two, = self.rpc(call(2, "slab_pack", sync_repo=True, expected_revision=1), repo=root)
        self.assertEqual(two["structuredContent"]["fact_revisions"], {fid: 2})
        self.assertEqual(two["structuredContent"]["stale_claim_ids"], ["built"])
        self.assertNotIn("private_sentinel", two["structuredContent"]["prompt"])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM slab_journal WHERE instr(snapshot, 'private_sentinel')").fetchone()[0], 0)
        # A broken index must not be mistaken for an empty project.
        (root / ".git" / "index").write_bytes(b"broken")
        failed, done = self.rpc(call(3, "slab_pack", sync_repo=True), call(4, "slab_pack"), repo=root)
        self.assertTrue(failed["isError"])
        self.assertEqual(done["structuredContent"]["fact_revisions"], {fid: 2})
        self.assertEqual(done["structuredContent"]["store_revision"], 3)

    def test_git_path_filter_handles_scoped_removal_without_erasing_other_work(self):
        root = self.path.parent / "scoped"
        (root / "a b").mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
        selected = root / "a b" / "rule.py"
        selected.write_text("def check(): return True\n")
        (root / "a b-more").write_text("not in the selected tree")
        (root / "extra").write_text("another file")
        subprocess.run(["git", "add", "--", "a b/rule.py", "a b-more", "extra"], cwd=root, env=env, check=True)
        opts = dict(repo=root, paths=["a b/", "extra"])
        symbol = "repo:symbol:a%20b/rule.py#check"
        first, = self.rpc(call(1, "slab_pack", sync_repo=True, auto_symbols=True,
                               claims=[dict(id="tested", claim="verified", depends_on=[symbol])]), **opts)
        self.assertEqual(first["structuredContent"]["fact_revisions"],
                         {"repo:file:a%20b/rule.py": 1, "repo:file:extra": 1, symbol: 1})
        selected.unlink()
        (root / "extra").write_text("outside the new scope")
        second, = self.rpc(call(2, "slab_pack", sync_repo=True), repo=root, paths=["a b"])
        self.assertEqual(second["structuredContent"]["fact_revisions"],
                         {"repo:file:a%20b/rule.py": 2, "repo:file:extra": 1, symbol: 2})
        self.assertEqual(second["structuredContent"]["stale_cone"], ["tested"])
        fail, = self.rpc(call(3, "slab_pack", sync_repo=True), repo=root, paths=["../other"])
        self.assertTrue(fail["isError"])
        with ECS.open(self.path) as mem:
            self.assertEqual(mem.store_revision, 2)
            for paths in ([], "extra", [None], [".git"], ["/etc"], [""]):
                with self.assertRaises(ValueError):
                    mem.sync_repo(root, paths=paths)

    def test_portable_pin_and_text_validation(self):
        with ECS.open(self.path) as mem:
            mem.observe_fact("f", "body")
            for rev in [True, 1.5, "1"]:
                with self.assertRaises(ValueError):
                    mem.derive_claim("bad", "text", depends_on=[("f", rev)])
            with self.assertRaises(ValueError):
                mem.derive_claim("bad", "text", depends_on=["f", ("f", 2)])
            with self.assertRaises(InvalidSnapshot):
                mem.derive_claim("bad", "two\nlines", depends_on=["f"])
            with self.assertRaises(InvalidSnapshot):
                mem.propose_hypothesis("bad", "test | trace=ambiguous")
            with self.assertRaises(InvalidSnapshot):
                mem.observe_fact("ambiguous@r1", "text")
            self.assertEqual(mem.store_revision, 1)
            mem.derive_claim("ok", "one", depends_on=["f", ("f", 1)])
        self.assertEqual(ECS.open(self.path).graph.get_claim("ok").requires, (("f", 1),))

    def test_mcp_automatic_symbol_handles_partial_edits(self):
        pin = "repo:symbol:policy.py#allow"
        one, two, bad = self.rpc(
            call(1, "slab_pack", files={"policy.py": "def allow(): return True"}, auto_symbols=True,
                 claims=[dict(id="ok", claim="allowed", depends_on=[pin])]),
            call(2, "slab_pack", files={"policy.py": "def allow("}, auto_symbols=True),
            call(3, "slab_pack", auto_symbols=True))
        self.assertEqual(one["structuredContent"]["fact_revisions"][pin], 1)
        self.assertEqual(two["structuredContent"]["unparsed"], ["policy.py"])
        self.assertEqual(two["structuredContent"]["stale_claim_ids"], ["ok"])
        self.assertTrue(bad["isError"])
