"""Recheck measured inputs, grades and accounting without running Ollama."""
import asyncio
import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from bench import agent_benchmark as bench
from bench.local_model import ChatResult, DIGEST
from context_mmu.tokenizer import ByteTokenizer
from context_mmu.workspace import Workspace


def message(**fields):
    return {"role": "assistant", "content": "", **fields}


def invoke(**changes):
    args = dict(query=bench.CASES[0].query, budget=4096, include_source=True)
    args.update(changes)
    return message(tool_calls=[{"function": {"name": "select_context", "arguments": args}}])


class BenchmarkTests(unittest.TestCase):
    def test_output_is_checked_before_any_model_call(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            existing = parent / "existing.json"
            existing.write_text("user data")
            for path in (existing, parent / "absent" / "run.json"):
                with self.subTest(path=path), patch.object(bench, "benchmark", new_callable=AsyncMock) as run:
                    run.return_value = {"rows": []}
                    with patch("sys.argv", ["benchmark", "--out", str(path)]), patch("sys.stderr"):
                        with self.assertRaises(SystemExit) as exc:
                            bench.main()
                        self.assertEqual(exc.exception.code, 2)
                    run.assert_not_awaited()
            self.assertEqual(existing.read_text(), "user data")

    def test_concurrent_output_preserves_user_file_and_all_completed_rows(self):
        report = json.loads((bench.ROOT / "bench/results/agent.json").read_text())
        with TemporaryDirectory() as temp:
            output = Path(temp) / "run.json"

            async def replay(journal):
                bench.checkpoint(journal, {"model": report["model"]})
                for row in report["rows"]:
                    bench.checkpoint(journal, row)
                output.write_text("another writer")
                return report

            with patch.object(bench, "benchmark", replay), patch("sys.stderr"):
                with self.assertRaises(FileExistsError):
                    bench.run_to_file(output)
            self.assertEqual(output.read_text(), "another writer")
            progress, = Path(temp).glob("run.json.*.jsonl")
            lines = [json.loads(line) for line in progress.read_text().splitlines()]
            self.assertEqual(lines[1:], report["rows"])

    def test_new_report_is_published_and_progress_removed(self):
        report = {"rows": [], "totals": {}}
        with TemporaryDirectory() as temp, patch.object(bench, "benchmark", return_value=report):
            destination = Path(temp) / "complete.json"
            with patch("sys.stderr"):
                self.assertEqual(bench.run_to_file(destination), report)
            self.assertEqual(json.loads(destination.read_text()), report)
            self.assertEqual([p for p in Path(temp).iterdir() if not p.name.startswith("._")], [destination])

    def test_no_hard_links_still_refuses_a_racing_writer(self):
        with TemporaryDirectory() as temp, patch.object(bench, "benchmark", return_value={"rows": []}):
            target = Path(temp) / "complete.json"
            with patch.object(bench.os, "link", side_effect=OSError(errno.ENOTSUP, "no links")), patch("sys.stderr"):
                bench.run_to_file(target)
                self.assertEqual(json.loads(target.read_text()), {"rows": []})
                target.write_text("another writer")
                with self.assertRaises(FileExistsError):
                    bench.run_to_file(target)
            self.assertEqual(target.read_text(), "another writer")
            self.assertEqual(len(list(Path(temp).glob("complete.json.*.jsonl"))), 1)

    def test_window_starts_at_declaration_even_if_marker_is_far_away(self):
        source = "from mod import find\ndef find():\n" + "    pass\n" * 56 + "    f()  # BUG\n"
        part = bench.window(source, "find")
        self.assertEqual(len(part.splitlines()), 50)
        self.assertTrue(part.startswith("def find"))
        self.assertNotIn("# BUG", part)
        with self.assertRaises(ValueError):
            bench.window(source, "other")

    def test_invalid_tool_call_still_counts_tokens(self):
        for invalid in (message(), invoke(query="elsewhere"), invoke(root="."), invoke(budget=4096.0),
                        invoke(include_source="true"), invoke(include_source=1)):
            with self.subTest(message=invalid), patch.object(bench, "chat") as chat:
                chat.return_value = ChatResult(invalid, 152, 22, 15, "stop")
                row = asyncio.run(bench.attempt("context_mmu", bench.CASES[0], "", "", None, {}))
                self.assertEqual(row["status"], "invalid_tool_call")
                self.assertFalse(row["correct"])
                self.assertEqual(row["steps"][0]["input"], 152)
                chat.assert_called_once()

    def test_structured_receipt_stays_local_and_all_tokens_are_counted(self):
        case = bench.CASES[0]
        original = (bench.ROOT / case.path).read_text()
        source = case.mutate(original)
        first = ChatResult(invoke(), 155, 30, 15, "stop")
        client = AsyncMock()
        client.call_tool.return_value = SimpleNamespace(
            is_error=False, content=[SimpleNamespace(text="shown")],
            structured_content=dict(status="ok", encoding="byte", budget_tokens=4096, total_tokens=5,
                                    backend="rust", revision=1, slices=[], private="do not send"),
        )
        for reason, raw, status in (
            ("stop", json.dumps({"line": case._statement}), "answered"),
            ("stop", '{"line":"upper = 1","line":' + json.dumps(case._statement) + '}', "invalid_answer"),
            ("stop", "{", "invalid_json"),
            ("stop", '{"foo": "line"}', "invalid_answer"),
            ("stop", '[["line", "upper = 1"]]', "invalid_answer"),
            ("stop", '{"line": {"line": "upper = 1"}}', "invalid_answer"),
            ("length", '{"line": "upper', "length"),
        ):
            with self.subTest(reason=reason, raw=raw), patch.object(bench, "chat") as chat:
                chat.side_effect = [first, ChatResult(message(content=raw), 211, 20, 23, reason)]
                row = asyncio.run(bench.attempt("context_mmu", case, original, source, client, {}))
                self.assertEqual(row["correct"], status == "answered")
                self.assertEqual(row["status"], status)
                self.assertEqual(row["response"], raw)
                self.assertEqual([x["output"] for x in row["steps"]], [30, 20])
                sent = chat.call_args.args[0]
                self.assertEqual(sent[-1]["content"], "shown")
                self.assertNotIn("do not send", json.dumps(sent))

    def test_published_pairs_answers_and_inputs_are_reproducible(self):
        data = json.loads((bench.ROOT / "bench/results/agent.json").read_text())
        rows = data["rows"]
        self.assertEqual(data["model"]["digest"], DIGEST)
        self.assertEqual(data["system"], bench.SYSTEM)
        self.assertEqual(data["totals"], bench.summarize(rows))
        for invalid in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                bench.summarize(invalid)
        with TemporaryDirectory() as folder:
            workspace = Workspace(folder, ByteTokenizer())
            for i, case in enumerate(bench.CASES):
                original = (bench.ROOT / case.path).read_text()
                source = case.mutate(original)
                path = Path(folder) / case.path
                path.parent.mkdir(exist_ok=True)
                path.write_text(source)
                receipt, rendered = workspace.select(case.query, bench.BUDGET)
                controls = dict(whole_file=source, window_50=bench.window(source, case.query),
                                context_mmu=rendered)
                ordered = [r for r in rows if r["case"] == case.name]
                n = i % len(bench.ARMS)
                self.assertEqual([r["arm"] for r in ordered], list(bench.ARMS[n:] + bench.ARMS[:n]))
                for row in ordered:
                    self.assertEqual(row["mutant_sha256"], bench.digest(source))
                    self.assertEqual(row["correct"], case.grade(original, row.get("line")))
                    for step in row["steps"]:
                        self.assertGreater(step["input"], 0)
                        self.assertGreater(step["output"], 0)
                        self.assertLessEqual(step["input"] + step["output"], bench.CONTEXT)
                    if row["status"] == "invalid_tool_call":
                        self.assertEqual(len(row["steps"]), 1)
                        continue
                    self.assertEqual(len(row["steps"]), 2)
                    text = controls[row["arm"]]
                    self.assertEqual(row["marker_seen"], text.count("# BUG") == 1)
                    self.assertEqual(row["source_sha256"], bench.digest(text))
                    self.assertEqual(row["source_bytes"], len(text.encode()))
                    if row["arm"] == "context_mmu":
                        self.assertEqual(row["revision"], receipt["revision"])
                        self.assertEqual(row["selection"], [[s["atom_id"], s["level"]]
                                                           for s in receipt["slices"]])
                path.unlink()
