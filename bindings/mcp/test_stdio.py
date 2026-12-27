"""Run a real client and subprocess. No test-only transport or model is involved."""
import asyncio
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.shared.exceptions import MCPError

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "examples/dispatch/pkg"
TOOL = "select_context"
EVENT = "ERR_EMPTY_BATCH"


def client_for(path):
    command = StdioServerParameters(command=sys.executable, cwd=ROOT,
                                    args=["-B", "-m", "context_mmu.mcp_server", "--root", str(path)])
    return Client(command, read_timeout_seconds=30)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_opt_in_budget_and_receipts(self):
        async with client_for(SAMPLE) as client:
            tool, = (await client.list_tools()).tools
            self.assertEqual(tool.name, TOOL)
            self.assertTrue(tool.annotations.read_only_hint)
            self.assertFalse(tool.annotations.open_world_hint)
            self.assertFalse(tool.input_schema["additionalProperties"])
            self.assertEqual(tool.input_schema["required"], ["query"])
            result = await client.call_tool(TOOL, {"query": EVENT})
            self.assertFalse(result.is_error)
            metadata = json.loads(result.content[0].text)
            self.assertEqual(metadata, result.structured_content)
            self.assertEqual(metadata["budget_tokens"], 4096)
            self.assertNotIn("if not jobs:", result.content[0].text)
            self.assertNotIn("ValueError", result.content[0].text)
            self.assertEqual(metadata["matches"], ["dispatch.py::send_batch"])
            self.assertIn(metadata["backend"], ("rust", "python"))
            big, small = await asyncio.gather(*[
                client.call_tool(TOOL, {"query": EVENT, "budget": budget, "include_source": True})
                for budget in (512, 300)
            ])
            for answer, size in ((big, 491), (small, 269)):
                receipt = answer.structured_content
                text = answer.content[0].text
                self.assertEqual(receipt["total_tokens"], size)
                self.assertEqual(len(text.encode()), size)
                self.assertEqual(receipt["revision"], 1)
                self.assertEqual("if not jobs:" in text, size == 491)
                self.assertNotIn("if not jobs:", json.dumps(receipt))
                seen = set()
                for part in receipt["slices"]:
                    self.assertTrue(set(part["requires"]) <= seen)
                    seen.add(part["atom_id"])

    async def test_strict_arguments_and_errors_keep_the_session_alive(self):
        async with client_for(SAMPLE) as client:
            for changes in ({"root": ".."}, {"path": "/tmp"}, {"query": ""}, {"query": "   "},
                            {"query": 1}, {"query": "a" * 513}, {"budget": True}, {"budget": 0},
                            {"budget": 8193}, {"budget": 0.5}, {"budget": "512"},
                            {"include_source": "false"}, {"include_source": 1}, {"query": "x\nx"}):
                with self.subTest(changes=changes):
                    result = await client.call_tool(TOOL, {"query": EVENT, **changes})
                    self.assertTrue(result.is_error)
                    self.assertEqual(result.structured_content["status"], "invalid_request")
                    self.assertNotIn("raise ValueError", result.content[0].text)
            with self.assertRaises(MCPError) as error:
                await client.call_tool("unrelated", {"query": EVENT})
            self.assertEqual(error.exception.code, -32602)
            for query, status in ((EVENT, "over_budget"), ("SOMETHING_MISSING", "no_match")):
                result = await client.call_tool(TOOL, {"query": query, "budget": 1, "include_source": True})
                self.assertTrue(result.is_error)
                self.assertEqual(result.structured_content["status"], status)
                self.assertEqual(result.structured_content["slices"], [])
            self.assertFalse((await client.call_tool(TOOL, {"query": EVENT})).is_error)

    async def test_edit_bad_syntax_recovery_and_no_project_import(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test project"
            shutil.copytree(SAMPLE, path)
            source = path / "dispatch.py"
            original = source.read_text()
            args = {"query": "send_batch", "include_source": True}
            async with client_for(path) as client:
                before = await client.call_tool(TOOL, args)
                self.assertIn(EVENT, before.content[0].text)
                source.write_text("def broken(:\n    PRIVATE_SOURCE_FRAGMENT\n")
                with self.assertRaises(MCPError) as error:
                    await client.call_tool(TOOL, args)
                self.assertEqual(error.exception.code, -32001)
                self.assertNotIn("PRIVATE_SOURCE_FRAGMENT", str(error.exception))
                self.assertNotIn(directory, str(error.exception))
                source.write_text("raise RuntimeError('do not import')\n" +
                                  original.replace(EVENT, "ERR_FIXED_BATCH"))
                after = await client.call_tool(TOOL, args)
                self.assertEqual(after.structured_content["revision"], 2)
                self.assertIn("ERR_FIXED_BATCH", after.content[0].text)
                self.assertNotIn(EVENT, after.content[0].text)
