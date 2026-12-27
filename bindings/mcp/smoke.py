"""Check the isolated installation through the same stdio transport as an agent."""

import argparse
import asyncio
from pathlib import Path
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

SAMPLE = Path(__file__).resolve().parents[2] / "examples/dispatch/pkg"


def parameters(root, options=()):
    return StdioServerParameters(command=sys.executable, args=[
        "-I", "-B", "-m", "context_mmu.mcp_server", "--root", str(root), *options,
    ])


async def verify(backend, root, options):
    async with Client(parameters(SAMPLE), read_timeout_seconds=30) as client:
        tools = (await client.list_tools()).tools
        if len(tools) != 1 or tools[0].name != "select_context" or not tools[0].annotations.read_only_hint:
            raise RuntimeError("unexpected MCP tool inventory")
        for budget, expected in ((512, 491), (300, 269)):
            result = await client.call_tool("select_context", {
                "query": "ERR_EMPTY_BATCH", "budget": budget, "include_source": True,
            })
            receipt = result.structured_content
            text = result.content[0].text
            if (result.is_error or receipt["backend"] != backend or receipt["total_tokens"] != expected
                    or len(text.encode()) != expected or ("if not jobs:" in text) != (budget == 512)):
                raise RuntimeError(f"sample failed at {budget} bytes")
    print(f"Passed the MCP sample with {backend}. 491 / 512 bytes show the check. 269 / 300 hide it.")
    if root != SAMPLE or options:
        async with Client(parameters(root, options), read_timeout_seconds=60) as client:
            probe = await client.call_tool("select_context", {"query": "context_mmu_install_probe"})
            if (not probe.structured_content or probe.structured_content["backend"] != backend
                    or probe.structured_content["status"] not in {"ok", "no_match", "over_budget"}):
                raise RuntimeError("could not index the configured source root")
        print("Indexed the selected directory. No project code was executed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("python", "rust"))
    parser.add_argument("--root", required=True, type=Path)
    args, extra = parser.parse_known_args()
    asyncio.run(verify(args.backend, args.root, extra))
