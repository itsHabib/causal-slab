# Give an agent a local source lookup

An agent debugging **ERR_EMPTY_BATCH** can ask for just the code that fits its prompt. ContextMMU exposes one read-only tool, **select_context**, over the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/specification/latest/server/tools). The agent starts a local process and exchanges requests over standard input and output. The process has no listening port and makes no model calls.

## Try the sample

From the ContextMMU checkout on macOS or Linux, use Python 3.11+ with pip and venv. Git is needed for directories in a Git checkout. Setup downloads packages and, for a native build, Rust crates. Start with one command.

~~~sh
python3 install.py
~~~

This checks tool discovery and reads the dispatch sample twice. Expect **491 / 512 bytes** with the rejection check and **269 / 300** with signatures alone. It prints a command for a generic MCP client and leaves client settings alone. A terminal waiting for input after starting that command is normal. For a one-shot terminal query use the [offline CLI](../../README.md#try-a-failing-request).

To register the sample directly, you can skip the previous command. Choose one of the following from the checkout.

| Client | One-time setup | Verify after restarting |
| --- | --- | --- |
| [Codex](https://developers.openai.com/codex/mcp/) | `python3 install.py --client codex` | `codex mcp get context-mmu --json` |
| [Claude Code](https://code.claude.com/docs/en/mcp) | `python3 install.py --client claude` | `claude mcp get context-mmu` from this project |

**Codex uses a user-wide registration.** It can make the selected tree available in other projects. Claude Code uses local settings for the project containing the source root. The install location must remain available. With an extracted archive outside a Git project, open Claude Code in the selected directory.

The installer prefers Rust (Cargo with Rust 1.85+) when present and otherwise uses Python. Choose `--backend rust` to require a native build or `--backend python` to avoid compiling. A failed Rust build is reported. The installer keeps separate environments in `target/mcp-rust` and `target/mcp-python`. An existing Codex entry with the same command is reused. For a conflicting name or a duplicate Claude entry, choose a new name or remove the old registration.

Open a new agent session and ask it the following.

> Use select_context to look up ERR_EMPTY_BATCH. Start with a budget of 512. List the matching function and prerequisites. Then set include_source to true with the same budget and explain which check ran before authorization. Tell me if the code doesn't show the answer.

The result should mention `send_batch`, `check_quota` and `Quota`. The body checks `if not jobs:`. Try 300 bytes and look for a missing body.

## Use your own project

Choose a trusted directory that the agent may inspect. A small package that includes the relevant dependencies works well. For example, replace the path below with your project and choose the client you use.

~~~sh
python3 install.py --client codex --name my-code --root "$HOME/my-project/src"
~~~

The installer tests the sample and checks the selected directory before registering. Both the agent and its model provider may receive tool results, including private paths, names or source. **Only index material you can share with that client.** The setting `include_source` controls the response format. An agent with tool access can set it to true. Each server has one fixed directory. Choose another name to keep two directories available. Ask the agent for `select_context` **from my-code** and check the server name in the client's tool log. The returned paths are relative to that directory. Check the configured root in the client's `mcp get` output if the same files occur in both projects.

The server reads Python, Markdown, plain text, Rust, TypeScript, TSX and Go. It uses local `go.mod` files to resolve Go imports. It skips symlinks, hidden entries, common generated directories and nested Git checkouts. To search a nested repository, select it directly with `--root`. In Git trees, it considers tracked files and non-ignored untracked files. Outside Git, ignore rules do not apply. Parsed files must be valid UTF-8. Limits are 512 KiB per file, 8 MiB overall, 2,000 source files including Go manifests, 10,000 declarations and 256 KiB of indexed symbol names and error literals. Use a smaller directory if a limit is reached.

Each call reads the current source, reuses unchanged parses and rebuilds dependencies after a change. A failed refresh reports an error, so retry after fixing syntax or the directory scope. The revision is local to one running process. Editing files during a read can mix revisions across files. Retry once edits are complete. Lookups do not manage the host's conversation, model cache or other tools.

## Request and result

The first request below returns metadata only. Setting `include_source` to true puts the framed code into the text response. The same metadata, called the selection receipt, remains in `structuredContent`. Clients that display only text can request metadata separately.

~~~json
{"query":"ERR_EMPTY_BATCH","budget":512,"include_source":false}
~~~

For example, the sample receipt reports `total_tokens` of 491 and `encoding` of `byte`. The last entry in `slices` is the matching body below. Its two dependencies precede it in the list. Imports outside the selected directory cannot be linked.

~~~json
{
  "atom_id": "dispatch.py::send_batch",
  "level": 2,
  "tokens": 317,
  "requires": ["policy.py::check_quota", "types.py::Quota"]
}
~~~

- `query` accepts a symbol or error literal of up to 512 printable characters. Match names literally. This tool does not answer natural-language questions.
- `budget` defaults to 4,096 and accepts 1 through 8,192. It covers the framed code. Agent instructions, receipts and protocol overhead are extra. The default unit is one UTF-8 byte.
- `matches` contains direct hits. Only `slices` lists selected definitions. Level 0 is a signature, 1 a summary, 2 a body. A required definition appears before its caller. See [what the linker can resolve](../../docs/auto-mipmap.md#what-the-graph-represents).
- `no_match` means try a different symbol or scope. `over_budget` means increase the budget. `invalid_request` identifies an unsupported argument or an oversized receipt. The server rejects file paths and root overrides as arguments.
- For model tokens, [fetch the vocabulary files that tell the tokenizer how to split text](../../docs/auto-mipmap.md#count-model-tokens-instead-of-bytes) and append `--encoding cl100k_base --ranks-path target/ranks/cl100k_base.tiktoken` to setup. The server also accepts `o200k_base` with the corresponding file. Only use an encoding that matches the intended consumer.

## Remove or change a registration

Use the same name you supplied at setup. Run the Claude command from the same project. These commands remove only the named registration.

~~~sh
codex mcp remove context-mmu
claude mcp remove context-mmu --scope local
~~~

After removing all registrations that use an environment, you can remove its `target/mcp-rust` or `target/mcp-python` directory. Reinstall after moving the checkout or updating the source. A new installation can use a new directory, client name or backend.
