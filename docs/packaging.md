# Run Causal Slab 1.0 from source

If a second agent needs to reopen the first agent’s work, give both processes the same local database path and session name. Start with a fresh private directory. Do not reuse a production database to try the examples.

| SDK | Requirements | Entry point |
|---|---|---|
| Python | Python 3.10+ with the standard SQLite module | `from causal_slab import ECS` |
| Go | Go 1.22+ in `sdk/go`. `CGO_ENABLED=0` uses the standard library. Sharing SQLite with other SDKs requires cgo, a C compiler and SQLite development files | `slab "github.com/itsHabib/causal-slab/sdk/go"` |
| Node | Node 20+ for memory, 22.13+ with `node:sqlite` for persistence. Use Node 24+ to run the TypeScript snippet directly | `bindings/node/ecs.mjs` with TypeScript declarations |

[Autograph](autograph.md) uses the local Go 1.22+ toolchain to scan Go from Python and an isolated Python 3.10+ interpreter to scan Python from Go. Both scan JS/TS directly. The wheel carries the parser sources and the [offline recorder](studio.md) assets. A [static daemon](slabd.md) runs without either interpreter or a compiler after the build.

From the repository root, `python3 -B scripts/check_quickstarts.py` exercises all three column examples without an install. It needs the full toolchain above. For a Go consumer in a separate local module, point a `replace` directive for `github.com/itsHabib/causal-slab/sdk/go` at the checkout’s `sdk/go` directory. Go's package name is `ecs`. Use the alias `slab` in the examples. Use `slab.Open` for persistence in either build. [Which file can I reopen?](ecs.md#static-go-journals)

## Build a Python wheel offline

No wheel is needed to run from the repository root. To run from other projects, build with Python 3.11+ or Python 3.10 with `tomli` already available. Use a fresh virtual environment for the install.

```sh
mkdir -p dist
ECS_SKIP_NATIVE_BUILD=1 python3 -B -c 'import _pep517_backend as b; print(b.build_wheel("dist"))'
python3 -m pip install --no-index --no-deps dist/causal_slab-1.0.0-py3-none-any.whl
python3 -m causal_slab mcp --self-test
```

Omit `ECS_SKIP_NATIVE_BUILD` to try building the C11 acceleration kernel on the target machine. The optional Rust selector extension is separate. `python3 -m causal_slab select … --json` reports the active backend. No extra package is required for the four slab tools over stdio. The [older, read-only selection server](../bindings/mcp/README.md) has separate dependencies. Rust selector crate versions are independent of the Causal Slab release number.

## Migrate a planner

New SDK slabs default to `code-v1`. This local estimate groups up to five ASCII letters with an optional preceding space, up to three digits and common operator pairs. Other characters fall back to individual Unicode scalars. There is no downloaded vocabulary. It can undercount or overcount relative to a model. Use its IDs only to plan local work.

- Reproduce old byte-based plans with Python `ByteTokenizer()`, Go `slab.ByteTokenizer{}`, Node `new ByteTokenizer()` or MCP `--tokenizer byte`. The historical handover wire format is unchanged.
- For a model-specific plan in Python, use `from causal_slab import TiktokenBPE` and pass `tokenizer=TiktokenBPE("cl100k_base", ranks_path)` to `ECS.open`. This needs the optional `tiktoken` package and a [local file of vocabulary merge priorities checked by digest](auto-mipmap.md#choose-a-tokenizer).
- A custom codec supplies `encode(text)` returning unsigned 32-bit IDs in Python and Node or `Encode(string) []uint32` in Go. For persistence give it a unique, stable `id` (Go `ID() string`), and supply the same implementation on every open. Use a separate session and cache salt when the model, tokenizer or framing changes.
- Do not reinterpret existing block hashes. Match encoded IDs, page size, salt and rendered UTF-8 bytes before comparing. The shared golden tests include the byte planner and the subword planner.

In-memory constructors remain available. They do not backfill the journal. Call `open` before the first observation you need to retain. Use short, distinct IDs without `@r`, commas, square brackets, pipes or line breaks. Keep claims and hypothesis descriptions on one line. Pass traces separately.

Compatibility footnote — `import ecs` and `import context_mmu` continue to work for existing applications.
