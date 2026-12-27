# Choose a backend for an agent session

An agent edits files, sees errors and needs a bounded prompt every turn. Pass the same dictionaries to both backends. The Rust extension converts objects directly in memory and releases the GIL during engine work. The Python backend runs from source with the standard library.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install maturin
CARGO_BUILD_JOBS=1 maturin develop --release --locked
python -m unittest discover -s bindings/python
~~~

From the repository root or an installed wheel, try a two-turn session.

~~~python
from context_mmu import Engine

session = Engine({
    "arena": {
        "boot_blocks": [["instructions", 1, "work"]],
        "profile": {"provider": "vllm_paged", "page_size": 16},
        "tokenizer": {"kind": "demo"},
    }
})
print(session.backend)
first = session.step({"event_text": "bench", "turn_timestamp": 0})
second = session.step({"event_text": "next", "turn_timestamp": 12})
print(first["receipt"]["cache"]["raw_seam_merges"])
print(second["receipt"]["cached_tokens"])
~~~

The first turn flags the unfenced token merge at block 1. The second reuses 16 tokens. A failed turn discards its pending edits, timestamps and stream samples. Use a separate session per conversation. Call **session.pack(80, {"handler": 2.0})** for a read-only query on the configured graph.

Use **backend="auto"** (default) to select Rust when installed, **backend="rust"** to require it or **backend="python"** to test the fallback. A broken native installation raises an error. To build a wheel, run **CARGO_BUILD_JOBS=1 maturin build --release --locked**. To use just the fallback on a machine without Rust, import from the source directory.

The common interface expects the [CLI configuration and turn shape](../../crates/README.md). Python integers, Decimal and Fraction preserve exact telemetry values. Use strings for decimal values that cannot be represented as binary floats. See [cache profiles](../../docs/cache-physics.md) for model vocabulary files and optional packages. The legacy Python class API remains available for direct tokenizer injection.

## Build a prompt in Python

Run this from the checkout with Python 3.10+. The standard-library fallback works immediately. The native wheel runs the same interface in-process with PyO3.

~~~python
from context_mmu import Engine

engine = Engine({
    "arena": {
        "boot_blocks": [["rules", 1, "A newer revision replaces older revisions of the same file."]],
        "profile": {"provider": "vllm_paged", "page_size": 16},
        "tokenizer": {"kind": "byte"},
        "coalesce_turn_upserts": True,
        "hard_token_cap": 512,
    },
    "patterns": [{"pattern": "ERR_LATE", "atom_id": "timeout"}],
    "atoms": [
        {"atom_id": "Request", "lods": [
            {"level": 0, "tokens": 1, "scale": 1, "content": "class Request: id: str"}]},
        {"atom_id": "timeout", "requires": [["Request", 0]], "lods": [
            {"level": 0, "tokens": 1, "scale": 1, "content": "timeout(request: Request)"}]},
    ],
    "l3_budget_tokens": 128,
})
engine.step({"event_text": "Start the check", "turn_timestamp": 0})
step = engine.step({
    "upserts": [{"key": "router.py", "tokens": 1, "content": "router.py rev 2: deadline_ms = 150"}],
    "event_text": "ERR_LATE", "turn_timestamp": 12,
})
assert [s["atom_id"] for s in step["packing"]["slices"]] == ["Request", "timeout"]
print(engine.backend, step["receipt"]["cached_tokens"])
print(step["receipt"]["cache"]["rendered_prompt"])
~~~

With a profile, the tokenizer recomputes the placeholder counts of 1. The example uses UTF-8 bytes for portability. For a real model [provide its tokenizer](../../docs/cache-physics.md) and send the returned prompt or token IDs unchanged. Without a profile, the original block-count API uses your explicit token counts and block identities.
