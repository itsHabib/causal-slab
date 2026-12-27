# Causal Slab for Node

When a writer changes, which claims about its output need another test? The in-process ESM SDK records the dependency and its revision. From the repository root with Node 24+, run this once with a fresh local database.

```js
import { ECS } from './bindings/node/ecs.mjs'
const m = ECS.open('writer.db')
try {
  m.syncFiles({rule: 'exact'})
  m.deriveClaim('safe', 'Reject partial writes', {dependsOn: ['repo:file:rule']})
  console.log(m.syncFiles({rule: 'positive'}).stale_cone) // ['safe']
} finally { m.close() }
```

Use `new ECS()` for in-memory work. Only `open` requires `node:sqlite` (Node 22.13+). Use `m.transaction(tx => { ... })` for a batch. Mutate through `tx` only and await any returned promise. The file map uses UTF-8 strings or bytes, with `null` for removals. The [SDK guide](../../docs/ecs.md) covers conflicts and sharing a file with other runtimes.

## Optional Rust process client

Keep one local Rust process alive while a debugging session advances. A failed turn leaves its previous prompt intact. Each client has an independent session. This ESM client needs Node 22 or newer and the built CLI. No npm packages or network connection are needed at runtime.

From the repository root, build once and try a session.

~~~sh
cargo build -j 1 -p context-mmu-cli
node --input-type=module <<'JS'
import { ContextMMU } from './bindings/node/index.mjs';

const mmu = new ContextMMU();
try {
  const arena = {
    boot_blocks: [['rules', 1, 'work']],
    profile: { provider: 'vllm_paged', page_size: 16 },
    tokenizer: { kind: 'demo' },
  };
  await mmu.init({ arena });
  const first = await mmu.step({ event_text: 'bench', turn_timestamp: 0 });
  const second = await mmu.step({ event_text: 'more', turn_timestamp: 1 });
  console.log(first.receipt.cache.raw_seam_merges, second.receipt.cached_tokens);
} finally {
  await mmu.close();
}
JS
node --test bindings/node/*.test.mjs
~~~

Expect a merge at block index 1 without the fence, and 16 reusable tokens on the second turn.

| Call | Effect |
| --- | --- |
| **init(config)** | Validate and replace the session. Returns the engine version. |
| **step(turn)** | Commit one turn and return its receipt, selected slices, routing and telemetry. |
| **pack(params)** | Query the current graph with budget_tokens and optional reflex_scores, satisfied_lods and solver. |
| **replay(config, turns)** | Run a separate trace and return its steps without touching the live session. |
| **encode(tokenizer, texts)** | Return one token ID array per input string. Works before initialization. |
| **close()** | Stop accepting calls, drain pending replies and await process termination. Safe to repeat. |

Choose the executable with **new ContextMMU({ binary })**, then **CONTEXT_MMU_BIN** as a fallback. The default lookup checks the release build before the debug build under CARGO_TARGET_DIR, falling back to this repository's target directory when unset. Set the path explicitly when testing a freshly built debug binary alongside an older release.

Calls return promises and enter the process in submission order. Keep fewer than 128 calls outstanding before sending another request. Use bounded requests and sequential steps for long traces. RPC validation errors reject an individual request with the engine's numeric **code**. A process or protocol failure rejects outstanding requests, subsequent calls and close. Create a new client after such a failure. The bridge never replays failed writes automatically.

Pass [exact numeric telemetry](../../crates/README.md) as decimal or rational strings, or as bigint integers. The bridge converts bigint to decimal text. Ordinary JSON numbers use binary64. Unsafe integer numbers, non-finite numbers and undefined values are rejected before submission. Omit unused fields. Integer result fields that exceed the safe JavaScript range are returned as exact decimal strings.

For rank files, provider settings and cost assumptions see [cache physics](../../docs/cache-physics.md). The bridge handles trusted local inputs. Keep executable and rank file paths under application control.

For a paired experiment, pass **{ compareInPlace: true }** as the third argument to **replay**. Each step gains **in_place** with a separately priced cache receipt and physical blocks. This requires a cache profile. The comparison keeps one current state per key in sorted order between the boot prefix and the same retained history and evidence. Both arms use the same timestamps and tokenizer.

Run **node lab/server.mjs** from the repository root and open the printed loopback URL. The live lab allows only the four fixed profiles, two evidence budgets, an idle switch and small demo BPE inputs. Open **lab/index.html** directly for the same recorded results without starting a process. Regenerate them with **node lab/generate.mjs**. To exercise the file and live versions install Playwright for Python, run **python -m playwright install chromium** and then **python scripts/check_lab.py**.
