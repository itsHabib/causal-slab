# Run the engine

A changing file near the front of a prompt can discard the model's reusable prefix. ContextMMU appends state changes, evicts one-turn material, and selects prerequisite-complete slices for the remaining space. The CLI keeps a session in memory. Each line is a JSON-RPC 2.0 request with a string or integer id. Send these three lines to the same process.

~~~sh
cargo run -q -p context-mmu-cli <<'JSON'
{"jsonrpc":"2.0","id":1,"method":"init","params":{"arena":{"boot_blocks":[["boot",20,"instructions"]],"hard_token_cap":100},"atoms":[{"atom_id":"guard","lods":[{"level":0,"tokens":4,"scale":1,"content":"guard(user)"}]}],"patterns":[{"pattern":"ERR_USER","atom_id":"guard"}]}}
{"jsonrpc":"2.0","id":2,"method":"step","params":{"upserts":[{"key":"active","tokens":5,"content":"version 1"}],"event_text":"ERR_USER","turn_tokens":3}}
{"jsonrpc":"2.0","id":3,"method":"step","params":{"event_text":"ok","turn_tokens":1}}
JSON
~~~

The first step emits the guard in the L3 tail. The next step can reuse 28 tokens. No guard remains. Initialization replaces the session only after successful validation. A failed step rolls back state, telemetry and time. Use one process per independent session.

- [EngineConfig and Turn](context-mmu-core/src/engine.rs) define the request fields. In the default count model, block triples are key, positive token count and text. A zero turn count omits the history block. Upserts keep every write by default for contract parity. Set arena.coalesce_turn_upserts to retain only final writes in final-write order.
- Use exact strings such as "1/10", "0.1", "9007199254740993" or "inf" for telemetry. Unquoted fractional JSON numbers are binary64. Send wide integers as strings before any JavaScript conversion. The lexical matcher folds ASCII only and checks adjacent Unicode letters, numbers and underscores.
- The **pack** method accepts budget_tokens, optional reflex_scores, satisfied_lods and solver. It uses the initialized graph without mutating the arena. **replay** accepts config and turns and runs an isolated trace. Use sequential steps for long sessions, since replay retains all receipts. These are local trusted-input interfaces. Bound the sizes of graphs and requests before exposing them to other clients.
- **auto** and **exact** attempt a proof on at most 64 active atoms. The search uses a relaxed suffix knapsack upper bound, up to 4,096 alternative levels and 200,000 search nodes. Where no tag spans the remaining decision boundary, earlier choices with identical blocked targets have the same future options. The solver discards a partial plan if another such plan already costs no more and scores at least as much. The gap is (optimal value − CELF value) / optimal value, zero for a proven zero optimum. Unproven results report a null optimum and gap, the actual solver and a fallback reason. **celf** selects Python-compatible heuristic behavior. The objective is floating point. Dependency closure and physical token accounting use integers.

Run **python3 scripts/check.py --differential** for the sealed contract, workspace checks, Python tests, JavaScript syntax checks and 5,000 stateful Rust/Python traces in each of CELF and automatic modes. Pass **--breaker /path/to/scanner.py** to include an optional diff escape-hatch scan. Cargo uses one job in this checkout.

## What a turn does

1. **Route the event.** A byte Aho–Corasick automaton folds ASCII and checks Unicode word boundaries. An interval tree evaluates exact numeric rules. Use strings for wide integers and rational limits across JSON boundaries. A DGIM window and winsorized exponentially weighted average classify streaming surprises.
2. **Choose evidence.** Each atom offers levels of detail from signature to full body. The packer orders prerequisites first, shares their cost across dependents, and counts overlapping topic benefits once. **auto** tries to prove the best assignment on up to 64 active atoms. **celf** chooses the faster greedy algorithm. Inspect the actual solver, fallback reason and measured gap on the receipt.
3. **Lay out the prompt.** L0 holds immutable instructions. L1 is the compacted snapshot. L2 appends file changes and conversation turns in order. L3 holds evidence for this turn only. The latest revision wins. Include keys and revision semantics in the text you send to the model.
4. **Account and commit.** A hard cap can reclaim old versions, shed temporary material or evict old conversation. A failed session step leaves the prior state intact. A cache profile verifies block fences, computes the token-ID prefix, and applies page, price, marker and expiry rules.

Each session is local and in memory. Use trusted inputs, keep source manifests private and enforce limits on incoming graphs and request sizes. Provider profiles estimate reuse from the preceding committed request. Real billing and memory pressure require observed provider counters. No model calls are made by the engine, lab or bundled Cascade example.
