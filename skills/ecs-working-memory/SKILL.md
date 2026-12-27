---
name: ecs-working-memory
description: Replace fragile markdown scratchpads with an ECS (Epistemic Causal Slab) causal working-memory graph and KV-aligned prefix slab. Use when an agent must track multi-turn file/tool observations, pin non-negotiable invariants, invalidate stale conclusions when tests fail or code changes, avoid repeating falsified hypotheses, or compile prompt-cache-aligned requests for Anthropic, OpenAI, Gemini, or vLLM.
---

# ECS Working Memory (`import ecs` / `@ecs-sdk/core`)

Flat markdown scratchpads (`NOTES.md`) and append-only chat transcripts fail on multi-turn engineering tasks in three ways:
1. **Silent Stale Beliefs:** When `auth.py` or a test output changes on turn 9, conclusions derived from turn 2 keep reading as authoritative facts.
2. **Broken KV-Cache Prefixes:** Editing or re-sorting a scratchpad near byte `0` invalidates chained PagedAttention / provider prompt-cache blocks (`H_i = sha256(H_{i-1} || block_i)`), dropping KV prefix reuse from `~90%` to `<30%`.
3. **Repeated Dead Ends:** Context compaction drops failed attempts, causing you or downstream subagents to retry disproved fixes.

Use **ECS (`Epistemic Causal Slab`)** as your structured working memory so every belief is causally pinned to exact input revisions and every prompt stays prefix-stable for GPU KV caches.

---

## 1. The Four-Node Epistemic Discipline

Never mix raw observations, derived conclusions, and hard constraints in freeform prose. Separate every piece of state into its exact ECS node type:

| Node Type | Python SDK Call | TypeScript SDK Call | Rule of Thumb |
|---|---|---|---|
| **Pinned Invariant (`L0`)** | `mem.pin_invariant(id, predicate)` | `mem.pinInvariant(id, predicate)` | Non-negotiable specs, safety bounds, or contracts. Frozen in `L0`; never evicted on compaction or handover. |
| **Versioned Fact (`L1` / Delta)** | `mem.observe_fact(id, content, summary=...)` | `mem.observeFact(id, content, { summary })` | Verbatim deterministic observations ONLY: file slices, test stdout, SQL rows, telemetry snapshots. Auto-increments `rev` only when SHA-256 content changes. |
| **Derived Claim (DAG Edge)** | `mem.derive_claim(id, claim, depends_on=[...])` | `mem.deriveClaim(id, claim, { dependsOn })` | Every inference or diagnosis you draw, explicitly listing upstream fact/claim IDs (`["auth.py"]` or `[("auth.py", 1)]`). |
| **Negative Memory (`RuledOut`)** | `mem.rule_out(id, desc, falsifying_trace=...)` | `mem.ruleOut(id, { description, falsifyingTrace })` | Every disproved hypothesis paired with the concrete trace that falsified it. |

### Minimal Python Setup (Zero External Dependencies)

```python
import ecs

mem = ecs.ECS(session_id="bugfix-auth", budget_tokens=8192, page_size=64)

# 1. Pin L0 invariants first so L0 KV blocks freeze immediately
mem.pin_invariant("inv:mtls", "Every /v2/billing route verifies client mTLS before opening a DB session.")
mem.pin_invariant("inv:latency", "Auth middleware p99 overhead must stay <= 4 ms.")

# 2. Record raw observations as FactNodes (or wrap deterministic tools with @ecs.tool)
mem.observe_fact(
    "file:auth.py",
    open("auth.py", encoding="utf-8").read(),
    summary="verify_mtls() checks cert.valid and cert.revoked; skew_s defaults to 0.",
)

# 3. Record conclusions as DerivedClaimNodes pinned to current revisions
mem.derive_claim(
    "claim:revocation-enforced",
    "verify_mtls rejects revoked client certificates before route dispatch",
    depends_on=["file:auth.py", "inv:mtls"],
)
```

### Automatic Tool Observation Decorator

Wrap file readers, test runners, or telemetry probes with `@ecs.tool` so every deterministic output automatically updates its `FactNode` revision and invalidates downstream claims if the output changed:

```python
@ecs.tool(mem, fact_id=lambda suite: f"pytest:{suite}")
def run_pytest(suite: str) -> str:
    ...
```

---

## 2. Handling Edits & Failing Tests: Stale-Cone Invalidation

Whenever a file is edited or a probe contradicts an earlier observation, re-ingest the fact under the **same `fact_id`**:

```python
obs = mem.observe_fact("file:auth.py", updated_source)
if obs.changed:
    print("Newly invalidated claims:", obs.receipt.invalidated_claim_ids)
    print("Full transitive stale cone:", mem.stale_cone())
```

### Rules When `mem.stale_cone()` Is Non-Empty

1. **Never act on a `[STALE]` claim.** ECS marks only the $K$ claims transitively reachable from `file:auth.py` as `STALE` (via the `clang -O3` Native C 64-bit bitset kernel in `~241 ns`–`1.7 µs`), leaving all $N - K$ orthogonal claims `VALID`.
2. **Re-verify in topological waves (`reverify_stale`), not one by one:**
   ```python
   def batch_verifier(shared_prefix: str, claim_suffixes: list[str]) -> list[tuple[bool, str]]:
       # Evaluate all claims in the current dependency wave sharing one frozen KV prefix.
       # Return (True, "") if the claim still holds on the new revision, or (False, "reason") if disproved.
       return [evaluate_against_prefix(shared_prefix, suffix) for suffix in claim_suffixes]

   receipt = mem.reverify_stale(verifier_fn=batch_verifier)
   # Verified claims re-pin to the new fact revision; any downstream claim depending
   # on a falsified claim is automatically quarantined with 0 wasted model calls!
   ```
3. **Log disproved hypotheses immediately in `RuledOut`:**
   ```python
   mem.rule_out(
       "hyp:redis-ttl-eviction",
       "401 spike caused by Redis session TTL eviction",
       falsifying_trace="redis INFO stats keyspace_misses=0 across 500 failing requests",
   )
   ```

---

## 3. Compiling KV-Cache-Aligned Prompts

Never manually concatenate sorted dictionaries into a prompt string. Let `PrefixStableSlab` keep `L0` invariants and `L1` snapshots byte-identical while appending `SUPERSEDES` deltas until exact mathematical break-even compaction:

```python
bundle = mem.step_prompt(query="Implement 30-second clock-skew tolerance without breaking revocation.")

# Inspect exact KV block reuse before calling a model
print(f"KV reuse: {bundle.kv.reuse_pct}% ({bundle.kv.reused_vram_blocks}/{bundle.kv.total_blocks} blocks)")

# Emit provider-native cache-aligned payloads:
anthropic_payload = ecs.to_anthropic_messages(bundle)      # ephemeral cache_control on L0 & L1 blocks
openai_messages   = ecs.to_openai_messages(bundle)         # frozen L0+L1 system prefix first
gemini_payload    = ecs.to_gemini_contents(bundle)         # cached_content_prefix + delta_tail_contents
vllm_payload      = ecs.to_vllm_granite_request(bundle)    # prompt + chained SHA-256 kv_block_hashes
```

---

## 4. Handing Off to Subagents or Fresh Context Windows

Before spawning a builder/verifier subagent or compacting a long session, compile a budget-bounded `HandoverCapsule` instead of passing a truncated chat log:

```python
capsule = mem.handover(
    budget_tokens=1500,
    next_action="Run pytest tests/test_auth_mtls.py with 30s skew certificate fixture",
    expected_signal="revoked cert still raises 403 while +25s skewed valid cert returns 200",
    falsifies_if="revoked cert passes or valid skewed cert returns 401",
)
assert capsule.verify_against(mem.graph)  # guarantees 100% invariants, 100% RuledOut, 0 stale claims
subagent_prompt = capsule.to_prompt()
```

---

## 5. Quick CLI Diagnostics

Run these from the repository root to verify your local ECS kernel and inspect live slab mechanics:

```sh
python3 -B -m ecs doctor                       # verify Native C11 kernel, Rust engine, Node SDK & benchmarks
python3 -B -m ecs demo                         # run 28-claim mutation, KV reuse & speculative wave tour
python3 -B -m ecs bench-native --iterations 5000
```

## Anti-Patterns to Avoid

- **Anti-Pattern 1 — Storing your own hypothesis via `observe_fact`:** If a model inferred it, it is a `DerivedClaimNode` (`derive_claim`) or `HypothesisNode` (`propose_hypothesis`), never a `FactNode`.
- **Anti-Pattern 2 — Renaming fact IDs on every turn (`auth_py_turn1`, `auth_py_turn2`):** Use a stable canonical ID (`file:auth.py`) so `observe_fact` increments `rev` (`r1 -> r2`), appends a `SUPERSEDES` record, and triggers automatic stale-cone invalidation.
- **Anti-Pattern 3 — Omitting `falsifying_trace` when ruling out a dead end:** Downstream agents trust a `RuledOut` tombstone because it carries the exact empirical counterexample (`pg_stat_activity=18%`, `pcap 0 misses`, failing assertion line).
