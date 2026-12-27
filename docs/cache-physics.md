# Predict a prefix hit from the actual input

A request builder appends a block to a prompt. Two byte strings can merge into one token at that boundary. Even an unchanged token prefix may end in a partial cache page. Before sending the request, inspect what will be reusable and which tokens you will pay to process.

~~~python
from context_mmu import CachePhysicsProfile, DemoBPE, PromptArena

a = PromptArena([("rules", 1, "work")],
                profile=CachePhysicsProfile("vllm_paged", page_size=16),
                tokenizer=DemoBPE())
first = a.commit_turn(turn_content="bench", turn_timestamp=0)
assert first.cache.raw_seam_merges == (1,)
print(first.cache.rendered_prompt, first.cache.token_ids)
second = a.commit_turn(turn_content="details", turn_timestamp=15)
print(second.cache.token_lcp, second.cached_tokens, second.prefill_tokens)
~~~

With a profile, use **receipt.cache.rendered_prompt** or its **token_ids** as the input. The arena frames each block with a context header and footer. It checks that the full prompt produces exactly the concatenation of the individual framed ID sequences. A tokenizer that violates the fence aborts the turn. The framing is a tokenizer boundary and carries no trust or instruction-following guarantees. Persisted writes remain in the prompt until compaction. Applications should include any required key and version semantics in block content.

## Supply an encoding

Without a profile, the sealed count model uses explicit counts and block identities. With one, counts are recomputed for boot, updates, history, extras and every LOD. Nonempty event text creates history. Each atom's measured LOD costs must strictly increase. The default deterministic tokenizer emits one ID per UTF-8 byte. The small **demo** vocabulary intentionally merges work and bench. Neither is a production model encoding.

To check both real [OpenAI rank tables and split rules](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py), use a fresh virtual environment. The only network steps are package installation and the explicit public rank download.

~~~sh
python3 -m pip install tiktoken
python3 scripts/fetch_ranks.py target/ranks
cargo build -j 1 -p context-mmu-cli
python3 scripts/verify_bpe.py --ranks-dir target/ranks
python3 scripts/physics_parity.py --ranks-dir target/ranks
~~~

The Rust loader uses local SHA-256-pinned rank files and ordinary-text BPE. Special-looking strings remain literal. Python uses the same files and the optional tiktoken extension for these two encodings. A missing or corrupted file is an error. For another model implement **Tokenizer.encode** in Python or the Rust **Tokenizer** trait with **PromptArena::with_tokenizer**. Disable implicit BOS, EOS and chat template additions or include them explicitly in the layout.

~~~json
{"jsonrpc":"2.0","id":1,"method":"init","params":{"arena":{"boot_blocks":[["boot",1,"rules"]],"profile":{"provider":"openai"},"tokenizer":{"kind":"cl100k_base","ranks_path":"target/ranks/cl100k_base.tiktoken"}}}}
{"jsonrpc":"2.0","id":2,"method":"step","params":{"event_text":"an error occurred","turn_timestamp":100}}
{"jsonrpc":"2.0","id":3,"method":"encode","params":{"tokenizer":{"kind":"demo"},"texts":["work","bench","workbench"]}}
~~~

## Interpret the prediction

These are **configurable scenarios**. Providers vary by model, region, request shape, routing, server-side serialization and cache residency. Use measured usage for invoicing. Predictions compare with the preceding committed request, assuming residency until expiration. Reuse from older requests, concurrent traffic, memory pressure and hidden provider tokens are outside this two-request model.

| Provider scenario | Page | Floor | Read | Write |
| --- | ---: | ---: | ---: | ---: |
| vllm_paged | 16 | 0 | 0.10 | 1.00 |
| openai | 128 | 1,024 | 0.10 | 1.00 |
| gemini | 64 | 1,024 | 0.10 | 1.00 |
| anthropic | content blocks | 1,024 | 0.10 | 1.25 |

Set **page_size** to 16, 64 or 128 for a page experiment, or 1 for token granularity. Adjust **min_prefix_tokens**, **read_pct**, **write_pct** and **cache_ttl_sec** explicitly. vLLM's price columns are relative compute weights. Its [cache manager](https://docs.vllm.ai/en/stable/api/vllm/v1/core/kv_cache_manager/) reserves a prompt token for logits before rounding reuse down to whole pages. Newly cacheable complete pages count as writes. Unmarked or partial tails pay the base rate. Gemini page size and timeouts here are experiments. See the provider documentation for [Google](https://ai.google.dev/gemini-api/docs/caching), [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching) and [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

The raw ID LCP is independent of expiry. **cached_tokens** applies availability, page and marker rules. **billed_token_pct** is an integer in hundredths of a base input token. It counts hits at the read rate, new writes at the write rate and everything else at 100. Divide by 100 to obtain equivalent tokens.

For the ski-rental policy add dead tokens times **read_pct** to the accumulated rent on each turn after the first. Compact at or above the full rewrite budget of (live state + retained history, including the incoming turn) times **write_pct**. The policy charges a conservative full rewrite. The receipt independently prices actual ID reuse. A hard cap can force earlier compaction. If the gap between supplied timestamps in seconds **exceeds** the TTL (default 300), hits are zero. Reclaim any tombstones immediately with zero additional invalidation cost. The new request still pays for prefill. A missing timestamp leaves the logical clock unchanged. Time may never move backward.

## Place up to four cache_control markers

Marker indices are zero-based over the ordered blocks, ending before L3. On Anthropic, only the selected endpoints are written. A selected endpoint can read a matching prior endpoint up to 19 blocks back, including itself in the 20-position window. To apply a plan, construct one separate text content block per framed persistent segment and attach the ephemeral cache_control object at each listed index. Provider-specific content serialization can alter the prediction.

The solver maximizes expected one-turn savings under a supplied nonincreasing forecast of prefix survival. The built-in forecast is illustrative. It assigns 10,000 basis points to L0, 9,700 to L1 and 9,000 minus 50 per chronological delta or history block, down to 5,000. To use calibrated forecasts, call **optimal_breakpoints** with cumulative persistent token ends and survival probabilities in basis points.

For each selected end, multiply the additional span since the preceding marker by its survival probability and the read discount. Add current hits times the write-to-read discount, then subtract the write premium through the final marker. The dynamic program tracks the best plan with and without hit credit for each marker count. Monotone slopes and forecasts let it maintain a deque of candidate predecessors in linear time. Integer arithmetic resolves ties in favor of fewer then earlier markers. The Python and Rust tests check this objective against enumeration.
