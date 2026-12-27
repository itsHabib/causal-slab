# How much code did the agent need?

A coding agent has a bug report and knows the failing symbol. Should it request the entire file, the next 50 lines or a selection with the symbol's dependencies? In a recorded local-model baseline run (now standardized on work-portable **IBM Granite** `ibm-granite/granite-4.2-3b` / `granite4:3b`, fallback `ibm-granite/granite-4.0-1b`), ContextMMU used the fewest tokens. **Each approach restored only two of twelve statements.** One of the two successes changed with the retrieval method.

| Code returned by the tool | Input tokens | Generated tokens | Combined | Bug visible | Exact repairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole file | 28,159 | 645 | 28,804 | 12 / 12 | 2 / 12 |
| 50 lines from the declaration | 10,868 | 671 | 11,539 | 12 / 12 | 2 / 12 |
| ContextMMU via MCP | 9,585 | 651 | 10,236 | 12 / 12 | 2 / 12 |

Across both model calls per task, ContextMMU used 64.46% fewer tokens than the whole file and 11.29% fewer than the fixed window. These are the local model server's token counters. They include the tool request, conversation and answer. They do not measure a hosted client's bill or GPU cache hits.

## Look at the failures

- All three repaired the idle-clock error. They changed the stored time from the previous timestamp to the current one.
- Only the whole file restored the duplicate-rule scoring key. ContextMMU supplied the `dedupe_key` field declaration but omitted how that value is calculated. The window omitted both.
- Only the two smaller inputs restored the reverse-edge traversal for recursive declarations.
- The model returned the unchanged buggy statement on seven whole files, five windows and six ContextMMU selections. Showing a faulty line did not ensure the model would fix it.

An exact repair must restore the original Python syntax tree. This excludes alternate valid implementations. For instance, on `repeat-merges` the smaller inputs led to `symbols.replace(pair, token, symbols.count(pair))`. With this nonempty pair, the explicit count covers all non-overlapping occurrences, like the original two-argument call. It still scores zero. The [saved results](../bench/results/agent.json) contain each decoded line and the two token counts per model call. The original run saved only the decoded answers, so duplicate JSON keys cannot be audited after the fact. New runs preserve the raw reply and reject repeated fields.

### What to do when a signature is insufficient

The duplicate-rule bug was in the `route_fields` method. Its first selection included the field `dedupe_key: str` and these lines from the faulty method.

~~~python
all_hits = [hit for field in fields for hit in self.automaton.scan(field)]
# ...
k = (hit.atom_id, hit.reason)  # BUG
~~~

To learn how a hit gets its key, follow the call to `scan`. The first selection lists the method as a signature. The body constructs the key. Repeating the query for `route_fields` at 8,192 bytes still returned 2,344 bytes. Raising the ceiling did not request more detail about the helper. Asking for `scan` directly revealed the missing lines in `AhoCorasickAutomaton.scan`.

~~~python
reason=f"lex:{rule.pattern}",
dedupe_key=f"lex:{norm_key}:{int(rule.whole_token)}",
~~~

The reason preserves the original spelling. The key uses the normalized pattern, so it groups case variants. Try that second lookup on the clean checkout.

~~~sh
python3 -B -m context_mmu . scan --path context_mmu/reflex.py --budget 4096 --prompt
~~~

This follow-up happened after scoring. No arm received another attempt.

## How the comparison works

1. [Twelve test cases](../bench/repair_cases.py) each change one real line in a ContextMMU module and add a `# BUG` comment. A [test](../tests/test_repair_cases.py) verifies that the clean module passes and the fixed, project-authored mutation fails the named unit test. Each trial uses a temporary directory containing just the affected module.
2. A fresh conversation gives the local model (`granite4:3b` default) the file, symbol and issue. It must request the named symbol using the same tool schema in all three conditions. The harness rotates the order of the conditions across cases. Temperature is zero and seed is 42.
3. The control responses return the entire module or 50 lines starting at the declaration. They ignore the selection budget. The ContextMMU condition sends the tool call through the Python MCP client to a Rust-backed stdio server with a 4,096-byte selection budget. The model sees the text block. The harness keeps the structured receipt locally.
4. A second model call requests a single replacement line in JSON. The grader parses the proposed replacement in context and compares syntax trees. It never executes generated code. Invalid tool calls, malformed answers and length stops count as failures. The run made 72 local calls with a maximum of 160 generated tokens each.

This test isolates a small repair after localization. It does not measure finding an unknown bug, navigating a large repository, writing a multi-file patch or recovering from test feedback. The low success count and single model are insufficient to claim equal repair quality. For larger changes, inspect omitted definitions and run the project's tests.

## Reproduce

From the checkout with Python 3.11+ on macOS or Linux, recheck the recorded source hashes, answers and arithmetic without running a model.

~~~sh
python3 -B -m unittest discover -s tests -p 'test_*benchmark.py'
python3 -B -m unittest discover -s tests -p test_repair_cases.py
~~~

For a new model run, install [Ollama](https://ollama.com/) and start its local service. The measured run used Ollama 0.32.5 and Q4_K_M weights. The runner requires the exact local model digest in [the adapter](../bench/local_model.py). It will stop if the tag has changed. The optional model download is several gigabytes. Allow room for memory pressure and run builds separately from inference.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install maturin==1.16.0 mcp==2.4.0
CARGO_BUILD_JOBS=1 maturin develop --release --locked
ollama pull granite4:3b
python -B -m bench.agent_benchmark --out target/my-agent-run.json
~~~

The benchmark starts the server from the working tree. Check `backend` on the ContextMMU rows in your output. The [harness](../bench/agent_benchmark.py) contacts only the local Ollama port and refuses to overwrite an existing report. Choose an existing output directory. With `--out`, a temporary JSON Lines file in that directory holds settings and each completed attempt. If interrupted, inspect the path printed on stderr. A new run starts from the beginning. After successful publication of the report, the runner removes its temporary log. Package and weight downloads are separate setup steps.
