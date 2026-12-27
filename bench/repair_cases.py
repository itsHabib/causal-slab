"""Single-line regressions for measuring code retrieval and repair.

Only source text goes into the grader. A pass means the proposed line restores
the original module's AST, a stricter criterion than behavioral equivalence.
"""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class RepairCase:
    name: str
    path: str
    query: str
    issue: str
    test: str
    _statement: str
    _regression: str

    def _replace(self, original: str, line: str) -> str:
        rows = original.split("\n")
        matches = [i for i, row in enumerate(rows) if row.lstrip(" ") == self._statement]
        if len(matches) != 1 or "# BUG" in original:
            raise ValueError(f"{self.name}: expected one unmarked source statement in {self.path}")
        i = matches[0]
        rows[i] = rows[i].removesuffix(self._statement) + line
        return "\n".join(rows)

    def mutate(self, original: str) -> str:
        return self._replace(original, self._regression + "  # BUG")

    def grade(self, original: str, answer: str) -> bool:
        """Compare syntax in context. Never import, evaluate or run the answer."""
        if (type(answer) is not str or not 0 < len(answer) <= 512
                or not answer.isascii() or not answer.isprintable()
                or answer != answer.strip() or any(c in answer for c in "#;\\")):
            return False
        expected = ast.dump(ast.parse(original))
        candidate = self._replace(original, answer)
        try:
            actual = ast.dump(ast.parse(candidate))
        except (SyntaxError, ValueError, RecursionError):
            return False
        return actual == expected


CASES = (
    RepairCase(
        "final-page", "context_mmu/physics.py", "page_hit",
        "vLLM reports a full cache hit on a repeated 32-token prompt with 16-token pages. "
        "It must recompute the final token for logits. Other providers may reuse the entire prompt.",
        "tests.test_cache_physics.CacheTests.test_page_floors_and_ttl",
        'upper = max(0, prompt - 1) if self.provider == "vllm_paged" else prompt',
        "upper = prompt",
    ),
    RepairCase(
        "idle-clock", "context_mmu/physics.py", "advance",
        "A busy session triggers cold compaction five minutes after its first turn. "
        "The TTL measures idle time between consecutive turns.",
        "tests.test_cache_physics.CacheTests.test_prices_shift_threshold_and_expired_turns_pay_no_invalidation",
        "self.timestamp = now",
        "self.timestamp = last",
    ),
    RepairCase(
        "ephemeral-billing", "context_mmu/physics.py", "record",
        "Anthropic charges appear inflated when an ephemeral tail is appended. "
        "Only persistent cache writes incur the premium. Uncached input costs the base rate.",
        "tests.test_cache_physics.CacheTests.test_anthropic_uses_only_prior_persistent_writes",
        "billed = hit * p.read_pct + writes * p.write_pct + uncached * 100",
        "billed = hit * p.read_pct + writes * p.write_pct + uncached * p.write_pct",
    ),
    RepairCase(
        "marker-lookback", "context_mmu/markers.py", "_hit",
        "A cache entry at block zero remains reachable from block 20. "
        "The provider checks 20 positions in total, including the marked block.",
        "tests.test_markers.MarkerTests.test_twenty_positions_count_the_current_block",
        "return ends[i] if marker - i < _WINDOW else 0",
        "return ends[i] if marker - i <= _WINDOW else 0",
    ),
    RepairCase(
        "write-premium", "context_mmu/markers.py", "optimal_breakpoints",
        "The planner rejects even a guaranteed future read at 10% cost with a 125% write rate. "
        "Evaluate the extra expense of caching relative to ordinary input.",
        "tests.test_markers.MarkerTests.test_empty_floor_premium_and_hit",
        "premium = end * (write_pct - 100) * _BPS",
        "premium = end * write_pct * _BPS",
    ),
    RepairCase(
        "window-estimate", "context_mmu/stream.py", "estimate",
        "The anomaly count drops to zero on an isolated event. "
        "Approximate the uncertain overlap of the oldest bucket without discarding a singleton.",
        "tests.test_context_mmu.DGIMAndStreamTests.test_dgim_respects_theoretical_error_bound",
        "total -= oldest_contributing.count // 2",
        "total -= oldest_contributing.count",
    ),
    RepairCase(
        "suffix-matches", "context_mmu/reflex.py", "scan",
        "Substring matching finds 'she' but loses 'he' in 'ushers'. "
        "Report all patterns ending at each position, including nested suffixes.",
        "tests.test_context_mmu.ReflexAutomatonTests.test_overlapping_and_nested_patterns_match_bruteforce",
        "cur = self._out_link[cur]",
        "cur = 0",
    ),
    RepairCase(
        "duplicate-weights", "context_mmu/reflex.py", "route_fields",
        "Case variants of one lexical rule double an atom's score in case-insensitive mode. "
        "Count the strongest duplicate once and keep distinct evidence additive.",
        "tests.test_context_mmu.ReflexAutomatonTests.test_large_int_precision_and_decimal_metrics_and_case_dedupe",
        "k = (hit.atom_id, hit.dedupe_key)",
        "k = (hit.atom_id, hit.reason)",
    ),
    RepairCase(
        "cycle-members", "context_mmu/linker.py", "components",
        "Two mutually recursive functions absorb a helper that never calls back. "
        "Only mutually reachable symbols belong in one group.",
        "tests.test_auto_mipmap.CompilerTests.test_scc_keeps_internal_members_and_external_requirements",
        "todo.extend(reverse[node])",
        "todo.extend(edges[node])",
    ),
    RepairCase(
        "import-alias", "context_mmu/python_source.py", "_bindings",
        "After 'from store import DB as Source', an annotation referring to Source "
        "loses its link to DB. Preserve both the local name and original declaration.",
        "tests.test_auto_mipmap.CompilerTests.test_multiple_declarations_reference_typed_collaborators",
        "bindings[part.asname or part.name] = (module, part.name)",
        "bindings[part.name] = (module, part.name)",
    ),
    RepairCase(
        "receipt-order", "context_mmu/cascade.py", "CascadeReceipt",
        "A teacher receipt lists policy before its prerequisite types although the prompt "
        "presented types first. Attribution must follow actual prompt order.",
        "tests.test_cascade.EscalationTests.test_prompt_contains_every_prerequisite_once_and_only_attributed_atoms",
        "return tuple(atom_id for atom_id, _ in self.selection)",
        "return tuple(sorted(atom_id for atom_id, _ in self.selection))",
    ),
    RepairCase(
        "repeat-merges", "context_mmu/tokenizer.py", "_fold",
        "The demo tokenizer encodes 'ab' as one token but leaves later copies in 'ababab' "
        "unmerged. Each rank should cover all nonoverlapping instances.",
        "tests.test_tokenizer.TokenizerTests.test_demo_uses_ranked_pairs_across_boundaries",
        "symbols = symbols.replace(pair, token)",
        "symbols = symbols.replace(pair, token, 1)",
    ),
)
