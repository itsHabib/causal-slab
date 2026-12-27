"""Volatility-Tiered Physical KV-Prefix Arena (L0 | L1 | L2 Unified WAL | L3 Evicted Tail)."""

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from .physics import CachePhysicsProfile, CacheReceipt
    from .tokenizer import Tokenizer


@dataclass(frozen=True)
class PromptBlock:
    """Immutable physical token segment rendered into the Transformer prompt."""

    tier: str       # "L0", "L1", "D" (L2 state delta), "H" (L2 turn history), or "L3"
    key: str
    version: int
    tokens: int
    content: str

    def __post_init__(self) -> None:
        if self.tier not in ("L0", "L1", "D", "H", "L3"):
            raise ValueError(f"Invalid PromptBlock.tier {self.tier!r}")
        if not isinstance(self.key, str):
            raise ValueError("PromptBlock.key must be a str")
        if type(self.version) is not int or self.version < 0:
            raise ValueError("PromptBlock.version must be a non-negative int")
        if type(self.tokens) is not int or self.tokens < 1:
            raise ValueError("PromptBlock.tokens must be a positive int")

    def cache_identity(self) -> tuple[str, str, int, int, str]:
        return (self.tier, self.key, self.version, self.tokens, self.content)


@dataclass(frozen=True)
class TurnReceipt:
    """Exact physical KV-cache and Ski-Rental accounting for one rendered turn."""

    turn_index: int
    compacted: bool
    compaction_reason: str
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    boot_tokens: int
    live_state_tokens: int
    dead_tokens: int
    history_tokens: int
    ephemeral_l3_tokens: int
    evicted_history_tokens: int
    dropped_l3_tokens: int
    cumulative_waste_pct: int
    rewrite_cost_pct: int
    blocks: tuple[PromptBlock, ...]
    cache: Optional["CacheReceipt"] = None


def physical_lcp_tokens(
    prev_blocks: Sequence[PromptBlock] | None,
    cur_blocks: Sequence[PromptBlock],
) -> int:
    """Block-aligned Longest Common Prefix token sum between consecutive rendered prompts.

    Note: assumes delimiter-isolated blocks (e.g. newline/XML-fenced segments where BPE merges
    do not cross block boundaries). Sub-page alignment (e.g. 128-token vLLM pages) can round
    this down via `(lcp // page_size) * page_size`.
    """
    if not prev_blocks:
        return 0
    cached = 0
    for a, b in zip(prev_blocks, cur_blocks):
        if a.cache_identity() != b.cache_identity():
            break
        cached += a.tokens
    return cached


class PromptArena:
    """LSM-structured prompt memory preserving prefix KV-cache invariance and strict hard caps.

    Physical layout in linear token order:
      [ L0: Frozen Boot ] -> [ L1: Compacted Epoch Snapshot ]
      -> [ L2: Unified Chronological WAL (State Deltas + Turn History) ]
      -> [ L3: Single-Tick Ephemeral Tail (evicted immediately after turn) ]

    Strict `hard_token_cap` enforcement (transactional):
      1. If `boot_tokens + post_upsert_live_state_tokens + current_turn_tokens > hard_token_cap`,
         refuses transactionally (`ValueError`) BEFORE mutating arena state.
      2. If `projected_total > hard_token_cap`:
         a. Reclaims dead tombstones via `L1 + L2` compaction first (if `dead_tokens > 0`).
         b. Drops trailing ephemeral `L3` slices if still over `hard_token_cap`.
         c. Evicts oldest prior `H` turn history entries (and compacts cleanly into `L1`) if
            persistent state + prior history still exceeds `hard_token_cap`.
      Every committed `TurnReceipt` is guaranteed to satisfy `prompt_tokens <= hard_token_cap`.
    """

    def __init__(
        self,
        boot_blocks: Sequence[tuple[str, int, str]],
        *,
        cached_ratio_pct: int = 10,
        hard_token_cap: int | None = None,
        coalesce_turn_upserts: bool = False,
        profile: "CachePhysicsProfile | dict | None" = None,
        tokenizer: "Tokenizer | dict | None" = None,
    ) -> None:
        if type(cached_ratio_pct) is not int or not (1 <= cached_ratio_pct <= 100):
            raise ValueError("cached_ratio_pct must be an int in [1, 100]")
        if hard_token_cap is not None and (type(hard_token_cap) is not int or hard_token_cap < 1):
            raise ValueError("hard_token_cap must be a positive int or None")

        self._physics = None
        if tokenizer is not None and profile is None:
            raise ValueError("tokenizer requires a cache physics profile")
        if profile is not None:
            from .physics import CachePhysics, CachePhysicsProfile
            from .tokenizer import build_tokenizer

            if isinstance(profile, dict):
                profile = CachePhysicsProfile(**profile)
            if not isinstance(profile, CachePhysicsProfile):
                raise ValueError("expected a CachePhysicsProfile")
            if tokenizer is None or isinstance(tokenizer, dict):
                tokenizer = build_tokenizer(tokenizer)
            self._physics = CachePhysics(profile, tokenizer)
        self._l0: tuple[PromptBlock, ...] = tuple(
            PromptBlock("L0", str(k), 0, self.block_tokens(int(tok), str(txt)), str(txt))
            for k, tok, txt in boot_blocks
        )
        if not self._l0:
            raise ValueError("PromptArena requires at least one L0 boot block")

        self.boot_tokens: int = sum(b.tokens for b in self._l0)
        if hard_token_cap is not None and self.boot_tokens > hard_token_cap:
            raise ValueError("boot_tokens exceeds hard_token_cap")

        self.cached_ratio_pct = cached_ratio_pct
        self.hard_token_cap = hard_token_cap
        self.coalesce_turn_upserts = bool(coalesce_turn_upserts)

        self._l1: list[PromptBlock] = []
        self._l2: list[PromptBlock] = []
        self._latest_state: dict[str, tuple[int, int, str, int | None]] = {}
        self._dead_tokens: int = 0
        self._history_tokens: int = 0
        self._cumulative_waste_pct: int = 0
        self._turn_index: int = 0
        self._prev_rendered: tuple[PromptBlock, ...] | None = None
        self._pending_upserts: list[tuple[str, int, str, int | None]] = []

    def fork(self) -> "PromptArena":
        """Copy mutable indices. Tokenizer, immutable blocks and IDs are shared."""
        other = copy(self)
        other._l1 = self._l1.copy()
        other._l2 = self._l2.copy()
        other._latest_state = self._latest_state.copy()
        other._pending_upserts = self._pending_upserts.copy()
        other._physics = copy(self._physics)
        return other

    @property
    def profile(self) -> "CachePhysicsProfile | None":
        return self._physics.profile if self._physics is not None else None

    def block_tokens(self, supplied: int, content: str) -> int:
        return self._physics.count(content) if self._physics is not None else supplied

    def history_size(self, supplied: int, content: str) -> int:
        if supplied == 0 and not content:
            return 0
        return self.block_tokens(supplied, content)

    @property
    def dead_tokens(self) -> int:
        return self._dead_tokens

    @property
    def live_state_tokens(self) -> int:
        return sum(v[1] for v in self._latest_state.values())

    @property
    def history_tokens(self) -> int:
        return self._history_tokens

    def projected_persistent_live_tokens(self, incoming_turn_tokens: int = 0) -> int:
        """Return `boot + live_state (including pending upserts) + history + incoming_turn`."""
        sim_sizes = {k: v[1] for k, v in self._latest_state.items()}
        for k, tok, _txt, _lod in self._pending_upserts:
            sim_sizes[k] = tok
        return self.boot_tokens + sum(sim_sizes.values()) + self._history_tokens + incoming_turn_tokens

    def active_persistent_lods(self) -> dict[str, int]:
        """Return `{key: lod}` for committed + pending persistent state items."""
        out = {
            k: lod
            for k, (_ver, _tok, _txt, lod) in self._latest_state.items()
            if lod is not None
        }
        for k, _tok, _txt, lod in self._pending_upserts:
            if lod is None:
                out.pop(k, None)
            else:
                out[k] = lod
        return out

    def effective_state(self) -> dict[str, tuple[int, int, str]]:
        return {
            k: (ver, tok, txt)
            for k, (ver, tok, txt, _lod) in sorted(self._latest_state.items())
        }

    def stage_upsert(
        self,
        key: str,
        tokens: int,
        content: str,
        *,
        lod: int | None = None,
    ) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty str")
        tokens = self.block_tokens(tokens, str(content))
        if type(tokens) is not int or tokens < 1:
            raise ValueError("tokens must be a positive int")
        self._pending_upserts.append((key, tokens, str(content), lod))

    def clear_pending_upserts(self) -> None:
        self._pending_upserts.clear()

    def commit_turn(
        self,
        *,
        turn_tokens: int = 0,
        turn_content: str = "",
        ephemeral_blocks: Sequence[tuple[str, int, str]] = (),
        key_sort_fn=None,
        turn_timestamp: int | None = None,
    ) -> TurnReceipt:
        """Commit after all cap, tokenization, clock and cache checks succeed."""
        next_arena = self.fork()
        receipt = next_arena._commit_turn(turn_tokens, turn_content, ephemeral_blocks,
                                          key_sort_fn, turn_timestamp)
        self.__dict__.update(next_arena.__dict__)
        return receipt

    def _commit_turn(self, turn_tokens, turn_content, ephemeral_blocks,
                     key_sort_fn, turn_timestamp) -> TurnReceipt:
        if self._physics is None and turn_timestamp is not None:
            raise ValueError("turn_timestamp requires a profile")
        cold = self._physics.advance(turn_timestamp) if self._physics else False
        turn_tokens = self.history_size(turn_tokens, turn_content)
        if self._physics:
            ephemeral_blocks = [(k, self.block_tokens(n, text), text) for k, n, text in ephemeral_blocks]
        if type(turn_tokens) is not int or turn_tokens < 0:
            raise ValueError("turn_tokens must be a non-negative int")

        staged = list(self._pending_upserts)
        if self.coalesce_turn_upserts and len(staged) > 1:
            # Keep only the final write per key within the same turn while preserving last-write order.
            last_idx_by_key = {k: idx for idx, (k, _t, _c, _l) in enumerate(staged)}
            staged = [item for idx, item in enumerate(staged) if last_idx_by_key[item[0]] == idx]

        # Pre-check minimum irreducible footprint (boot + live state + current turn message) against hard_token_cap!
        if self.hard_token_cap is not None:
            sim_live = {k: v[1] for k, v in self._latest_state.items()}
            for k, tok, _txt, _lod in staged:
                sim_live[k] = tok
            min_footprint = self.boot_tokens + sum(sim_live.values()) + turn_tokens
            if min_footprint > self.hard_token_cap:
                raise ValueError(
                    f"Irreducible turn footprint ({min_footprint} tokens) exceeds hard_token_cap ({self.hard_token_cap})"
                )

        t = self._turn_index
        for key, tok, txt, lod in staged:
            if key in self._latest_state:
                old_ver, old_tok, _old_txt, _old_lod = self._latest_state[key]
                self._dead_tokens += old_tok
                ver = old_ver + 1
            else:
                ver = 1
            self._latest_state[key] = (ver, tok, txt, lod)
            self._l2.append(PromptBlock("D", key, ver, tok, txt))
        self._pending_upserts.clear()

        if turn_tokens > 0:
            self._l2.append(PromptBlock("H", f"turn:{t}", 0, turn_tokens, turn_content))
            self._history_tokens += turn_tokens

        tail = [
            PromptBlock("L3", str(ek), t, int(etok), str(etxt))
            for ek, etok, etxt in ephemeral_blocks
            if int(etok) > 0
        ]
        orig_l3_tokens = sum(b.tokens for b in tail)
        live_tok = self.live_state_tokens
        read_pct = self.profile.read_pct if self.profile else self.cached_ratio_pct
        write_pct = self.profile.write_pct if self.profile else 100
        rewrite_cost_pct = 0 if cold else (live_tok + self._history_tokens) * write_pct

        compacted = False
        reason = "none"
        evicted_hist_tokens = 0
        dropped_l3_tokens = 0

        if t > 0 and self._dead_tokens > 0:
            self._cumulative_waste_pct += self._dead_tokens * read_pct
            if self._cumulative_waste_pct >= rewrite_cost_pct:
                compacted = True
                reason = "ttl_cold_wake" if cold else "ski_rental_threshold"

        # Enforce hard_token_cap strictly if configured:
        if self.hard_token_cap is not None:
            cur_total = self.boot_tokens + live_tok + self._dead_tokens + self._history_tokens + sum(b.tokens for b in tail)
            if not compacted and cur_total > self.hard_token_cap and self._dead_tokens > 0:
                compacted = True
                reason = "hard_token_cap_reclaim_dead"

            post_dead = 0 if compacted else self._dead_tokens
            cur_total = self.boot_tokens + live_tok + post_dead + self._history_tokens + sum(b.tokens for b in tail)

            # Shed trailing L3 ephemeral slices before touching persistent history
            while tail and cur_total > self.hard_token_cap:
                dropped = tail.pop()
                dropped_l3_tokens += dropped.tokens
                cur_total -= dropped.tokens

            # If still over cap, compact + evict oldest prior H history blocks (never the current turn block!)
            if cur_total > self.hard_token_cap:
                compacted = True
                if reason == "none":
                    reason = "hard_token_cap_evict_history"

        if compacted:
            kept_history = [blk for blk in (self._l1 + self._l2) if blk.tier == "H"]
            if self.hard_token_cap is not None:
                l3_now = sum(b.tokens for b in tail)
                # Evict oldest prior turns until boot + live + kept_history + l3_now <= hard_token_cap
                while (
                    len(kept_history) > (1 if turn_tokens > 0 else 0)
                    and (self.boot_tokens + live_tok + sum(h.tokens for h in kept_history) + l3_now) > self.hard_token_cap
                ):
                    ev = kept_history.pop(0)
                    evicted_hist_tokens += ev.tokens
                    self._history_tokens -= ev.tokens

            ordered_keys = sorted(self._latest_state.keys(), key=key_sort_fn)
            self._l1 = [
                PromptBlock(
                    "L1",
                    k,
                    self._latest_state[k][0],
                    self._latest_state[k][1],
                    self._latest_state[k][2],
                )
                for k in ordered_keys
            ] + kept_history
            self._l2 = []
            self._dead_tokens = 0
            self._cumulative_waste_pct = 0

        rendered = tuple([*self._l0, *self._l1, *self._l2, *tail])
        prompt_tok = sum(b.tokens for b in rendered)
        if self.hard_token_cap is not None and prompt_tok > self.hard_token_cap:
            raise AssertionError(f"hard_token_cap invariant violated: {prompt_tok} > {self.hard_token_cap}")

        cache = self._physics.record(rendered, cold) if self._physics else None
        cached_tok = cache.cached_tokens if cache else physical_lcp_tokens(self._prev_rendered, rendered)
        prefill_tok = prompt_tok - cached_tok

        receipt = TurnReceipt(
            turn_index=t,
            compacted=compacted,
            compaction_reason=reason,
            prompt_tokens=prompt_tok,
            cached_tokens=cached_tok,
            prefill_tokens=prefill_tok,
            boot_tokens=self.boot_tokens,
            live_state_tokens=live_tok,
            dead_tokens=self._dead_tokens,
            history_tokens=self._history_tokens,
            ephemeral_l3_tokens=orig_l3_tokens - dropped_l3_tokens,
            evicted_history_tokens=evicted_hist_tokens,
            dropped_l3_tokens=dropped_l3_tokens,
            cumulative_waste_pct=self._cumulative_waste_pct,
            rewrite_cost_pct=rewrite_cost_pct,
            blocks=rendered,
            cache=cache,
        )
        self._prev_rendered = rendered
        self._turn_index += 1
        return receipt


def simulate_arena_trace(
    boot_tokens: int,
    cached_ratio_pct: int,
    turns: Sequence[tuple[Sequence[Sequence[int]], int, int]],
) -> list[dict[str, object]]:
    """Pure trace adapter matching the sealed `contracts/contract.py` specification."""
    arena = PromptArena([("boot", int(boot_tokens), "BOOT")], cached_ratio_pct=int(cached_ratio_pct))
    trace: list[dict[str, object]] = []

    for idx, turn in enumerate(turns):
        upserts, hist_tokens, l3_tokens = turn
        for k_id, tok in upserts:
            key_int = int(k_id)
            tok_int = int(tok)
            arena.stage_upsert(str(key_int), tok_int, f"k{key_int}:{tok_int}")
        eph = [(f"eph:{idx}", int(l3_tokens), "L3")] if int(l3_tokens) > 0 else []
        receipt = arena.commit_turn(
            turn_tokens=int(hist_tokens),
            turn_content=f"h:{idx}",
            ephemeral_blocks=eph,
            key_sort_fn=int,
        )
        eff = arena.effective_state()
        live_keys = [[int(k), eff[k][1]] for k in sorted(eff, key=int)]
        trace.append(
            {
                "compacted": receipt.compacted,
                "prompt_tokens": receipt.prompt_tokens,
                "cached_tokens": receipt.cached_tokens,
                "prefill_tokens": receipt.prefill_tokens,
                "dead_tokens": receipt.dead_tokens,
                "live_keys": live_keys,
            }
        )
    return trace
