"""PrefixStableSlab: Append-Only KV-Cache-Aligned Virtual Memory with Break-Even Compaction."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Sequence

from .arena import PromptBlock
from .physics import CachePhysics, CachePhysicsProfile, CacheReceipt
from .tokenizer import ByteTokenizer, Tokenizer, build_tokenizer


@dataclass(frozen=True)
class PageSlot:
    """Physical KV-cache page annotation for observability and UI/benchmark inspection."""

    page_index: int
    token_start: int
    token_end: int
    zone: str   # "FROZEN_PREFIX" | "DELTA_TAIL"
    state: str  # "CACHED" | "SUPERSEDED" | "APPEND_DELTA" | "COMPACTED_WRITE"
    keys: tuple[str, ...]


@dataclass(frozen=True)
class SlabTurnReceipt:
    """Exact per-turn physical KV-cache accounting and break-even compaction telemetry."""

    turn_index: int
    compacted: bool
    compaction_reason: str
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    prefix_reuse_pct: float
    frozen_prefix_tokens: int
    frozen_pages: int
    tail_delta_tokens: int
    dead_tokens: int
    live_mutable_tokens: int
    cumulative_delta_tax_pct: int
    prefix_rewrite_cost_pct: int
    billed_token_pct: int
    rendered_prompt: str
    cache: CacheReceipt
    page_map: tuple[PageSlot, ...]


class PrefixStableSlab:
    """Append-only page-aligned virtual memory slab preserving KV-cache prefix stability.

    Physical layout:
      [ L0: Permanent Pinned Prefix (system rules / invariants / shared tenant slab) + page pad ]
      -> [ L1: Immutable Compacted Snapshot Pages ]
      -> [ D/H: Append-Only Delta & Tombstone Tail (`SUPERSEDES atom@r1 -> r2`) ]

    Compaction runs ONLY at the provably optimal break-even point (or free TTL cold wake):
      cumulative_delta_tax_pct >= prefix_rewrite_cost_pct
    where:
      delta_tax_step_pct     = dead_tokens * profile.read_pct
      prefix_rewrite_cost_pct = live_mutable_tokens * max(profile.write_pct - profile.read_pct, 1)
    """

    def __init__(
        self,
        *,
        profile: CachePhysicsProfile | None = None,
        tokenizer: Tokenizer | dict | None = None,
        frozen_blocks: Sequence[tuple[str, str]] = (),
        page_align_frozen: bool = True,
        session_id: str = "root",
    ) -> None:
        self.profile = profile if profile is not None else CachePhysicsProfile("vllm_paged", page_size=128)
        self.tokenizer = build_tokenizer(tokenizer) if isinstance(tokenizer, dict) else (
            tokenizer if tokenizer is not None else ByteTokenizer()
        )
        self._physics = CachePhysics(self.profile, self.tokenizer)
        self.page_align_frozen = bool(page_align_frozen)
        self.session_id = str(session_id)

        base_blocks = list(frozen_blocks) if frozen_blocks else [
            ("slab:boot", "ContextMMU v2 PrefixStableSlab. Later SUPERSEDES deltas override earlier revisions.")
        ]
        l0_list: list[PromptBlock] = []
        for key, content in base_blocks:
            tok = self._physics.count(str(content))
            l0_list.append(PromptBlock("L0", str(key), 0, tok, str(content)))
        if self.page_align_frozen and self.profile.page_size > 1:
            pad_block = self._build_alignment_pad(sum(b.tokens for b in l0_list), "L0", "slab:l0_pad")
            if pad_block is not None:
                l0_list.append(pad_block)
        self._l0: tuple[PromptBlock, ...] = tuple(l0_list)
        self._l1: list[PromptBlock] = []
        self._tail: list[PromptBlock] = []

        # key -> (rev, live_tokens, raw_content, tombstone_flag)
        self._live: dict[str, tuple[int, int, str]] = {}
        self._versions: dict[str, int] = {}
        self._staged: list[tuple[str, str, str | None]] = []  # (op: "put"|"del", key, content)
        self._dead_tokens: int = 0
        self._tail_history_tokens: int = 0
        self._cumulative_delta_tax_pct: int = 0
        self._turn_index: int = 0
        self._compaction_count: int = 0

    def _build_alignment_pad(self, current_tokens: int, tier: str, key: str) -> PromptBlock | None:
        page = self.profile.page_size
        rem = current_tokens % page
        if rem == 0:
            return None
        need = page - rem
        # Construct deterministic padding whose exact framed token length matches a page boundary.
        # ByteTokenizer: exact byte match; BPE tokenizers: adjust pad length monotonically to exact remainder.
        empty_frame_overhead = self._physics.count(" ")
        while empty_frame_overhead > need:
            need += page
        extra = need - empty_frame_overhead
        text = " " + ("." * extra)
        tok = self._physics.count(text)
        # Fine-tune for BPE tokenizers where repeated characters merge into multi-byte tokens.
        steps = 0
        while (current_tokens + tok) % page != 0 and steps < page * 4:
            text += " " if steps % 2 == 0 else "_"
            tok = self._physics.count(text)
            steps += 1
        return PromptBlock(tier, key, 0, tok, text)

    @property
    def frozen_l0_tokens(self) -> int:
        return sum(b.tokens for b in self._l0)

    @property
    def dead_tokens(self) -> int:
        return self._dead_tokens

    @property
    def live_mutable_tokens(self) -> int:
        return sum(item[1] for item in self._live.values())

    @property
    def compaction_count(self) -> int:
        return self._compaction_count

    def effective_atoms(self) -> dict[str, tuple[int, str]]:
        return {k: (rev, content) for k, (rev, _tok, content) in sorted(self._live.items())}

    def put(self, atom_id: str, content: str) -> int:
        """Stage an append-only revision update (`SUPERSEDES atom@r_old -> r_new`).

        Multiple uncommitted writes to the same `atom_id` within a turn return
        strictly increasing staged revisions matching `commit_turn()`.
        """
        if type(atom_id) is not str or not atom_id.strip():
            raise ValueError("atom_id must be a non-empty string")
        if type(content) is not str or not content:
            raise ValueError("content must be a non-empty string")
        staged_count = sum(1 for _op, k, _c in self._staged if k == atom_id)
        next_rev = self._versions.get(atom_id, 0) + staged_count + 1
        self._staged.append(("put", atom_id, content))
        return next_rev

    def delete(self, atom_id: str) -> int:
        """Stage an append-only tombstone for an existing atom."""
        if type(atom_id) is not str or not atom_id.strip():
            raise ValueError("atom_id must be a non-empty string")
        staged_count = sum(1 for _op, k, _c in self._staged if k == atom_id)
        next_rev = self._versions.get(atom_id, 0) + staged_count + 1
        self._staged.append(("del", atom_id, None))
        return next_rev

    def fork_session(self, session_id: str) -> "PrefixStableSlab":
        """Create an isolated per-tenant / per-session overlay sharing the exact frozen prefix.

        The forked session inherits the identical frozen L0+L1 pages and warm CachePhysics prefix
        from the parent slab so tenant turns immediately reuse the shared prefix cache while
        keeping all subsequent session deltas strictly isolated.
        """
        if type(session_id) is not str or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        child = copy(self)
        child.session_id = session_id
        child._l1 = list(self._l1)
        child._tail = list(self._tail)
        child._live = dict(self._live)
        child._versions = dict(self._versions)
        child._staged = []
        child._physics = copy(self._physics)
        # Warm shared prefix KV cache if parent has not yet emitted a turn.
        if not child._physics.previous:
            base = tuple([*child._l0, *child._l1])
            _, ids, _ = child._physics._layout(base)
            child._physics.previous = ids
        return child

    def _build_page_map(
        self,
        blocks: tuple[PromptBlock, ...],
        cached_tokens: int,
        compacted: bool,
    ) -> tuple[PageSlot, ...]:
        page = max(1, self.profile.page_size)
        total = sum(b.tokens for b in blocks)
        if total == 0:
            return ()
        frozen_end = sum(b.tokens for b in self._l0) + sum(b.tokens for b in self._l1)
        # Build token spans for each block to detect superseded dead blocks inside pages.
        spans: list[tuple[int, int, PromptBlock, bool]] = []
        cursor = 0
        for blk in blocks:
            end = cursor + blk.tokens
            is_dead = False
            if blk.tier in ("L1", "D") and not blk.key.startswith("slab:"):
                live_entry = self._live.get(blk.key)
                if live_entry is None or live_entry[0] != blk.version:
                    is_dead = True
            spans.append((cursor, end, blk, is_dead))
            cursor = end

        slots: list[PageSlot] = []
        for p_idx, start in enumerate(range(0, total, page)):
            end = min(total, start + page)
            overlap = [sp for sp in spans if sp[0] < end and sp[1] > start]
            keys = tuple(dict.fromkeys(sp[2].key for sp in overlap))
            zone = "FROZEN_PREFIX" if start < frozen_end else "DELTA_TAIL"
            has_dead = any(sp[3] for sp in overlap)
            rebuilt_overlap = any(sp[2].tier == "L1" for sp in overlap)
            if compacted and (start >= self.frozen_l0_tokens or (start < self.frozen_l0_tokens < end and rebuilt_overlap)):
                state = "COMPACTED_WRITE"
            elif end <= cached_tokens:
                state = "SUPERSEDED" if has_dead else "CACHED"
            else:
                state = "APPEND_DELTA"
            slots.append(
                PageSlot(
                    page_index=p_idx,
                    token_start=start,
                    token_end=end,
                    zone=zone,
                    state=state,
                    keys=keys,
                )
            )
        return tuple(slots)

    def commit_turn(
        self,
        turn_text: str = "",
        *,
        turn_timestamp: int | None = None,
        force_compact: bool = False,
    ) -> SlabTurnReceipt:
        """Commit staged deltas/tombstones, evaluate break-even compaction, and record cache physics."""
        cold = self._physics.advance(turn_timestamp)
        t = self._turn_index

        for op, key, content in self._staged:
            prev_ver = self._versions.get(key, 0)
            new_ver = prev_ver + 1
            self._versions[key] = new_ver
            old_live = self._live.get(key)
            if op == "put":
                assert content is not None
                if old_live is not None:
                    self._dead_tokens += old_live[1]
                    delta_text = f"SUPERSEDES {key}@r{old_live[0]} -> r{new_ver}\n{content}"
                else:
                    delta_text = f"SET {key}@r{new_ver}\n{content}"
                tok = self._physics.count(delta_text)
                self._live[key] = (new_ver, tok, content)
                self._tail.append(PromptBlock("D", key, new_ver, tok, delta_text))
            else:
                if old_live is not None:
                    self._dead_tokens += old_live[1]
                    del self._live[key]
                tomb_text = f"TOMBSTONE {key}@r{prev_ver} -> deleted@r{new_ver}"
                tok = self._physics.count(tomb_text)
                self._dead_tokens += tok
                self._tail.append(PromptBlock("D", key, new_ver, tok, tomb_text))
        self._staged.clear()

        if turn_text:
            h_tok = self._physics.count(turn_text)
            self._tail.append(PromptBlock("H", f"turn:{t}", t, h_tok, turn_text))
            self._tail_history_tokens += h_tok

        live_mut_tok = self.live_mutable_tokens
        rewrite_unit = max(self.profile.write_pct - self.profile.read_pct, 1)
        rewrite_cost_pct = 0 if cold else (live_mut_tok + self._tail_history_tokens) * rewrite_unit

        compacted = False
        reason = "none"
        if force_compact:
            compacted = True
            reason = "manual"
        elif t > 0 and self._dead_tokens > 0:
            self._cumulative_delta_tax_pct += self._dead_tokens * self.profile.read_pct
            if self._cumulative_delta_tax_pct >= rewrite_cost_pct:
                compacted = True
                reason = "ttl_cold_wake" if cold else "break_even_delta_tax"

        if compacted:
            kept_history = [blk for blk in (self._l1 + self._tail) if blk.tier == "H"]
            rebuilt_l1: list[PromptBlock] = []
            rebuilt_live: dict[str, tuple[int, int, str]] = {}
            for key in sorted(self._live):
                ver, _old_tok, raw_content = self._live[key]
                snap_text = f"ATOM {key}@r{ver}\n{raw_content}"
                snap_tok = self._physics.count(snap_text)
                rebuilt_live[key] = (ver, snap_tok, raw_content)
                rebuilt_l1.append(PromptBlock("L1", key, ver, snap_tok, snap_text))
            rebuilt_l1.extend(kept_history)
            if self.page_align_frozen and self.profile.page_size > 1:
                prefix_so_far = self.frozen_l0_tokens + sum(b.tokens for b in rebuilt_l1)
                pad_l1 = self._build_alignment_pad(prefix_so_far, "L1", f"slab:l1_pad_{t}")
                if pad_l1 is not None:
                    rebuilt_l1.append(pad_l1)
            self._l1 = rebuilt_l1
            self._live = rebuilt_live
            self._tail = []
            self._dead_tokens = 0
            self._cumulative_delta_tax_pct = 0
            self._compaction_count += 1

        rendered_blocks = tuple([*self._l0, *self._l1, *self._tail])
        cache = self._physics.record(rendered_blocks, cold)
        prompt_tokens = len(cache.token_ids)
        cached_tokens = cache.cached_tokens
        prefill_tokens = prompt_tokens - cached_tokens
        reuse_pct = round((cached_tokens * 100.0) / prompt_tokens, 2) if prompt_tokens else 0.0
        frozen_prefix_tokens = self.frozen_l0_tokens + sum(b.tokens for b in self._l1)
        tail_delta_tokens = sum(b.tokens for b in self._tail)
        page_map = self._build_page_map(rendered_blocks, cached_tokens, compacted)

        receipt = SlabTurnReceipt(
            turn_index=t,
            compacted=compacted,
            compaction_reason=reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            prefill_tokens=prefill_tokens,
            prefix_reuse_pct=reuse_pct,
            frozen_prefix_tokens=frozen_prefix_tokens,
            frozen_pages=sum(1 for slot in page_map if slot.zone == "FROZEN_PREFIX"),
            tail_delta_tokens=tail_delta_tokens,
            dead_tokens=self._dead_tokens,
            live_mutable_tokens=self.live_mutable_tokens,
            cumulative_delta_tax_pct=self._cumulative_delta_tax_pct,
            prefix_rewrite_cost_pct=rewrite_cost_pct,
            billed_token_pct=cache.billed_token_pct,
            rendered_prompt=cache.rendered_prompt,
            cache=cache,
            page_map=page_map,
        )
        self._turn_index += 1
        return receipt


def compare_slab_vs_naive_repack(
    turns: int = 100,
    *,
    profile: CachePhysicsProfile | None = None,
    tokenizer: Tokenizer | None = None,
    num_atoms: int = 12,
    edit_every: int = 1,
) -> dict[str, object]:
    """Compare PrefixStableSlab vs naive sorted in-place repacking over N edit turns.

    Both arms use the exact same CachePhysicsProfile, Tokenizer, frozen boot prefix,
    and identical per-turn edits; naive repacking overwrites atoms in sorted key order
    near the front of the prompt, breaking KV-cache prefix reuse on almost every edit.
    """
    prof = profile if profile is not None else CachePhysicsProfile("vllm_paged", page_size=128)
    tok = tokenizer if tokenizer is not None else ByteTokenizer()
    boot_text = (
        "SYSTEM: Enterprise SaaS/API QA Co-Pilot. Hard invariants pinned at L0. "
        "Apply latest SUPERSEDES revision for every mutated atom.\n"
        + ("RULE_INVARIANT: deterministic verification required.\n" * 6)
    )
    slab = PrefixStableSlab(
        profile=prof,
        tokenizer=tok,
        frozen_blocks=[("boot:rules", boot_text)],
        page_align_frozen=True,
    )
    naive_physics = CachePhysics(prof, tok)
    boot_block = PromptBlock("L0", "boot:rules", 0, naive_physics.count(boot_text), boot_text)

    # Seed initial working-set atoms (12 modules/rules ~220 bytes each).
    naive_state: dict[str, tuple[int, str]] = {}
    for idx in range(num_atoms):
        aid = f"atom_{idx:02d}"
        body = (
            f"module={aid} rev=1 status=verified "
            + f"invariant_scope=tier0_guard_{idx:02d} "
            + ("checksum_payload_block_" + f"{idx:02d}_" * 6)
        )
        slab.put(aid, body)
        naive_state[aid] = (1, f"ATOM {aid}@r1\n{body}")

    slab_total_prompt = 0
    slab_total_cached = 0
    slab_total_billed = 0
    naive_total_prompt = 0
    naive_total_cached = 0
    naive_total_billed = 0
    compaction_turns: list[int] = []
    trace: list[dict[str, object]] = []
    naive_history: list[PromptBlock] = []

    for turn in range(turns):
        if turn > 0 and turn % edit_every == 0:
            # Edit one of the earliest 3 atoms so sorted in-place repacking invalidates the prefix.
            target_idx = turn % 3
            aid = f"atom_{target_idx:02d}"
            ver = naive_state[aid][0] + 1
            body = (
                f"module={aid} rev={ver} status=edited_turn_{turn:03d} "
                + f"invariant_scope=tier0_guard_{target_idx:02d} "
                + ("checksum_payload_block_" + f"{target_idx:02d}_" * 6)
            )
            slab.put(aid, body)
            naive_state[aid] = (ver, f"ATOM {aid}@r{ver}\n{body}")

        turn_msg = f"Turn {turn:03d}: verify active invariants and latest deltas."
        slab_rec = slab.commit_turn(turn_msg, turn_timestamp=turn * 5)

        # Naive sorted in-place repacker: rewrites sorted atoms directly after boot block.
        naive_blocks = [boot_block]
        for k in sorted(naive_state):
            ver, txt = naive_state[k]
            naive_blocks.append(PromptBlock("L1", k, ver, naive_physics.count(txt), txt))
        naive_history.append(PromptBlock("H", f"turn:{turn}", turn, naive_physics.count(turn_msg), turn_msg))
        naive_blocks.extend(naive_history)
        naive_cold = naive_physics.advance(turn * 5)
        naive_rec = naive_physics.record(tuple(naive_blocks), naive_cold)
        naive_pt = len(naive_rec.token_ids)
        naive_reuse = round((naive_rec.cached_tokens * 100.0) / naive_pt, 2) if naive_pt else 0.0

        slab_total_prompt += slab_rec.prompt_tokens
        slab_total_cached += slab_rec.cached_tokens
        slab_total_billed += slab_rec.billed_token_pct
        naive_total_prompt += naive_pt
        naive_total_cached += naive_rec.cached_tokens
        naive_total_billed += naive_rec.billed_token_pct
        if slab_rec.compacted:
            compaction_turns.append(turn)

        trace.append(
            {
                "turn": turn,
                "slab_prompt_tokens": slab_rec.prompt_tokens,
                "slab_cached_tokens": slab_rec.cached_tokens,
                "slab_reuse_pct": slab_rec.prefix_reuse_pct,
                "slab_dead_tokens": slab_rec.dead_tokens,
                "slab_compacted": slab_rec.compacted,
                "naive_prompt_tokens": naive_pt,
                "naive_cached_tokens": naive_rec.cached_tokens,
                "naive_reuse_pct": naive_reuse,
            }
        )

    slab_reuse_pct = round((slab_total_cached * 100.0) / slab_total_prompt, 2) if slab_total_prompt else 0.0
    naive_reuse_pct = round((naive_total_cached * 100.0) / naive_total_prompt, 2) if naive_total_prompt else 0.0
    slab_prefill = slab_total_prompt - slab_total_cached
    naive_prefill = naive_total_prompt - naive_total_cached
    prefill_reduction = (
        round(((naive_prefill - slab_prefill) * 100.0) / naive_prefill, 2) if naive_prefill else 0.0
    )
    billed_reduction = (
        round(((naive_total_billed - slab_total_billed) * 100.0) / naive_total_billed, 2)
        if naive_total_billed
        else 0.0
    )

    return {
        "turns": turns,
        "provider": prof.provider,
        "page_size": prof.page_size,
        "slab_reuse_pct": slab_reuse_pct,
        "naive_reuse_pct": naive_reuse_pct,
        "slab_total_prompt_tokens": slab_total_prompt,
        "slab_total_cached_tokens": slab_total_cached,
        "slab_prefill_tokens": slab_prefill,
        "naive_total_prompt_tokens": naive_total_prompt,
        "naive_total_cached_tokens": naive_total_cached,
        "naive_prefill_tokens": naive_prefill,
        "prefill_reduction_pct": prefill_reduction,
        "billed_reduction_pct": billed_reduction,
        "compaction_count": len(compaction_turns),
        "compaction_turns": compaction_turns,
        "trace": trace,
    }
