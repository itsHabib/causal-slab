"""Transparent, local predictions of reuse from token IDs and explicit cache policy."""
from dataclasses import dataclass
from typing import Sequence

from .markers import optimal_breakpoints, reachable_hit
from .tokenizer import Tokenizer

_DEFAULTS = {
    # page size, minimum reusable prefix, write price in hundredths
    "vllm_paged": (16, 0, 100),
    "openai": (128, 1024, 100),
    "gemini": (64, 1024, 100),
    "anthropic": (1, 1024, 125),
}


@dataclass(frozen=True, init=False)
class CachePhysicsProfile:
    """An explicit modeling scenario. Override rates and TTL for a deployment."""

    provider: str
    page_size: int
    min_prefix_tokens: int
    cache_ttl_sec: int
    read_pct: int
    write_pct: int

    def __init__(self, provider: str, *, page_size: int | None = None,
                 min_prefix_tokens: int | None = None, cache_ttl_sec: int = 300,
                 read_pct: int = 10, write_pct: int | None = None):
        if provider not in _DEFAULTS:
            raise ValueError(f"unknown cache profile {provider!r}")
        page, minimum, write = _DEFAULTS[provider]
        object.__setattr__(self, "provider", provider)
        fields = {
            "page_size": page if page_size is None else page_size,
            "min_prefix_tokens": minimum if min_prefix_tokens is None else min_prefix_tokens,
            "cache_ttl_sec": cache_ttl_sec, "read_pct": read_pct,
            "write_pct": write if write_pct is None else write_pct,
        }
        for name, value in fields.items():
            if type(value) is not int or not 0 <= value < 2**64:
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, value)
        if self.page_size not in {1, 16, 64, 128}:
            raise ValueError("page_size must be 1, 16, 64 or 128")
        if provider == "anthropic" and self.page_size != 1:
            raise ValueError("Anthropic uses content block boundaries")
        if read_pct > 100 or not 100 <= self.write_pct < 2**32:
            raise ValueError("invalid cache price")

    def page_hit(self, lcp: int, prompt: int) -> int:
        """Recompute at least the final prompt token for vLLM logits."""
        if self.provider == "anthropic":
            raise ValueError("Anthropic cache hits require prior breakpoints")
        if type(lcp) is not int or type(prompt) is not int or min(lcp, prompt) < 0:
            raise ValueError("token counts must be non-negative integers")
        upper = max(0, prompt - 1) if self.provider == "vllm_paged" else prompt
        aligned = min(lcp, upper) // self.page_size * self.page_size
        return aligned if aligned >= self.min_prefix_tokens else 0


def token_lcp(left: Sequence[int], right: Sequence[int]) -> int:
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def fenced(content: str) -> str:
    return f"[context]\n{content}\n[/context]\n"


@dataclass(frozen=True)
class CacheReceipt:
    profile: CachePhysicsProfile
    token_ids: tuple[int, ...]
    rendered_prompt: str
    token_lcp: int
    cold_wake: bool
    raw_seam_merges: tuple[int, ...]
    fence_verified: bool
    breakpoints: tuple[int, ...]
    cached_tokens: int
    write_tokens: int
    uncached_tokens: int
    billed_token_pct: int


class CachePhysics:
    """Mutable per-session history. Prior token IDs and markers are immutable."""

    def __init__(self, profile: CachePhysicsProfile, tokenizer: Tokenizer):
        self.profile = profile
        self.tokenizer = tokenizer
        self.previous = ()
        self.previous_markers = ()
        self.timestamp = None

    def _encode(self, text):
        ids = self.tokenizer.encode(text)
        if not all(type(i) is int and 0 <= i < 2**32 for i in ids):
            raise ValueError("tokenizer must return unsigned 32-bit token IDs")
        return ids

    def count(self, text: str) -> int:
        ids = self._encode(fenced(text))
        if not ids:
            raise ValueError("tokenizer produced an empty framed block")
        return len(ids)

    def advance(self, now: int | None) -> bool:
        if now is None:
            return False
        if type(now) is not int or not 0 <= now < 2**64:
            raise ValueError("turn_timestamp must be unsigned seconds")
        last = now if self.timestamp is None else self.timestamp
        if now < last:
            raise ValueError("turn_timestamp moved backwards")
        self.timestamp = now
        return now - last > self.profile.cache_ttl_sec

    def _layout(self, blocks):
        parts, separate, seams = [], [], []
        left = []
        for i, block in enumerate(blocks):
            frame = fenced(block.content)
            encoded = self._encode(frame)
            if len(encoded) != block.tokens:
                raise ValueError(f"unstable token count at block {i}")
            parts.append(frame)
            separate.extend(encoded)
            right = self._encode(block.content)
            if i and self._encode(blocks[i-1].content + block.content) != left + right:
                seams.append(i)
            left = right
        prompt = "".join(parts)
        actual = self._encode(prompt)
        if actual != separate:
            raise ValueError("BPE merged across a delimiter fence, refusing an inexact layout")
        return prompt, tuple(actual), tuple(seams)

    def _anthropic(self, blocks, available):
        ends, survival = [], []
        n = wal = 0
        for b in blocks:
            if b.tier == "L3":
                break
            n += b.tokens
            ends.append(n)
            if b.tier in ("D", "H"):
                wal += 1
            survival.append({"L0": 10000, "L1": 9700}.get(b.tier, 9000 - 50 * min(wal, 80)))
        previous = [i for i, end in self.previous_markers
                    if end <= available and i < len(ends) and ends[i] == end]
        p = self.profile
        selected = tuple(optimal_breakpoints(ends, survival, previous, p.min_prefix_tokens,
                                             p.read_pct, p.write_pct))
        hit = reachable_hit(ends, previous, selected)
        through = ends[selected[-1]] if selected else 0
        self.previous_markers = tuple((i, ends[i]) for i in selected)
        return selected, hit, through - hit

    def record(self, blocks, cold_wake):
        prompt, ids, seams = self._layout(blocks)
        lcp = token_lcp(self.previous, ids)
        available = 0 if cold_wake else lcp
        p = self.profile
        if p.provider == "anthropic":
            markers, hit, writes = self._anthropic(blocks, available)
        else:
            markers = ()
            hit = p.page_hit(available, len(ids))
            complete = len(ids) // p.page_size * p.page_size
            writes = complete - hit if complete >= p.min_prefix_tokens else 0
        uncached = len(ids) - hit - writes
        billed = hit * p.read_pct + writes * p.write_pct + uncached * 100
        self.previous = ids
        return CacheReceipt(p, ids, prompt, lcp, cold_wake, seams, True, markers,
                            hit, writes, uncached, billed)
