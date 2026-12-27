"""Local, model-independent token IDs for ECS packing and KV planning.

Choose ByteTokenizer for legacy byte plans. A provider codec can implement
Tokenizer.encode directly, or use context_mmu.tokenizer.TiktokenBPE with a
local rank file. Use a separate cache salt per model and tokenizer revision.
"""
from __future__ import annotations

import re
from typing import Sequence

from context_mmu.physics import token_lcp
from context_mmu.tokenizer import ByteTokenizer, TiktokenBPE as _LocalBPE, Tokenizer

__all__ = ["ByteTokenizer", "CodeTokenizer", "TiktokenBPE", "Tokenizer"]


class TiktokenBPE(_LocalBPE):
    """Use explicitly provided, digest-checked local ranks. Never fetch a vocabulary."""

    def __init__(self, kind, ranks_path):
        super().__init__(kind, ranks_path)
        self.id = "tiktoken:" + kind


# Ordered alternatives define code-v1 across Python, Go and Node. The final
# alternative consumes one Unicode scalar, including newlines and NUL.
_PIECES = re.compile(
    r" ?(?:[A-Z][a-z]{1,4}|[A-Z]{1,5}|[a-z]{1,5})|[0-9]{1,3}|"
    r"[=!<>+*/-]=|=>|->|::|&&|\|\||//|\*\*|<<|>>|.",
    re.DOTALL,
)


class CodeTokenizer:
    """Lossless code/prose subwords for local planning.

    Five ASCII letters fit in 30 bits using their six low bits (A..Z = 1..26,
    a..z = 33..58). The two high bits mark a word and its optional leading
    space. Other pieces have disjoint tags. Nonzero digits in each packed
    field preserve leading zeros and length without hashing or a vocabulary.
    """

    id = "code-v1"

    def encode(self, text: str) -> list[int]:
        text.encode("utf-8")  # Refuse unpaired surrogates instead of replacing them.
        ids = []
        for match in _PIECES.finditer(text):
            piece = match[0]
            start = 1 if len(piece) > 1 and piece[0] == " " else 0
            first = piece[start]
            if "A" <= first <= "Z" or "a" <= first <= "z":
                value = 0
                for ch in piece[start:]:
                    value = (value << 6) | (ord(ch) & 63)
                ids.append((0xC0000000 if start else 0x80000000) | value)
            elif "0" <= first <= "9":
                value = 0
                for ch in piece:
                    value = (value << 4) | (ord(ch) - ord("0") + 1)
                ids.append(0x10000000 | value)
            elif len(piece) == 2:
                ids.append(0x20000000 | (ord(first) << 8) | ord(piece[1]))
            else:
                ids.append(0x01000000 | ord(first))
        return ids


def checked_token_ids(ids: Sequence[int]) -> list[int]:
    """Validate even partial tails before a planner can remember the input."""
    if isinstance(ids, str):
        raise TypeError("expected token IDs from tokenizer.encode")
    values = list(ids)
    if any(type(i) is not int or not 0 <= i <= 0xFFFFFFFF for i in values):
        raise ValueError("tokenizer must return unsigned 32-bit token IDs")
    return values


def stable_prefix_tokens(tokenizer: Tokenizer, frozen_text: str, full_ids: Sequence[int]) -> int:
    """A model codec may merge the end of the prefix into the mutable tail."""
    return token_lcp(checked_token_ids(tokenizer.encode(frozen_text)), full_ids)
