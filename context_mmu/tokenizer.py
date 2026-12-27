"""Ordinary text tokenizers. No downloads or interpretation of special tokens."""
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from typing import Protocol


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]:
        """Return token IDs, preserving the input UTF-8 text exactly."""
        ...


class ByteTokenizer:
    """Deterministic fallback. One token per UTF-8 byte."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


# Every entry merges two earlier tokens. IDs 0..255 denote literal bytes.
_DEMO = (
    "he", "hel", "hell", "hello", " w", " wo", " wor", " worl", " world", "hello world",
    "wo", "wor", "work", "be", "ben", "benc", "bench", "workbench", " work", " workbench",
    "pr", "pre", "fi", "fix", "prefix", "co", "con", "te", "tex", "text", "context",
    "ca", "cac", "cach", "cache", "to", "tok", "toke", "token", "iz", "iza", "izat",
    "izati", "izatio", "ization", "tokenization", "ab",
)


def _fold(symbols, merges):
    for pair, token in merges:
        symbols = symbols.replace(pair, token)
    return symbols


def _compile_demo():
    # Latin-1 maps every byte to a unique code point. The demo vocabulary
    # is small enough to apply all binary merge rules in rank order.
    merges = []
    for rank, spelling in enumerate(_DEMO, start=256):
        pair = _fold(spelling, merges)
        if len(pair) != 2:
            raise ValueError(f"unreachable demo merge {spelling!r}")
        merges.append((pair, chr(rank)))
    return tuple(merges)


class DemoBPE:
    """Small byte BPE for deterministic seam experiments, including space merges."""

    _merges = _compile_demo()

    def encode(self, text: str) -> list[int]:
        symbols = text.encode("utf-8").decode("latin-1")
        return list(map(ord, _fold(symbols, self._merges)))


# Ordinary-text split rules and published rank digests from OpenAI tiktoken
# https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
_ENCODINGS = {
    "cl100k_base": (
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
        r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s",
    ),
    "o200k_base": (
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ),
}


class TiktokenBPE:
    """Load local merge ranks into the optional tiktoken Python extension."""

    def __init__(self, kind: str, ranks_path: str | Path):
        digest, pattern = _ENCODINGS[kind]
        path = Path(ranks_path)
        if not path.is_file():
            raise ValueError(f"{kind} requires a local rank file: {path}")
        with path.open("rb") as file:
            data = file.read(4 * 1024 * 1024)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{kind} rank file SHA-256 mismatch: {path}")

        import tiktoken

        ranks = {b64decode(token, validate=True): int(rank)
                 for token, rank in (line.split() for line in data.splitlines())}
        self._encoding = tiktoken.Encoding(
            name=kind, pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
        )

    def encode(self, text: str) -> list[int]:
        # Match Rust's str contract, including refusal of unpaired surrogates.
        text.encode("utf-8")
        return self._encoding.encode_ordinary(text)


def build_tokenizer(config: dict | None = None) -> Tokenizer:
    """Construct byte, demo, cl100k_base or o200k_base. Never downgrade on error."""
    if config is None:
        config = {}
    if not isinstance(config, dict) or config.keys() - {"kind", "ranks_path"}:
        raise ValueError("expected a tokenizer object with kind and optional ranks_path")
    kind = config.get("kind", "byte")
    path = config.get("ranks_path")
    if kind in ("byte", "demo"):
        if path is not None:
            raise ValueError(f"{kind} does not use a ranks_path")
        return ByteTokenizer() if kind == "byte" else DemoBPE()
    if kind not in _ENCODINGS:
        raise ValueError(f"unknown tokenizer kind: {kind!r}")
    if not path:
        raise ValueError(f"{kind} requires ranks_path")
    return TiktokenBPE(kind, path)
