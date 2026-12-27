#!/usr/bin/env python3
"""Compare Rust to byte/demo references and tiktoken using local pinned rank files."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context_mmu.tokenizer import build_tokenizer

# Captured from unmodified tiktoken.get_encoding(name).encode_ordinary(PROBE).
PROBE = "workbench  中文 👋!\nI'm naïve.\t12345678<|endoftext|>"
EXPECTED = {
    "cl100k_base": [1816, 28122, 220, 73958, 17161, 62904, 233, 4999, 40, 2846, 95980,
                    588, 13, 197, 4513, 10961, 2495, 27, 91, 8862, 728, 428, 91, 29],
    "o200k_base": [1596, 43460, 220, 83711, 61138, 233, 4175, 15390, 153475, 737, 13,
                   197, 7633, 19354, 4388, 27, 91, 419, 1440, 919, 91, 29],
}


def corpus():
    yield from (
        PROBE, "", "İ xI\u0307", "Hello  world!", "  ", "\tnormal\r\n\r\n  ", "1.002",
        "\0", "你好 👋🏻", "e\u0301", "workbench", "hello world", "a" * 4097, " " * 4097,
        "ab" * 4097, "🐍" * 257, "aBc" * 256 + " WILL'S", "!\r\n///////\n·",
    )
    rng = random.Random(20261221)
    pieces = (
        "hello", " world", "a", "b", "work", "bench", "token", "ization", "prefix", "x",
        "!", "\n", "\r\n", "☁️", "🇺🇸", "🫥", " a", "Ａ", "ज", "＇", "⁣", "9", "1234",
        "İ", "𝟝", "ẞ", "\u00a0", "   ", "  ", "你好", "لا", "日本語", "λ", "😶‍🌫️",
        "e\u0301", "ø", "👩🏽‍💻", "◌", "\t", "'LL", "'t", "'d", "/", "*/", "\0",
    )
    for _ in range(512):
        yield "".join(rng.choices(pieces, k=rng.randrange(1, 64)))


def verify(config, texts, binary, stock=False):
    kind = config["kind"]
    tokenizer = build_tokenizer(config)
    expected = [tokenizer.encode(text) for text in texts]
    if kind in EXPECTED and expected[0] != EXPECTED[kind]:
        raise AssertionError(f"{kind}: Python loader disagrees with stock tiktoken")
    if stock and kind in EXPECTED:
        import tiktoken

        official = tiktoken.get_encoding(kind)
        if expected != [official.encode_ordinary(text) for text in texts]:
            raise AssertionError(f"{kind}: ordinary IDs disagree with stock tiktoken")
    request = dict(jsonrpc="2.0", id=kind, method="encode", params=dict(tokenizer=config, texts=texts))
    proc = subprocess.run([binary], text=True, encoding="utf-8", input=json.dumps(request) + "\n",
                          stdout=subprocess.PIPE, check=True)
    reply = json.loads(proc.stdout)
    if reply.get("id") != kind or "error" in reply:
        raise RuntimeError(f"{kind} RPC failure: {reply}")
    for i, (want, actual) in enumerate(zip(expected, reply["result"], strict=True)):
        if want != actual:
            raise AssertionError(
                f"{kind} text {i}: {texts[i][:160]!r}\nExpected {want[:64]}\nRust {actual[:64]}"
            )
    return dict(kind=kind, texts=len(texts), tokens=sum(map(len, expected)), mismatches=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/debug/context-mmu")
    parser.add_argument("--ranks-dir", type=Path, required=True,
                        help="directory containing cl100k_base.tiktoken and o200k_base.tiktoken")
    parser.add_argument("--stock", action="store_true",
                        help="also load stock tiktoken encodings, may download public tables if uncached")
    args = parser.parse_args()
    texts = list(corpus())
    configs = [{"kind": "byte"}, {"kind": "demo"}]
    for kind in EXPECTED:
        path = args.ranks_dir / f"{kind}.tiktoken"
        configs.append({"kind": kind, "ranks_path": str(path.resolve(strict=True))})
    print(json.dumps([verify(config, texts, args.binary, args.stock) for config in configs], indent=2))


if __name__ == "__main__":
    main()
