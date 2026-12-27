"""Select local code for a symbol or error, including its resolved prerequisites."""

import argparse
import json
from pathlib import Path
import sys

from .auto_mipmap import compile_repository
from .query import Queries
from .tokenizer import build_tokenizer


def budget_value(raw):
    amount = int(raw)
    if not 0 < amount < 2**64:
        raise argparse.ArgumentTypeError("budget must be a positive 64-bit unsigned integer")
    return amount


def table(receipt, args):
    unit = "UTF-8 bytes" if args.encoding == "byte" else f"{args.encoding} tokens"
    lines = [f"{receipt['total_tokens']} / {args.budget} {unit}   Resolved prerequisites checked"]
    labels = ("signature", "summary", "body")
    for part in receipt["slices"]:
        kind = "match" if part["atom_id"] in receipt["matches"] else "required"
        name = part["atom_id"]
        label = name if name.isprintable() else ascii(name)
        lines.append(f"{part['tokens']:>5}  {labels[part['level']]:<10} {kind:<9} {label}")
    return "\n".join(lines) + "\n"


def write_output(text):
    data = text.encode("utf-8")
    stream = sys.stdout.buffer
    if stream.write(data) != len(data):
        raise OSError("incomplete output to stdout")
    stream.flush()


def main():
    parser = argparse.ArgumentParser(
        prog="python3 -m context_mmu", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("root", type=Path, help="directory to read without executing project code")
    parser.add_argument("query", help="symbol name, error code or event text")
    parser.add_argument("--budget", type=budget_value, default=512, help="token limit including delimiters (default 512)")
    parser.add_argument("--path", action="append", default=[], help="limit to a path under root, repeatable")
    parser.add_argument("--encoding", choices=("byte", "cl100k_base", "o200k_base"), default="byte",
                        help="one token per UTF-8 byte by default")
    parser.add_argument("--ranks-path", type=Path, help="local .tiktoken file for a model encoding")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="machine-readable selection without source text")
    output.add_argument("--prompt", action="store_true", help="write only framed source text to stdout")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"expected a source directory, got {args.root}")
    for path in args.path:
        if Path(path).is_absolute() or ".." in Path(path).parts or not (args.root / path).exists():
            parser.error(f"--path requires an existing relative path under the source directory, got {path}")
    if args.encoding != "byte" and not args.ranks_path:
        parser.error(f"{args.encoding} requires --ranks-path")
    if args.encoding == "byte" and args.ranks_path:
        parser.error("--ranks-path requires a model encoding")

    tokenizer = build_tokenizer({"kind": args.encoding, "ranks_path": args.ranks_path})
    index = compile_repository(args.root, paths=args.path, tokenizer=tokenizer)
    receipt, prompt = Queries(index, tokenizer, args.encoding).select(args.query, args.budget)
    if args.json:
        write_output(json.dumps(receipt, allow_nan=False) + "\n")
    if receipt["status"] == "no_match":
        parser.error("no matching symbol or error. Check the spelling and selected paths.")
    if receipt["status"] == "over_budget":
        parser.error("no match fits with its prerequisites. Increase --budget.")
    if not args.json:
        text = prompt if args.prompt else table(receipt, args)
        write_output(text)


if __name__ == "__main__":
    main()
