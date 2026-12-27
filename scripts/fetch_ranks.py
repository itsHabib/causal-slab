#!/usr/bin/env python3
"""Explicit, free download of the two published ordinary-token rank tables."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from context_mmu.tokenizer import _ENCODINGS


def fetch(directory, name, digest):
    path = directory / f"{name}.tiktoken"
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"existing file has unexpected digest: {path}")
        return path
    with urlopen(f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken",
                 timeout=45) as response:
        data = response.read(4 * 1024 * 1024)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"rank file hash mismatch: {name}")
    with path.open("xb") as out:
        out.write(data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for kind, (pin, _) in _ENCODINGS.items():
        print(fetch(args.directory, kind, pin))
