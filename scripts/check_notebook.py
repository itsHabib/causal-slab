#!/usr/bin/env python3
"""Run the embedded CPU cells offline in an empty directory with the pinned tokenizer."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()
    subprocess.run([sys.executable, ROOT / "scripts/build_notebook.py", "--check"], check=True)
    notebook = nbformat.read(ROOT / "notebooks/colab_vllm_kv_parity.ipynb", as_version=4)
    nbformat.validate(notebook)
    sources = {cell.id: cell.source for cell in notebook.cells if cell.cell_type == "code"}
    predictions = json.loads((ROOT / "bench/results/gpu_preflight.json").read_text())
    with TemporaryDirectory() as temp:
        root = Path(temp)
        cache = root / "hf"
        snapshot = (
            cache
            / ("models--" + predictions["model"].replace("/", "--"))
            / "snapshots"
            / predictions["revision"]
        )
        snapshot.mkdir(parents=True)
        shutil.copyfile(args.tokenizer, snapshot / "tokenizer.json")
        script = root / "preflight.py"
        script.write_text(
            "\n".join(sources[k] for k in ("workspace", "wheels", "source", "trace"))
            + "\npython = Path(sys.executable)\n"
            + sources["predict"],
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": "",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_CACHE": str(cache),
            "HF_HOME": str(root / "hf-home"),
        }
        subprocess.run([sys.executable, "-I", script], cwd=root, env=env, check=True)
        (run,) = root.glob("context-mmu-*")
        if json.loads((run / "preflight/predictions.json").read_text()) != predictions:
            raise AssertionError("embedded CPU predictions diverged from reference")
        if (run / "requirements.txt").read_bytes() != (
            ROOT / "notebooks/requirements-colab.txt"
        ).read_bytes():
            raise AssertionError("embedded environment differs")
    print("Offline IBM Granite replay verified. GPU performance must be measured on CUDA.")


if __name__ == "__main__":
    main()
