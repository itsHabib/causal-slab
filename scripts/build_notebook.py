#!/usr/bin/env python3
"""Build the independent Colab artifact from the exact engine and replay sources."""

import argparse
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/colab_vllm_kv_parity.ipynb"
MODULES = ("arena", "markers", "mipmap", "mmu", "optimal", "physics", "reflex", "tokenizer")


def cell(name, text, code=False, folded=False):
    item = dict(
        cell_type="code" if code else "markdown",
        id=name,
        metadata={"id": name},
        source=(dedent(text).strip() + "\n").splitlines(True),
    )
    if code:
        item.update(execution_count=None, outputs=[])
    if folded:
        item["metadata"].update(cellView="form", jupyter={"source_hidden": True})
    return item


def bundle(paths, title):
    # Plain source within a raw string keeps the notebook inspectable offline.
    lines = ["#@title " + title]
    for name, target in paths:
        source = (ROOT / name).read_text(encoding="utf-8")
        if "'''" in source:
            raise ValueError(f"cannot include a triple single quote in {name}")
        lines.append("write_source(" + repr(target) + ", r'''" + source + "''')")
    return "\n".join(lines)


def build():
    sources = [(f"context_mmu/{name}.py", f"context_mmu/{name}.py") for name in MODULES]
    return dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            kernelspec=dict(name="python3", display_name="Python 3"),
            language_info={"name": "python"},
            accelerator="GPU",
            colab={"gpuType": "T4", "provenance": []},
        ),
        cells=[
            cell(
                "start",
                """
                # Does a router edit force the model to reread the conversation?

                A debugging agent edits `router.py` every four turns. vLLM can reuse computations for the unchanged beginning of a prompt. Replacing the earlier file changes the prompt near the front. Appending the revision keeps the earlier tokens intact but makes the prompt longer. **Can we predict exactly how many tokens vLLM reuses, and does the extra reuse lower time to first token?**

                Choose **Runtime → Change runtime type → T4 GPU** in a fresh free Colab runtime, then **Run all**. A free GPU depends on availability. The workload targets the public [IBM Granite 4.2 3B model](https://huggingface.co/ibm-granite/granite-4.2-3b) (or lightweight [IBM Granite 4.0 1B](https://huggingface.co/ibm-granite/granite-4.0-1b)) with FP16 computation and one generated token per request. Expect several GB of public downloads. No model API, paid inference, repository checkout, access token or Drive mount is needed.

                The experiment makes two warm-up requests and **60 requests per layout**. A valid run produces 120 exact cached-token matches and 120 measured latencies. A counter mismatch, missing measurement, changed prompt or failed install stops the run. Timing varies with the machine. There is no speed threshold.
            """,
            ),
            cell(
                "workspace",
                """
                import csv, json, math, os, subprocess, sys, tempfile
                from pathlib import Path

                audited = None
                work = Path(tempfile.mkdtemp(prefix="context-mmu-", dir=Path.cwd()))
                def write_source(relative, source):
                    path = work / relative
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_text(source, encoding="utf-8")

                write_source("context_mmu/__init__.py", "")
                run_env = {**os.environ, "VLLM_NO_USAGE_STATS":"1", "HF_HUB_DISABLE_TELEMETRY":"1",
                           "HF_HUB_DISABLE_IMPLICIT_TOKEN":"1", "TOKENIZERS_PARALLELISM":"false",
                           "UV_PYTHON_INSTALL_DIR":str(work/"runtime"), "OMP_NUM_THREADS":"2",
                           "PYTHONPATH":"", "PYTHONNOUSERSITE":"1"}
                def run(*args):
                    subprocess.run(args, cwd=work, env=run_env, check=True)

                print("This run writes only synthetic examples and local measurements to", work)
            """,
                True,
            ),
            cell(
                "device",
                """
                from shutil import which
                if which("nvidia-smi") is None:
                    raise RuntimeError("Select a free T4 GPU runtime and restart from the first cell.")
                run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")
            """,
                True,
            ),
            cell(
                "setup",
                """
                ## 1. Create a separate inference environment

                The dependency list and engine are embedded as readable Python text. Expand folded cells to inspect them. The installer creates a private CPython 3.12 environment in the run directory. The Colab kernel keeps its existing PyTorch and NumPy packages. vLLM runs as a separate process, so a runtime restart is unnecessary.
            """,
            ),
            cell(
                "wheels",
                bundle(
                    [("notebooks/requirements-colab.txt", "requirements.txt")],
                    "Write the pinned Linux wheel requirements",
                ),
                True,
                True,
            ),
            cell(
                "install",
                """
                run(sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "--no-deps", "--only-binary=:all:", "--target", work/"tools", "uv==0.9.13")
                uv = work/"tools/bin/uv"
                python = work/"env/bin/python"
                run(uv, "venv", "--managed-python", "--python", "3.12.12", work/"env")
                run(uv, "pip", "sync", "--python", python, "--no-cache", "--only-binary=:all:",
                    work/"requirements.txt")
                run(uv, "pip", "check", "--python", python)
            """,
                True,
            ),
            cell(
                "method",
                """
                ## 2. Predict before loading weights

                Both layouts receive the same current files, conversation, and error-specific code with its required request type. **ContextMMU** appends each revision and periodically compacts old versions. **InPlaceMutator** keeps the latest files near the start of every prompt. Prompt length may differ. The workload uses the model's pinned tokenizer and sends the verified integer IDs directly, without a chat wrapper or implicit start token.

                For a prompt of length *n*, count matching token IDs from the beginning of the preceding prompt. Limit this count to *n − 1*, then round down to a multiple of 16. [vLLM reserves the last token for logits](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py). An independent tree indexes full pages of **all** earlier requests. If an older prompt could produce a better match, this trace fails before loading weights.
            """,
            ),
            cell(
                "source",
                bundle(sources, "Write the Python ContextMMU engine from this release"),
                True,
                True,
            ),
            cell(
                "trace",
                bundle(
                    [("bench/gpu_replay.py", "gpu_replay.py")],
                    "Write the workload, all-history check and vLLM measurement code",
                ),
                True,
                True,
            ),
            cell(
                "predict",
                """
                run(python, "gpu_replay.py", "--output", "preflight")
                forecasts = json.loads((work/"preflight/predictions.json").read_text())
                for arm, stats in forecasts["arms"].items():
                    print(arm, "predicts", stats["predicted_prefill"], "tokens to process from scratch.")
            """,
                True,
            ),
            cell(
                "measure",
                """
                ## 3. Compare with actual GPU requests

                Prefix caching is enabled with 16-token blocks. Two identical 32-token probes must report 0 then 16 cached tokens. The prefix cache is reset before each arm. One request runs at a time. **Time to first token (TTFT)** comes from [vLLM's request metrics](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py). The [output processor](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/output_processor.py) provides the actual cached-token count. The CSV also records end-to-end request duration separately.

                A count mismatch leaves the offending row in **probes.csv** for warm-up or **turns.csv** for the measured arms, then raises an error. The summary appears only after every check succeeds. If interrupted, rerun this cell for a new, empty results directory.
            """,
            ),
            cell(
                "gpu",
                """
                from uuid import uuid4
                audited = None
                results = work / ("gpu-" + uuid4().hex[:10])
                print("Writing GPU receipts to", results, flush=True)
                run(python, "gpu_replay.py", "--gpu", "--output", results)
            """,
                True,
            ),
            cell(
                "audit",
                """
                audited = None
                report = json.loads((results/"gpu.json").read_text())
                with (results/"probes.csv").open(newline="") as stream:
                    probes = list(csv.DictReader(stream))
                if [int(p["num_cached_tokens"]) for p in probes] != [0,16]:
                    raise AssertionError("The cold and warm probes did not pass")
                if forecasts != json.loads((results/"predictions.json").read_text()):
                    raise AssertionError("The two runs used different forecasts")
                with (results/"turns.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != 120 or set(report["arms"]) != {"ContextMMU","InPlaceMutator"}:
                    raise AssertionError("The two runs are incomplete")
                for arm, stats in report["arms"].items():
                    samples = [r for r in rows if r["arm"] == arm]
                    if [int(r["turn"]) for r in samples] != list(range(1,61)):
                        raise AssertionError("Missing or repeated turn in " + arm)
                    for r in samples:
                        ms = float(r["ttft_ms"])
                        if not math.isfinite(ms) or ms <= 0 or int(r["predicted_cached_tokens"]) != int(r["num_cached_tokens"]):
                            raise AssertionError(r)
                    hits = sum(int(r["num_cached_tokens"]) for r in samples)
                    if hits != forecasts["arms"][arm]["predicted_hits"] or hits != stats["observed_hits"]:
                        raise AssertionError("Cached-token totals disagree for " + arm)
                    print(f"{arm:16} {hits:,} hits   TTFT median {stats['ttft_ms_p50']:.2f} ms   p95 {stats['ttft_ms_p95']:.2f} ms")
                audited = results
                print("All 120 observed prefix counts match. See", results)
            """,
                True,
            ),
            cell(
                "interpret",
                """
                ## 4. Read the outcome

                Each measured point should lie on its prediction line. The count assertion stops a failing run before plotting. Compare the green and orange timings separately. Reuse can increase while TTFT stays flat because scheduling, kernel launch overhead, longer prompts and GPU conditions also affect latency. The vertical line marks a compaction. This is a fixed, sequential, resident-cache workload. It does not test eviction under concurrency, arbitrary revisits, hosted billing or answer quality.
            """,
            ),
            cell(
                "plot",
                """
                if audited != results:
                    raise RuntimeError("Complete the audit for the current GPU run before plotting.")
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(2,1,figsize=(11,6),sharex=True,layout="constrained",facecolor="#FBF9F4")
                for ax in axes:
                    ax.set_facecolor("#FBF9F4")
                    ax.grid(axis="y", alpha=.2)
                    ax.spines[["top","right"]].set_visible(False)
                for arm, color in [("ContextMMU","#126657"),("InPlaceMutator","#b74c1e")]:
                    samples = [r for r in rows if r["arm"] == arm]
                    x = [int(r["turn"]) for r in samples]
                    axes[0].plot(x,[int(r["predicted_cached_tokens"]) for r in samples],color=color,label=arm+" prediction")
                    axes[0].scatter(x,[int(r["num_cached_tokens"]) for r in samples],s=15,color=color,label=arm+" GPU")
                    axes[1].plot(x,[float(r["ttft_ms"]) for r in samples],color=color,label=arm)
                for turn in forecasts["arms"]["ContextMMU"]["compaction_turns"]:
                    for ax in axes:
                        ax.axvline(turn,ls=":",color="#675f53",alpha=.7)
                axes[0].set_ylabel("Cached tokens")
                axes[1].set_ylabel("Time to first token (ms)")
                axes[1].set_xlabel("Turn")
                axes[0].legend(ncols=2,fontsize=9)
                axes[1].legend(fontsize=9)
                fig.savefig(results/"parity.png",dpi=150)
                plt.show()
            """,
                True,
            ),
            cell(
                "save",
                """
                Download **probes.csv**, **turns.csv**, **gpu.json**, **predictions.json** and **parity.png** from the printed results folder in the Colab Files panel before the free runtime is reclaimed. Only files in that folder are needed to inspect the run.
            """,
            ),
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    notebook = build()
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), item["id"], "exec")
    raw = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != raw:
            raise RuntimeError("regenerate notebook with python3 scripts/build_notebook.py")
    else:
        OUTPUT.write_text(raw, encoding="utf-8")
    print(f"Notebook verified, {len(notebook['cells'])} cells")


if __name__ == "__main__":
    main()
