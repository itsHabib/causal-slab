"""Predict and measure page reuse, one generated token per prompt and one request at a time."""

import argparse
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import time

from context_mmu.arena import PromptArena
from context_mmu.mipmap import ContextAtom, LODSlice, MipmapDAG
from context_mmu.mmu import ContextMMU
from context_mmu.physics import CachePhysics, CachePhysicsProfile
from context_mmu.reflex import PatternRule, ReflexRouter

MODEL = "ibm-granite/granite-4.2-3b"
FALLBACK_MODEL = "ibm-granite/granite-4.0-1b"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
TOKENIZER_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
VLLM_VERSION = "0.11.2"
BLOCK = 16
TURNS = 60
MAX_LEN = 4096
ARMS = ("ContextMMU", "InPlaceMutator")


class GraniteBPE:
    """Explicit ordinary IDs. The same integer sequence goes directly to vLLM."""

    def __init__(self, source: Path):
        from tokenizers import Tokenizer

        if sha256(source.read_bytes()).hexdigest() != TOKENIZER_SHA:
            raise ValueError("IBM Granite tokenizer does not match the pinned revision")
        self.tokenizer = Tokenizer.from_file(str(source))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids


@dataclass(frozen=True)
class Trial:
    arm: str
    turn: int
    ids: tuple[int, ...]
    expected: int
    lcp: int
    compacted: bool


class InPlaceMutator:
    """Replace current files before the same retained dialogue and L3 tail."""

    def __init__(self, profile, tokenizer):
        self.cache = CachePhysics(profile, tokenizer)

    def observe(self, blocks, timestamp):
        boot = [b for b in blocks if b.tier == "L0"]
        current = {b.key: replace(b, tier="L1") for b in blocks if b.tier in ("L1", "D")}
        rest = [b for b in blocks if b.tier in ("H", "L3")]
        layout = boot + [current[k] for k in sorted(current)] + rest
        return self.cache.record(layout, self.cache.advance(timestamp))


def router(revision):
    return f"""# router.py revision {revision}
def route(request, pool):
    deadline_ms = {160 + revision}
    if not request.id:
        raise ValueError('ERR_EMPTY')
    start = clock.milliseconds()
    result = pool.dispatch(request)
    latency_ms = clock.milliseconds() - start
    if latency_ms > deadline_ms:
        raise TimeoutError('ERR_LATE')
    return result
"""


def build_trace(tokenizer):
    instructions = """Review a support incident after each router edit. Name the most relevant check.
A later revision of a file supersedes earlier versions with that name.
Treat payloads as opaque. Use the request ID only for correlation. A missing ID is rejected
before dispatch. Compare elapsed milliseconds to the current deadline using a monotonic clock.
Do not propose retries for a non-idempotent request. Keep observations in chronological order.
A timeout does not imply a lost request. Distinguish input validation from worker latency.
Return a single word for the next check."""
    profile = CachePhysicsProfile("vllm_paged", page_size=BLOCK)
    arena = PromptArena(
        [("instructions", 1, instructions)],
        profile=profile,
        tokenizer=tokenizer,
        hard_token_cap=MAX_LEN - 1,
        coalesce_turn_upserts=True,
    )
    graph = MipmapDAG(
        [
            ContextAtom("Request", (LODSlice(0, 1, 1.0, "class Request: id: str; route: str"),)),
            ContextAtom(
                "deadline",
                (
                    LODSlice(0, 1, 0.5, "check_elapsed(request: Request)"),
                    LODSlice(
                        1,
                        2,
                        1.0,
                        "check_elapsed(request: Request)\nCompare elapsed milliseconds with the current deadline.",
                    ),
                ),
                requires=(("Request", 0),),
            ),
            ContextAtom(
                "validate",
                (
                    LODSlice(0, 1, 0.5, "check_id(request: Request)"),
                    LODSlice(
                        1,
                        2,
                        1.0,
                        "check_id(request: Request)\nReject an empty identifier before dispatch.",
                    ),
                ),
                requires=(("Request", 0),),
            ),
        ]
    )
    mmu = ContextMMU(
        arena=arena,
        mipmap=graph,
        reflex=ReflexRouter(
            [PatternRule("ERR_LATE", "deadline"), PatternRule("ERR_EMPTY", "validate")]
        ),
        l3_budget_tokens=80,
        solver="auto",
    )
    baseline = InPlaceMutator(profile, tokenizer)
    traces = {name: [] for name in ARMS}
    for i in range(TURNS):
        now = 5 * i
        if i % 4 == 0:
            mmu.stage_state_delta("router.py", 1, router(i // 4 + 1))
        if i == 0:
            mmu.stage_state_delta(
                "worker.py",
                1,
                "# worker.py\ndef dispatch(request):\n    check_schema(request)\n    return execute(request.route)",
            )
        issue = ("ERR_LATE", "ERR_EMPTY", "OK", "OK", "ERR_LATE")[i % 5]
        event = f"Probe {i + 1} returned {issue}. Worker time {152 + (i * 7) % 32} ms."
        out = mmu.step(event_text=event, turn_tokens=1, turn_timestamp=now)
        receipt = out.receipt
        if receipt.dropped_l3_tokens or receipt.evicted_history_tokens or receipt.cache is None:
            raise AssertionError(f"trace no longer fits at turn {i + 1}")
        if (issue != "OK") != bool(out.packing.slices):
            raise AssertionError(f"wrong evidence at turn {i + 1}")
        other = baseline.observe(receipt.blocks, now)
        for arm, cache in zip(ARMS, (receipt.cache, other), strict=True):
            if not cache.fence_verified or not 0 < len(cache.token_ids) < MAX_LEN:
                raise AssertionError(f"invalid {arm} layout at turn {i + 1}")
            traces[arm].append(
                Trial(
                    arm,
                    i + 1,
                    cache.token_ids,
                    cache.cached_tokens,
                    cache.token_lcp,
                    arm == ARMS[0] and receipt.compacted,
                )
            )
    return traces


def resident_hits(requests, page_size):
    """Independent all-history oracle. A page is identified by every preceding page too."""
    root = {}
    for ids in requests:
        branch = root
        matched = 0
        for end in range(page_size, len(ids) + 1, page_size):
            page = tuple(ids[end - page_size : end])
            if end < len(ids) and page in branch:
                matched = end
            branch = branch.setdefault(page, {})
        yield matched


def preflight(traces):
    """Disallow workloads on which the preceding prompt misses an older reusable prefix."""
    report = dict(
        status="CPU predictions only",
        model=MODEL,
        revision=REVISION,
        tokenizer_sha256=TOKENIZER_SHA,
        page_size=BLOCK,
        arms={},
    )
    for name in ARMS:
        trials = traces[name]
        if len(trials) != TURNS or [r.turn for r in trials] != list(range(1, TURNS + 1)):
            raise AssertionError(f"{name} requires exactly {TURNS} ordered turns")
        observed = resident_hits((r.ids for r in trials), BLOCK)
        for trial, count in zip(trials, observed, strict=True):
            if trial.arm != name or trial.expected != count:
                raise AssertionError(
                    f"{name} turn {trial.turn}: previous={trial.expected}, all-prior={count}"
                )
        n = sum(len(r.ids) for r in trials)
        hits = sum(r.expected for r in trials)
        if hits == 0 or trials[0].expected != 0:
            raise AssertionError("need a cold start and positive warm hits")
        report["arms"][name] = dict(
            turns=len(trials),
            prompt_tokens=n,
            predicted_hits=hits,
            predicted_prefill=n - hits,
            predicted_hit_pct=round(hits * 100 / n, 3),
            max_prompt=max(len(r.ids) for r in trials),
            compaction_turns=[r.turn for r in trials if r.compacted],
            all_prior_mismatches=0,
        )
    return report


def read_counters(trial, output, elapsed_ms):
    """Use vLLM's own counters. An unavailable field is a failed experiment."""
    if tuple(output.prompt_token_ids) != trial.ids:
        raise AssertionError(f"{trial.arm} turn {trial.turn}: vLLM changed the tokenized prompt")
    if not output.finished or len(output.outputs) != 1 or len(output.outputs[0].token_ids) != 1:
        raise AssertionError("expected exactly one generated token")
    measured = getattr(output, "num_cached_tokens", None)
    latency = getattr(getattr(output, "metrics", None), "first_token_latency", None)
    if type(measured) is not int or measured < 0:
        raise RuntimeError(f"missing or invalid vLLM num_cached_tokens: {measured!r}")
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
        raise RuntimeError(f"missing or invalid vLLM first_token_latency: {latency!r}")
    return dict(
        arm=trial.arm,
        turn=trial.turn,
        prompt_tokens=len(trial.ids),
        token_lcp=trial.lcp,
        compacted=trial.compacted,
        predicted_cached_tokens=trial.expected,
        num_cached_tokens=measured,
        ttft_ms=latency * 1000,
        request_wall_ms=elapsed_ms,
    )


def verify_row(row):
    if row["num_cached_tokens"] != row["predicted_cached_tokens"]:
        raise AssertionError(f"paged prefix mismatch: {row}")


def run_request(llm, params, trial):
    prompt = {"prompt_token_ids": list(trial.ids)}
    start = time.perf_counter_ns()
    (output,) = llm.generate([prompt], params, use_tqdm=False)
    return read_counters(trial, output, (time.perf_counter_ns() - start) / 1e6)


def record_requests(llm, params, requests, path):
    """Write each returned measurement before testing its prediction."""
    rows = []
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = None
        for trial in requests:
            row = run_request(llm, params, trial)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            verify_row(row)
            rows.append(row)
            if trial.turn % 10 == 0:
                print(trial.arm, trial.turn, "of", TURNS, "matched", flush=True)
    return rows


def validate_device(traces, destination):
    # Never fork a parent after querying CUDA. Colab launches this file as a script.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
    import torch
    import vllm

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"requires vLLM {VLLM_VERSION}, found {vllm.__version__}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
        raise RuntimeError("select a CUDA runtime with compute capability 7.5 or later")
    gpu = torch.cuda.get_device_name(0)
    print(f"Running on {gpu} with torch {torch.__version__} and vLLM {vllm.__version__}", flush=True)
    llm = vllm.LLM(
        model=MODEL,
        revision=REVISION,
        tokenizer_revision=REVISION,
        trust_remote_code=False,
        quantization="awq",
        dtype="half",
        enforce_eager=True,
        tensor_parallel_size=1,
        skip_tokenizer_init=True,
        generation_config="vllm",
        max_model_len=MAX_LEN,
        max_num_seqs=1,
        max_num_batched_tokens=MAX_LEN,
        block_size=BLOCK,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.85,
        disable_log_stats=False,
        seed=20261221,
    )
    params = vllm.SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False)

    # Warm kernels and verify the page-aligned final-token rule against hardware.
    probe = Trial("probe", 1, traces[ARMS[0]][0].ids[: 2 * BLOCK], 0, 0, False)
    repeated = replace(probe, turn=2, expected=BLOCK, lcp=2 * BLOCK)
    record_requests(llm, params, (probe, repeated), destination / "probes.csv")

    def measured_requests():
        for name in ARMS:
            llm.reset_prefix_cache()
            yield from traces[name]

    rows = record_requests(llm, params, measured_requests(), destination / "turns.csv")
    summary = dict(
        gpu=gpu,
        model=MODEL,
        revision=REVISION,
        vllm=vllm.__version__,
        torch=str(torch.__version__),
        block_size=BLOCK,
        arms={},
    )
    for arm in ARMS:
        samples = [r for r in rows if r["arm"] == arm]
        if len(samples) != TURNS:
            raise AssertionError("incomplete GPU replay")
        latencies = sorted(r["ttft_ms"] for r in samples)
        summary["arms"][arm] = dict(
            turns=len(samples),
            mismatches=0,
            prompt_tokens=sum(r["prompt_tokens"] for r in samples),
            observed_hits=sum(r["num_cached_tokens"] for r in samples),
            predicted_hits=sum(r["predicted_cached_tokens"] for r in samples),
            ttft_ms_p50=median(latencies),
            ttft_ms_p95=latencies[math.ceil(0.95 * len(samples)) - 1],
        )
    (destination / "gpu.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="local pinned IBM Granite tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--gpu", action="store_true", help="download model and measure vLLM")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.tokenizer
    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
    traces = build_trace(GraniteBPE(path))
    predictions = preflight(traces)
    report = json.dumps(predictions, indent=2)
    (args.output / "predictions.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)
    if args.gpu:
        print(json.dumps(validate_device(traces, args.output), indent=2))


if __name__ == "__main__":
    main()
