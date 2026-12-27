"""Offline quota decisions. Only unresolved cases produce teacher labels."""
import json
from pathlib import Path

from context_mmu import PatternRule, ReflexRouter
from context_mmu.auto_mipmap import compile_repository
from context_mmu.cascade import CascadeDecision, CascadeEscalationMMU, Tier3Request


def decide(batch_size: int, send_probability: float, repair_costs: tuple[int, int]) -> CascadeDecision:
    """Three deterministic exits for a synthetic job dispatcher."""
    if batch_size < 1:
        return CascadeDecision(0, violated_constraints=("ERR_EMPTY_BATCH",))

    # A binary conformal set with a fixed illustrative nonconformity cutoff.
    scores = {"send": 1 - send_probability, "repair": send_probability}
    plausible = tuple(k for k in sorted(scores, key=scores.get) if scores[k] <= 0.7)
    if len(plausible) == 2:
        return CascadeDecision(1, conformal_top2=plausible)
    if plausible == ("send",):
        return CascadeDecision(1, answer="send")

    costs = dict(zip(("split", "defer"), repair_costs, strict=True))
    if costs["split"] == costs["defer"]:
        return CascadeDecision(2, twin_repairs=("split", "defer"))
    return CascadeDecision(2, answer=min(costs, key=costs.get))


def local_teacher(request: Tier3Request) -> str:
    """A test callback. Replace this function to connect a model."""
    if "[context]\nviolated_constraints\n" in request.prompt and "def send_batch" in request.prompt:
        return "collect jobs"
    if "[context]\nconformal_top2\n" in request.prompt and "def check_quota" in request.prompt:
        return "repair"
    if "[context]\ntwin_repairs\n" in request.prompt and "def check_quota" in request.prompt:
        return "split"
    raise ValueError("teacher received no usable evidence")


def main():
    index = compile_repository(Path(__file__).parent / "dispatch", paths=["pkg"])
    quota = "pkg/policy.py::check_quota"
    router = ReflexRouter([
        *index.patterns,
        PatternRule("conformal_top2", quota),
        PatternRule("twin_repairs", quota),
    ])
    cascade = CascadeEscalationMMU(
        mipmap=index.dag(), reflex=router, teacher=local_teacher,
        max_calls=3, max_input_tokens=1100, max_output_tokens=32,
    )
    for size, score, costs in [(3, 0.95, (1, 2)), (2, 0.05, (1, 2)), (0, 0.8, (1, 2)),
                               (5, 0.55, (1, 2)), (5, 0.05, (2, 2))]:
        decision = decide(size, score, costs)
        receipt = cascade.resolve(decision, task=f"Dispatch {size} jobs with 3 quota units remaining.")
        if receipt.tier == 3:
            index.require_closed(receipt.lods)
            print(json.dumps(receipt.teacher_row(), sort_keys=True))


if __name__ == "__main__":
    main()
