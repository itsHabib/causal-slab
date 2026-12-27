# Escalate an ambiguous dispatch

A job dispatcher can send an ordinary batch locally. When the batch is empty, two actions remain plausible, or two repairs cost the same, a teacher can resolve the ambiguity. Run the five synthetic dispatches below to see which three reach the teacher and exactly which source slices accompany them.

~~~sh
PYTHONPATH=. python3 examples/cascade_demo.py
~~~

The [example](../examples/cascade_demo.py) uses an illustrative cutoff for a binary prediction set. It demonstrates control flow, without a statistical coverage claim. Its local teacher checks the evidence and returns a deterministic answer. The adapter makes no network calls and installs no dependencies.

| Decision | Handoff | Evidence in this example |
| --- | --- | --- |
| Tier 0 guard | violated_constraints | ERR_EMPTY_BATCH |
| Tier 1 ranker | conformal_top2 | send and repair |
| Tier 2 repair comparison | twin_repairs | split and defer |
| Confident answer at any local tier | return immediately | none |

## Connect a teacher

Supply the compiled DAG, a ReflexRouter, and a callable accepting one Tier3Request. Use one adapter instance for all calls sharing the same attempt budget.

~~~python
from context_mmu.cascade import CascadeDecision, CascadeEscalationMMU

def dispatch_empty(index, teacher):
    bridge = CascadeEscalationMMU(
        mipmap=index.dag(), reflex=index.router(), teacher=teacher,
        max_calls=1, max_input_tokens=1100, max_output_tokens=32,
    )
    decision = CascadeDecision(0, violated_constraints=("ERR_EMPTY_BATCH",))
    return bridge.resolve(decision, task="Dispatch an empty batch.")
~~~

The router matches the reason and each literal evidence item independently. Neither bullet formatting nor text spanning two fields can activate a rule. A task description cannot activate an unrelated atom. The router narrows the graph to matching atoms and their prerequisites. The adapter removes prior and tag bonuses, packs a fresh ContextMMU turn, and sends the entire verified prompt to the callback. A missing trigger or insufficient space for a complete target fails before a call. Prior cases never appear in a later request.

The default tokenizer counts UTF-8 bytes. Pass the model's tokenizer for model-specific budgets. The input cap includes instructions, task, evidence, framing, and selected snippets. The callback must enforce request.max_output_tokens at generation time and account for any provider-added chat wrappers. The adapter also checks the returned text. Each attempted callback consumes a slot, even on failure. Errors propagate without retries.

## Capture a distillation example

For Tier 3 only, call receipt.teacher_row() to obtain a JSON-ready example for an @evaporate teacher-data pipeline. It contains the task, source tier, abstention evidence, teacher_output, used_atoms, lods, and token counts. The atom IDs follow actual prompt order, including prerequisites. Attribution records what was supplied, without claiming the teacher relied on every slice. The row excludes the retrieved source. Review the task and answer for sensitive data before exporting. This adapter neither persists examples nor runs training.
