"""Serve independent retrievals from the same immutable source index."""

from .binding import Engine
from .physics import fenced


class Queries:
    def __init__(self, index, tokenizer, encoding):
        self.index = index
        self.tokenizer = tokenizer
        self.encoding = encoding
        self.requires = {a.atom_id: [key for key, _ in a.requires] for a in index.atoms}
        # The boot block is private to the engine. With zero history tokens each
        # lookup replaces the entire temporary tail, leaving the next budget intact.
        self.engine = Engine({"arena": {"boot_blocks": [["index", 1, " "]]}, **index.engine_fields()})

    def select(self, query, budget):
        step = self.engine.step({"event_text": query, "turn_tokens": 0, "l3_budget_override": budget})
        plan = step["packing"]
        parts = plan["slices"]
        self.index.require_closed({s["atom_id"]: s["level"] for s in parts})
        frames = [fenced(s["content"]) for s in parts]
        prompt = "".join(frames)
        ids = self.tokenizer.encode(prompt)
        if len(ids) > budget:
            raise ValueError("rendered context exceeds the requested budget")
        if len(ids) != plan["total_tokens"] or ids != [i for f in frames for i in self.tokenizer.encode(f)]:
            raise ValueError("tokenization changed across a frame boundary")

        matches = sorted(step["reflex_scores"])
        status = "ok"
        if not matches:
            status = "no_match"
        elif not parts:
            status = "over_budget"
        return {
            "status": status,
            "encoding": self.encoding,
            "total_tokens": plan["total_tokens"],
            "budget_tokens": budget,
            "matches": matches,
            "slices": [
                {"atom_id": s["atom_id"], "level": s["level"], "tokens": s["tokens"],
                 "requires": self.requires[s["atom_id"]].copy()}
                for s in parts
            ],
        }, prompt
