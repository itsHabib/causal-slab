"""Dependency-free provider payload builders for an ``ECSTurnBundle``.

Each adapter keeps the frozen L0/L1 text byte-identical and first, so provider prefix
caches can reuse it. Only the delta tail, epistemic footer and query change per turn.
"""

from __future__ import annotations

from .compute import DEFAULT_MODEL
from .sdk import ECSTurnBundle


def _tail(bundle: ECSTurnBundle) -> str:
    parts = [bundle.delta_text, bundle.epistemic_footer]
    if bundle.query:
        parts.append(f"[QUERY]\n{bundle.query}")
    return "\n".join(p for p in parts if p)


def to_anthropic_messages(bundle: ECSTurnBundle) -> dict[str, object]:
    """``system`` blocks with ``cache_control`` breakpoints at the L0 and L1 boundaries."""
    system: list[dict[str, object]] = [
        {"type": "text", "text": bundle.l0_text, "cache_control": {"type": "ephemeral"}}
    ]
    if bundle.l1_text:
        system.append({"type": "text", "text": bundle.l1_text, "cache_control": {"type": "ephemeral"}})
    return {"system": system, "messages": [{"role": "user", "content": _tail(bundle) or "(no delta)"}]}


def to_openai_messages(bundle: ECSTurnBundle) -> list[dict[str, str]]:
    """Frozen prefix as the first system message; automatic prefix caching keys on it."""
    return [
        {"role": "system", "content": bundle.frozen_prefix},
        {"role": "user", "content": _tail(bundle) or "(no delta)"},
    ]


def to_gemini_contents(bundle: ECSTurnBundle) -> dict[str, object]:
    """Split for explicit context caching: create the cache from the prefix, send the tail."""
    return {
        "cached_content_prefix": bundle.frozen_prefix,
        "delta_tail_contents": [{"role": "user", "parts": [{"text": _tail(bundle) or "(no delta)"}]}],
    }


def to_vllm_granite_request(bundle: ECSTurnBundle, *, model: str = DEFAULT_MODEL) -> dict[str, object]:
    """OpenAI-compatible completions body for vLLM with the block hashes as metadata."""
    return {
        "model": model,
        "prompt": bundle.prompt,
        "temperature": 0.0,
        "cache_salt": bundle.session_id,
        "metadata": {
            "ecs_turn": bundle.turn_index,
            "kv_block_size": bundle.kv.block_size,
            "kv_block_hashes": list(bundle.kv.block_hashes),
            "frozen_prefix_tokens": bundle.slab.frozen_prefix_tokens,
        },
    }
