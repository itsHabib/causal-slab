"""One bounded Ollama call against the benchmark's pinned local IBM Granite weights.

Default work-portable target: IBM Granite (`granite4:3b` / `ibm-granite/granite-4.2-3b`,
fallback `ibm-granite/granite-4.0-1b`). The caller owns the agent loop and must count every
response, including a length stop. There is no provider fallback, model download or automatic retry.
"""
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPConnection
import json

MODEL = "granite4:3b"
FALLBACK_MODEL = "ibm-granite/granite-4.0-1b"
DIGEST = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
MAX_BYTES = 512 * 1024


@dataclass(frozen=True)
class ChatResult:
    message: dict
    prompt_tokens: int
    output_tokens: int
    duration_ms: float
    done_reason: str


def _request(path, payload=None):
    body = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(body) > MAX_BYTES:
            raise ValueError("Ollama request size exceeded")
    # A direct connection ignores proxy variables and does not follow redirects.
    timeout = 120 if body else 5
    with closing(HTTPConnection("127.0.0.1", 11434, timeout=timeout)) as client:
        client.request("POST" if body else "GET", path, body=body, headers={"Content-Type": "application/json"})
        with client.getresponse() as reply:
            if reply.status != 200:
                raise RuntimeError(f"Ollama {path} returned HTTP {reply.status}")
            data = reply.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise RuntimeError("Ollama response size exceeded")
    result = json.loads(data)
    if not isinstance(result, dict) or "error" in result:
        raise RuntimeError(f"Ollama failed at {path}: {result!r}")
    return result


def _positive(record, name):
    value = record.get(name)
    if type(value) is not int or value <= 0:
        raise RuntimeError(f"missing or invalid Ollama {name}: {value!r}")
    return value


def _local_weights(model):
    if model != MODEL:
        raise ValueError(f"this benchmark requires {MODEL}")
    rows = _request("/api/tags").get("models")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RuntimeError("invalid Ollama model list")
    matches = [entry for entry in rows if entry.get("name") == MODEL]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one local {MODEL} tag")
    tag = matches[0]
    details = tag.get("details", {})
    if (tag.get("digest") != DIGEST or tag.get("model") != MODEL
            or tag.get("remote_host") or tag.get("remote_model")
            or not isinstance(details, dict) or details.get("format") != "gguf"):
        raise RuntimeError(f"expected local {MODEL} GGUF weights with digest {DIGEST}")
    _positive(tag, "size")
    if not details.get("quantization_level"):
        raise RuntimeError("missing Ollama quantization level")
    return details


def model_info(model: str = MODEL) -> dict:
    """Report benchmark provenance using only the daemon's installed model list."""
    details = _local_weights(model)
    version = _request("/api/version").get("version")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError("missing Ollama version")
    return {
        "name": model,
        "digest": DIGEST,
        "version": version,
        "quantization": details["quantization_level"],
        "context_length": _positive(details, "context_length"),
    }


def chat(messages: list[dict], *, model=MODEL, seed=42, context=8192, max_tokens=160,
         tools=None, format=None) -> ChatResult:
    """Use the daemon's real counters and nanosecond total_duration for one turn."""
    if not messages or not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("expected a non-empty list of messages")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("invalid seed")
    if type(context) is not int or not 512 <= context <= 32768:
        raise ValueError("invalid context size")
    if type(max_tokens) is not int or not 1 <= max_tokens <= min(context - 1, 1024):
        raise ValueError("invalid output limit")
    if context > _positive(_local_weights(model), "context_length"):
        raise ValueError("requested context exceeds local model capacity")
    payload = {
        "model": model, "messages": messages, "stream": False, "truncate": False, "keep_alive": "2m",
        "options": {"seed": seed, "temperature": 0, "num_ctx": context, "num_predict": max_tokens},
    }
    if tools is not None:
        payload["tools"] = tools
    if format is not None:
        payload["format"] = format
    data = _request("/api/chat", payload)
    if data.get("model") != MODEL or data.get("remote_host") or data.get("remote_model"):
        raise RuntimeError("unexpected Ollama model or remote response")
    reason = data.get("done_reason")
    if data.get("done") is not True or reason not in ("stop", "length"):
        raise RuntimeError(f"incomplete Ollama response: {reason!r}")
    message = data.get("message")
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)
            or not isinstance(message.get("tool_calls", []), list)):
        raise RuntimeError("invalid Ollama assistant message")
    prompt = _positive(data, "prompt_eval_count")
    output = _positive(data, "eval_count")
    if prompt + output > context or output > max_tokens:
        raise RuntimeError("Ollama counters exceeded the requested limits")
    return ChatResult(message, prompt, output, _positive(data, "total_duration") / 1e6, reason)
