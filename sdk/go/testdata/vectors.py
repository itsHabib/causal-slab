"""Deterministic Python reference vectors, signed by the actual in-memory WSGI service."""
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from context_mmu.tokenizer import ByteTokenizer
from ecs import KVBlockTablePlanner
from ecs.service import ECSCloudService

SEED = 2026122701
PUBLIC_TEST_VECTOR = "ecs-interop-fixture"
ISSUED = "2026-01-01T00:00:00Z"


def vectors(service):
    # All state, including the synthetic quota account, dies with this process.
    token = service.meter.issue_paid_key("pro")["api_key"]

    def post(path, body):
        raw = json.dumps(body).encode()
        environ = {"REQUEST_METHOD": "POST", "PATH_INFO": path, "CONTENT_LENGTH": str(len(raw)),
                   "HTTP_X_API_KEY": token, "wsgi.input": BytesIO(raw), "CONTENT_TYPE": "application/json"}
        codes = []
        response = json.loads(b"".join(service(environ, lambda code, headers: codes.append(code))))
        if not codes[0].startswith("2"):
            raise ValueError((path, codes, response))
        return response

    rng = Random(SEED)
    for n in range(1, 129):
        with patch("ecs.service.secrets.token_hex", return_value=f"{n:024x}"):
            sid = post("/v1/slabs", {"budget_tokens": 65536})["slab_id"]
        base = "/v1/slabs/" + sid
        claims = []
        roots = ["root", "stable", "policy"]
        for i in range(n):
            if i < 3:
                deps = ["root" if i == 0 else f"c{i-1:03}"]
            else:
                deps = rng.sample(roots, rng.randint(1, min(3, len(roots))))
            cid = f"c{i:03}"
            claims.append({"id": cid, "claim": f"observation {i}", "depends_on": deps})
            roots.append(cid)
        graph = {
            "facts": [{"id": "root", "content": "v1"}, {"id": "stable", "content": "café ✓"}],
            "invariants": [{"id": "policy", "predicate": 'Keep <ids> & "quotes", π\u2028Δ\u2029\\u2028'}],
            "claims": claims,
            "hypotheses": [{"id": "dead", "status": "FALSIFIED", "description": "cache miss",
                            "falsifying_trace": f"hit, no change: {n}\nretry failed"}],
        }
        post(base + "/ingest", graph)
        post(base + "/ingest", {"facts": [{"id": "root", "content": "v2"}]})
        compiled = post(base + "/compile", {"provider": "vllm", "query": f"Compare {n} 🧭"})
        prompt = compiled["compiled_payload"]["prompt"]
        with patch("ecs.service._utc_now_iso", return_value=ISSUED):
            capsule = post(base + "/handover", {"budget_tokens": 65536})["capsule"]
        if not capsule["verified_invariants_and_negative_memory"]:
            raise ValueError("Invalid reference capsule")
        size = (16, 31, 64, 128)[n % 4]
        salt = f"tenant:{n}/π" if n % 3 else ""
        planner = KVBlockTablePlanner(block_size=size, cache_salt=salt, tokenizer=ByteTokenizer())
        code = KVBlockTablePlanner(block_size=size, cache_salt=salt)
        tokens = [0, 255, 65536, 2**32 - 1] + [rng.getrandbits(32) for _ in range(3 * size)]
        yield {
            "graph": graph, "slab_id": sid, "prompt": prompt, "size": size, "salt": salt,
            "hashes": planner.plan(prompt).block_hashes,
            "code_ids": code.tokenizer.encode(prompt), "code_hashes": code.plan(prompt).block_hashes,
            "tokens": tokens, "token_hashes": planner.hash_blocks(tokens)[0],
            "waves": compiled["pro_telemetry"]["speculative_waves"], "capsule": capsule,
        }


if __name__ == "__main__":
    with closing(ECSCloudService(db_path=":memory:", signing_secret=PUBLIC_TEST_VECTOR, tokenizer=ByteTokenizer())) as app:
        print(json.dumps(list(vectors(app)), separators=(",", ":")))
