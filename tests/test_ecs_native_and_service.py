"""Tests for the Native C ECS kernel (`ecs/native.py`) and Managed ECS Cloud service (`ecs/service.py`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import ecs
from ecs.__main__ import main as cli_main
from ecs.compute import _stale_cone_python, _stale_waves_python
from ecs.native import (
    DEFAULT_KERNEL,
    PYTHON_FALLBACK_KERNEL,
    NativeECSKernel,
    PackedBitsetDAG,
    benchmark_native_vs_python,
    compile_native_library,
    ecs_plan_kv_blocks,
    ecs_stale_cone_bitset,
    graph_stale_cone_and_waves,
)
from ecs.service import ECSCloudService, create_http_server

ROOT = Path(__file__).resolve().parents[1]
PARITY_VECTOR = "a73a3823d1df40de8f94087087da56d04f60c5d47a429294bcb8378ffa0a0693"

if not DEFAULT_KERNEL.active:
    try:
        compile_native_library()
        DEFAULT_KERNEL.__init__()
    except (OSError, Exception):
        pass


def _call_wsgi(
    svc: ECSCloudService,
    method: str,
    path: str,
    body: object = None,
    *,
    api_key: str | None = None,
    query_string: str = "",
    remote_addr: str = "127.0.0.1",
    extra_headers: dict[str, str] | None = None,
    raw_bytes: bytes | None = None,
    omit_content_length: bool = False,
) -> tuple[int, dict[str, object], dict[str, str]]:
    if raw_bytes is not None:
        payload_bytes = raw_bytes
    elif body is not None:
        payload_bytes = json.dumps(body).encode("utf-8")
    else:
        payload_bytes = b""

    env: dict[str, object] = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": query_string,
        "wsgi.input": io.BytesIO(payload_bytes),
        "REMOTE_ADDR": remote_addr,
    }
    if not omit_content_length and payload_bytes:
        env["CONTENT_LENGTH"] = str(len(payload_bytes))
    if api_key is not None:
        env["HTTP_X_API_KEY"] = api_key
    for k, v in (extra_headers or {}).items():
        if k.upper() == "CONTENT-LENGTH":
            env["CONTENT_LENGTH"] = v
        else:
            env["HTTP_" + k.upper().replace("-", "_")] = v

    status_holder: list[int] = []
    hdr_holder: dict[str, str] = {}

    def start_response(status_str: str, headers: list[tuple[str, str]]) -> None:
        status_holder.append(int(status_str.split()[0]))
        for hk, hv in headers:
            hdr_holder[hk.lower()] = hv

    chunks = svc(env, start_response)
    raw_out = b"".join(chunks)
    data = json.loads(raw_out.decode("utf-8")) if raw_out else {}
    return status_holder[0], data, hdr_holder


class NativeKernelParityTests(unittest.TestCase):
    def test_native_c_kernel_active_and_transparent_fallback(self):
        self.assertTrue(DEFAULT_KERNEL.active, f"Expected compiled libecs_native: {DEFAULT_KERNEL.load_error}")
        self.assertEqual(DEFAULT_KERNEL.backend_name, "native-c")

        missing = NativeECSKernel(lib_path=ROOT / "ecs" / "nonexistent_libecs.dylib")
        self.assertFalse(missing.active)
        self.assertEqual(missing.backend_name, "pure-python")

        dag = PackedBitsetDAG(4, [(3, 0), (0, 1)], claim_indices=[0, 1, 2])
        c_res = ecs_stale_cone_bitset(dag, mutated_indices=[3], kernel=DEFAULT_KERNEL)
        py_res = ecs_stale_cone_bitset(dag, mutated_indices=[3], kernel=missing)
        self.assertEqual(c_res.backend, "native-c")
        self.assertEqual(py_res.backend, "pure-python")
        self.assertEqual(c_res.topo_cone, (0, 1))
        self.assertEqual(c_res.waves, ((0,), (1,)))
        self.assertEqual(c_res.topo_cone, py_res.topo_cone)
        self.assertEqual(c_res.waves, py_res.waves)

    def test_portable_sha256_boundary_lengths(self):
        lib = DEFAULT_KERNEL._lib
        self.assertIsNotNone(lib)
        for length in (0, 1, 55, 56, 57, 63, 64, 65, 128, 1025):
            msg = bytes((i * 37 + 11) % 256 for i in range(length))
            out = ctypes.create_string_buffer(32)
            lib.ecs_sha256_portable(msg, len(msg), out)
            self.assertEqual(out.raw.hex(), hashlib.sha256(msg).hexdigest(), f"length={length}")

    def test_reverse_lexicographic_dependency_order_exact_parity(self):
        # Verify tricky case where c:02 depends on c:19 (reverse index) while c:15 depends on c:01
        mem = ecs.ECS()
        mem.observe_fact("f:0", "v1")
        mem.derive_claim("c:01", "hop1 low", depends_on=["f:0"])
        mem.derive_claim("c:19", "hop1 high", depends_on=["f:0"])
        mem.derive_claim("c:02", "hop2 depends on high", depends_on=["c:19"])
        mem.derive_claim("c:15", "hop2 depends on low", depends_on=["c:01"])
        mem.observe_fact("f:0", "v2")

        c_cone, c_waves = graph_stale_cone_and_waves(mem.graph, kernel=DEFAULT_KERNEL)
        py_cone = _stale_cone_python(mem.graph)
        py_waves = _stale_waves_python(mem.graph)
        self.assertEqual(c_cone, py_cone)
        self.assertEqual(c_waves, py_waves)

    def test_4096_node_max_boundary_and_cycle_detection(self):
        # 4096 nodes = 64 uint64 words (full bitset capacity)
        edges = [(4095, 0), (0, 2048), (2048, 4094)]
        dag = PackedBitsetDAG(4096, edges, claim_indices=range(4095))
        c_res = dag.propagate([4095], kernel=DEFAULT_KERNEL)
        py_res = dag.propagate([4095], kernel=PYTHON_FALLBACK_KERNEL)
        self.assertEqual(c_res.topo_cone, (0, 2048, 4094))
        self.assertEqual(c_res.waves, ((0,), (2048,), (4094,)))
        self.assertEqual(c_res.stale_mask_words, py_res.stale_mask_words)

        cyclic = PackedBitsetDAG(3, [(2, 0), (0, 1), (1, 0)], claim_indices=[0, 1])
        with self.assertRaises(ValueError):
            cyclic.propagate([2], kernel=DEFAULT_KERNEL)

    def test_kv_planner_parity_across_utf8_u32_and_block_sizes(self):
        c_utf8 = ecs_plan_kv_blocks(b"abcdefgh", block_size=4, cache_salt="s", kernel=DEFAULT_KERNEL)
        c_u32 = ecs_plan_kv_blocks(list(b"abcdefgh"), block_size=4, cache_salt="s", kernel=DEFAULT_KERNEL)
        py_ref = ecs_plan_kv_blocks(b"abcdefgh", block_size=4, cache_salt="s", kernel=PYTHON_FALLBACK_KERNEL)
        self.assertEqual(c_utf8.block_hashes[-1], PARITY_VECTOR)
        self.assertEqual(c_u32.block_hashes, c_utf8.block_hashes)
        self.assertEqual(py_ref.block_hashes, c_utf8.block_hashes)
        self.assertEqual(c_u32.rolling_fingerprint, py_ref.rolling_fingerprint)

        rng = random.Random(42)
        for bs in (16, 64, 128):
            text1 = "".join(chr(65 + rng.randrange(26)) for _ in range(1050))
            text2 = text1 + "APPEND_DELTA_TURN_2" * 8
            text3 = "MUTATED_FRONT_" + text2
            c1 = ecs_plan_kv_blocks(text1, block_size=bs, cache_salt="k", kernel=DEFAULT_KERNEL)
            p1 = ecs_plan_kv_blocks(text1, block_size=bs, cache_salt="k", kernel=PYTHON_FALLBACK_KERNEL)
            self.assertEqual(c1.block_hashes, p1.block_hashes)

            c2 = ecs_plan_kv_blocks(
                text2,
                block_size=bs,
                cache_salt="k",
                prev_hashes=c1.block_hashes,
                frozen_prefix_tokens=512,
                kernel=DEFAULT_KERNEL,
            )
            p2 = ecs_plan_kv_blocks(
                text2,
                block_size=bs,
                cache_salt="k",
                prev_hashes=p1.block_hashes,
                frozen_prefix_tokens=512,
                kernel=PYTHON_FALLBACK_KERNEL,
            )
            self.assertEqual(c2.reused_vram_blocks, c1.full_blocks)
            self.assertEqual(c2.pinned_vram_blocks, p2.pinned_vram_blocks)
            self.assertEqual(c2.fragmentation_ratio, p2.fragmentation_ratio)

            c3 = ecs_plan_kv_blocks(
                text3,
                block_size=bs,
                cache_salt="k",
                prev_hashes=c2.block_hashes,
                kernel=DEFAULT_KERNEL,
            )
            p3 = ecs_plan_kv_blocks(
                text3,
                block_size=bs,
                cache_salt="k",
                prev_hashes=p2.block_hashes,
                kernel=PYTHON_FALLBACK_KERNEL,
            )
            self.assertEqual(c3.reused_vram_blocks, 0)
            self.assertGreater(c3.fragmentation_ratio, 0.4)
            self.assertEqual(c3.fragmentation_ratio, p3.fragmentation_ratio)

    def test_benchmark_parity_harness_and_cli(self):
        report = benchmark_native_vs_python(dag_iterations=500, kv_iterations=500)
        self.assertTrue(report["parity_verified"])
        self.assertEqual(report["total_parity_assertions"], 1000)

        buf = io.StringIO()
        import contextlib

        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench-native", "--iterations", "100"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["parity_verified"])


class ECSCloudServiceTests(unittest.TestCase):
    def setUp(self):
        self.svc = ECSCloudService(db_path=":memory:", ip_trial_keys_per_day=3)

    def tearDown(self):
        self.svc.close()

    def test_health_openapi_and_pricing_calculator(self):
        st, health, _ = _call_wsgi(self.svc, "GET", "/v1/health")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["privacy_architecture"]["ephemeral_ram_only"])
        self.assertFalse(health["privacy_architecture"]["disk_prompt_persistence"])
        self.assertTrue(health["open_source_core"]["local_sdk_unrestricted"])
        self.assertTrue(health["native_c_kernel"]["active"])

        st, spec, _ = _call_wsgi(self.svc, "GET", "/v1/openapi.json")
        self.assertEqual(st, 200)
        self.assertEqual(spec["openapi"], "3.1.0")
        for route in (
            "/v1/health",
            "/v1/auth/trial-key",
            "/v1/slabs",
            "/v1/slabs/{slab_id}/ingest",
            "/v1/slabs/{slab_id}/compile",
            "/v1/slabs/{slab_id}/speculative-plan",
            "/v1/slabs/{slab_id}/handover",
            "/v1/slabs/{slab_id}/kv-plan",
        ):
            self.assertIn(route, spec["paths"])

        st, est, _ = _call_wsgi(
            self.svc,
            "GET",
            "/v1/pricing/estimate",
            query_string="turns_per_day=50000&tokens_per_turn=16384&provider=openai",
        )
        self.assertEqual(st, 200)
        self.assertGreater(est["cost_reduction_vs_stateless_pct"], 60.0)
        self.assertEqual(est["reference_ttft_t4_granite_3b"]["ttft_speedup_vs_naive_x"], 4.51)

    def test_fail_closed_auth_and_sqlite_store_unavailable(self):
        st, err, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {})
        self.assertEqual(st, 401)
        self.assertEqual(err["error"], "missing_api_key")

        st, err, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {}, api_key="ecs_trl_bogus")
        self.assertEqual(st, 401)
        self.assertEqual(err["error"], "invalid_api_key")

        _, issued, _ = _call_wsgi(self.svc, "POST", "/v1/auth/trial-key", {})
        tkey = str(issued["api_key"])
        self.svc.meter.revoke_key(tkey)
        st, err, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {}, api_key=tkey)
        self.assertEqual(st, 401)

        # Fail-closed 503 if SQLite connection closes unexpectedly
        _, issued2, _ = _call_wsgi(self.svc, "POST", "/v1/auth/trial-key", {})
        self.svc.meter.close()
        st503, err503, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {}, api_key=str(issued2["api_key"]))
        self.assertEqual(st503, 503)
        self.assertEqual(err503["error"], "quota_store_unavailable")

    def test_ip_issuance_rate_limit_ignores_untrusted_xff(self):
        # ip_trial_keys_per_day=3; spoofing X-Forwarded-For must NOT bypass REMOTE_ADDR cap
        for attempt in range(3):
            st, data, _ = _call_wsgi(
                self.svc,
                "POST",
                "/v1/auth/trial-key",
                {},
                remote_addr="203.0.113.9",
                extra_headers={"X-Forwarded-For": f"198.51.100.{attempt + 1}"},
            )
            self.assertEqual(st, 200)
            self.assertTrue(str(data["api_key"]).startswith("ecs_trl_"))

        st429, err429, hdrs = _call_wsgi(
            self.svc,
            "POST",
            "/v1/auth/trial-key",
            {},
            remote_addr="203.0.113.9",
            extra_headers={"X-Forwarded-For": "198.51.100.99"},
        )
        self.assertEqual(st429, 429)
        self.assertEqual(err429["error"], "trial_key_issuance_rate_limited")
        self.assertIn("retry-after", hdrs)

    def test_atomic_sqlite_wal_concurrent_429_and_zero_disk_prompt_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "ecs_quota.sqlite3"
            disk_svc = ECSCloudService(db_path=db_file)
            try:
                # Issue paid key with tight flat cap of 5 ops/day and hammer with 16 concurrent threads
                key_info = disk_svc.meter.issue_paid_key("pro", daily_limit=5)
                pkey = key_info["api_key"]

                def worker(idx: int) -> int:
                    st, _, _ = _call_wsgi(
                        disk_svc,
                        "POST",
                        "/v1/slabs",
                        {"budget_tokens": 2048 + idx},
                        api_key=pkey,
                    )
                    return st

                with ThreadPoolExecutor(max_workers=8) as pool:
                    codes = list(pool.map(worker, range(16)))
                self.assertEqual(codes.count(201), 5)
                self.assertEqual(codes.count(429), 11)

                # Now ingest a sensitive customer secret on a fresh key and verify ZERO bytes hit disk
                secret_key = disk_svc.meter.issue_paid_key("pro", daily_limit=20)["api_key"]
                _, slab, _ = _call_wsgi(disk_svc, "POST", "/v1/slabs", {}, api_key=secret_key)
                sid = str(slab["slab_id"])
                sentinel = "TOP_SECRET_CUSTOMER_PROMPT_9918273645"
                st_i, _, _ = _call_wsgi(
                    disk_svc,
                    "POST",
                    f"/v1/slabs/{sid}/ingest",
                    {"facts": [{"id": "secret.py", "content": sentinel}]},
                    api_key=secret_key,
                )
                self.assertEqual(st_i, 200)
                st_c, _, _ = _call_wsgi(
                    disk_svc,
                    "POST",
                    f"/v1/slabs/{sid}/compile",
                    {"provider": "anthropic", "query": sentinel},
                    api_key=secret_key,
                )
                self.assertEqual(st_c, 200)

                for db_artifact in Path(tmp).glob("ecs_quota.sqlite3*"):
                    raw_disk = db_artifact.read_bytes()
                    self.assertNotIn(sentinel.encode("utf-8"), raw_disk)
                    self.assertNotIn(secret_key.encode("utf-8"), raw_disk)
            finally:
                disk_svc.close()

    def test_trial_workflow_redaction_32_claim_cap_and_zero_burn_402_gates(self):
        _, issued, _ = _call_wsgi(self.svc, "POST", "/v1/auth/trial-key", {})
        tkey = str(issued["api_key"])
        self.assertEqual(issued["daily_limit"], 250)

        st, slab, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {"page_size": 64}, api_key=tkey)
        self.assertEqual(st, 201)
        sid = str(slab["slab_id"])
        self.assertEqual(slab["max_claims"], 32)
        self.assertEqual(slab["quota"]["used_today"], 1)

        # Ingest 1 invariant, 2 facts, 2 claims
        st, ing, _ = _call_wsgi(
            self.svc,
            "POST",
            f"/v1/slabs/{sid}/ingest",
            {
                "invariants": [{"id": "inv:1", "predicate": "Auth required"}],
                "facts": [{"id": "f:0", "content": "v1_code\n" * 12}],
                "claims": [
                    {"id": "c:0", "claim": "f:0 is v1", "depends_on": ["f:0"]},
                    {"id": "c:1", "claim": "c:0 holds under inv:1", "depends_on": ["c:0", "inv:1"]},
                ],
            },
            api_key=tkey,
        )
        self.assertEqual(st, 200)
        self.assertEqual(ing["valid_claim_ids"], ["c:0", "c:1"])
        self.assertEqual(ing["quota"]["used_today"], 2)

        # Compile for vLLM on Trial -> must redact kv_block_hashes in metadata!
        st, cmp_vllm, _ = _call_wsgi(
            self.svc,
            "POST",
            f"/v1/slabs/{sid}/compile",
            {"provider": "vllm", "query": "check"},
            api_key=tkey,
        )
        self.assertEqual(st, 200)
        self.assertEqual(cmp_vllm["upgrade_tier"], "pro")
        self.assertIn("REDACTED", cmp_vllm["compiled_payload"]["metadata"]["kv_block_hashes"])
        used_before_gates = cmp_vllm["quota"]["used_today"]

        # Pro endpoints must return 402 AND burn ZERO Trial quota!
        for pro_ep in ("speculative-plan", "handover", "kv-plan"):
            st402, body402, _ = _call_wsgi(
                self.svc,
                "POST",
                f"/v1/slabs/{sid}/{pro_ep}",
                {},
                api_key=tkey,
            )
            self.assertEqual(st402, 402, pro_ep)
            self.assertEqual(body402["upgrade_tier"], "pro")
            self.assertEqual(body402["quota"]["used_today"], used_before_gates)

        # Exceeding 32 claims on Trial returns 402 without burning Trial quota or adding partial claims
        too_many = [{"id": f"c:{i}", "claim": f"claim {i}", "depends_on": ["f:0"]} for i in range(2, 35)]
        st_cap, body_cap, _ = _call_wsgi(
            self.svc,
            "POST",
            f"/v1/slabs/{sid}/ingest",
            {"claims": too_many},
            api_key=tkey,
        )
        self.assertEqual(st_cap, 402)
        self.assertEqual(body_cap["error"], "trial_claim_limit_exceeded")
        _, q_after, _ = _call_wsgi(self.svc, "GET", "/v1/auth/quota", api_key=tkey)
        self.assertEqual(q_after["quota"]["used_today"], used_before_gates)

    def test_cross_tenant_slab_isolation_returns_403(self):
        _, k1, _ = _call_wsgi(self.svc, "POST", "/v1/auth/trial-key", {}, remote_addr="10.0.0.1")
        _, k2, _ = _call_wsgi(self.svc, "POST", "/v1/auth/trial-key", {}, remote_addr="10.0.0.2")
        _, slab, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {}, api_key=str(k1["api_key"]))
        sid = str(slab["slab_id"])

        st403, err403, _ = _call_wsgi(
            self.svc,
            "POST",
            f"/v1/slabs/{sid}/compile",
            {"provider": "openai"},
            api_key=str(k2["api_key"]),
        )
        self.assertEqual(st403, 403)
        self.assertEqual(err403["error"], "slab_access_denied")

    def test_pro_tier_live_http_server_end_to_end(self):
        pro_key = self.svc.meter.issue_paid_key("pro")["api_key"]
        srv = create_http_server(self.svc, host="127.0.0.1", port=0)
        port = srv.server_port
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            def http_json(method: str, path: str, body: object = None) -> tuple[int, dict[str, object]]:
                data = json.dumps(body).encode("utf-8") if body is not None else None
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=data,
                    headers={"Content-Type": "application/json", "X-API-Key": pro_key},
                    method=method,
                )
                try:
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            # Pro unlocks >32 claims (ingest 36 claims)
            st, slab = http_json("POST", "/v1/slabs", {"page_size": 64})
            self.assertEqual(st, 201)
            sid = str(slab["slab_id"])

            claims_36 = [{"id": f"c:{i:02d}", "claim": f"claim {i}", "depends_on": [f"f:{i % 3}"]} for i in range(18)]
            claims_36 += [{"id": f"c:{i:02d}", "claim": f"hop2 {i}", "depends_on": [f"c:{i - 18:02d}", "inv:root"]} for i in range(18, 36)]
            st, ing = http_json(
                "POST",
                f"/v1/slabs/{sid}/ingest",
                {
                    "invariants": [{"id": "inv:root", "predicate": "Zero data leakage"}],
                    "facts": [{"id": f"f:{i}", "content": f"fact_{i}_v1\n" * 20} for i in range(3)],
                    "claims": claims_36,
                    "hypotheses": [
                        {
                            "id": "hyp:dead",
                            "status": "FALSIFIED",
                            "description": "bad timeout config",
                            "falsifying_trace": "timeout is 120s, failure happens at 4ms",
                            "evidence": ["f:0"],
                        }
                    ],
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(ing["total_claims"], 36)

            # Mutate f:0 -> invalidates 12 claims across 2 waves
            st, ing2 = http_json("POST", f"/v1/slabs/{sid}/ingest", {"facts": [{"id": "f:0", "content": "fact_0_v2\n" * 20}]})
            self.assertEqual(st, 200)
            self.assertEqual(len(ing2["stale_claim_ids"]), 12)

            # Pro /speculative-plan
            st, spec = http_json("POST", f"/v1/slabs/{sid}/speculative-plan", {})
            self.assertEqual(st, 200)
            self.assertEqual(spec["stale_count"], 12)
            self.assertEqual(spec["pruned_valid_claims"], 24)
            self.assertEqual(spec["wave_count"], 2)

            # Pro /handover -> excludes stale claims, keeps invariant & ruled-out hypothesis, HMAC-signed
            st, ho = http_json(
                "POST",
                f"/v1/slabs/{sid}/handover",
                {"budget_tokens": 2048, "next_action": "Re-verify f:0 v2 routes"},
            )
            self.assertEqual(st, 200)
            cap = ho["capsule"]
            self.assertTrue(cap["verified_invariants_and_negative_memory"])
            self.assertEqual(len(cap["capsule_hmac_sha256"]), 64)
            self.assertEqual(len(cap["stale_invalidated_ids"]), 12)
            self.assertEqual(len(cap["ruled_out"]), 1)

            # Pro /kv-plan -> returns exact chained SHA-256 block_hashes + cost telemetry
            st, kv = http_json("POST", f"/v1/slabs/{sid}/kv-plan", {"turns_per_day": 50000})
            self.assertEqual(st, 200)
            self.assertGreater(len(kv["kv_plan"]["block_hashes"]), 0)
            self.assertIn("anthropic", kv["cost_savings_telemetry"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_malformed_inputs_400_404_405_413_422_guards(self):
        _, issued, _ = _call_wsgi(self.svc, "POST", "/v1/auth/trial-key", {})
        tkey = str(issued["api_key"])
        _, slab, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {}, api_key=tkey)
        sid = str(slab["slab_id"])

        # 400 malformed JSON & invalid UTF-8
        st, _, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", api_key=tkey, raw_bytes=b"{bad json")
        self.assertEqual(st, 400)
        st, _, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", api_key=tkey, raw_bytes=b"\xff\xfe")
        self.assertEqual(st, 400)

        # 413 oversized payload + 400 on missing Content-Length for required-body POST (never blocking read)
        big = b'{"query":"' + (b"A" * 270_000) + b'"}'
        st, _, _ = _call_wsgi(self.svc, "POST", f"/v1/slabs/{sid}/compile", api_key=tkey, raw_bytes=big)
        self.assertEqual(st, 413)
        st, _, _ = _call_wsgi(
            self.svc,
            "POST",
            f"/v1/slabs/{sid}/ingest",
            api_key=tkey,
            raw_bytes=big,
            omit_content_length=True,
        )
        self.assertEqual(st, 400)

        # 422 boolean-as-int, JSON array root, unknown dependency, bad provider
        st, _, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", {"budget_tokens": True}, api_key=tkey)
        self.assertEqual(st, 422)
        st, _, _ = _call_wsgi(self.svc, "POST", "/v1/slabs", [1, 2, 3], api_key=tkey)
        self.assertEqual(st, 422)
        st, _, _ = _call_wsgi(
            self.svc,
            "POST",
            f"/v1/slabs/{sid}/ingest",
            {"claims": [{"id": "c:bad", "claim": "missing dep", "depends_on": ["nonexistent"]}]},
            api_key=tkey,
        )
        self.assertEqual(st, 422)
        st, _, _ = _call_wsgi(self.svc, "POST", f"/v1/slabs/{sid}/compile", {"provider": "unknown"}, api_key=tkey)
        self.assertEqual(st, 422)

        # 404 & 405
        st, _, _ = _call_wsgi(self.svc, "POST", "/v1/slabs/slab_missing/compile", {}, api_key=tkey)
        self.assertEqual(st, 404)
        st, _, _ = _call_wsgi(self.svc, "POST", "/v1/health")
        self.assertEqual(st, 405)


class CommercialBundleLockdownTests(unittest.TestCase):
    def test_engine_client_js_under_4096_bytes_and_zero_inline_or_dark_boxes(self):
        dirs = [ROOT / "lab" / "ecs"]

        for folder in dirs:
            js_path = folder / "engine-client.js"
            html_path = folder / "commercial.html"
            idx_path = folder / "index.html"
            css_path = folder / "styles.css"
            fix_path = folder / "commercial_preview_fixture.json"

            self.assertTrue(js_path.is_file(), js_path)
            size = js_path.stat().st_size
            self.assertLessEqual(size, 4096, f"{js_path} is {size} bytes (must be <= 4096)")

            js_text = js_path.read_text(encoding="utf-8")
            for forbidden in ("sha256", "crypto.subtle", "SUPERSEDES", "staleCone", "MipmapDAG", "PrefixStableSlab"):
                self.assertNotIn(forbidden, js_text, f"Proprietary logic {forbidden!r} leaked into {js_path}")

            html_text = html_path.read_text(encoding="utf-8")
            inline_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html_text, re.I | re.S)
            self.assertEqual(inline_scripts, [], f"Inline scripts forbidden in {html_path}")
            self.assertNotIn("#24211d", html_text.lower())
            self.assertNotIn("#24211d", css_path.read_text(encoding="utf-8").lower())
            self.assertIn("commercial.html", idx_path.read_text(encoding="utf-8"))
            self.assertTrue(fix_path.is_file(), fix_path)


class KernelAndServiceSecurityRegressionTests(unittest.TestCase):
    def test_f1_f2_block_size_uint32_truncation_and_c_bounds_guards(self):
        # F1: (1 << 32) + 1 must raise ValueError instead of truncating to 1 in ctypes.c_uint32
        for bad_bs in (0, -1, 65537, (1 << 32) + 1, (1 << 32) + 64, True):
            with self.assertRaises(ValueError, msg=f"bad_bs={bad_bs!r}"):
                ecs_plan_kv_blocks(b"A" * 64, block_size=bad_bs)  # type: ignore[arg-type]

        # Clamp huge frozen_prefix_tokens cleanly without uint32 wraparound
        res = ecs_plan_kv_blocks(b"A" * 128, block_size=64, frozen_prefix_tokens=(1 << 40))
        self.assertEqual(res.total_blocks, 2)

        # Direct C-level guard checks: out_hashes_cap too small, block_size > 65536, n_tokens > UINT32_MAX
        lib = DEFAULT_KERNEL._lib
        self.assertIsNotNone(lib)
        from ecs.native import _CKVPlanMetrics

        m = _CKVPlanMetrics()
        tiny_buf = ctypes.create_string_buffer(16)  # < 64 bytes needed for 1 full block
        rc_small_cap = lib.ecs_plan_kv_blocks_utf8(
            b"A" * 64, 64, 64, b"", 0, None, 0, 0, tiny_buf, 16, ctypes.byref(m)
        )
        self.assertEqual(rc_small_cap, -1)

        ok_buf = ctypes.create_string_buffer(64)
        rc_big_bs = lib.ecs_plan_kv_blocks_utf8(
            b"A" * 64, 64, 70000, b"", 0, None, 0, 0, ok_buf, 64, ctypes.byref(m)
        )
        self.assertEqual(rc_big_bs, -1)

        rc_huge_n = lib.ecs_plan_kv_blocks_utf8(
            b"A", (1 << 32) + 5, 64, b"", 0, None, 0, 0, ok_buf, 64, ctypes.byref(m)
        )
        self.assertEqual(rc_huge_n, -1)

        rc_null_salt = lib.ecs_plan_kv_blocks_utf8(
            b"A" * 64, 64, 64, None, 5, None, 0, 0, ok_buf, 64, ctypes.byref(m)
        )
        self.assertEqual(rc_null_salt, -1)

    def test_f3_neon_16_byte_alignment_for_small_and_large_blocks(self):
        # Exercises both stack_msg (<=512 tokens/block) and heap malloc (>512 tokens/block) NEON widening
        for bs in (16, 64, 128, 512, 1024):
            payload = bytes((i * 13 + 7) % 256 for i in range(bs * 2 + 5))
            c_res = ecs_plan_kv_blocks(payload, block_size=bs, cache_salt="align", kernel=DEFAULT_KERNEL)
            py_res = ecs_plan_kv_blocks(payload, block_size=bs, cache_salt="align", kernel=PYTHON_FALLBACK_KERNEL)
            self.assertEqual(c_res.block_hashes, py_res.block_hashes)

    def test_f4_speculative_plan_colon_claim_ids_and_fail_closed_verdicts(self):
        svc = ECSCloudService(db_path=":memory:")
        try:
            pkey = svc.meter.issue_paid_key("pro")["api_key"]
            _, slab, _ = _call_wsgi(svc, "POST", "/v1/slabs", {}, api_key=pkey)
            sid = str(slab["slab_id"])
            _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{sid}/ingest",
                {
                    "facts": [{"id": "f:0", "content": "v1"}],
                    "claims": [
                        {"id": "c:01", "claim": "hop1 false", "depends_on": ["f:0"]},
                        {"id": "c:02", "claim": "hop1 true", "depends_on": ["f:0"]},
                        {"id": "c:99", "claim": "hop2 on c:01", "depends_on": ["c:01"]},
                    ],
                },
                api_key=pkey,
            )
            _call_wsgi(svc, "POST", f"/v1/slabs/{sid}/ingest", {"facts": [{"id": "f:0", "content": "v2"}]}, api_key=pkey)

            # Missing verdict for c:02 must fail closed with 422 and zero partial graph mutation!
            st422, err422, _ = _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{sid}/speculative-plan",
                {"verdicts": {"c:01": False}},
                api_key=pkey,
            )
            self.assertEqual(st422, 422)
            self.assertEqual(err422["error"], "missing_verdict")

            # Unknown claim ID in verdicts must fail closed with 422!
            st_unk, _, _ = _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{sid}/speculative-plan",
                {"verdicts": {"c:01": False, "c:02": True, "c:bogus": True}},
                api_key=pkey,
            )
            self.assertEqual(st_unk, 422)

            # Passing {"c:01": False, "c:02": True}: c:01 MUST be falsified (NOT defaulted to True!),
            # c:99 quarantined without needing a verdict, and c:02 reverified VALID!
            st_ok, res_ok, _ = _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{sid}/speculative-plan",
                {"verdicts": {"c:01": False, "c:02": True}},
                api_key=pkey,
            )
            self.assertEqual(st_ok, 200)
            applied = res_ok["applied_verification"]
            self.assertEqual(applied["verified"], ["c:02"])
            self.assertIn("c:01", applied["falsified"])
            self.assertIn("c:99", applied["falsified"])
        finally:
            svc.close()

    def test_f5_per_slab_ram_cap_atomic_ingest_pool_isolation_and_lazy_threads(self):
        # 1. Lazy AsyncMipmapPipeline spawns 0 threads on ECS() creation
        mem = ecs.ECS()
        self.assertIsNone(mem.compute.mipmap._pool)
        mem.compute.mipmap.close()

        # 2. Trial slab creation spam can NEVER evict active Pro slabs
        svc = ECSCloudService(db_path=":memory:", max_trial_slabs=3, max_paid_slabs=3, ip_trial_keys_per_day=20)
        try:
            pkey = svc.meter.issue_paid_key("pro")["api_key"]
            _, pro_slab, _ = _call_wsgi(svc, "POST", "/v1/slabs", {}, api_key=pkey)
            pro_sid = str(pro_slab["slab_id"])

            for idx in range(6):
                _, tk, _ = _call_wsgi(svc, "POST", "/v1/auth/trial-key", {}, remote_addr=f"10.9.0.{idx}")
                _call_wsgi(svc, "POST", "/v1/slabs", {}, api_key=str(tk["api_key"]))

            # Pro slab must still be alive in its dedicated paid LRU pool!
            st_pro, _, _ = _call_wsgi(svc, "POST", f"/v1/slabs/{pro_sid}/compile", {"provider": "openai"}, api_key=pkey)
            self.assertEqual(st_pro, 200)

            # 3. Per-slab cumulative byte cap & atomic rollback on partial /ingest failure
            _, tk0, _ = _call_wsgi(svc, "POST", "/v1/auth/trial-key", {}, remote_addr="10.9.9.9")
            tkey = str(tk0["api_key"])
            _, t_slab, _ = _call_wsgi(svc, "POST", "/v1/slabs", {"budget_tokens": 1024}, api_key=tkey)
            tsid = str(t_slab["slab_id"])  # budget_tokens=1024 -> 32,768 byte cap on Trial

            # Atomic rollback on mid-batch error: fact f:atomic must NOT remain in graph if claim fails!
            st_fail, _, _ = _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{tsid}/ingest",
                {
                    "facts": [{"id": "f:atomic", "content": "should rollback"}],
                    "claims": [{"id": "c:broken", "claim": "bad dep", "depends_on": ["missing_node"]}],
                },
                api_key=tkey,
            )
            self.assertEqual(st_fail, 422)
            rec = svc._trial_slabs[tsid]
            self.assertIsNone(rec.ecs.graph.get_fact("f:atomic"))
            self.assertEqual(rec.ecs.slab._staged, [])

            # Cumulative per-slab byte cap enforcement across sequential ingests
            st_ok1, _, _ = _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{tsid}/ingest",
                {"facts": [{"id": "f:big1", "content": "X" * 12_000}]},
                api_key=tkey,
            )
            self.assertEqual(st_ok1, 200)
            st_cap, err_cap, _ = _call_wsgi(
                svc,
                "POST",
                f"/v1/slabs/{tsid}/ingest",
                {"facts": [{"id": "f:big2", "content": "Y" * 28_000}]},
                api_key=tkey,
            )
            self.assertEqual(st_cap, 413)
            self.assertEqual(err_cap["error"], "slab_memory_limit_exceeded")
            self.assertIsNone(rec.ecs.graph.get_fact("f:big2"))
        finally:
            svc.close()

    def test_f6_speculative_plan_large_dag_over_4096_nodes_fallback(self):
        svc = ECSCloudService(db_path=":memory:")
        try:
            pkey = svc.meter.issue_paid_key("pro")["api_key"]
            _, slab, _ = _call_wsgi(svc, "POST", "/v1/slabs", {}, api_key=pkey)
            sid = str(slab["slab_id"])

            # Directly populate > 4096 nodes into the Pro slab in-RAM to test > 4096 fallback quickly
            mem = svc._paid_slabs[sid].ecs
            mem.observe_fact("f:root", "v1")
            for i in range(4100):
                mem.derive_claim(f"c:{i:04d}", f"claim {i}", depends_on=["f:root"])
            mem.observe_fact("f:root", "v2")

            st, res, _ = _call_wsgi(svc, "POST", f"/v1/slabs/{sid}/speculative-plan", {}, api_key=pkey)
            self.assertEqual(st, 200)
            self.assertEqual(res["planner_backend"], "pure-python-large-dag")
            self.assertEqual(res["stale_count"], 4100)
        finally:
            svc.close()

    def test_f7_ephemeral_hmac_deep_json_400_blocking_stream_and_xff_rightmost(self):
        s1 = ECSCloudService(db_path=":memory:")
        s2 = ECSCloudService(db_path=":memory:", trust_proxy_headers=True, ip_trial_keys_per_day=1)
        try:
            # Ephemeral random per-instance default HMAC secret
            self.assertNotEqual(s1._signing_secret, s2._signing_secret)
            self.assertEqual(len(s1._signing_secret), 32)

            # Deeply nested JSON triggers RecursionError -> caught as HTTP 400 invalid_json (not 500!)
            deep_json = ("{" * 1500 + "}" * 1500).encode("utf-8")
            st_deep, err_deep, _ = _call_wsgi(s1, "POST", "/v1/auth/trial-key", raw_bytes=deep_json)
            self.assertEqual(st_deep, 400)
            self.assertEqual(err_deep["error"], "invalid_json")

            # Missing Content-Length never calls blocking stream.read()
            class PoisonBlockingStream:
                def read(self, *_args):
                    raise AssertionError("Should never read stream when Content-Length is missing/0")

            env = {
                "REQUEST_METHOD": "POST",
                "PATH_INFO": "/v1/auth/trial-key",
                "QUERY_STRING": "",
                "wsgi.input": PoisonBlockingStream(),
                "REMOTE_ADDR": "127.0.0.1",
            }
            codes: list[int] = []
            s1(env, lambda st, _h: codes.append(int(st.split()[0])))
            self.assertEqual(codes, [200])

            # Rightmost X-Forwarded-For hop used when trust_proxy_headers=True (spoofed left hop ignored)
            st_a, _, _ = _call_wsgi(
                s2,
                "POST",
                "/v1/auth/trial-key",
                {},
                extra_headers={"X-Forwarded-For": "1.1.1.1, 198.51.100.77"},
            )
            self.assertEqual(st_a, 200)
            st_b, _, _ = _call_wsgi(
                s2,
                "POST",
                "/v1/auth/trial-key",
                {},
                extra_headers={"X-Forwarded-For": "2.2.2.2, 198.51.100.77"},
            )
            self.assertEqual(st_b, 429)
        finally:
            s1.close()
            s2.close()


if __name__ == "__main__":
    unittest.main()
