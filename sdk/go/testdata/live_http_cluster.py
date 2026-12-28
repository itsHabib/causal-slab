"""Live loopback TCP/HTTP cluster fixture for Go CloudClient wire integration tests."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import threading
from wsgiref.simple_server import make_server

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ecs import ECS, KVBlockTablePlanner, PrefixAffinityRouter, ShardReplica
from ecs.service import (
    ECSCloudService,
    QuietWSGIRequestHandler,
    ThreadingWSGIServer,
    create_http_server,
)


def main() -> int:
    mem = ECS()
    mem.pin_invariant("policy", "Verify signed session token")
    mem.observe_fact("build", "queued")
    mem.observe_fact("docs", "published")
    mem.rule_out(
        "hyp:cache",
        "stale CDN",
        falsifying_trace="direct origin probe also failed",
        evidence=["build"],
    )
    mem.derive_claim("a", "waiting", depends_on=["build", "policy"])
    mem.derive_claim("β", "blocked", depends_on=["a"])
    mem.derive_claim("stable", "available", depends_on=["docs"])

    worker_names = ["gpu-0", "gpu-1", "gpu-2", "gpu-3"]
    planner = KVBlockTablePlanner(block_size=16, cache_salt="live-wire")
    router = PrefixAffinityRouter(worker_names, capacity_factor=1.25, concurrent_agents=16)
    expected_routes = [
        router.reserve(planner.plan(f"shared L0/L1 prefix group {i % 3} padded block text").block_hashes)
        for i in range(16)
    ]

    with ExitStack() as stack:
        service = ECSCloudService(db_path=":memory:", signing_secret="ecs-interop-fixture")
        stack.callback(service.close)
        token = str(service.meter.issue_paid_key("pro", daily_limit=500_000)["api_key"])

        if os.environ.get("ECS_TEST_OFFLINE") == "1":
            # Ports are identifiers in the pipe protocol. No server is opened.
            from pipe_wsgi import serve
            apps = {"127.0.0.1:8000": service}
            urls = {}
            for index, name in enumerate(worker_names, 1):
                host = f"127.0.0.1:{8000 + index}"
                apps[host] = ShardReplica("project", mem.graph)
                urls[name] = "http://" + host
            print(json.dumps({"service_url": "http://127.0.0.1:8000", "api_key": token,
                              "workers": urls, "expected_routes": expected_routes}), flush=True)
            serve(lambda req: apps[req["host"]])
            return 0

        svc_srv = create_http_server(service, host="127.0.0.1", port=0)
        stack.callback(svc_srv.server_close)
        stack.callback(svc_srv.shutdown)
        threading.Thread(target=svc_srv.serve_forever, args=(0.02,), daemon=True).start()

        worker_urls: dict[str, str] = {}
        for name in worker_names:
            replica = ShardReplica("project", mem.graph)
            rep_srv = make_server(
                "127.0.0.1",
                0,
                replica,
                server_class=ThreadingWSGIServer,
                handler_class=QuietWSGIRequestHandler,
            )
            stack.callback(rep_srv.server_close)
            stack.callback(rep_srv.shutdown)
            threading.Thread(target=rep_srv.serve_forever, args=(0.02,), daemon=True).start()
            worker_urls[name] = f"http://127.0.0.1:{rep_srv.server_port}"

        print(
            json.dumps(
                {
                    "service_url": f"http://127.0.0.1:{svc_srv.server_port}",
                    "api_key": token,
                    "workers": worker_urls,
                    "expected_routes": expected_routes,
                }
            ),
            flush=True,
        )
        sys.stdin.read()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
