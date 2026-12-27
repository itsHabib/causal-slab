"""Carry actual Go client requests over pipes to Python's two WSGI apps."""
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sys
from wsgiref.util import setup_testing_defaults

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ecs import ECS, ShardReplica
from ecs.service import ECSCloudService

mem = ECS()
mem.observe_fact("build", "queued")
mem.observe_fact("docs", "published")
mem.derive_claim("a", "waiting", depends_on=["build"])
mem.derive_claim("β", "blocked", depends_on=["a"])
mem.derive_claim("stable", "available", depends_on=["docs"])
replica = ShardReplica("project", mem.graph)

with closing(ECSCloudService(db_path=":memory:", signing_secret="ecs-interop-fixture")) as service:
    token = service.meter.issue_paid_key("pro")["api_key"]
    for line in sys.stdin:
        req = json.loads(line)
        body = req["body"].encode()
        path = req["path"].encode().decode("latin-1")
        environ = {"REQUEST_METHOD": req["method"], "PATH_INFO": path, "wsgi.input": BytesIO(body),
                   "CONTENT_LENGTH": str(len(body)), "CONTENT_TYPE": req["type"],
                   "HTTP_X_ECS_MIN_EPOCH": req["min_epoch"] or "0",
                   "HTTP_X_API_KEY": token if req["account"] == "test" else ""}
        setup_testing_defaults(environ)
        codes = []
        app = replica if path.startswith("/v1/slabs/project/") else service
        raw = b"".join(app(environ, lambda code, headers: codes.append(int(code.split()[0]))))
        print(json.dumps({"status": codes[0], "body": raw.decode()}), flush=True)
