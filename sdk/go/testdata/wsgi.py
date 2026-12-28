"""Carry actual Go client requests over pipes to Python's two WSGI apps."""
from contextlib import closing
from pathlib import Path
import sys
from pipe_wsgi import serve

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
    serve(lambda req: replica if req["path"].startswith("/v1/slabs/project/") else service,
          lambda account: token if account == "test" else "")
