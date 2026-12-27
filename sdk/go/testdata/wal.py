"""Cold Python reader and writer for TestWALRoundTrip."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from causal_slab import ECS, KVBlockTablePlanner

_, path, phase = sys.argv
with ECS.open(path) as mem:
    assert mem.graph.get_fact("unicode").full_content == "A\n🐚\0漢"
    assert mem.graph.get_invariant("policy").predicate_desc == "Keep the independent check"
    assert mem.graph.get_hypothesis("unchanged").falsifying_trace == "expected v1"
    assert mem.graph.get_hypothesis("unchanged").evidence_refs == (("test:compat", 1),)
    with mem.transaction():
        if phase == "restore":
            assert mem.store_revision == 2 and mem.stale_cone() == ("api", "user")
            mem.observe_fact("metadata", "first line\n" * 20, summary="brief", tags=["api"], base_prior=2)
            mem.propose_hypothesis("confirmed", "v2", evidence=["repo:file:main.go"])
            mem.confirm_hypothesis("confirmed")
            mem.derive_claim("api", "uses v2", depends_on=["repo:file:main.go", "confirmed"])
        elif phase == "check":
            assert mem.store_revision == 4 and mem.stale_cone() == ("user",)
            f = mem.graph.get_fact("metadata")
            assert f.full_content == "edited" and f.rev == 2
            assert f.tags == {"api"} and f.base_prior == 2
            assert mem.graph.get_hypothesis("confirmed").rev == 2
            mem.record_test("compat", passed=True)
        else:
            assert mem.store_revision == 7 and mem.stale_cone() == ()
            assert mem.graph.get_claim("user").rev == 2
            assert mem.graph.get_fact("metadata").base_prior == 2
            assert mem.graph.get_hypothesis("confirmed").status == "CONFIRMED"
            with sqlite3.connect(path) as db:
                rows = db.execute("SELECT revision,snapshot,sha256 FROM slab_journal ORDER BY revision").fetchall()
                assert [rev for rev, _, _ in rows] == list(range(1, 8))
                assert [json.loads(raw)["runtime"]["sdk"] for _, raw, _ in rows] == [
                    "go", "node", "python", "go", "python", "node", "go"]
                assert all(sha256(raw.encode()).hexdigest() == checksum for _, raw, checksum in rows)
        if phase != "finish":
            assert mem.step_prompt(query="check").kv.reused_vram_blocks == 0

planner = KVBlockTablePlanner(block_size=4, cache_salt="test")
print(json.dumps(planner.plan("const π = calculate(42) + 🐚;\r\n").block_hashes))
