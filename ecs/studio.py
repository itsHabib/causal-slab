"""Export a read-only replay of SQLite and native Causal Slab journals.

The browser receives deltas, never the original journal, fact bodies, cached
prompts, model token IDs, cache salt or block hashes. Treat the output as
private: identifiers, conclusions and falsifying traces are intentionally visible.
"""

from __future__ import annotations

from base64 import b64encode
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile

from .persistence import InvalidSnapshot


def _native_rows(path: Path, session: str):
    """Read one bounded prefix. Only a torn final append may be ignored."""
    with path.open("rb") as source:
        if os.name == "posix":
            import fcntl
            fcntl.flock(source, fcntl.LOCK_SH)
        end = os.fstat(source.fileno()).st_size
        if source.read(8) != b"CSLABW01":
            raise InvalidSnapshot("Unknown journal format")
        while source.tell() < end:
            head = source.read(min(56, end - source.tell()))
            if not b"SNAPSHOT".startswith(head[:8]):
                raise InvalidSnapshot("Damaged native frame header")
            if len(head) < 24:
                break
            size, complement = struct.unpack_from("<QQ", head, 8)
            if not size or size ^ complement != (1 << 64) - 1:
                raise InvalidSnapshot("Damaged native frame size")
            if len(head) < 56 or size > end - source.tell():
                break
            raw = source.read(size)
            if len(raw) != size or sha256(raw).digest() != head[24:]:
                raise InvalidSnapshot("Native journal checksum mismatch")
            footer = source.read(min(16, end - source.tell()))
            if not (struct.pack("<Q", size) + b"SLABEND1").startswith(footer):
                raise InvalidSnapshot("Damaged native commit marker")
            if len(footer) < 16:
                break
            row = json.loads(raw.decode("utf-8"))
            if row["session"] == session:
                yield row["revision"], row


def _rows(path: Path, session: str):
    if not path.is_file():
        raise FileNotFoundError(f"Journal not found: {path}")
    # Never open a raw descriptor to sniff a live SQLite file. Closing it
    # could release another connection's POSIX locks in this process.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        try:
            rows = db.execute("SELECT revision, snapshot, sha256 FROM slab_journal "
                              "WHERE session=? ORDER BY revision", (session,))
        except sqlite3.DatabaseError as exc:
            if getattr(exc, "sqlite_errorcode", None) != 26 and "not a database" not in str(exc):
                raise
        else:
            for revision, raw, checksum in rows:
                if not isinstance(raw, str) or sha256(raw.encode()).hexdigest() != checksum:
                    raise InvalidSnapshot(f"Journal checksum mismatch at revision {revision}")
                yield revision, json.loads(raw)
            return
    yield from _native_rows(path, session)


def _natural(n):
    return type(n) is int and n >= 0


def _hashes(values):
    if not isinstance(values, list) or any(not isinstance(x, str) or not re.fullmatch("[a-f0-9]{64}", x)
                                           for x in values):
        raise InvalidSnapshot("Bad block hashes")
    return values


def _worker(worker, size, blocks, frozen, reused, invalidated):
    if (not worker or not all(map(_natural, (size, blocks, reused, invalidated))) or size < 1
            or reused > blocks or frozen is not None and (not _natural(frozen) or frozen > blocks)):
        raise InvalidSnapshot("Bad worker block counts")
    return dict(id=worker, block_size=size, blocks=blocks, frozen=frozen,
                reused=reused, invalidated=invalidated)


def _plan(row, previous):
    rt = row["runtime"]
    sdk = rt["sdk"]
    if not isinstance(sdk, str) or not sdk or not _natural(rt.get("turn", 0)):
        raise InvalidSnapshot("Invalid runtime")
    hashes = _hashes(rt.get("previous" if sdk == "python" else "last_hashes", []))
    prefix = rt.get("prefix")
    frozen = rt.get("frozen_blocks")
    if prefix is not None:
        if _hashes(prefix) != hashes[:len(prefix)]:
            raise InvalidSnapshot("Bad frozen prefix")
        frozen = len(prefix)
    old_sdk, before, turn = previous
    if sdk != old_sdk:
        before, turn = [], None
    sample = None
    if (hashes != before or "frozen_blocks" in rt or
            (rt.get("turn") and turn != rt["turn"])):
        matching = 0
        for left, right in zip(before, hashes):
            if left != right:
                break
            matching += 1
        sample = _worker("local · " + sdk, row["page_size"], len(hashes), frozen, matching,
                         len(before) - matching)
    return sample, (sdk, hashes, rt.get("turn"))


def _node(kind, item, timings):
    key, rev = item["id"], item["rev"]
    if not isinstance(key, str) or not key or not _natural(rev) or not rev:
        raise InvalidSnapshot("Invalid node identity")
    node = dict(kind=kind, id=key, rev=rev)
    if kind in ("fact", "invariant"):
        content, digest = (("content", "source_hash") if kind == "fact" else ("predicate_desc", "pin_hash"))
        if sha256(item[content].encode()).hexdigest() != item[digest]:
            raise InvalidSnapshot("Bad observation digest")
        node["digest"] = item[digest][:12]
        if kind == "fact" and key.startswith("test:"):
            if item[content] == "passed":
                node["outcome"] = "Passed"
            elif re.fullmatch(r"failed sha256:[0-9a-f]{64}", item[content]):
                node["outcome"] = "Failed"
        if key.startswith(("repo:", "auto:")) and item[content] == "deleted":
            node["deleted"] = True
    else:
        node["status"] = item["status"]
        if kind == "claim":
            if node["status"] not in ("VALID", "STALE") or not item["requires"]:
                raise InvalidSnapshot("Invalid claim state")
            node.update(text=item["claim"], requires=item["requires"])
        else:
            if node["status"] not in ("OPEN", "CONFIRMED", "FALSIFIED"):
                raise InvalidSnapshot("Invalid hypothesis state")
            node.update(text=item["description"], requires=item["evidence_refs"])
            if item["status"] == "FALSIFIED":
                node["trace"] = item["falsifying_trace"]
                if not isinstance(node["trace"], str) or not node["trace"].strip():
                    raise InvalidSnapshot("Missing failure trace")
        if not isinstance(node["text"], str) or not isinstance(node["requires"], list):
            raise InvalidSnapshot("Invalid claim or hypothesis")
        for dep, pin in node["requires"]:
            if not isinstance(dep, str) or not _natural(pin) or not pin:
                raise InvalidSnapshot("Invalid revision pin")
        if not node["requires"]:
            del node["requires"]
        if not node["text"]:
            del node["text"]
    if key in timings:
        if not _natural(timings[key]):
            raise InvalidSnapshot("Invalid timing")
        node["invalidation_ns"] = timings[key]
    return node


def recording(path: str | os.PathLike, *, session: str = "root") -> dict:
    """Read and verify every committed revision in the selected session."""
    if not isinstance(session, str) or not session.strip() or "\x00" in session:
        raise ValueError("Expected a session name")
    frames = []
    previous = {}
    previous_plan = (None, [], None)
    try:
        for rev, row in _rows(Path(path).resolve(), session):
            if (not _natural(rev) or rev != len(frames) + 1 or row["session"] != session
                    or not _natural(row["version"]) or row["version"] != 1
                    or not _natural(row["revision"]) or row["revision"] != rev
                    or not _natural(row["page_size"]) or not row["page_size"]):
                raise InvalidSnapshot("Invalid journal revision sequence or version")
            runtime = row["runtime"]
            timings = runtime.get("invalidation_ns", {})
            if not isinstance(timings, dict) or not all(map(_natural, timings.values())):
                raise InvalidSnapshot("Invalid timing data")
            nodes, workers, current = [], [], {}
            for group, kind in (("facts", "fact"), ("invariants", "invariant"),
                                ("claims", "claim"), ("hypotheses", "hypothesis")):
                if not isinstance(row[group], list):
                    raise InvalidSnapshot("Expected a list of graph nodes")
                for item in sorted(row[group], key=lambda i: i["id"]):
                    key = item["id"]
                    if key in current:
                        raise InvalidSnapshot("Duplicate journal node")
                    node = _node(kind, item, timings)
                    current[key] = (item["rev"], item.get("status"))
                    if current[key] == previous.get(key) or key == "cluster:state":
                        continue
                    if kind == "fact" and key.startswith("cluster:kv:"):
                        kv = json.loads(item["content"])
                        n = len(_hashes(kv["hashes"]))
                        workers.append(_worker(key[11:], kv["block_size"], n, n,
                                               kv["reused"], kv["invalidated"]))
                    else:
                        nodes.append(node)
            for claim in row["claims"]:
                for dep, pin in claim["requires"]:
                    observed, status = current.get(dep, (0, None))
                    if pin > observed or (claim["status"] == "VALID" and
                                          (pin != observed or status in ("STALE", "FALSIFIED"))):
                        raise InvalidSnapshot("Claim refers to unavailable evidence")
            sample, previous_plan = _plan(row, previous_plan)
            if sample:
                workers.append(sample)
            frames.append(dict(revision=rev, sdk=runtime["sdk"], nodes=nodes, workers=workers))
            previous = current
    except (KeyError, TypeError, AttributeError, IndexError, UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidSnapshot(f"Invalid recorder data at revision {len(frames) + 1}") from exc
    if not frames:
        raise InvalidSnapshot(f"No committed revisions for session {session!r}")
    return dict(version=1, session=session, frames=frames)


def _render(payload: dict) -> str:
    # A single source for both SDKs. Wheels carry a private copy of the
    # three resources. Source checkouts use the files embedded by Go.
    here = Path(__file__).resolve().parent
    assets = here / "_studio"
    if not assets.is_dir():
        assets = here.parent / "sdk" / "go" / "studio"
    text = (assets / "recorder.html").read_text(encoding="utf-8")
    for kind, suffix in (("CSS", "css"), ("JS", "js")):
        code = (assets / ("recorder." + suffix)).read_text(encoding="utf-8")
        digest = b64encode(sha256(code.encode()).digest()).decode("ascii")
        text = text.replace("__" + kind + "_HASH__", digest).replace("__" + kind + "__", code)
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    # HTML's tokenizer recognizes a closing script tag even in application/json.
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("://", ":\\/\\/")
    return text.replace("__RECORDING__", raw)


def export_studio(path: str | os.PathLike = ".causal-slab.db",
                  out: str | os.PathLike = "flight-recorder.html", *, session: str = "root") -> Path:
    """Atomically write a standalone private recorder, never the input journal."""
    source, output = Path(path).resolve(), Path(out)
    if (output.suffix.lower() not in (".html", ".htm") or output.is_symlink()
            or output.exists() and (not output.is_file() or output.samefile(source))):
        raise ValueError("Choose a separate HTML output file")
    html = _render(recording(source, session=session))
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    try:
        with tmp:
            tmp.write(html.encode())
        os.replace(tmp.name, output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return output
