"""Harvest local source dependencies without importing the project or running tests.

Use one repository per slab. The auto: namespace holds file and symbol
digests, declaration links, and static coverage claims. A test link records
a source reference only. It cannot certify that the test ran or passed.
"""

from __future__ import annotations

from base64 import b64encode
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, unquote

from ._autograph_js import parse_js
from ._autograph_source import JS_EXTENSIONS, link, parse_python
from .repo_bridge import _MAX_SOURCE, _include, _report, _working_digest
from .sdk import ECS

_FILE = "auto:file:"
_BODY = "auto:body:"
_SYMBOL = "auto:symbol:"
_TEST = "auto:test:"
_CLAIM = "auto:claim:"
_SKIP = {"node_modules", "__pycache__", "venv", "vendor", "dist", "build", "target", "coverage"}
_HASH = re.compile(r"sha256:[a-f0-9]{64}")


def _go_symbols(sources: dict, unparsed: list) -> dict:
    """Run only the bundled parser, in its own module, with downloads off."""
    if not any(path.endswith(".go") for path in sources):
        return {}
    package = Path(__file__).resolve().parent
    sdk = package / "_go"
    if not sdk.is_dir():
        sdk = package.parent / "sdk" / "go"
    env = dict(os.environ, GOWORK="off", GOENV="off", GOTOOLCHAIN="local", CGO_ENABLED="0",
               GOPROXY="off", GOSUMDB="off", GOTELEMETRY="off")
    try:
        proc = subprocess.run(
            ["go", "run", "-mod=readonly", "-buildvcs=false", "./autograph/internal/goparse/bridge"],
            cwd=sdk, env=env, input=json.dumps(sources).encode("ascii"), capture_output=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("scanning Go files requires Go 1.22+ and the bundled parser") from exc
    if proc.returncode:
        raise RuntimeError("Go parser failed: " + proc.stderr.decode("utf-8", errors="replace").strip())
    inventory = json.loads(proc.stdout)
    unparsed.extend(inventory["unparsed"])
    return inventory["symbols"]


class _Sources:
    """Collector for the repository bridge's regular-file, no-follow reader."""

    def __init__(self):
        self.modules = {}
        self.go = {}
        self.unparsed = []

    def wants(self, path):
        return True

    def collect(self, path, raw):
        try:
            module = path.rpartition("/")[2] == "go.mod"
            if module and len(raw) > _MAX_SOURCE:
                return
            if len(raw) > _MAX_SOURCE:
                raise ValueError("oversized source")
            if path.endswith(".go") or module:
                self.go[path] = b64encode(raw).decode("ascii")
                return
            parser = parse_python if path.endswith(".py") else parse_js
            self.modules[path] = parser(raw)
        except (SyntaxError, ValueError, RecursionError):
            # Retiring the old symbols is safer than trusting a partial parse.
            self.unparsed.append(path)


def scan(root: str | os.PathLike = ".", *, store_path: str | None = None) -> dict:
    """Return a serializable inventory of regular Python, Go and JS/TS sources.

    Tracked and untracked files are included. Hidden directories, dependency
    trees and build outputs are skipped. File contents stay local.
    """
    root = Path(os.path.abspath(root))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a repository directory")

    def fail(error):
        raise error

    sources = _Sources()
    files = {}
    for directory, dirs, names in os.walk(root, onerror=fail, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d.lower() not in _SKIP and not d.startswith("."))
        for name in sorted(names):
            if name.startswith(".") or (name != "go.mod" and not name.endswith((".py", ".go", *JS_EXTENSIONS))):
                continue
            path = (Path(directory) / name).relative_to(root).as_posix()
            if _include(path, root, store_path):
                digest = _working_digest(root, path, sources)
                if digest is not None and name != "go.mod":
                    files[path] = digest
    symbols = link(sources.modules)
    symbols.update(_go_symbols(sources.go, sources.unparsed))
    return {"files": dict(sorted(files.items())), "symbols": dict(sorted(symbols.items())),
            "unparsed": sorted(sources.unparsed)}


def _key(symbol: str) -> str:
    return symbol.split(":", 2)[2]


def _observations(files: dict, symbols: dict, unparsed: set) -> dict[str, str]:
    """Validate an incoming snapshot before reconciling any deletions."""
    if not isinstance(files, dict) or not isinstance(symbols, dict) or not unparsed <= files.keys():
        raise ValueError("invalid source inventory")
    updates = {}
    for path, digest in files.items():
        if (not isinstance(path, str) or any(p in ("", ".", "..") for p in path.split("/"))
                or any(ord(c) < 32 or ord(c) == 127 for c in path)
                or "\\" in path or ":" in path or not isinstance(digest, str) or not _HASH.fullmatch(digest)):
            raise ValueError("invalid file observation")
        updates[_FILE + quote(path)] = digest
    for key, symbol in symbols.items():
        if not isinstance(key, str) or not key.startswith((_SYMBOL, _TEST)) or not isinstance(symbol, dict):
            raise ValueError("invalid symbol observation")
        encoded, _, name = _key(key).partition("#")
        path = unquote(encoded)
        body = _BODY + _key(key)
        digest, calls = symbol.get("digest"), symbol.get("calls")
        if (path not in files or path in unparsed or quote(path) != encoded or not name
                or quote(unquote(name)) != name or body in updates
                or not isinstance(digest, str) or not _HASH.fullmatch(digest)
                or not isinstance(calls, list) or not all(isinstance(c, str) and c in symbols for c in calls)
                or key in calls or calls != sorted(set(calls))):
            raise ValueError(f"invalid symbol observation for {key!r}")
        # Include the resolved edges so an import-only rebind changes the
        # caller even when its declaration bytes are identical.
        # The same path and name can change kind when a newly added symbol
        # occupies the name of a JavaScript test. Keep only the current alias.
        kind = "test" if key.startswith(_TEST) else "symbol"
        updates[body] = "\n".join([kind + " " + digest, *calls])
    return updates


def _components(symbols: dict):
    """Kosaraju's algorithm, iteratively so long call chains are safe."""
    parents = {k: [] for k in symbols}
    order, visited = [], set()
    for root in sorted(symbols):
        stack = [(root, False)]
        while stack:
            key, done = stack.pop()
            if done:
                order.append(key)
            elif key not in visited:
                visited.add(key)
                stack.append((key, True))
                for child in symbols[key]["calls"]:
                    parents[child].append(key)
                    stack.append((child, False))

    components = []
    while order:
        root = order.pop()
        if root in visited:
            members = set()
            todo = [root]
            while todo:
                key = todo.pop()
                if key in visited:
                    visited.remove(key)
                    members.add(key)
                    todo.extend(parents[key])
            components.append(members)
    return reversed(components)


def _claims(symbols: dict):
    for members in _components(symbols):
        # A recursive group shares the bodies of all its members and all
        # external calls. This preserves reachability without creating a
        # cycle in the slab's revision-pinned DAG.
        pins = {_BODY + _key(key) for key in members}
        pins.update(ref for key in members for ref in symbols[key]["calls"] if ref not in members)
        requires = sorted(pins)
        for key in sorted(members):
            if key.startswith(_TEST):
                yield key, "Test " + _key(key), requires
                yield _CLAIM + _key(key), "Static coverage of " + _key(key), [key]
            else:
                yield key, "Declaration " + _key(key), requires


def sync(slab: ECS, inventory: dict, *, rebuild: bool = False,
         extensions: tuple[str, ...] | None = None) -> dict:
    """Reconcile a complete inventory in one transaction.

    Existing stale pins remain inspectable until rebuild=True explicitly
    re-derives the static links. New claims that require stale evidence
    wait in the report's deferred list. No user conclusion is revalidated.
    Limit tombstones with extensions when importing a language-specific scan.
    """
    if not isinstance(inventory, dict) or type(rebuild) is not bool:
        raise ValueError("expected a source inventory and boolean rebuild flag")
    unparsed = inventory.get("unparsed", [])
    if not isinstance(unparsed, list) or not all(isinstance(p, str) for p in unparsed):
        raise ValueError("invalid unparsed path list")
    symbols = inventory.get("symbols")
    updates = _observations(inventory.get("files"), symbols, set(unparsed))
    changed, deferred = [], []
    with slab.transaction():
        graph = slab.graph
        previous = {f.id: f.full_content for f in graph.facts() if f.id.startswith((_BODY, _FILE))}
        for key in previous:
            if extensions is None or _key(key).partition("#")[0].endswith(extensions):
                updates.setdefault(key, "deleted")
        for key, value in sorted(updates.items()):
            if previous.get(key) != value:
                changed.append([key, slab.observe_fact(key, value).rev])
        for key, text, pins in _claims(symbols):
            old = graph.get_claim(key)
            if old is not None and (not rebuild or not old.is_stale):
                continue
            if any(not dep.startswith(_BODY) and (not (c := graph.get_claim(dep)) or c.is_stale)
                   for dep in pins):
                deferred.append(key)
                continue
            slab.derive_claim(key, text, depends_on=pins)
        report = _report(slab, changed)
        report["symbols"] = len(symbols)
        report["tests"] = sum(key.startswith(_TEST) for key in symbols)
        if unparsed:
            report["unparsed"] = sorted(unparsed)
        if deferred:
            report["deferred"] = sorted(deferred)
        return report


def autograph_sync(slab: ECS, repo_root: str | os.PathLike = ".", *, rebuild: bool = False) -> dict:
    """Scan source declarations and link their calls to tests and static claims."""
    return sync(slab, scan(repo_root, store_path=slab.store_path), rebuild=rebuild,
                extensions=(".py", ".go", *JS_EXTENSIONS))


def derive_auto_claim(slab: ECS, id: str, claim: str, *, confidence: float = 1.0):
    """Pin an agent conclusion to named declarations in the current graph.

    Backtick names take precedence over ordinary words. Qualify a duplicate
    name as path#name. Ambiguous, unknown or stale evidence is rejected.
    """
    if not isinstance(id, str) or id.startswith("auto:") or not isinstance(claim, str):
        raise ValueError("expected a non-reserved claim ID and claim text")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence must be within [0, 1]")
    with slab.transaction():
        aliases = {}
        for node in slab.graph.claims():
            if not node.id.startswith((_SYMBOL, _TEST)):
                continue
            key = _key(node.id)
            fact = slab.graph.get_fact(_BODY + key)
            kind = "test" if node.id.startswith(_TEST) else "symbol"
            if not fact or not fact.full_content.startswith(kind + " "):
                continue
            name = unquote(key.partition("#")[2])
            for alias in (node.id, key, unquote(key), name):
                aliases.setdefault(alias, set()).add(node.id)
        mentions = claim.split("`")
        if len(mentions) % 2 == 0:
            raise ValueError("unmatched backtick")
        explicit = mentions[1::2]
        words = explicit or re.findall(r"[\w$]+(?:\.[\w$]+)*", claim)
        pins = set()
        for word in words:
            matches = aliases.get(word, ())
            if len(matches) > 1:
                raise ValueError(f"ambiguous source name {word!r}, qualify as path#name")
            if explicit and not matches:
                raise ValueError(f"unknown source name {word!r}")
            pins.update(matches)
        if not pins:
            raise ValueError("claim must name a harvested symbol or test")
        requires = tuple((pin, slab.graph.current_revision(pin)) for pin in sorted(pins))
        old = slab.graph.get_claim(id)
        rev, extra = slab._annotations.get(id, (None, {}))
        if (old and old.claim == claim and old.requires == requires and slab.graph.is_claim_fresh(old)
                and (extra.get("confidence", 1.0) if rev == old.rev else 1.0) == float(confidence)):
            return old
        return slab.derive_claim(id, claim, depends_on=requires, confidence=confidence)
