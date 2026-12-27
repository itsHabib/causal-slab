"""Turn local source snapshots and explicit test receipts into ECS observations.

Use a separate slab per repository. The bridge owns the repo:file:,
repo:symbol: and test: ID prefixes. Paths and symbol names are visible
in IDs. Source bytes are hashed locally. Supply only shareable traces because
an explicit falsification retains its trace verbatim in the rejected hypothesis.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
import ast
import errno
import hashlib
import os
from pathlib import Path
import stat
import subprocess
from urllib.parse import quote

from .compute import stale_waves
from .sdk import ECS

_FILE = "repo:file:"
_SYMBOL = "repo:symbol:"
_DELETED = "deleted"
_SIDECARS = ("-wal", "-shm", "-journal")
_IGNORED = {".git", ".ds_store", "__pycache__", ".tmp", "tmp", "temp"}
_SUFFIXES = ("~", ".tmp", ".temp", ".swp", ".swo", ".pyc", ".db", ".sqlite", ".sqlite3")

Source = str | bytes
Symbols = Mapping[str, Mapping[str, Source]]


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip() or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError("expected a non-empty name without control characters")
    name.encode("utf-8")


def _check_id(name: str) -> None:
    _check_name(name)
    if "@r" in name or any(c in name for c in ",[]|"):
        raise ValueError("reserved character in node ID")


def _include(path: str, root: Path, store: str | None) -> bool:
    _check_name(path)
    parts = path.lower().split("/")
    if "\\" in path or ":" in path or any(p in ("", ".", "..") for p in parts):
        raise ValueError("expected a relative slash-separated file path")
    if any(p in _IGNORED or p.startswith("._") for p in parts):
        return False
    base = parts[-1]
    for suffix in _SIDECARS:
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    if base.endswith(_SUFFIXES):
        return False
    if store:
        target = os.path.normcase(os.path.abspath(store))
        candidate = os.path.normcase(str(root / path))
        if candidate == target or any(candidate == target + suffix for suffix in _SIDECARS):
            return False
    return True


def _digest(source: Source) -> str:
    if isinstance(source, str):
        source = source.encode("utf-8")
    if not isinstance(source, bytes):
        raise ValueError("expected UTF-8 text or bytes")
    return "sha256:" + hashlib.sha256(source).hexdigest()


def _report(mem: ECS, changed: list[list]) -> dict:
    return {
        "changed": sorted(changed),
        "stale_cone": [name for wave in stale_waves(mem.graph) for name in sorted(wave)],
    }


_MAX_SOURCE = 1 << 20


def _python_digests(raw: bytes) -> dict[str, str]:
    """Fingerprint declared source spans, including decorators, without importing the module."""
    text = raw.decode("utf-8-sig")
    tree = ast.parse(text)
    lines = text.encode("utf-8").splitlines(keepends=True)
    result = {}

    def visit(body, prefix=""):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            name = prefix + node.name
            if name in result:
                raise ValueError("Ambiguous definition")
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            end = node.end_lineno - 1
            result[name] = _digest(b"".join(lines[first:end]) + lines[end][:node.end_col_offset])
            if isinstance(node, ast.ClassDef):
                visit(node.body, name + ".")

    visit(tree.body)
    return result


class _Symbols:
    """Keep only digests once each tracked file has been read."""
    def __init__(self, symbols: Symbols | None, auto: bool):
        if symbols is not None and not isinstance(symbols, Mapping):
            raise ValueError("symbols must be a file-to-symbol map")
        if type(auto) is not bool:
            raise ValueError("auto_symbols must be boolean")
        self.auto = auto
        self.digests = {}
        self.unparsed = []
        for path, members in (symbols or {}).items():
            if not isinstance(members, Mapping):
                raise ValueError("symbols require a live file in the same scan")
            self.digests[path] = {}
            for name, source in members.items():
                _check_name(name)
                self.digests[path][name] = _digest(source)

    def wants(self, path: str) -> bool:
        return self.auto and path.endswith(".py") and path not in self.digests

    def collect(self, path: str, source: Source):
        data = source.encode("utf-8") if isinstance(source, str) else source
        try:
            if len(data) > _MAX_SOURCE:
                raise ValueError("Source too large")
            self.digests[path] = _python_digests(data)
        except (SyntaxError, ValueError, RecursionError):
            # A temporarily broken edit must still invalidate previous symbol pins.
            self.digests[path] = {}
            self.unparsed.append(path)


def _selected(path: str, roots: tuple[str, ...] | None) -> bool:
    return roots is None or any(path == base or path.startswith(base + "/") for base in roots)


def _apply(mem: ECS, files: dict[str, str], snapshot: bool, symbols: _Symbols,
           roots: tuple[str, ...] | None = None) -> dict:
    # Match stored IDs in their escaped form, including paths no longer in Git.
    keys = None if roots is None else tuple(quote(base) for base in roots)
    """Reconcile against graph facts so a fresh process can resume a scan."""
    updates = {_FILE + quote(path): value for path, value in files.items()}
    refresh = set()
    for path, members in symbols.digests.items():
        if files.get(path, _DELETED) == _DELETED:
            raise ValueError("symbols require a live file in the same scan")
        key = quote(path)
        refresh.add(key)
        for name, digest in members.items():
            updates[_SYMBOL + key + "#" + quote(name)] = digest

    with mem.transaction():
        previous = {f.id: f.full_content for f in mem.graph.facts() if f.id.startswith((_FILE, _SYMBOL))}
        for key, value in previous.items():
            if key.startswith(_FILE):
                if snapshot and _selected(key[len(_FILE):], keys):
                    updates.setdefault(key, _DELETED)
                if key in updates and updates[key] != value:
                    refresh.add(key[len(_FILE):])
        # Symbols are independent roots. If a changed file has no new
        # symbol inventory, its old symbols can no longer be trusted.
        for key in previous:
            if key.startswith(_SYMBOL) and key[len(_SYMBOL):].partition("#")[0] in refresh:
                updates.setdefault(key, _DELETED)
        changed = []
        for key, value in sorted(updates.items()):
            if previous.get(key, _DELETED) != value:
                changed.append([key, mem.observe_fact(key, value).rev])
        report = _report(mem, changed)
        if symbols.unparsed:
            report["unparsed"] = sorted(symbols.unparsed)
        return report


def sync_files(
    mem: ECS,
    files: Mapping[str, Source | None],
    *,
    snapshot: bool = False,
    symbols: Symbols | None = None,
    auto_symbols: bool = False,
) -> dict:
    """Sync a partial file map. None deletes a path, empty bytes are a live file.

    With snapshot=True, omitted paths are removed too. Each supplied symbol
    map is the complete inventory for that file. Unchanged symbols retain
    their own revisions even when other parts of the same file change.
    auto_symbols hashes Python functions, classes and methods unless the path
    has explicit symbols. Check unparsed for syntax errors and size limits.
    """
    if not isinstance(files, Mapping) or type(snapshot) is not bool:
        raise ValueError("expected a file map and boolean snapshot flag")
    root = Path.cwd()
    store = mem.store_path
    digests = {
        path: _DELETED if value is None else _digest(value)
        for path, value in files.items() if _include(path, root, store)
    }
    inventory = _Symbols(symbols, auto_symbols)
    for path in digests:
        if files[path] is not None and inventory.wants(path):
            inventory.collect(path, files[path])
    return _apply(mem, digests, snapshot, inventory)


def _working_digest(root: Path, path: str, inventory: _Symbols) -> str | None:
    """Read only regular files with no link in any relative component."""
    parts = path.split("/")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        with ExitStack() as handles:
            directory = None
            if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"):
                # Anchor every lookup to the previously opened directory so
                # a concurrent rename cannot redirect a later lookup.
                flags |= os.O_NOFOLLOW
                for part in [root, *parts[:-1]]:
                    directory = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
                    handles.callback(os.close, directory)
                target = parts[-1]
                info = os.stat(target, dir_fd=directory, follow_symlinks=False)
            else:
                target = root
                for part in parts:
                    target /= part
                    info = target.lstat()
                    if stat.S_ISLNK(info.st_mode):
                        return None
            if not stat.S_ISREG(info.st_mode):
                return None
            with os.fdopen(os.open(target, flags, dir_fd=directory), "rb") as source:
                if not os.path.samestat(info, os.fstat(source.fileno())):
                    raise ValueError("tracked file changed while opening")
                digest = hashlib.sha256()
                if inventory.wants(path):
                    data = source.read(_MAX_SOURCE + 1)
                    inventory.collect(path, data)
                    digest.update(data)
                for chunk in iter(lambda: source.read(128 * 1024), b""):
                    digest.update(chunk)
                return "sha256:" + digest.hexdigest()
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return None
        raise


def sync_repo(mem: ECS, root: str | os.PathLike = ".", *, symbols: Symbols | None = None,
              auto_symbols: bool = False, paths: list[str] | tuple[str, ...] | None = None) -> dict:
    """Scan tracked working bytes under literal files or directories, including unstaged edits.

    With paths=None the snapshot covers the whole checkout. Otherwise missing
    files are treated as deleted only inside the selected paths.
    """
    root = Path(os.path.abspath(root))
    if root.is_symlink() or (root / ".git").is_symlink() or not (root / ".git").exists():
        raise ValueError("expected a Git working tree root")
    roots = None
    if paths is not None:
        if not isinstance(paths, (list, tuple)) or not paths or not all(isinstance(p, str) for p in paths):
            raise ValueError("paths must be a non-empty list of relative files or directories")
        roots = tuple(p.removesuffix("/") for p in paths)
        for path in roots:
            if not _include(path, root, mem.store_path):
                raise ValueError("cannot select an excluded path")
    index = subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "ls-files", "--stage", "-z"],
        cwd=root, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        check=True, capture_output=True,
    ).stdout
    files = {}
    inventory = _Symbols(symbols, auto_symbols)
    store = mem.store_path
    for item in index.split(b"\0"):
        if not item.startswith((b"100644 ", b"100755 ")):
            continue
        path = item.split(b"\t", 1)[1].decode("utf-8")
        if path not in files and _selected(path, roots) and _include(path, root, store):
            digest = _working_digest(root, path, inventory)
            if digest is not None:
                files[path] = digest
    return _apply(mem, files, True, inventory, roots)


def record_test(
    mem: ECS,
    name: str,
    *,
    passed: bool,
    trace: str = "",
    hypothesis_id: str = "",
    description: str = "",
    invariants: Mapping[str, str] | None = None,
) -> dict:
    """Record an existing result without executing a test or inferring a cause.

    Failed tests require a trace. Supply hypothesis_id only if this result
    actually disproves that hypothesis. A later pass revises the test fact
    but leaves the historical falsification intact. Explicit invariants are
    pinned independently of the test outcome.
    """
    _check_name(name)
    fact_id = "test:" + quote(name)
    if type(passed) is not bool or not isinstance(trace, str) or (not passed and not trace.strip()):
        raise ValueError("expected a boolean passed flag and a trace for failures")
    if not isinstance(description, str) or any(c in description for c in ("\r", "\n", " | trace=")):
        raise ValueError("expected a single-line hypothesis description")
    trace.encode("utf-8")
    description.encode("utf-8")
    if hypothesis_id != "":
        _check_id(hypothesis_id)
        if hypothesis_id == fact_id:
            raise ValueError("test and hypothesis IDs must differ")
    elif description:
        raise ValueError("a description requires an explicit hypothesis_id")
    if invariants is not None and not isinstance(invariants, Mapping):
        raise ValueError("invariants must map IDs to predicates")
    for key, predicate in (invariants or {}).items():
        _check_id(key)
        if key in (fact_id, hypothesis_id) or not isinstance(predicate, str) or not predicate.strip():
            raise ValueError("expected a distinct invariant ID and a non-empty predicate")

    with mem.transaction():
        changed = []
        for key, predicate in sorted((invariants or {}).items()):
            old = mem.graph.get_invariant(key)
            if old is None or old.predicate_desc != predicate:
                changed.append([key, mem.pin_invariant(key, predicate).rev])
        fact = mem.observe_fact(fact_id, "passed" if passed else "failed " + _digest(trace))
        if fact.changed:
            changed.append([fact_id, fact.rev])
        if not passed and hypothesis_id:
            old = mem.graph.get_hypothesis(hypothesis_id)
            evidence = ((fact_id, fact.rev),)
            if (old is None or old.falsifying_trace != trace or old.evidence_refs != evidence
                    or (description and old.description != description)):
                ruled = mem.rule_out(hypothesis_id, description, falsifying_trace=trace, evidence=evidence)
                changed.append([hypothesis_id, ruled.rev])
        return _report(mem, changed)
