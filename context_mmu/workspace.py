"""Refresh a bounded source index in one operator-chosen POSIX directory."""

import os
from pathlib import Path
import stat
import subprocess
import threading
import unicodedata

from .auto_mipmap import _IGNORED, compile_units, parse_unit
from .linker import LANG
from .query import Queries

MAX_FILE = 512 * 1024
MAX_TOTAL = 8 * 1024 * 1024
MAX_FILES = 2_000
MAX_SYMBOLS = 10_000
MAX_PATTERN_BYTES = 256 * 1024


def _path_key(path):
    return unicodedata.normalize("NFC", str(path)).casefold()


class _GitFiles:
    """Use index spellings for lookup but the actual directory entry for receipts."""

    def __init__(self, root, paths):
        self.root = root
        self.folders = set()
        self.spellings = {}
        for name in paths:
            path = Path(name)
            if path.name.casefold() != "go.mod" and path.suffix.casefold() not in LANG:
                continue
            self.spellings.setdefault(_path_key(name), set()).add(name)
            self.folders.update(_path_key(parent) for parent in path.parents)

    def includes(self, path):
        names = self.spellings.get(_path_key(path), ())
        if path in names:
            return True
        # On a case-insensitive volume Git can retain the indexed spelling
        # across an unstaged rename. Never trust a folded match by itself.
        for name in names:
            cached = self.root / name
            if not cached.is_symlink() and cached.is_file() and cached.samefile(self.root / path):
                return True
        return False


def _visible_paths(root):
    if not any((d / ".git").exists() for d in (root, *root.parents)):
        return None
    # Only use Git for listing. Never read a path supplied by Git directly.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    result = subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", str(root),
         "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "."],
        stdin=subprocess.DEVNULL, capture_output=True, check=True, env=env, timeout=10,
    )
    return _GitFiles(root, (os.fsdecode(p) for p in result.stdout.split(b"\0") if p))


def _raise_walk_error(error):
    raise error


def _read_file(folder, name, path):
    info = os.stat(name, dir_fd=folder, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        return None
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=folder), "rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError("source changed while opening files, retry")
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError(f"source exceeds {MAX_FILE} bytes, use a smaller root: {path}")
    return data


def _snapshot(fd, visible):
    files = {}
    total = 0
    walk = os.fwalk(".", dir_fd=fd, onerror=_raise_walk_error, follow_symlinks=False)
    for folder, dirs, names, parent in walk:
        if folder != "." and (".git" in dirs or ".git" in names):
            # Nested checkouts have independent scopes and ignore rules.
            # The operator can select such a directory as a separate root.
            dirs.clear()
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _IGNORED
                         and (visible is None or _path_key(Path(folder) / d) in visible.folders))
        for name in sorted(names):
            if name.startswith(".") or (name != "go.mod" and Path(name).suffix not in LANG):
                continue
            path = (Path(folder) / name).as_posix()
            if visible is not None and not visible.includes(path):
                continue
            data = _read_file(parent, name, path)
            if data is None:
                continue
            total += len(data)
            if len(files) >= MAX_FILES or total > MAX_TOTAL:
                raise ValueError("scope exceeds 2,000 files or 8 MiB, use a smaller root")
            files[path] = data
    return files


class Workspace:
    """Publish complete snapshots only. Never reuse stale results after a failed edit."""

    def __init__(self, root, tokenizer, encoding="byte"):
        if not hasattr(os, "fwalk") or not hasattr(os, "O_NOFOLLOW"):
            raise RuntimeError("the MCP server requires POSIX directory descriptors")
        self.root = Path(root).resolve(strict=True)
        self._identity = self.root.stat()
        if not stat.S_ISDIR(self._identity.st_mode):
            raise ValueError("expected a source directory")
        self._files = None
        self._units = {}
        self._queries = None
        self._lock = threading.Lock()
        self.tokenizer = tokenizer
        self.encoding = encoding
        self.revision = 0

    def _refresh(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not os.path.samestat(self._identity, os.fstat(fd)):
                raise ValueError("source root changed, restart with the desired directory")
            files = _snapshot(fd, _visible_paths(self.root))
        finally:
            os.close(fd)
        if files == self._files:
            return self._queries
        units, manifests = {}, {}
        count = 0
        for path, data in sorted(files.items()):
            if Path(path).name == "go.mod":
                manifests[path] = data.decode("utf-8")
                continue
            if self._files is not None and self._files.get(path) == data:
                units[path] = self._units[path]
            else:
                units[path] = parse_unit(path, data.decode("utf-8"))
            count += len(units[path].symbols)
            if count > MAX_SYMBOLS:
                raise ValueError("scope exceeds 10,000 declarations, use a smaller root")
        index = compile_units(units, self.tokenizer, manifests=manifests)
        if sum(len(p.pattern.encode("utf-8")) for p in index.patterns) > MAX_PATTERN_BYTES:
            raise ValueError("trigger dictionary exceeds 256 KiB, use a smaller root")
        queries = Queries(index, self.tokenizer, self.encoding)
        self._files, self._units, self._queries = files, units, queries
        self.revision += 1
        return queries

    def select(self, query, budget):
        # A cancelled MCP request may still be finishing its read in a worker.
        with self._lock:
            queries = self._refresh()
            receipt, prompt = queries.select(query, budget)
            receipt.update(revision=self.revision, backend=queries.engine.backend)
            return receipt, prompt
