"""Resolve project-local references, then condense recursive declarations."""
from collections import defaultdict
from pathlib import PurePosixPath
import posixpath
import re

from .structural import SourceUnit

DOCS = {".md", ".mdx", ".txt"}
LANG = {".py": "python", ".ts": "typescript", ".tsx": "typescript",
        ".go": "go", ".rs": "rust", **{ext: "docs" for ext in DOCS}}


def _module_keys(path):
    file = PurePosixPath(path)
    if file.suffix == ".go":
        yield str(file.parent)
        return
    yield str(file.with_suffix(""))
    entrypoints = {".py": {"__init__"}, ".ts": {"index"}, ".tsx": {"index"}, ".rs": {"mod", "lib"}}
    if file.stem in entrypoints.get(file.suffix, ()):
        yield str(file.parent)


def _module_paths(path, module):
    file = PurePosixPath(path)
    root = str(file.parent)
    if file.suffix == ".py":
        n = len(module) - len(module.lstrip("."))
        suffix = module[n:].replace(".", "/")
        if n:
            return [posixpath.normpath(posixpath.join(root, *[".."]*(n-1), suffix))]
        return [suffix, posixpath.normpath(posixpath.join(root, suffix))]
    if file.suffix == ".rs":
        parts = module.split("::")
        if parts[0] == "crate":
            prefix = root.split("/src/")[0] + "/src" if "/src/" in root else root
            if prefix.startswith("src/"):
                prefix = "src"
            return [posixpath.normpath(posixpath.join(prefix, *parts[1:]))]
        if parts[0] == "self":
            parts = parts[1:]
        parts = [".." if v == "super" else v for v in parts]
        return [posixpath.normpath(posixpath.join(root, *parts))]
    if file.suffix == ".go":
        return [module]
    module = module.removesuffix(".js")
    return [posixpath.normpath(posixpath.join(root, module))] if module.startswith(".") else [module]


def _manifest(root, path, manifests):
    if manifests is not None:
        return manifests.get(path.as_posix())
    location = root / path
    if location.is_symlink() or not location.is_file():
        return None
    return location.read_text(encoding="utf-8")


def _go_modules(root, files, manifests):
    """Map module declarations to project-relative directories, even in nested examples."""
    roots = {}
    for path in files:
        if not path.endswith(".go"):
            continue
        for folder in PurePosixPath(path).parents:
            manifest = folder / "go.mod"
            text = _manifest(root, manifest, manifests)
            if text is None:
                continue
            match = re.search(r'^\s*module\s+"?([^"\s]+)', text, re.M)
            if not match:
                raise ValueError(f"missing Go module path in {manifest}")
            roots[str(folder)] = match[1]
            break
    return roots


class Linker:
    def __init__(self, root, files: dict[str, SourceUnit], *, manifests=None):
        self.files = files
        self.go_roots = _go_modules(root, files, manifests)
        self.nodes = {}
        self.by_file = defaultdict(list)
        self.by_name = defaultdict(list)
        self.modules = defaultdict(list)
        for path, unit in sorted(files.items()):
            lang = LANG[PurePosixPath(path).suffix]
            for key in _module_keys(path):
                self.modules[lang, key].append(path)
            for symbol in unit.symbols:
                ident = f"{path}::{symbol.name}"
                if ident in self.nodes:
                    ident += f"@{symbol.line}"
                if ident in self.nodes:
                    raise ValueError(f"duplicate declaration {ident}")
                self.nodes[ident] = path, symbol
                self.by_file[path, symbol.name].append(ident)
                self.by_name[lang, symbol.name].append(ident)

    def _files_for(self, path, module):
        lang = LANG[PurePosixPath(path).suffix]
        for name in _module_paths(path, module):
            if (lang, name) in self.modules:
                return self.modules[lang, name]
            if lang == "go":
                for folder in PurePosixPath(path).parents:
                    prefix = self.go_roots.get(str(folder))
                    if prefix and (name == prefix or name.startswith(prefix+"/")):
                        package = str(folder / name[len(prefix):].lstrip("/"))
                        return self.modules.get((lang, package), [])
        return []

    def _resolve(self, path, ref, seen):
        if (path, ref) in seen:
            return []
        seen.add((path, ref))
        lang = LANG[PurePosixPath(path).suffix]
        if self.by_file.get((path, ref)):
            return self.by_file[path, ref]
        first, _, rest = ref.partition(".")
        binding = self.files[path].imports.get(first)
        if binding:
            module, original = binding
            target = ".".join(filter(None, (original, rest)))
            hits = []
            for other in self._files_for(path, module):
                if original == "default" and not rest:
                    hits.extend(k for k, (p, s) in self.nodes.items()
                                if p == other and "export default" in s.full[:120])
                if target:
                    hits.extend(self._resolve(other, target, seen))
            if hits:
                return hits
            if lang == "rust" and module.startswith(("crate", "super")):
                return self._unique(lang, target)
            return []
        if lang == "go":
            files = self.modules[lang, str(PurePosixPath(path).parent)]
            return [k for f in files for k in self.by_file.get((f, ref), [])]
        if lang == "rust" and "." in ref:
            module, symbol = ref.rsplit(".", 1)
            files = self._files_for(path, module.replace(".", "::"))
            return [k for f in files for k in self.by_file.get((f, symbol), [])]
        if lang == "docs":
            hits = [k for (kind, name), keys in self.by_name.items()
                    if kind != "docs" and name == ref for k in keys]
            return hits if len(hits) == 1 else []
        return []

    def _unique(self, lang, name):
        hits = self.by_name.get((lang, name), [])
        return hits if len(hits) == 1 else []

    def edges(self):
        result = {}
        for ident, (path, symbol) in self.nodes.items():
            deps = set()
            for ref in symbol.refs:
                deps.update(self._resolve(path, ref, set()))
            deps.discard(ident)
            result[ident] = tuple(sorted(deps))
        return result


def components(edges):
    """Iterative Kosaraju pass. Keep a stable ID and every member of a cycle."""
    reverse = {k: [] for k in edges}
    for key, neighbors in edges.items():
        for dep in neighbors:
            reverse[dep].append(key)
    seen = set()
    order = []
    for root in sorted(edges):
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((child, False) for child in edges[node])
    groups = {}
    while order:
        group = []
        todo = [order.pop()]
        while todo:
            node = todo.pop()
            if node not in seen:
                continue
            seen.remove(node)
            group.append(node)
            todo.extend(reverse[node])
        if group:
            groups[min(group)] = tuple(sorted(group))
    return dict(sorted(groups.items()))
