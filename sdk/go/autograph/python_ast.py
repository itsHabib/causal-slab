"""Source declarations and local import resolution for Autograph.

References are (module specifier, qualified name) pairs. An empty specifier
means a local lookup. Nothing here loads a module from the project.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import cache
import hashlib
import posixpath
from urllib.parse import quote

JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mts", ".mjs", ".cts", ".cjs")
Reference = tuple[str, str]


@dataclass
class Symbol:
    digest: str
    references: set[Reference]
    test: bool = False


@dataclass
class Module:
    symbols: dict[str, Symbol] = field(default_factory=dict)
    imports: dict[str, Reference] = field(default_factory=dict)
    exports: dict[str, Reference] = field(default_factory=dict)
    receivers: dict[str, str] = field(default_factory=dict)
    stars: list[str] = field(default_factory=list)

    def declare(self, name: str, body: bytes, refs: set[Reference], *, test: bool = False):
        if not name or name in self.symbols:
            raise ValueError("empty or ambiguous declaration")
        self.symbols[name] = Symbol("sha256:" + hashlib.sha256(body).hexdigest(), refs, test)


def substitute(name: str, bindings: dict[str, Reference]) -> Reference | None:
    """Apply a lexical binding, preserving a method or namespace suffix."""
    first, _, tail = name.partition(".")
    if first not in bindings:
        return None
    source, target = bindings[first]
    if target == "*":  # CommonJS require() can bind a function or a namespace.
        return source, tail or "default"
    return source, ".".join(filter(None, (target, tail)))


def _python_imports(node: ast.Import | ast.ImportFrom):
    for alias in node.names:
        if isinstance(node, ast.ImportFrom):
            yield alias.asname or alias.name, ("." * node.level + (node.module or ""), alias.name)
        else:
            first = alias.name.partition(".")[0]
            yield alias.asname or first, (alias.name if alias.asname else first, "")


def _qualified(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _qualified(node.value)
        if base:
            return base + "." + node.attr
    if isinstance(node, ast.Call):
        return _qualified(node.func)
    return ""


def _function_refs(node, owner=""):
    args = node.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    params.extend(p for p in (args.vararg, args.kwarg) if p)
    # Defaults and decorators are evaluated outside the parameter scope.
    outer = [*getattr(node, "decorator_list", ()), *args.defaults, *(d for d in args.kw_defaults if d)]
    body = [node.body] if isinstance(node, ast.Lambda) else node.body
    return _python_refs(outer, owner) | _python_refs([*params, *body], owner)


def _python_refs(nodes: list[ast.AST], owner: str = "") -> set[Reference]:
    """Track direct references and simple local receiver bindings.

    Local names shadow module imports. A call on a receiver constructed in
    the same scope can be linked without guessing from method names alone.
    """
    local, bound, names, refs = {}, set(), set(), set()
    pending = list(nodes)
    while pending:
        part = pending.pop()
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not isinstance(part, ast.Lambda):
                bound.add(part.name)
            refs.update(_function_refs(part, owner))
            continue
        if isinstance(part, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Only the first iterable is evaluated outside the comprehension.
            pending.append(part.generators[0].iter)
            inner = [part.key, part.value] if isinstance(part, ast.DictComp) else [part.elt]
            inner.extend([part.generators[0].target, *part.generators[0].ifs, *part.generators[1:]])
            refs.update(_python_refs(inner, owner))
            continue
        pending.extend(ast.iter_child_nodes(part))
        if isinstance(part, ast.arg):
            bound.add(part.arg)
            if part.annotation and (annotation := _qualified(part.annotation)):
                local[part.arg] = ("", annotation)
        elif isinstance(part, (ast.Import, ast.ImportFrom)):
            local.update(_python_imports(part))
        elif isinstance(part, (ast.Assign, ast.AnnAssign)):
            targets = part.targets if isinstance(part, ast.Assign) else [part.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name) and part.value:
                name = _qualified(part.value)
                if name:
                    local[targets[0].id] = ("", name)
        elif isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
            bound.add(part.id)
        elif isinstance(part, (ast.Name, ast.Attribute)) and isinstance(part.ctx, ast.Load):
            if name := _qualified(part):
                names.add(name)
    names.update(name for module, name in refs if not module)
    refs = {(module, name) for module, name in refs if module}
    if owner:
        local.update(self=("", owner), cls=("", owner))
    for name in names:
        first = name.partition(".")[0]
        if "." not in name and (first in bound or first in ("self", "cls")):
            continue
        if ref := substitute(name, local):
            module, member = ref
            # Resolve "instance = ImportedType()" after a function-local import.
            if not module:
                ref = substitute(member, local) or ref
            refs.add(ref)
        elif first not in bound:
            refs.add(("", name))
    return refs


def parse_python(raw: bytes) -> Module:
    """Hash exact declaration spans, including decorators and UTF-8 columns."""
    source = raw.decode("utf-8-sig").encode("utf-8")
    tree = ast.parse(source.decode("utf-8"))
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    result = Module()

    def span(node):
        decorators = getattr(node, "decorator_list", ())
        first = decorators[0].lineno if decorators else node.lineno
        return (offsets[first - 1] + node.col_offset, offsets[node.end_lineno - 1] + node.end_col_offset)

    def declare(node, owner=""):
        start, end = span(node)
        prefix = owner + "." if owner else ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            test = (node.name.startswith("test_") or node.name == "test"
                    or (node.name.startswith("test") and node.name[4:5].isupper()))
            result.declare(prefix + node.name, source[start:end], _function_refs(node, owner), test=test)
        elif isinstance(node, ast.ClassDef):
            # Exclude methods from the class digest. A change to one method
            # must not invalidate every other user of the same class.
            name = prefix + node.name
            # Use only the header and non-method statements. Gaps left by
            # removing a sibling method are not part of the class contract.
            parts = [source[start:span(node.body[0])[0]].rstrip()]
            expressions = [*node.decorator_list, *node.bases, *node.keywords]
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    declare(child, name)
                else:
                    left, right = span(child)
                    parts.append(source[left:right])
                    expressions.append(child)
            refs = _python_refs(expressions)
            for constructor in (name + ".__new__", name + ".__init__"):
                if constructor in result.symbols:
                    refs.add(("", constructor))
            result.declare(name, b"\x00".join(parts), refs)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                name = targets[0].id
                result.declare(name, source[start:end], _python_refs([node.value]))
                if isinstance(node.value, ast.Call) and (constructor := _qualified(node.value.func)):
                    result.receivers[name] = constructor

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name, target in _python_imports(node):
                if name == "*":
                    result.stars.append(target[0])
                else:
                    result.imports[name] = target
        else:
            declare(node)
    return result


def symbol_id(path: str, name: str, symbol: Symbol) -> str:
    kind = "test" if symbol.test else "symbol"
    return f"auto:{kind}:{quote(path)}#{quote(name)}"


def _python_targets(path: str, module: str, name: str):
    """Resolve package imports, including namespace packages and src layouts."""
    dots = len(module) - len(module.lstrip("."))
    if dots:
        dirs = path.split("/")[:-1]
        if dots > len(dirs) + 1:
            return
        bases = [dirs[:len(dirs) + 1 - dots]]
    else:
        bases = [[], ["src"]]
    tail = module[dots:].split(".") if module[dots:] else []
    members = name.split(".")
    for base in bases:
        for count in reversed(range(len(members))):
            stem = "/".join(base + tail + members[:count])
            attr = ".".join(members[count:])
            yield stem + ".py", attr
            yield posixpath.join(stem, "__init__.py"), attr


def _js_targets(path: str, module: str, name: str):
    if not module.startswith(("./", "../")):
        return
    stem = posixpath.normpath(posixpath.join(posixpath.dirname(path), module))
    yield stem, name
    base, ext = posixpath.splitext(stem)
    # TS authors often spell the emitted JS extension in ESM imports.
    equivalents = {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}
    for suffix in equivalents.get(ext, ()):
        yield base + suffix, name
    for prefix in (stem, stem + "/index"):
        for suffix in JS_EXTENSIONS:
            yield prefix + suffix, name


def link(modules: dict[str, Module]) -> dict:
    """Resolve local and exported names. Never guess by global basename."""
    ids = {(path, name): symbol_id(path, name, symbol)
           for path, module in modules.items() for name, symbol in module.symbols.items()}

    # A JS test title is a label, never a local binding. For example,
    # test("add", ...) can exercise an imported function named add.
    lexical = {key: value for key, value in ids.items()
               if key[0].endswith(".py") or not value.startswith("auto:test:")}

    @cache
    def resolve(origin: str, ref: Reference):
        queue = [(origin, *ref, False)]
        seen = set()
        expanded = set()
        while queue:
            key = queue.pop()
            path, spec, name, external = key
            if key in seen or not name:
                continue
            seen.add(key)
            module = modules[path]
            python = path.endswith(".py")
            if spec:
                targets = _python_targets if python else _js_targets
                for other, member in targets(path, spec, name):
                    if other in modules:
                        queue.append((other, "", member, True))
                        break
                continue
            if python or not external:
                if (path, name) in lexical:
                    return lexical[path, name]
                first, _, tail = name.partition(".")
                if tail and first in module.receivers:
                    # An import cycle can grow the member suffix forever,
                    # so full-name equality alone cannot ensure termination.
                    if (path, first) in expanded:
                        continue
                    expanded.add((path, first))
                    name = module.receivers[first] + "." + tail
                    if (path, name) in lexical:
                        return lexical[path, name]
                alias = substitute(name, module.imports)
            else:
                alias = substitute(name, module.exports)
            if alias:
                queue.append((path, *alias, False))
            elif python or (external and name != "default"):
                queue.extend((path, star, name, False) for star in module.stars)
        return None

    symbols = {}
    for (path, name), key in ids.items():
        symbol = modules[path].symbols[name]
        # Swapping two aliases changes behavior even if the sorted set of
        # callees and every byte of the caller stay the same.
        calls, bindings = set(), []
        for ref in symbol.references:
            target = resolve(path, ref)
            if target and target != key:
                calls.add(target)
                bindings.append(quote(ref[0]) + "#" + quote(ref[1]) + "=" + target)
        digest = symbol.digest
        if bindings:
            digest = "sha256:" + hashlib.sha256("\n".join([digest, *sorted(bindings)]).encode()).hexdigest()
        symbols[key] = {"digest": digest, "calls": sorted(calls)}
    return dict(sorted(symbols.items()))


if __name__ == "__main__":
    # The Go adapter supplies bytes over a private pipe. No project modules or
    # path entries are loaded by the isolated interpreter.
    from base64 import b64decode
    import json
    import sys

    parsed, unparsed = {}, []
    for path, data in json.load(sys.stdin.buffer).items():
        try:
            parsed[path] = parse_python(b64decode(data, validate=True))
        except (SyntaxError, ValueError, RecursionError):
            unparsed.append(path)
    json.dump({"symbols": link(parsed), "unparsed": sorted(unparsed)}, sys.stdout)
