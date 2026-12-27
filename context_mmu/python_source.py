"""Extract source slices without importing, evaluating or running the project."""
import ast
from io import StringIO
import re
import tokenize

from .structural import SourceUnit, Symbol


_ERROR = re.compile(r"\b(?:ERR(?:OR)?_[A-Z0-9_]+|E[0-9]{3,6}|HTTP_[0-9]{3})\b")
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _name(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        root = _name(expr.value)
        return f"{root}.{expr.attr}" if root else ""
    return ""


def _headers(text):
    """End column of a declaration's colon outside type and argument lists."""
    result = {}
    start = None
    depth = 0
    for tok in tokenize.generate_tokens(StringIO(text, newline="").readline):
        if tok.type == tokenize.NAME and tok.string in {"class", "def"}:
            start = tok.start[0]
            depth = 0
        if start is None or tok.type != tokenize.OP:
            continue
        if tok.string == ":" and depth == 0:
            result[start] = tok.end
            start = None
        if tok.string in "([{":
            depth += 1
        if tok.string in ")]}":
            depth -= 1
    return result


def _members(node):
    """Walk the current declaration without duplicating method implementations."""
    stack = list(reversed(list(ast.iter_child_nodes(node))))
    while stack:
        child = stack.pop()
        if isinstance(child, _DEFS) and isinstance(node, ast.ClassDef):
            continue
        yield child
        stack.extend(reversed(list(ast.iter_child_nodes(child))))


def _bindings(body):
    bindings = {}
    for item in body:
        if isinstance(item, ast.Import):
            for part in item.names:
                local = part.asname or part.name.split(".")[0]
                bindings[local] = (part.name if part.asname else local, "")
        if isinstance(item, ast.ImportFrom):
            module = "." * item.level + (item.module or "")
            for part in item.names:
                bindings[part.asname or part.name] = (module, part.name)
    return bindings


def _annotation(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if re.fullmatch(r"[\w.]+", node.value) else ""
    return _name(node)


def _parameters(item):
    if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    params = item.args
    return {p.arg: _annotation(p.annotation) for p in (*params.posonlyargs, *params.args, *params.kwonlyargs)
            if _annotation(p.annotation)}


def _fields(item):
    """Track typed class attributes and straightforward constructor assignments."""
    known = {}
    for stmt in item.body:
        if isinstance(stmt, ast.AnnAssign):
            known["self." + _name(stmt.target)] = _annotation(stmt.annotation)
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            args = _parameters(stmt)
            for assignment in ast.walk(stmt):
                if isinstance(assignment, ast.AnnAssign):
                    known[_name(assignment.target)] = _annotation(assignment.annotation)
                if isinstance(assignment, ast.Assign):
                    value = assignment.value
                    if isinstance(value, ast.IfExp):
                        value = value.orelse
                    kind = args.get(_name(value), "")
                    if isinstance(value, ast.Call):
                        kind = _name(value.func)
                    for target in assignment.targets:
                        known[_name(target)] = kind
    return {k: v for k, v in known.items() if k.startswith("self.") and v}


def _refs(nodes, owner, types=None):
    refs = set()
    for node in nodes:
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            name = _name(node)
            if types and "." in name:
                head, _, method = name.rpartition(".")
                if head in types:
                    refs.add(types[head] + "." + method)
                    refs.add(types[head])
            if owner and name.startswith(("self.", "cls.")):
                name = owner + "." + name.split(".", 1)[1]
            if name and name not in ("self", "cls"):
                refs.add(name)
        for attr in ("annotation", "returns"):
            annotation = getattr(node, attr, None)
            if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                refs.update(re.findall(r"\b[A-Za-z_]\w*(?:\.\w+)*", annotation.value))
    return tuple(sorted(refs))


def _facts(item, nodes, segment):
    facts = []
    errors = set()
    if ast.get_docstring(item, clean=False) is not None:
        facts.append(segment(item.body[0]))
    for node in nodes:
        if isinstance(node, ast.If) and any(isinstance(stmt, ast.Raise) for stmt in node.body):
            facts.append("if " + segment(node.test) + ":")
        if isinstance(node, (ast.Assert, ast.Raise)):
            facts.append(segment(node))
            for arg in ast.walk(node):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    literal = arg.value.strip()
                    if 3 <= len(literal) <= 160 and "\n" not in literal:
                        errors.add(literal)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            errors.update(_ERROR.findall(node.value))
    return tuple(dict.fromkeys(facts)), tuple(sorted(errors))


def parse_python(path: str, text: str) -> SourceUnit:
    tree = ast.parse(text, filename=path)
    # Match Python's physical lines. splitlines would also split on form
    # feeds and Unicode separators inside comments and string literals.
    lines = StringIO(text, newline="").readlines()
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def offset(line, byte_column):
        # AST columns count UTF-8 bytes. tokenize columns count characters.
        return offsets[line-1] + len(lines[line-1].encode("utf-8")[:byte_column].decode("utf-8"))

    def segment(node):
        return text[offset(node.lineno, node.col_offset):offset(node.end_lineno, node.end_col_offset)]

    headers = _headers(text)
    symbols = []

    def extract(item, owner="", fields=None):
        name = f"{owner}.{item.name}" if owner else item.name
        first = min([item.lineno, *(d.lineno for d in item.decorator_list)])
        begin = offsets[first-1]
        end_line, end_column = headers[item.lineno]
        signature = text[begin:offsets[end_line-1]+end_column]
        full = text[begin:offset(item.end_lineno, item.end_col_offset)]
        if isinstance(item, ast.ClassDef):
            declarations = [segment(stmt) for stmt in item.body if isinstance(stmt, ast.AnnAssign)]
            signature += "".join("\n    " + field for field in declarations)
        nodes = list(_members(item))
        facts, errors = _facts(item, nodes, segment)
        refs = _refs([item, *nodes], owner, {**(fields or {}), **_parameters(item)})
        symbols.append(Symbol(name, first, signature, full, facts, errors, refs))
        if isinstance(item, ast.ClassDef):
            known = _fields(item)
            for child in item.body:
                if isinstance(child, _DEFS):
                    extract(child, name, known)

    for item in tree.body:
        if isinstance(item, _DEFS):
            extract(item)
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            target = item.target if isinstance(item, ast.AnnAssign) else item.targets[0]
            if isinstance(target, ast.Name) and (target.id.isupper() or target.id[:1].isupper()):
                source = segment(item)
                header = segment(target)
                if isinstance(item, ast.AnnAssign):
                    header += ": " + segment(item.annotation)
                symbols.append(Symbol(target.id, item.lineno, header, source, (),
                                      tuple(sorted(set(_ERROR.findall(source)))), _refs([item, *_members(item)], "")))
    return SourceUnit(tuple(symbols), _bindings(tree.body))


def parse_document(path: str, text: str) -> SourceUnit:
    """ATX sections, with literal fenced code excluded from heading detection."""
    lines = text.splitlines(keepends=True)
    headings = []
    fence = None
    for i, line in enumerate(lines):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            mark = marker.group(1)
            if fence is None:
                fence = mark
            elif mark.startswith(fence):
                fence = None
            continue
        heading = re.match(r"^ {0,3}#{1,6}\s+(.+)", line) if fence is None else None
        if heading:
            headings.append((i, heading.group(1).strip()))
    if text.strip() and (not headings or headings[0][0] != 0):
        headings.insert(0, (0, path))
    symbols = []
    for j, (start, name) in enumerate(headings):
        stop = headings[j+1][0] if j+1 < len(headings) else len(lines)
        full = "".join(lines[start:stop])
        header = lines[start].rstrip() or name
        body = "".join(lines[start+1:stop]).strip()
        facts = [body.split("\n\n", 1)[0]] if body else []
        facts.extend(line.strip() for line in body.splitlines() if re.search(r"\b(must|requires?|assert)\b", line, re.I))
        refs = re.findall(r"`([A-Za-z_][\w.]*)`", body)
        symbols.append(Symbol(name, start+1, header, full, tuple(dict.fromkeys(facts)),
                              tuple(sorted(set(_ERROR.findall(body)))), tuple(sorted(set(refs)))))
    return SourceUnit(tuple(symbols), {})
