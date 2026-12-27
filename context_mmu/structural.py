"""Source declarations and lightweight syntax-tree front ends for Rust, TS/TSX and Go.

Source positions and signatures come from the grammar. References are syntactic
candidates for the repository linker, without evaluating code or running a build.
"""
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import PurePosixPath
import re


@dataclass(frozen=True)
class Symbol:
    name: str
    line: int
    signature: str
    full: str
    facts: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceUnit:
    symbols: tuple[Symbol, ...]
    imports: dict[str, tuple[str, str]]


_GRAMMARS = {
    ".rs": ("tree_sitter_rust", "language"),
    ".go": ("tree_sitter_go", "language"),
    ".ts": ("tree_sitter_typescript", "language_typescript"),
    ".tsx": ("tree_sitter_typescript", "language_tsx"),
}
_COMMENTS = {"comment", "line_comment", "block_comment"}
_STRINGS = {"string_literal", "raw_string_literal", "string", "interpreted_string_literal", "template_string"}
_DECLARATIONS = {
    "function_item", "function_signature_item", "struct_item", "enum_item", "trait_item",
    "type_item", "const_item", "static_item", "union_item",
    "function_declaration", "method_declaration", "type_spec", "type_alias", "var_spec", "const_spec",
    "function_signature", "generator_function_declaration", "class_declaration", "abstract_class_declaration",
    "interface_declaration", "method_definition", "type_alias_declaration", "enum_declaration",
    "variable_declarator", "public_field_definition",
}
_GROUPS = {
    "lexical_declaration", "variable_declaration", "var_declaration", "const_declaration", "type_declaration"
}
_CODES = re.compile(r"\b(?:E\d{3,}|(?:E|ERR|ERROR)_[A-Z0-9_]+|[A-Z][A-Z0-9_]*_ERROR)\b")
_ASSERTS = {
    "assert", "assert_eq", "assert_ne", "debug_assert", "debug_assert_eq", "debug_assert_ne",
    "ensure", "invariant", "require", "requires", "panic", "bail", "unreachable",
    "Err", "ok_or", "ok_or_else", "expect", "errors.New", "fmt.Errorf", "reject",
}


@lru_cache(maxsize=len(_GRAMMARS))
def _language(suffix):
    module, factory = _GRAMMARS[suffix]
    try:
        from tree_sitter import Language
        return Language(getattr(import_module(module), factory)())
    except ImportError as exc:
        raise ImportError(f"parsing {suffix} requires tree-sitter and {module.replace('_', '-')}") from exc


def _text(node):
    return node.text.decode("utf-8") if node is not None else ""


def _walk(root, prune=()):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        if node.type not in prune:
            stack.extend(reversed(node.named_children))


def _rust_imports(node, prefix=""):
    kind = node.type
    if kind == "scoped_use_list":
        path = prefix + _text(node.child_by_field_name("path")) + "::"
        yield from _rust_imports(node.child_by_field_name("list"), path)
        return
    if kind == "use_list":
        for child in node.named_children:
            yield from _rust_imports(child, prefix)
        return
    if kind == "use_wildcard" or kind in _COMMENTS:
        return
    target = node.child_by_field_name("path") if kind == "use_as_clause" else node
    alias = _text(node.child_by_field_name("alias"))
    path = prefix + _text(target)
    if path.endswith("::self"):
        module = path.removesuffix("::self")
        yield (alias or module.split("::")[-1]), (module, "")
        return
    module, _, name = path.rpartition("::")
    if alias != "_":
        yield (alias or name), (module, name)


def _imports(root):
    for statement in root.named_children:
        if statement.type == "use_declaration":
            yield from _rust_imports(statement.child_by_field_name("argument"))
        if statement.type == "import_declaration":
            for spec in (n for n in _walk(statement) if n.type == "import_spec"):
                module = _text(spec.child_by_field_name("path"))[1:-1]
                name = _text(spec.child_by_field_name("name")) or module.split("/")[-1]
                if name not in {"_", "."}:
                    yield name, (module, "")
        if statement.type != "import_statement":
            continue
        module = _text(statement.child_by_field_name("source"))[1:-1]
        for item in _walk(statement):
            if item.type == "import_specifier":
                name = _text(item.child_by_field_name("name"))
                yield _text(item.child_by_field_name("alias")) or name, (module, name)
            if item.type == "namespace_import":
                yield _text(item.named_children[-1]), (module, "")
            if item.type == "identifier" and item.parent.type == "import_clause":
                yield _text(item), (module, "default")


def _docs(node, src):
    """Attach adjacent comments and Rust attributes, excluding module docs."""
    start = node.start_byte
    comments = []
    prev = node.prev_named_sibling
    while prev is not None and prev.type in _COMMENTS | {"attribute_item", "decorator"}:
        if prev.child_by_field_name("inner") or src[prev.end_byte:start].count(b"\n") + int(prev.text.endswith(b"\n")) > 1:
            break
        if prev.type in _COMMENTS:
            if src[src.rfind(b"\n", 0, prev.start_byte)+1:prev.start_byte].strip():
                break
            comments.append(_text(prev).rstrip())
        start = prev.start_byte
        prev = prev.prev_named_sibling
    return start, tuple(reversed(comments))


def _name(node):
    """Read a simple or scoped callee, discarding type arguments but never string contents."""
    if node is None:
        return ""
    kind = node.type
    if kind in {"scoped_identifier", "scoped_type_identifier"}:
        prefix = _name(node.child_by_field_name("path"))
        return ".".join(filter(None, (prefix, _text(node.child_by_field_name("name")))))
    if kind in {"field_expression", "member_expression", "selector_expression", "nested_type_identifier", "qualified_type"}:
        return ".".join(filter(None, (_name(n) for n in node.named_children if n.type not in _COMMENTS)))
    if kind in {"generic_function", "generic_type", "pointer_type", "reference_type", "type_annotation"}:
        base = node.child_by_field_name("function") or node.child_by_field_name("type")
        return _name(base or node.named_children[0])
    if kind.endswith("identifier") or kind in {"this", "self", "crate", "super"}:
        return _text(node)
    return ""


def _declarations(container, owner="", receiver=""):
    for wrapper in container.named_children:
        node = wrapper.child_by_field_name("declaration") if wrapper.type == "export_statement" else wrapper
        if node is None:
            continue
        if node.type == "impl_item":
            base = _name(node.child_by_field_name("type"))
            yield from _declarations(node.child_by_field_name("body"), base, "self")
            continue
        if node.type == "mod_item" and node.child_by_field_name("body"):
            yield from _declarations(node.child_by_field_name("body"), _text(node.child_by_field_name("name")))
            continue
        if node.type in _GROUPS:
            members = [n for n in _walk(node, _DECLARATIONS) if n.type in _DECLARATIONS]
            for member in members:
                yield member, wrapper if len(members) == 1 else member, owner, receiver
            continue
        if node.type not in _DECLARATIONS:
            continue
        if node.type == "method_declaration":
            param = next(n for n in _walk(node.child_by_field_name("receiver")) if n.type == "parameter_declaration")
            yield node, wrapper, _name(param.child_by_field_name("type")), _text(param.child_by_field_name("name"))
            continue
        yield node, wrapper, owner, receiver
        if node.type in {"class_declaration", "abstract_class_declaration", "trait_item"}:
            yield from _declarations(node.child_by_field_name("body"), _text(node.child_by_field_name("name")), "this")


def _signature(node, wrapper, src):
    child = node.child_by_field_name("value")
    body = node.child_by_field_name("body")
    if child and child.type in {"arrow_function", "function_expression"}:
        body = child.child_by_field_name("body")
    elif child and node.type != "type_alias_declaration":
        body = next((c for c in node.children if c.type == "="), None)
    if node.type == "type_spec":
        shape = node.child_by_field_name("type")
        if shape.type in {"struct_type", "interface_type"}:
            body = next((n for n in shape.children if n.type in {"{", "field_declaration_list"}), None)
    if body:
        return src[wrapper.start_byte:body.start_byte].decode().rstrip()
    return _text(wrapper)


def _literal(node):
    value = _text(node)
    if node.type == "template_string" and any(c.type == "template_substitution" for c in node.named_children):
        return ""
    if value.startswith(("r#", 'r"')):
        return value[value.find('"')+1:value.rfind('"')]
    return value[1:-1]


def _contract(node, callee):
    if node.type == "throw_statement":
        return True
    if node.type == "return_statement":
        return any(n.type == "identifier" and re.fullmatch(r"err|Err[A-Z]\w*", _text(n)) for n in _walk(node))
    return callee in _ASSERTS or callee.split(".")[-1] in _ASSERTS or callee.startswith("assert.")


def _guard(node, src):
    parent = node.parent
    while parent and parent.type in {
        "block", "statement_list", "expression_statement", "return_expression", "expression_list", "return_statement"
    }:
        parent = parent.parent
    if parent and parent.type in {"if_expression", "if_statement"}:
        condition = parent.child_by_field_name("condition")
        if condition:
            return src[parent.start_byte:condition.end_byte].decode()
    return ""


def _error_messages(node, callee):
    # For assertions only the first string after the asserted operands is
    # a diagnostic. Values being tested should not route future incidents.
    if "assert" in callee:
        args = next((c for c in node.named_children if c.type in {"arguments", "token_tree", "argument_list"}), None)
        if args is None:
            return
        operand_count = 2 if callee.endswith(("_eq", "_ne")) else 1
        commas = 0
        for token in args.children:
            if token.type == ",":
                commas += 1
            if commas == operand_count and token.type in _STRINGS:
                yield _literal(token)
                return
        return
    for part in _walk(node):
        if part.type in _STRINGS:
            yield _literal(part)
        if part.type == "identifier" and re.fullmatch(r"Err(?!or$)[A-Z]\w*", _text(part)):
            yield _text(part)
        if part.type == "scoped_identifier" and callee == "Err":
            yield _text(part)


def _field_types(declarations):
    """Read declared fields first so methods can precede their owner in source."""
    fields = {}
    for node, _, _, _ in declarations:
        if node.type not in {"struct_item", "type_spec", "class_declaration", "abstract_class_declaration"}:
            continue
        owner = _text(node.child_by_field_name("name"))
        body = node.child_by_field_name("body") or node.child_by_field_name("type")
        if body is None:
            continue
        if body.type == "struct_type":
            body = next(n for n in body.named_children if n.type == "field_declaration_list")
        for field in body.named_children:
            if field.type not in {"field_declaration", "public_field_definition"}:
                continue
            target = _name(field.child_by_field_name("type"))
            if target:
                for identifier in field.children_by_field_name("name"):
                    fields[owner, _text(identifier)] = target
    return fields


def _bound_call(callee, bindings, fields):
    base, *path = callee.split(".")
    target = bindings.get(base, base)
    if not path:
        return target
    for field in path[:-1]:
        target = fields.get((target, field), f"{target}.{field}")
    return f"{target}.{path[-1]}"


def _details(node, owner, receiver, imports, src, fields):
    refs = {owner} if owner else set()
    facts, errors = [], []
    bindings = {receiver: owner, "Self": owner} if receiver else {}
    generic = set()
    prune = {"method_definition", "function_item", "function_signature_item"} - {node.type}
    for n in _walk(node, _COMMENTS | prune):
        kind = n.type
        if kind in {"parameter", "parameter_declaration", "required_parameter", "optional_parameter"}:
            local = _text(n.child_by_field_name("pattern") or n.child_by_field_name("name"))
            target = _name(n.child_by_field_name("type"))
            if local and target:
                bindings[local] = target
        if kind in {"type_parameter", "type_parameter_declaration"}:
            generic.add(_text(n.child_by_field_name("name")))
        if kind in _STRINGS:
            errors.extend(_CODES.findall(_literal(n)))
        if kind == "identifier":
            if _text(n) in imports:
                refs.add(_text(n))
            if _CODES.fullmatch(_text(n)):
                errors.append(_text(n))
        if kind in {"type_identifier", "scoped_type_identifier", "nested_type_identifier", "qualified_type"}:
            if n.parent.type not in {"type_parameter", "scoped_type_identifier", "nested_type_identifier", "qualified_type"}:
                refs.add(_name(n))
        if kind == "extends_clause":
            refs.add(_name(n.child_by_field_name("value")))
        if kind in {"jsx_opening_element", "jsx_self_closing_element"}:
            refs.add(_name(n.child_by_field_name("name")))
        if kind not in {"call_expression", "macro_invocation", "new_expression", "throw_statement", "return_statement"}:
            continue
        callee = _name(n.child_by_field_name("function") or n.child_by_field_name("constructor") or n.child_by_field_name("macro"))
        if callee:
            refs.add(_bound_call(callee, bindings, fields))
        if _contract(n, callee):
            if guard := _guard(n, src):
                facts.append(guard)
            facts.append(_text(n))
            errors.extend(message for message in _error_messages(n, callee) if 0 < len(message) <= 200)
    refs.difference_update(generic | {"", "Self", _text(node.child_by_field_name("name"))})
    return tuple(dict.fromkeys(facts)), tuple(dict.fromkeys(errors)), tuple(sorted(refs))


def parse_source(path: str, text: str) -> SourceUnit:
    """Parse one UTF-8 source without executing it. Syntax errors abort indexing."""
    suffix = PurePosixPath(path).suffix
    if suffix not in _GRAMMARS:
        raise ValueError(f"unsupported language for {path}")
    language = _language(suffix)
    from tree_sitter import Parser

    src = text.encode()
    root = Parser(language).parse(src).root_node
    if root.has_error:
        bad = next(n for n in _walk(root) if n.is_error or n.is_missing)
        row, column = bad.start_point
        raise ValueError(f"{path}:{row+1}:{column+1}: syntax error near {bad.text[:48]!r}")
    imports = dict(_imports(root))
    symbols = []
    declarations = list(_declarations(root))
    fields = _field_types(declarations)
    for node, wrapper, owner, receiver in declarations:
        local = _text(node.child_by_field_name("name"))
        if not local or node.child_by_field_name("name").type in {"object_pattern", "array_pattern"}:
            continue
        name = f"{owner}.{local}" if owner else local
        start, docs = _docs(wrapper, src)
        facts, errors, refs = _details(node, owner, receiver, imports, src, fields)
        symbols.append(Symbol(name, wrapper.start_point.row + 1, _signature(node, wrapper, src),
                              src[start:wrapper.end_byte].decode(), docs + facts, errors, refs))
    return SourceUnit(tuple(symbols), imports)
