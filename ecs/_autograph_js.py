"""Structural JavaScript and TypeScript scanning without a JS runtime.

A token's source span is preserved for hashing. Balanced groups can be
skipped as one unit when reading declarations, then revisited for references.
This recognizes static local module links, not run-time dispatch.
"""

from __future__ import annotations

import re

from ._autograph_source import Module

_NAME = re.compile(r"(?:[^\W\d]|\$)[\w$]*")
_TOKEN = re.compile(r"[\w$]+|=>|\?\.|\.\.\.|.", re.DOTALL)
_OPEN = {"(": ")", "[": "]", "{": "}"}
_REGEX = {"", "=", "(", "[", "{", ":", ";", ",", "!", "?", "|", "&", "=>", "return", "throw", "case"}
_DECL = {"const", "let", "var"}
_TEST = {"it", "test", "describe", "suite"}
_STATEMENT = _DECL | _TEST | {"function", "class", "import", "export", "async", "exports", "module"}
_TICK = "`"


def _literal(value):
    if len(value) >= 2 and value[0] in ("'", '"', _TICK) and value[0] == value[-1]:
        return re.sub(r"""\\(['"`\\])""", r"\1", value[1:-1])
    return ""


def _quoted(text, i, delim):
    # A slash inside a character class does not close the expression.
    in_class = False
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char == delim and not in_class:
            return i + 1
        if delim == _TICK and text.startswith("${", i):
            return i
        if delim == "/" and char in "[]":
            in_class = char == "["
        if char in "\r\n" and delim != _TICK:
            break
        i += 1
    raise ValueError("unterminated literal")


def _lex(source):
    words, spans, stack, pairs = [], [], [], {}
    i = 0
    template = False
    while i < len(source):
        start, char = i, source[i]
        interpolation = False
        if template or char == _TICK:
            i = _quoted(source, i if template else i + 1, _TICK)
            # Template text is opaque, but expressions inside it are code.
            interpolates = source.startswith("${", i)
            words.append(_TICK if template or interpolates else source[start:i])
            spans.append((start, i))
            template = False
            if not interpolates:
                continue
            start, i, word, interpolation = i, i + 2, "{", True
        elif char.isspace():
            i += 1
            continue
        elif source.startswith("//", i) or (i == 0 and source.startswith("#!")):
            i = source.find("\n", i)
            if i < 0:
                break
            continue
        elif source.startswith("/*", i):
            i = source.index("*/", i + 2) + 2
            continue
        elif char in "'\"" or (char == "/" and (words[-1] if words else "") in _REGEX):
            i = _quoted(source, i + 1, char)
            if char == "/":
                while i < len(source) and source[i].isalpha():
                    i += 1
            word = source[start:i]
        else:
            match = _TOKEN.match(source, i)
            word, i = match.group(), match.end()
        if word in _OPEN:
            stack.append((word, len(words), interpolation))
        elif word in _OPEN.values():
            if not stack or _OPEN[stack[-1][0]] != word:
                raise ValueError("unmatched delimiter")
            _, index, template = stack.pop()
            pairs[index] = len(words)
        words.append(word)
        spans.append((start, i))
    if stack or template:
        raise ValueError("unclosed delimiter")
    return words, spans, pairs


class _Parser:
    def __init__(self, raw):
        self.source = raw.decode("utf-8-sig")
        self.t, self.spans, self.pairs = _lex(self.source)
        self.end = len(self.t)
        self.t.extend([""] * 5)  # lookahead at EOF
        self.module = Module()
        self.test_blocks = {}

    def span(self, start, end):
        return self.source[self.spans[start][0]:self.spans[end - 1][1]].encode()

    def skip(self, i):
        return self.pairs.get(i, i) + 1

    def type_arguments(self, i, stop):
        # In a declaration header, a generic constraint or return type can
        # itself contain a brace group. It is not the declaration's body.
        depth = 0
        while i < stop:
            if self.t[i] == "<":
                depth += 1
            elif self.t[i] == ">":
                depth -= 1
                if depth == 0:
                    return i + 1
            i = self.skip(i)
        raise ValueError("unclosed type arguments")

    def find(self, i, stop, choices, *, types=False):
        while i < stop and self.t[i] not in choices:
            i = self.type_arguments(i, stop) if types and self.t[i] == "<" else self.skip(i)
        return i

    def statement(self, start, stop):
        """Exclusive end, including an optional statement terminator."""
        i = start
        while i < stop:
            if self.t[i] == ";":
                return i + 1
            begins = self.t[i] in _STATEMENT or (_NAME.fullmatch(self.t[i]) and self.t[i + 1] in {"(", "=", "."})
            if (i > start and begins
                    and self.t[i - 1] not in {"=", "=>", ",", ".", "?.", ":", "?", "|", "&", "+", "-",
                                              "await", "new", "async", "const", "let", "var"}
                    and "\n" in self.source[self.spans[i - 1][1]:self.spans[i][0]]):
                break
            i = self.skip(i)
        return i

    def bindings(self, left):
        """Named imports/exports and simple object destructuring."""
        i, stop = left + 1, self.pairs[left]
        while i < stop:
            end = self.find(i, stop, {","})
            if i < end and self.t[i] != "type":
                yield self.t[i], self.t[i + 2] if self.t[i + 1] in {"as", ":"} else self.t[i]
            i = end + 1

    def module_clause(self, start, stop):
        t, i = self.t, start + 1
        if _literal(t[i]):  # side-effect import
            return i + 1
        if t[i] == "type":
            return self.statement(i, stop)
        if t[start] == "import":
            pos = self.find(i, stop, {"from", ";"})
            source = _literal(t[pos + 1])
            if pos >= stop or t[pos] != "from" or not source:
                raise ValueError("invalid import")
            if _NAME.fullmatch(t[i]):
                self.module.imports[t[i]] = (source, "default")
                i += 1
                if t[i] == ",":
                    i += 1
            if t[i] == "*":
                self.module.imports[t[i + 2]] = (source, "")
            elif t[i] == "{":
                for name, alias in self.bindings(i):
                    self.module.imports[alias] = (source, name)
            return pos + 2
        pos = self.skip(i)
        if t[pos] == "as":
            pos += 2
        source = _literal(t[pos + 1]) if t[pos] == "from" else ""
        if t[pos] == "from" and not source:
            raise ValueError("missing export source")
        if t[i] == "*" and t[i + 1] != "as":
            if source:
                self.module.stars.append(source)
        elif t[i] == "*":
            self.module.exports[t[i + 2]] = (source, "")
        else:
            for name, alias in self.bindings(i):
                self.module.exports[alias] = (source, name)
        return pos + 2 if source else pos

    def refs(self, start, end, params=None, owner=""):
        """Read dotted names and receivers with a statically visible class."""
        t, shadow, receivers, refs = self.t, set(), {}, set()
        if owner:
            receivers["this"] = owner
        if params is not None and t[params] != "(":
            shadow.add(t[params])  # arrow function with a single unparenthesized argument
        elif params is not None:
            i, last = params + 1, self.pairs[params]
            while i < last:
                if _NAME.fullmatch(t[i]):
                    shadow.add(t[i])
                    if t[i + 1] == ":":
                        receivers[t[i]] = t[i + 2]
                comma = self.find(i, last, {","})
                eq = self.find(i, comma, {"="})
                if eq < comma:
                    refs.update(self.refs(eq + 1, comma))
                i = comma + 1
        for i in range(start, end):
            if t[i] in _DECL and _NAME.fullmatch(t[i + 1]):
                shadow.add(t[i + 1])
                if t[i + 2] == "=" and t[i + 3] == "new":
                    receivers[t[i + 1]] = self.receiver(i + 4)
        # A nested callback shadows module bindings only inside its own
        # parameter list and body. Later sibling expressions still see them.
        hidden_until = {}
        for i in range(start, end):
            word = t[i]
            if word == "(" or _NAME.fullmatch(word):
                arrow = self.skip(i)
                if arrow < end and t[arrow] == "=>":
                    body = arrow + 1
                    limit = (self.skip(body) if t[body] == "{" else
                             self.find(body, end, {",", ";", ")", "]", "}"}))
                    arg = i + int(word == "(")
                    while arg < arrow:
                        if _NAME.fullmatch(t[arg]):
                            hidden_until[t[arg]] = max(limit, hidden_until.get(t[arg], 0))
                        arg = self.find(arg, arrow, {","}) + 1
            if i < hidden_until.get(word, 0):
                continue
            if not _NAME.fullmatch(word) or t[i - 1] in (".", "?."):
                continue
            if (t[i + 1] == ":" and t[i - 1] in ("{", ",")) or word in _DECL:
                continue
            if word in shadow and word not in receivers:
                continue
            name = receivers.get(word, word)
            j = i + 1
            namespace = self.module.imports.get(word, ("", None))[1] in ("", "*")
            if word not in receivers and not (namespace and t[j] in (".", "?.")):
                refs.add(("", name))
            while j < end:
                if t[j] == "(":
                    j = self.skip(j)
                if t[j] not in (".", "?.") or not _NAME.fullmatch(t[j + 1]):
                    break
                name += "." + t[j + 1]
                refs.add(("", name))
                j += 2
        return refs

    def receiver(self, pos):
        name = self.t[pos]
        while self.t[pos + 1] == "." and _NAME.fullmatch(self.t[pos + 2]):
            name += "." + self.t[pos + 2]
            pos += 2
        return name

    def value_refs(self, start, end, owner=""):
        args = start + (self.t[start] == "async")
        if self.t[args] == "<":
            args = self.type_arguments(args, end)
        if self.t[args] == "(" and self.t[self.skip(args)] in ("=>", ":"):
            return self.refs(self.skip(args) + 1, end, args, owner)
        if self.t[args + 1] == "=>" and _NAME.fullmatch(self.t[args]):
            return self.refs(args + 2, end, args, owner)
        return self.refs(start, end, owner=owner)

    def function(self, start, pos, stop, owner="", default=False):
        t = self.t
        if t[pos] == "*":
            pos += 1
        name = t[pos] if _NAME.fullmatch(t[pos]) else "default" if default else ""
        args = self.find(pos, stop, {"(", ";", "{"}, types=True)
        if not name or args >= stop or t[args] != "(":
            raise ValueError("invalid function")
        body = self.find(self.skip(args), stop, {"{", ";"}, types=True)
        if body < stop and t[body] == "{" and t[self.skip(body)] == "{":
            body = self.skip(body)  # a structural TS return type
        if body >= stop:
            raise ValueError("missing function body")
        if t[body] == ";":  # TypeScript overload signature
            return name, body + 1
        end = self.skip(body)
        key = owner + "." + name if owner else name
        refs = self.refs(body + 1, end - 1, args, owner)
        self.module.declare(key, self.span(start, end), refs)
        return name, end

    def class_decl(self, start, pos, stop, default):
        t = self.t
        name = t[pos] if _NAME.fullmatch(t[pos]) else "default" if default else ""
        body = self.find(pos, stop, {"{", ";"}, types=True)
        if not name or body >= stop or t[body] != "{":
            raise ValueError("invalid class")
        i, last = body + 1, self.pairs[body]
        refs = self.refs(pos + 1, body)
        while i < last:
            first = i
            modifiers = ("static", "async", "public", "private", "protected", "get", "set", "override")
            while t[i] in modifiers and t[i + 1] != "(":
                i += 1
            arg = self.find(i, last, {"(", "=", ";", "{"}, types=True)
            if arg < last and t[arg] == "(" and _NAME.fullmatch(t[i]):
                method, i = self.function(first, i, last, owner=name)
                if method == "constructor":
                    refs.add(("", name + ".constructor"))
            elif arg < last and t[arg] == "=" and _NAME.fullmatch(t[i]):
                end = self.statement(arg, last)
                field_refs = self.value_refs(arg + 1, end, name)
                self.module.declare(name + "." + t[i], self.span(first, end), field_refs)
                i = end
            else:
                i = self.skip(arg) if t[arg] == "{" else self.statement(arg, last)
        self.module.declare(name, self.span(start, body + 1), refs)
        return name, self.skip(body)

    def variable(self, start, pos, stop, exported):
        t = self.t
        end = self.statement(pos, stop)
        left = pos + 1
        eq = self.find(left, end, {"="})
        if eq == end:
            if t[pos] == "const":
                raise ValueError("missing initializer")
            return end
        while eq < end:
            if eq + 1 >= end or t[eq + 1] in (";", ","):
                raise ValueError("missing initializer")
            # Only split a comma list at a new binding. For example the
            # comma in <A, B>(x: A, y: B) is part of a generic arrow.
            comma = self.find(eq + 1, end, {","})
            while comma < end and t[comma + 2] not in ("=", ":") and t[comma + 1] not in ("{", "["):
                comma = self.find(comma + 1, end, {","})
            name = t[left]
            if t[eq + 1] == "require" and t[eq + 2] == "(" and (spec := _literal(t[eq + 3])):
                if t[left] == "{":
                    for member, alias in self.bindings(left):
                        self.module.imports[alias] = (spec, member)
                elif _NAME.fullmatch(name):
                    member = t[eq + 6] if t[eq + 5] == "." else "*"
                    self.module.imports[name] = (spec, member)
            elif _NAME.fullmatch(name):
                if t[eq + 1] == "new":
                    self.module.receivers[name] = self.receiver(eq + 2)
                refs = self.value_refs(eq + 1, comma)
                self.module.declare(name, self.span(start, comma), refs)
                if exported:
                    self.module.exports[name] = ("", name)
            start = left = comma + 1
            eq = self.find(left, end, {"="})
        return end

    def commonjs(self, start, pos, stop):
        t = self.t
        end = self.statement(pos, stop)
        if t[pos + 1] == "." and t[pos + 3] == "=":
            name, value = t[pos + 2], pos + 4
        elif t[pos + 1] == "=":
            name, value = "default", pos + 2
            if t[value] == "{":
                for member, target in self.bindings(value):
                    self.module.exports[member] = ("", target)
                return end
        else:
            return self.skip(start)
        if _NAME.fullmatch(t[value]) and (value + 1 == end or t[value + 1] == ";"):
            self.module.exports[name] = ("", t[value])
        else:
            self.module.declare(name, self.span(start, end), self.value_refs(value, end))
            self.module.exports[name] = ("", name)
        return end

    def tests(self, start, stop, suite):
        t, pos = self.t, start + 1
        kind = self.module.imports.get(t[start], ("", ""))[1]
        if kind not in _TEST:
            kind = t[start]
        if kind not in _TEST or t[start - 1] in (".", "?."):
            return None
        while t[pos] == ".":
            if t[pos + 1] in {"only", "skip", "todo", "concurrent"}:
                pos += 2
            elif t[pos + 1] == "each" and t[pos + 2] == "(":
                pos = self.skip(pos + 2)
            else:
                return None
        if t[pos] != "(" or not (title := _literal(t[pos + 1])):
            return None
        last = self.pairs[pos]
        title = suite + title
        if kind in ("describe", "suite"):
            body = self.find(pos + 2, last, {"{"})
            if body < last:
                self.region(body + 1, self.pairs[body], title + " > ")
        else:
            refs = self.refs(start + 1, pos) | self.refs(pos + 2, last)
            if title in self.test_blocks:
                raise ValueError("duplicate test title")
            self.test_blocks[title] = self.span(start, last + 1), refs
        return last + 1

    def region(self, i, stop, suite=""):
        t = self.t
        while i < stop:
            start = i
            if t[i] == "import" and t[i + 1] not in ("(", "."):
                i = self.module_clause(i, stop)
                continue
            if i + 2 < stop and t[i:i + 3] == ["module", ".", "exports"]:
                i = self.commonjs(start, i + 2, stop)
                continue
            if t[i] == "exports" and t[i + 1] == ".":
                i = self.commonjs(start, i, stop)
                continue
            if end := self.tests(i, stop, suite):
                i = end
                continue
            exported = t[i] == "export"
            if exported:
                if t[i + 1] in ("{", "*", "type"):
                    i = self.module_clause(i, stop)
                    continue
                i += 1
            if t[i] == "declare":
                i = self.statement(i, stop)
                continue
            default = exported and t[i] == "default"
            if default:
                i += 1
            if t[i] == "async" and t[i + 1] == "function":
                i += 1
            if t[i] == "function":
                name, i = self.function(start, i + 1, stop, default=default)
            elif t[i] == "class":
                name, i = self.class_decl(start, i + 1, stop, default)
            elif t[i] in _DECL:
                i = self.variable(start, i, stop, exported)
                continue
            elif default:
                end = self.statement(i, stop)
                name = t[i]
                if (not _NAME.fullmatch(name) or name in {"true", "false", "null"}
                        or i + 1 != end and t[i + 1] != ";"):
                    name = "default"
                    self.module.declare(name, self.span(start, end), self.value_refs(i, end))
                i = end
            else:
                i = self.skip(i)
                continue
            if exported:
                self.module.exports["default" if default else name] = ("", name)


def parse_js(raw: bytes) -> Module:
    parser = _Parser(raw)
    parser.region(0, parser.end)
    # Preserve both a declaration and a same-file test of the same name,
    # independent of which comes first in the file.
    names = set(parser.module.symbols)
    for title, (body, refs) in parser.test_blocks.items():
        label = "test > " + title if title in names else title
        parser.module.declare(label, body, refs, test=True)
    return parser.module
