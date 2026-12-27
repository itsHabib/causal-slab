"""Optional tree-sitter front ends. Run with the compiler dependencies installed."""
from pathlib import Path
import unittest

from context_mmu.structural import parse_source


class StructuralTests(unittest.TestCase):
    def test_rust_aliases_types_methods_and_error_literals(self):
        source = '''//! package docs
use crate::{cfg::{self, Input as Request}, api::send};
use super::Fault;
/// Handler docs
#[derive(Debug)]
pub struct Handler { cfg: cfg::Options }
impl Handler {
    /// Verify Δ before sending.
    pub fn submit(
        &self, req: &Request
    ) -> Result<(), Fault> {
        // bogus()
        assert_eq!(lookup("example"), "ok", "E_CHECK");
        self.verify(req)?;
        if req.empty() { return Err(Fault::Empty); }
        if !req.valid() { return Err(r#"ERR_NOT_VALID"#.into()); }
        send(req)
    }
}
'''
        result = parse_source("src/app.rs", source)
        self.assertEqual(result.imports, {
            "cfg": ("crate::cfg", ""), "Request": ("crate::cfg", "Input"),
            "send": ("crate::api", "send"), "Fault": ("super", "Fault"),
        })
        handler, submit = result.symbols
        self.assertEqual(handler.signature, "pub struct Handler")
        self.assertEqual(handler.facts, ("/// Handler docs",))
        self.assertIn("#[derive(Debug)]", handler.full)
        self.assertEqual(submit.name, "Handler.submit")
        self.assertEqual(submit.line, 9)
        self.assertEqual(submit.signature, "pub fn submit(\n        &self, req: &Request\n    ) -> Result<(), Fault>")
        self.assertIn(submit.full, source)
        self.assertIn("/// Verify Δ before sending.", submit.facts)
        self.assertIn("if req.empty()", submit.facts)
        self.assertTrue({"Handler.verify", "Request.empty", "Request", "Fault", "send"} <= set(submit.refs))
        self.assertNotIn("bogus", submit.refs)
        self.assertEqual(submit.errors, ("E_CHECK", "Fault::Empty", "ERR_NOT_VALID"))

    def test_go_receiver_qualified_types_and_grouped_imports(self):
        source = '''package client
import (
    "errors"
    api "internal/store"
    _ "init/other"
)
// Buffer contains the current record.
type Buffer struct { Last *api.Item }
type (
    Label = api.ID
    Writer interface { Write(in Label) error }
)
func (b *Buffer) Store(x *api.Item) error {
    if x == nil { return errors.New("ERR_MISSING") }
    b.trace()
    x.Validate()
    return api.Put(x)
}
'''
        result = parse_source("src/main.go", source)
        self.assertEqual(result.imports, {"api": ("internal/store", ""), "errors": ("errors", "")})
        buffer, alias, writer, store = result.symbols
        self.assertEqual(buffer.signature, "type Buffer struct")
        self.assertEqual(alias.signature, "Label = api.ID")
        self.assertEqual(writer.signature, "Writer interface")
        self.assertEqual(store.name, "Buffer.Store")
        self.assertEqual(store.signature, "func (b *Buffer) Store(x *api.Item) error")
        self.assertIn("if x == nil", store.facts)
        self.assertEqual(store.errors, ("ERR_MISSING",))
        self.assertTrue({"Buffer.trace", "api.Item.Validate", "api.Item", "api.Put"} <= set(store.refs))

    def test_typescript_exports_imports_arrows_and_generics(self):
        source = '''import Foo, { type Entry as Event } from "./events";
import * as worker from "./worker";
export type Alias = Foo;
/** A collection. */
export interface Payload<T> { value: T; name: string }
export class Dispatcher extends Foo {
  handle(e: Event): boolean {
    if (!e) throw new TypeError("required event");
    return this.send(e);
  }
}
export const check = (e: Event): boolean => worker.run(e);
export const run = <T>(input: Payload<T>) => { assert(input, "E_INPUT"); return check(input.value); };
export function literal() { return "worker.fake()"; }
'''
        result = parse_source("events.ts", source)
        self.assertEqual(result.imports, {
            "Foo": ("./events", "default"), "Event": ("./events", "Entry"), "worker": ("./worker", "")
        })
        symbols = {s.name: s for s in result.symbols}
        self.assertEqual(symbols["Alias"].signature, "export type Alias = Foo;")
        self.assertEqual(symbols["Payload"].facts, ("/** A collection. */",))
        self.assertEqual(symbols["Payload"].signature, "export interface Payload<T>")
        self.assertIn("Foo", symbols["Dispatcher"].refs)
        self.assertIn("Dispatcher.send", symbols["Dispatcher.handle"].refs)
        self.assertEqual(symbols["Dispatcher.handle"].errors, ("required event",))
        self.assertEqual(symbols["check"].signature, "export const check = (e: Event): boolean =>")
        self.assertIn("worker.run", symbols["check"].refs)
        self.assertEqual(symbols["run"].errors, ("E_INPUT",))
        self.assertIn("check", symbols["run"].refs)
        self.assertNotIn("T", symbols["run"].refs)
        self.assertEqual(symbols["literal"].refs, ())

    def test_tsx_components_and_docs_only_when_adjacent(self):
        result = parse_source("view.tsx", '''// separate note

export const View = (p: Props) => <Panel item={render(p)} />;
''')
        (view,) = result.symbols
        self.assertEqual(view.facts, ())
        self.assertEqual(view.refs, ("Panel", "Props", "render"))
        self.assertEqual(view.full, "export const View = (p: Props) => <Panel item={render(p)} />;")

    def test_receiver_field_types_are_scoped_to_their_owner(self):
        for name, text in [
            ("store.ts", "class Cache { db: Store; read() { return this.db.get(); } } "
                         "class Other { db: File; read() { return this.db.get(); } }"),
            ("store.go", "package pkg\ntype Cache struct { db *Store }\ntype Other struct { db *File }\n"
                         "func (c *Cache) read() { c.db.get() }\nfunc (o *Other) read() { o.db.get() }\n"),
            ("store.rs", "impl Cache { fn read(&self) { self.db.get(); } } "
                         "struct Cache { db: Store } struct Other { db: File } "
                         "impl Other { fn read(&self) { self.db.get(); } }"),
        ]:
            with self.subTest(name=name):
                symbols = {s.name: s for s in parse_source(name, text).symbols}
                self.assertIn("Store.get", symbols["Cache.read"].refs)
                self.assertIn("File.get", symbols["Other.read"].refs)

    def test_malformed_and_unsupported_sources_are_explicit(self):
        for suffix, text in (("go","package p\nfunc ("), ("ts","function bare("), ("rs","fn x( {")):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "broken.*syntax error"):
                parse_source(f"broken.{suffix}", text)
        with self.assertRaisesRegex(ValueError, "unsupported language"):
            parse_source("file.unknown", "")

    def test_repository_rust_declarations_are_deterministic_and_verbatim(self):
        root = Path(__file__).resolve().parents[1]
        units = {}
        for folder in ("crates", "bench"):
            for path in sorted((root / folder).rglob("*.rs")):
                source = path.read_text()
                name = path.relative_to(root).as_posix()
                unit = parse_source(name, source)
                self.assertEqual(unit, parse_source(name, source))
                for s in unit.symbols:
                    self.assertTrue(s.signature and s.signature in s.full, (path, s.name))
                    self.assertIn(s.full, source)
                units[name] = unit
        self.assertIn("bench/polyglot/kernel.rs", units)
        engine = units["crates/context-mmu-core/src/engine.rs"]
        step = next(s for s in engine.symbols if s.name == "ContextMMU.step")
        self.assertIn("MipmapDAG.pack", step.refs)
        self.assertIn("ReflexRouter.route", step.refs)
        self.assertNotIn("ContextMMU.mipmap.pack", step.refs)
        arena = units["crates/context-mmu-core/src/arena.rs"]
        render = next(s for s in arena.symbols if s.name == "PromptArena.render")
        self.assertIn("PromptArena.compact", render.refs)
        self.assertIn("irreducible turn footprint exceeds hard_token_cap", render.errors)
