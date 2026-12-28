"""File-system mutations against the public graph, including cold restarts."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from ecs import ECS
from ecs.autograph import autograph_sync, derive_auto_claim, scan, sync


class AutographTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.slab = ECS()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(dedent(text).lstrip().encode())
        return target

    def change(self, target, before, after):
        raw = target.read_bytes()
        self.assertIn(before.encode(), raw)
        target.write_bytes(raw.replace(before.encode(), after.encode()))

    def observe(self, **kwargs):
        return autograph_sync(self.slab, self.root, **kwargs)

    def assertFresh(self, *names):
        for name in names:
            node = self.slab.graph.get_claim(name)
            self.assertIsNotNone(node, name)
            self.assertTrue(self.slab.graph.is_claim_fresh(node), name)

    @unittest.skipUnless(shutil.which("go"), "Go toolchain required to scan a Go module")
    def test_mixed_tree_mutation_only_invalidates_the_edited_go_module(self):
        fixtures = Path(__file__).resolve().parents[1] / "sdk/go/autograph/testdata"
        for name in ("dispatch", "python", "web"):
            shutil.copytree(fixtures / name, self.root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("._*"))
        # Any attempt to build this target instead of parsing its bytes fails.
        self.write("go.work", "invalid workspace")
        first = self.observe()
        self.assertEqual((first["symbols"], first["tests"]), (19, 6))
        self.slab.derive_claim("agent:transfer", "TestShortReply checks incomplete writes")
        self.slab.derive_claim("agent:retry", "TestRetry limits attempts")
        self.slab.derive_claim("agent:py", "TestGate.test_short_reply checks incomplete writes")
        self.slab.derive_claim("agent:web", "See `gate > short reply`")
        self.change(self.root / "limits/rules.go", "== expected", "> 0")
        changed = self.observe()
        self.assertEqual(changed["changed"], [
            ["auto:body:limits/rules.go#Complete", 2], ["auto:file:limits/rules.go", 2],
        ])
        self.assertEqual(changed["stale_cone"], [
            "auto:symbol:limits/rules.go#Complete", "auto:symbol:gate/gate.go#Accept",
            "auto:test:gate/gate_test.go#TestShortReply", "agent:transfer", "auto:claim:gate/gate_test.go#TestShortReply",
        ])
        self.assertFresh("agent:retry", "agent:py", "agent:web", "auto:symbol:limits/rules.go#Retry",
                         "auto:test:gate/gate_test.go#TestRetry", "auto:symbol:limits/rules.py#complete",
                         "auto:symbol:rules.ts#complete")
        self.write("limits/rules.go", "package limits\nfunc broken(")
        self.assertEqual(self.observe()["unparsed"], ["limits/rules.go"])
        self.assertFresh("agent:py", "agent:web")

    def test_parser_failure_does_not_retire_previous_pins(self):
        self.write("safe.py", "def rate(): return 3")
        self.observe()
        self.write("limits.go", "package limits")
        with patch("ecs.autograph.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "requires Go"):
                self.observe()
        self.assertFresh("auto:symbol:safe.py#rate")
        self.assertIsNone(self.slab.graph.get_fact("auto:file:limits.go"))

    def test_python_mutation_keeps_sibling_test_and_agent_claim_fresh_after_reopen(self):
        rule = self.write("src/billing/rules.py", """
            def price(n): return 2 * n
            def fee(n): return n + 1
        """)
        self.write("src/billing/__init__.py", "from .rules import price as rate")
        self.write("src/billing/service.py", """
            from billing import rate as cost
            from . import rules
            def quote(n): return cost(n)
            def delivery(n): return rules.fee(n)
        """)
        self.write("tests/test_billing.py", """
            import billing.service as api
            def test_total(): assert api.quote(4) == 8
            def test_delivery(): assert api.delivery(4) == 5
        """)
        db = self.root / "session.db"
        with ECS.open(db) as slab:
            first = autograph_sync(slab, self.root)
            self.assertEqual((first["symbols"], first["tests"]), (6, 2))
            self.assertEqual(first["stale_cone"], [])
            self.assertEqual(slab.store_revision, 1)
            node = derive_auto_claim(slab, "agent:price", "`test_total` covers the price rule")
            self.assertEqual(node.requires, (("auto:test:tests/test_billing.py#test_total", 1),))
            derive_auto_claim(slab, "agent:delivery", "test_delivery covers delivery")
            self.assertEqual(autograph_sync(slab, self.root)["changed"], [])
            self.assertEqual(slab.store_revision, 3)
        self.change(rule, "2 * n", "3 * n")
        with ECS.open(db) as self.slab:
            edit = self.observe()
            self.assertEqual(edit["changed"], [
                ["auto:body:src/billing/rules.py#price", 2], ["auto:file:src/billing/rules.py", 2],
            ])
            self.assertEqual(edit["stale_cone"], [
                "auto:symbol:src/billing/rules.py#price",
                "auto:symbol:src/billing/service.py#quote",
                "auto:test:tests/test_billing.py#test_total",
                "agent:price", "auto:claim:tests/test_billing.py#test_total",
            ])
            self.assertEqual(self.slab.store_revision, 4)
        with ECS.open(db) as self.slab:
            unchanged = self.observe()
            self.assertEqual(unchanged["changed"], [])
            self.assertEqual(unchanged["stale_cone"], edit["stale_cone"])
            self.assertEqual(self.slab.store_revision, 4)
            self.assertFresh("auto:symbol:src/billing/rules.py#fee", "auto:symbol:src/billing/service.py#delivery",
                             "auto:test:tests/test_billing.py#test_delivery",
                             "auto:claim:tests/test_billing.py#test_delivery", "agent:delivery")
            self.assertEqual(self.observe(rebuild=True)["stale_cone"], ["agent:price"])
            self.assertEqual(derive_auto_claim(self.slab, "agent:price", node.claim).rev, 2)
            self.assertFalse(self.slab.stale_cone())

    def test_python_methods_decorators_and_local_imports(self):
        file = self.write("pkg/codec.py", """
            def cache(f): return f
            class Codec:
                @cache
                def label(self): return 'π'
                def version(self): return self.label()
                def size(self): return 12
        """)
        self.write("tests/test_methods.py", """
            from pkg.codec import Codec
            class TestCodec:
                def test_version(self):
                    from pkg.codec import Codec as Reader
                    instance = Reader()
                    assert instance.version() == "π"
                async def test_size(self):
                    assert Codec().size() == 12
        """)
        self.observe()
        self.change(file, "@cache", "@cache  # longer annotation")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:pkg/codec.py#Codec.label", "auto:symbol:pkg/codec.py#Codec.version",
            "auto:test:tests/test_methods.py#TestCodec.test_version",
            "auto:claim:tests/test_methods.py#TestCodec.test_version",
        ])
        self.assertFresh("auto:symbol:pkg/codec.py#Codec", "auto:symbol:pkg/codec.py#Codec.size",
                         "auto:test:tests/test_methods.py#TestCodec.test_size")

    def test_typescript_reexport_to_javascript_and_two_scoped_test_blocks(self):
        file = self.write("lib/parse.ts", """
            export function double(value: number): number { return value * 2 }
            export const triple = (value: number) => value * 3;
        """)
        self.write("lib/index.ts", "export { double as scale, triple } from './parse.js'")
        self.write("app/use.js", r"""
            import {scale as value, triple} from "../lib"
            export const run = (x) => value(x);
            export function other(x) {
              // value(x)
              const example = "value(x)" || /value\(x\)/;
              return triple(x)
            }
        """)
        self.write("tests/results.spec.ts", """
            import * as app from '../app/use.js'
            describe('output', () => {
              it('runs fast', () => expect(app.run(4)).toBe(8))
              test('runs slow', () => expect(app.other(4)).toBe(12))
            })
        """)
        self.assertEqual(self.observe()["tests"], 2)
        derive_auto_claim(self.slab, "agent:output", "See `output > runs fast` for the result")
        self.change(file, "value * 2", "value * 5")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:lib/parse.ts#double", "auto:symbol:app/use.js#run",
            "auto:test:tests/results.spec.ts#output%20%3E%20runs%20fast", "agent:output",
            "auto:claim:tests/results.spec.ts#output%20%3E%20runs%20fast",
        ])
        self.assertFresh("auto:symbol:lib/parse.ts#triple", "auto:symbol:app/use.js#other",
                         "auto:test:tests/results.spec.ts#output%20%3E%20runs%20slow")

    def test_javascript_default_class_and_template_expressions(self):
        file = self.write("src/text.mjs", """
            export default class Writer {
              token() { return 'A' }
              write() { return this.token() }
              noop() { return '' }
            }
        """)
        self.write("view.mjs", """
            import Printer from './src/text.mjs'
            export const report = () => `literal noop() ${new Printer().write()}`;
            export const blank = () => new Printer().noop()
        """)
        self.write("check.mjs", """
            import {report, blank} from './view.mjs'
            test(`renders`, () => assert.equal(report(), 'literal noop() A'))
            test('blank', () => assert.equal(blank(), ''))
        """)
        self.assertEqual(self.observe()["tests"], 2)
        self.change(file, "'A'", "'B'")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:src/text.mjs#Writer.token", "auto:symbol:src/text.mjs#Writer.write",
            "auto:symbol:view.mjs#report", "auto:test:check.mjs#renders", "auto:claim:check.mjs#renders",
        ])
        self.assertFresh("auto:symbol:src/text.mjs#Writer", "auto:symbol:view.mjs#blank",
                         "auto:test:check.mjs#blank")

    def test_commonjs_aliases_and_named_exports(self):
        file = self.write("math.cjs", """
            function add(a, b) { return a + b }
            function sub(a, b) { return a - b }
            module.exports = {sum: add, sub}
        """)
        self.write("app.cjs", """
            const {sum: total, sub} = require('./math.cjs')
            exports.main = () => total(1, 2);
            exports.other = () => sub(3, 2);
        """)
        self.write("test.cjs", """
            const app = require('./app.cjs')
            test('total', () => assert.equal(app.main(), 3))
            test('difference', () => assert.equal(app.other(), 1))
        """)
        self.observe()
        self.change(file, "a + b", "a - b")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:math.cjs#add", "auto:symbol:app.cjs#main",
            "auto:test:test.cjs#total", "auto:claim:test.cjs#total",
        ])
        self.assertFresh("auto:test:test.cjs#difference")

    def test_rebinding_a_single_import_preserves_pins_until_explicit_rebuild(self):
        before = self.write("old.py", "def compute(): return 1")
        self.write("new.py", "def compute(): return 2")
        wrapper = self.write("api.py", """
            from old import compute as run
            def result(): return run()
        """)
        self.observe()
        derive_auto_claim(self.slab, "agent:result", "result returns one")
        self.change(wrapper, "from old", "from new")
        self.write("test_api.py", "from api import result\ndef test_result(): assert result() == 2")
        edit = self.observe()
        self.assertEqual(edit["stale_cone"], ["auto:symbol:api.py#result", "agent:result"])
        self.assertEqual(edit["deferred"], ["auto:claim:test_api.py#test_result", "auto:test:test_api.py#test_result"])
        node = self.slab.graph.get_claim("auto:symbol:api.py#result")
        self.assertIn(("auto:symbol:old.py#compute", 1), node.requires)
        self.assertEqual(self.observe(rebuild=True)["stale_cone"], ["agent:result"])
        self.assertFresh("auto:test:test_api.py#test_result", "auto:claim:test_api.py#test_result")
        self.assertIn(("auto:symbol:new.py#compute", 1), self.slab.graph.get_claim(node.id).requires)
        self.change(before, "1", "3")
        self.assertEqual(set(self.observe()["stale_cone"]), {"agent:result", "auto:symbol:old.py#compute"})

    def test_mutual_recursion_pins_members_and_external_calls_without_cycles(self):
        path = self.write("alg.py", """
            def base(): return True
            def even(n): return odd(n-1) if n else base()
            def odd(n): return even(n-1) if n else False
            def twice(n): return n * 2
            def test_odd(): assert odd(3)
        """)
        self.observe()
        for name in ("even", "odd"):
            node = self.slab.graph.get_claim("auto:symbol:alg.py#" + name)
            self.assertEqual(node.requires, (("auto:body:alg.py#even", 1), ("auto:body:alg.py#odd", 1),
                                             ("auto:symbol:alg.py#base", 1)))
        expected = ["auto:symbol:alg.py#even", "auto:symbol:alg.py#odd",
                    "auto:test:alg.py#test_odd", "auto:claim:alg.py#test_odd"]
        self.change(path, "return True", "return False")
        self.assertEqual(self.observe()["stale_cone"], ["auto:symbol:alg.py#base", *expected])
        self.observe(rebuild=True)
        self.change(path, "even(n-1)", "even(n-2)")
        self.assertEqual(self.observe()["stale_cone"], expected)
        self.assertFresh("auto:symbol:alg.py#twice")

    def test_comments_strings_parameters_and_same_names_are_not_global_edges(self):
        file = self.write("left.py", "def compute(): return 7")
        self.write("right.py", "def compute(): return 9")
        self.write("caller.py", """
            from left import compute
            import right
            def run(): return compute()
            def unrelated(compute):
                # compute()
                return "compute()" + str(compute())
            def external(): return right.compute()
        """)
        self.observe()
        self.change(file, "7", "8")
        self.assertEqual(self.observe()["stale_cone"], ["auto:symbol:left.py#compute", "auto:symbol:caller.py#run"])
        self.assertFresh("auto:symbol:caller.py#unrelated", "auto:symbol:caller.py#external")

    def test_deleted_oversized_and_broken_files_retire_old_symbols(self):
        removed = self.write("removed.ts", "export const c = 1")
        self.write("bad.py", "def f(): return 2")
        self.write("bad.js", "export function f() { return 1 }")
        self.write("large.py", "def g(): return 0")
        self.write("clean.py", "def h(): return 0")
        self.observe()
        removed.unlink()
        self.write("bad.py", "def f(")
        self.write("bad.js", "export function f() { return 'incomplete")
        self.write("large.py", "#" + "x" * (1 << 20))
        edit = self.observe()
        self.assertEqual(edit["unparsed"], ["bad.js", "bad.py", "large.py"])
        self.assertEqual(edit["stale_cone"], [
            "auto:symbol:bad.js#f", "auto:symbol:bad.py#f", "auto:symbol:large.py#g", "auto:symbol:removed.ts#c",
        ])
        self.assertEqual(self.slab.graph.get_fact("auto:file:removed.ts").full_content, "deleted")
        self.assertEqual(self.slab.graph.get_fact("auto:body:bad.js#f").full_content, "deleted")
        self.assertEqual(self.observe()["changed"], [])
        self.assertFresh("auto:symbol:clean.py#h")

    def test_claim_matching_ambiguity_confidence_and_stale_evidence(self):
        path = self.write("a b.py", "def index(): return 1")
        self.write("other.py", "def index(): return 3")
        self.observe()
        for text in ["index returns 1", "indexer", "see `unknown`", "see `index"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                derive_auto_claim(self.slab, "wrong", text)
        text = "Use `a b.py#index` here"
        node = derive_auto_claim(self.slab, "report", text, confidence=0.75)
        self.assertEqual(node.requires, (("auto:symbol:a%20b.py#index", 1),))
        self.assertEqual(self.slab._annotations[node.id], (1, {"confidence": 0.75}))
        self.assertEqual(derive_auto_claim(self.slab, "report", text, confidence=0.75), node)
        for invalid in (-0.1, 1.1, float("nan")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                derive_auto_claim(self.slab, "report", text, confidence=invalid)
        self.change(path, "1", "9")
        self.observe()
        with self.assertRaisesRegex(ValueError, "STALE"):
            derive_auto_claim(self.slab, "report", text)
        with self.assertRaisesRegex(ValueError, "reserved"):
            derive_auto_claim(self.slab, "auto:forged", text)

    def test_inventory_escapes_ids_hides_source_and_skips_non_source_paths(self):
        file = self.write("lib/rate #1.py", """
            raise RuntimeError("must never execute the scanned project")
            def café(): return "private payload"
        """)
        for path in (".cache/extra.py", "venv/lib.js", "node_modules/demo.ts", "dist/out.js", "lib/._fork.py"):
            self.write(path, "def extra(): pass")
        inventory = scan(self.root)
        self.assertEqual(inventory["files"], {"lib/rate #1.py": "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest()})
        self.assertEqual(list(inventory["symbols"]), ["auto:symbol:lib/rate%20%231.py#caf%C3%A9"])
        encoded = json.dumps(inventory)
        self.assertNotIn("private payload", encoded)
        self.assertNotIn(str(self.root), encoded)
        self.assertEqual(sync(self.slab, json.loads(encoded))["tests"], 0)
        self.assertEqual(self.observe()["changed"], [])
        self.assertNotIn("private payload", self.slab.step_prompt().prompt)

    def test_invalid_inventory_or_kind_collision_rolls_back_whole_scan(self):
        self.write("x.py", "def f(): return 1")
        inv = scan(self.root)
        symbol, = inv["symbols"]
        for mutation in ({"digest": "unhashed"}, {"calls": ["missing"]}, {"calls": [symbol]}):
            bad = copy.deepcopy(inv)
            bad["symbols"][symbol].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                sync(self.slab, bad)
        self.slab.pin_invariant(symbol, "already taken")
        with self.assertRaises(ValueError):
            self.observe()
        self.assertFalse(self.slab.graph.facts())
        self.assertFalse(self.slab.graph.claims())

    def test_no_tombstones_from_failed_or_partial_scans(self):
        self.write("x.py", "def f(): return 1")
        self.observe()
        with self.assertRaises(ValueError):
            autograph_sync(self.slab, self.root / "missing")
        with patch("ecs.autograph._working_digest", side_effect=OSError("read failed")):
            with self.assertRaisesRegex(OSError, "read failed"):
                self.observe()
        with patch.object(Path, "is_symlink", return_value=True):
            with self.assertRaises(ValueError):
                self.observe()
        empty = {"files": {}, "symbols": {}, "unparsed": []}
        self.assertEqual(sync(self.slab, empty, extensions=(".go",))["changed"], [])
        self.assertFresh("auto:symbol:x.py#f")

    def test_file_only_change_does_not_advance_declaration(self):
        path = self.write("pkg.py", "# before\ndef f(): return 1\n")
        self.observe()
        self.change(path, "before", "after")
        self.assertEqual(self.observe()["changed"], [["auto:file:pkg.py", 2]])
        self.assertFresh("auto:symbol:pkg.py#f")

    def test_parameter_scopes_and_module_level_receivers(self):
        file = self.write("box.py", """
            class Box:
                def read(self): return 1
            current = Box()
            def value(): return current.read()
            def shared(): return 3
            def default(shared=shared): return shared()
            def nested():
                def helper(shared): return shared()
                return shared()
            def loop(): return [shared for shared in range(10)]
        """)
        symbols = scan(self.root)["symbols"]
        for name in ("default", "nested"):
            self.assertEqual(symbols["auto:symbol:box.py#" + name]["calls"], ["auto:symbol:box.py#shared"])
        self.assertEqual(symbols["auto:symbol:box.py#loop"]["calls"], [])
        self.observe()
        self.change(file, "return 1", "return 5")
        self.assertEqual(self.observe()["stale_cone"], ["auto:symbol:box.py#Box.read", "auto:symbol:box.py#value"])

    def test_script_test_title_does_not_hide_import_and_arrow_argument_does(self):
        file = self.write("library.cjs", "module.exports = function add(x, y) { return x + y }")
        self.write("use.js", """
            const add = require('./library.cjs');
            const shadow = add => add(3);
            function apply(x = add(1, 2)) { return x }
            test('add', () => assert.equal(add(3,4), 7));
            test.each([[1,2,3]])('again', (a,b,c) => assert.equal(add(a,b), c));
        """)
        self.observe()
        self.change(file, "x + y", "x - y")
        self.assertEqual(set(self.observe()["stale_cone"]), {
            "auto:symbol:library.cjs#default", "auto:symbol:use.js#apply",
            "auto:test:use.js#add", "auto:test:use.js#again",
            "auto:claim:use.js#add", "auto:claim:use.js#again",
        })
        self.assertFresh("auto:symbol:use.js#shadow")

    def test_typescript_class_fields_and_namespace_receivers(self):
        file = self.write("service.ts", """
            const count = 2;
            export class Counter {
                value = () => count;
                report() { return this.value() }
                unrelated() { return false }
            }
        """)
        self.write("page.ts", """
            import * as api from './service'
            const counter = new api.Counter()
            export function view() { return counter.report() }
            export function hidden() { const c = new api.Counter(); return c.unrelated() }
        """)
        self.observe()
        self.change(file, "count = 2", "count = 3")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:service.ts#count", "auto:symbol:service.ts#Counter.value",
            "auto:symbol:service.ts#Counter.report", "auto:symbol:page.ts#view",
        ])
        self.assertFresh("auto:symbol:page.ts#hidden")

    def test_swapping_import_names_changes_evidence_even_with_the_same_callees(self):
        self.write("defs.py", "def high(): return 9\ndef low(): return 2")
        self.write("defs.js", "export const high=9, low=2")
        py = self.write("run.py", """
            from defs import high as a, low as b
            def diff(): return a()-b()
            def fixed(): return 7
            def test_diff(): assert diff() == 7
        """)
        js = self.write("run.js", """
            import {high as a, low as b} from './defs'
            export function diff(){return a-b}
            export function fixed(){return 7}
            test('delta',()=>expect(diff()).toBe(7))
        """)
        self.observe()
        for path in py, js:
            self.change(path, "high as a, low as b", "low as a, high as b")
        self.assertEqual(set(self.observe()["stale_cone"]), {
            "auto:symbol:run.py#diff", "auto:test:run.py#test_diff", "auto:claim:run.py#test_diff",
            "auto:symbol:run.js#diff", "auto:test:run.js#delta", "auto:claim:run.js#delta",
        })
        self.assertFresh("auto:symbol:run.js#fixed", "auto:symbol:run.py#fixed")

    def test_removed_method_leaves_class_and_sibling_test_current(self):
        file = self.write("app.py", """
            class Counter:
                def value(self): return 1

                def other(self): return 2
            def test_value(): assert Counter().value() == 1
            def test_other(): assert Counter().other() == 2
        """)
        self.observe()
        self.change(file, "    def value(self): return 1\n", "")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:app.py#Counter.value", "auto:test:app.py#test_value", "auto:claim:app.py#test_value",
        ])
        self.assertFresh("auto:symbol:app.py#Counter", "auto:symbol:app.py#Counter.other",
                         "auto:test:app.py#test_other")

    def test_recursive_receiver_export_does_not_expand_indefinitely(self):
        from ecs import _autograph_source as links

        self.write("loop.ts", """
            import * as self from "./loop"
            export const value = new self.value.nested()
            export function run() { return value.read() }
        """)
        substitute = links.substitute

        def guarded(name, bindings):
            self.assertLess(len(name), 128, "cyclic export kept appending member names")
            return substitute(name, bindings)

        with patch.object(links, "substitute", guarded):
            self.assertEqual(scan(self.root)["unparsed"], [])

    def test_generic_headers_table_data_and_nested_callback_scopes(self):
        amount = self.write("amount.ts", "export default 42;")
        self.write("app.ts", """
            import step from './amount'
            export const cases = [[1, 2, 3]]
            export function read<T extends {id: number}>(v:T) { return v.id + step }
            export async function row(): Promise<{id:number}> { return {id:step} }
            export function outer(){ return [7].map((step)=>step+1).length+step }
            export function local(){ return [7].map(step=>step+1) }
            test.each(cases)('adds', (a,b,c)=>expect(a+b).toBe(c))
        """)
        self.observe()
        self.change(amount, "42", "43")
        self.assertEqual(set(self.observe()["stale_cone"]), {
            "auto:symbol:amount.ts#default", "auto:symbol:app.ts#read", "auto:symbol:app.ts#row",
            "auto:symbol:app.ts#outer",
        })
        self.assertFresh("auto:symbol:app.ts#local", "auto:test:app.ts#adds")
        self.observe(rebuild=True)
        self.change(self.root / "app.ts", "1, 2, 3", "1, 2, 4")
        self.assertEqual(self.observe()["stale_cone"], [
            "auto:symbol:app.ts#cases", "auto:test:app.ts#adds", "auto:claim:app.ts#adds",
        ])

    def test_retired_test_name_does_not_hide_live_declaration(self):
        self.write("a.js", "test('step',()=>1)")
        self.observe()
        self.write("a.js", "function step(){return 3}\ntest('step',()=>step())")
        self.observe(rebuild=True)
        claim = self.slab.derive_claim("new", "Use `a.js#step` now")
        self.assertEqual(claim.requires, (("auto:symbol:a.js#step", 1),))

    def test_cli_inventory_and_zero_wiring_claim_persist_across_processes(self):
        db = self.root / "app.db"
        rule = self.write("calc.py", "def twice(x): return x * 2")
        self.write("test_calc.py", "from calc import twice\ndef test_pair(): assert twice(1) == 2")

        def invoke(*args):
            command = [sys.executable, "-B", "-m", "ecs", "autograph", "--db", str(db), str(self.root), *args]
            proc = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)

        self.assertEqual(invoke("--inventory"), scan(self.root))
        self.assertFalse(db.exists())
        first = invoke("--claim-id", "pair", "--claim", "test_pair exercises doubling")
        self.assertEqual(first["revision"], 1)
        self.change(rule, "x * 2", "x * 3")
        edit = invoke()
        self.assertEqual(edit["revision"], 2)
        self.assertEqual(set(edit["stale_cone"]), {
            "auto:symbol:calc.py#twice", "auto:test:test_calc.py#test_pair",
            "auto:claim:test_calc.py#test_pair", "pair",
        })
        with ECS.open(db) as slab:
            self.assertEqual(slab.autograph_sync(self.root, rebuild=True)["stale_cone"], ["pair"])
            node = slab.derive_claim("pair", "test_pair exercises tripling", confidence=0.8)
            self.assertEqual(node.requires, (("auto:test:test_calc.py#test_pair", 2),))

    def test_generics_and_same_file_test_names_keep_the_implementation_body(self):
        path = self.write("types.ts", """
            test("step", () => expect(step(1)).toBe(2))
            function step(n: number) { return n + 1 }
            export const choose = <A, B>(a: A, b: B) => step(1)
            export function read<T extends {id:number}>(v: T) { return step(v.id) }
            export async function run(x: number): Promise<{id:number}> { return {id:step(x)} }
        """)
        self.assertEqual(self.observe()["symbols"], 5)
        self.change(path, "n + 1", "n + 2")
        self.assertEqual(set(self.observe()["stale_cone"]), {
            "auto:symbol:types.ts#step", "auto:symbol:types.ts#choose",
            "auto:symbol:types.ts#read", "auto:symbol:types.ts#run",
            "auto:test:types.ts#test%20%3E%20step", "auto:claim:types.ts#test%20%3E%20step",
        })
