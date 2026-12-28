package autograph_test

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/autograph"
)

func calls(t *testing.T, inv autograph.Inventory, id string, want ...string) {
	t.Helper()
	node, ok := inv.Symbols[id]
	if !ok || !slices.Equal(node.Calls, want) {
		t.Errorf("%s: got %v, present=%v, want %v", id, node.Calls, ok, want)
	}
}

func TestGoPackageTypesAndShadowing(t *testing.T) {
	root := t.TempDir()
	write(t, root, "go.mod", "module example.org/types\n")
	write(t, root, "v2/box.go", `package values
type Box[T any] struct{ Value T }
func (b *Box[T]) Read() T { return b.Value }
type Other struct{}
func (Other) Read() string { return "unrelated" }
`)
	write(t, root, "gate.go", `package gate
import "example.org/types/v2"
func Read() int { return 1 }
func Unbox() int { b := &values.Box[int]{Value: 5}; return b.Read() }
func Shadow() int { Read := func() int { return 7 }; return Read() }
`)
	write(t, root, "entry.go", `package gate
func Entry() int { return Unbox() }`)
	write(t, root, "unrelated.js", "export const x = 1")
	inv, err := autograph.ScanGo(root)
	check(t, err)
	if len(inv.Files) != 3 || len(inv.Unparsed) != 0 {
		t.Fatal("Go-only inventory", inv)
	}
	calls(t, inv, "auto:symbol:gate.go#Unbox", "auto:symbol:v2/box.go#Box", "auto:symbol:v2/box.go#Box.Read")
	calls(t, inv, "auto:symbol:gate.go#Shadow")
	calls(t, inv, "auto:symbol:entry.go#Entry", "auto:symbol:gate.go#Unbox")
	s := memory(t)
	scan(t, s, root)
	edit(t, root, "v2/box.go", "return b.Value", "return (b.Value)")
	want := []string{"auto:symbol:v2/box.go#Box.Read", "auto:symbol:gate.go#Unbox", "auto:symbol:entry.go#Entry"}
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, want) {
		t.Fatal("method mutation", r)
	}
}

func TestScriptAliasesMethodsAndOpaqueLiterals(t *testing.T) {
	root := t.TempDir()
	write(t, root, "math.ts", `export function source() { return 1 }
export function alternate() { return 2 }`)
	write(t, root, "lib/reader.ts", `import { source as read, alternate } from "../math.js"
export default class Reader {
  current() { return read() }
  other() { return alternate() }
  copy() { return this.current() }
}
export function local(read: () => number) { return read() }`)
	write(t, root, "lib/index.ts", `export { default as Value } from "./reader"`)
	write(t, root, "main.mjs", `import { Value as Named } from "./lib";
export const chosen = () => new Named().copy();
export const sibling = () => new Named().other();`)
	write(t, root, "suite.test.mjs", `import { it as check } from "node:test"
import * as gate from "./main.mjs"
describe("api", () => {
    check("copies", () => gate.chosen());
    check("other", () => gate.sibling());
})`)
	write(t, root, "helper.cjs", `const { source: evaluate, alternate } = require("./math")
const value = () => evaluate()
const ignored = () => {
  // evaluate()
  const x = "evaluate()";
  return /evaluate[(]/.test(x) || /[{}]/.test(x)
}
module.exports = { computed: value, ignored }`)
	write(t, root, "common.cjs", "const lib = require('./helper.cjs')\n"+
		"exports.message = () => `alternate() ${lib.computed()}`;")
	inv, err := autograph.Scan(root)
	check(t, err)
	if len(inv.Unparsed) != 0 {
		t.Fatal(inv.Unparsed)
	}
	calls(t, inv, "auto:symbol:lib/reader.ts#Reader.current", "auto:symbol:math.ts#source")
	calls(t, inv, "auto:symbol:lib/reader.ts#Reader.copy", "auto:symbol:lib/reader.ts#Reader.current")
	calls(t, inv, "auto:symbol:lib/reader.ts#local")
	calls(t, inv, "auto:symbol:main.mjs#chosen", "auto:symbol:lib/reader.ts#Reader", "auto:symbol:lib/reader.ts#Reader.copy")
	calls(t, inv, "auto:test:suite.test.mjs#api%20%3E%20copies", "auto:symbol:main.mjs#chosen")
	calls(t, inv, "auto:symbol:helper.cjs#ignored")
	calls(t, inv, "auto:symbol:helper.cjs#value", "auto:symbol:math.ts#source")
	calls(t, inv, "auto:symbol:common.cjs#message", "auto:symbol:helper.cjs#value")
	s := memory(t)
	scan(t, s, root)
	edit(t, root, "lib/reader.ts", "current() { return read() }", "current() { return read()+1 }")
	want := []string{"auto:symbol:lib/reader.ts#Reader.current", "auto:symbol:lib/reader.ts#Reader.copy", "auto:symbol:main.mjs#chosen", "auto:test:suite.test.mjs#api%20%3E%20copies", "auto:claim:suite.test.mjs#api%20%3E%20copies"}
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, want) {
		t.Fatal("class method mutation", r)
	}
}

func TestEscapingExclusionsAndUnparsedEdits(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"vendor/broken.go", "node_modules/broken.js", ".hidden/work.ts", "._index.mjs", "dist/broken.js"} {
		write(t, root, name, "broken(")
	}
	write(t, root, "space #/入口.go", "package app\nfunc Enter() {}")
	write(t, root, "large.ts", strings.Repeat(" ", (1<<20)+1))
	write(t, root, "main.js", "export function Ready() { return true }")
	if err := os.Symlink(filepath.Join(root, "main.js"), filepath.Join(root, "link.js")); err != nil {
		t.Logf("filesystem cannot create links: %v", err)
	}
	inv, err := autograph.Scan(root)
	check(t, err)
	if len(inv.Files) != 3 || !slices.Equal(inv.Unparsed, []string{"large.ts"}) {
		t.Fatal("excluded or oversized paths", inv)
	}
	calls(t, inv, "auto:symbol:space%20%23/%E5%85%A5%E5%8F%A3.go#Enter")
	raw, err := json.Marshal(inv)
	check(t, err)
	if strings.Contains(string(raw), "return true") || strings.Contains(string(raw), root) {
		t.Fatal("inventory leaked source or an absolute path")
	}
	var decoded autograph.Inventory
	check(t, json.Unmarshal(raw, &decoded))
	if !reflect.DeepEqual(inv, decoded) {
		t.Fatal("inventory JSON round trip")
	}
	s := memory(t)
	_, err = autograph.Sync(s, decoded)
	check(t, err)
	write(t, root, "main.js", "export function Ready() { return true ")
	write(t, root, "space #/入口.go", "package app\nfunc Incomplete(")
	broken := scan(t, s, root)
	if !slices.Equal(broken.Unparsed, []string{"large.ts", "main.js", "space #/入口.go"}) || len(broken.StaleCone) != 2 {
		t.Fatal("broken declarations retained", broken)
	}
	if r := scan(t, s, root); len(r.Changed) != 0 {
		t.Fatal("non-idempotent malformed source", r)
	}
}

func TestUnrelatedSourcesAndStoreConflict(t *testing.T) {
	dir := t.TempDir()
	db := filepath.Join(dir, "store.db")
	write(t, dir, "unit.js", "export function unit() { return 2 }")
	s := open(t, db)
	_, err := s.ObserveFact("repo:file:unit.js", "explicit")
	check(t, err)
	sibling := open(t, db)
	scan(t, s, dir)
	if _, err := autograph.AutographSync(sibling, dir); !errors.Is(err, ecs.ErrStoreConflict) {
		t.Fatal("expected competing writer conflict", err)
	}
	if _, ok := sibling.CurrentRevision("auto:file:unit.js"); ok {
		t.Fatal("partial state leaked to losing writer")
	}
	if pin, _ := s.CurrentRevision("repo:file:unit.js"); pin.Rev != 1 {
		t.Fatal(pin)
	}
}

func TestScriptReceiversAndDefaultExports(t *testing.T) {
	root := t.TempDir()
	write(t, root, "tools.ts", `export function seed() { return 3 }
export class Counter {
  value = seed();
  read = () => this.value;
}
export const shadow = seed => seed()
export const choose = <A,B>(left: A, right: B) => seed()
export function defaulted(x = seed()) { return x }`)
	write(t, root, "use.ts", `import * as t from "./tools"
const unit = new t.Counter()
export function one() {return unit.read()}
export function two() {const other = new t.Counter(); return other.read()}`)
	write(t, root, "read.cjs", `module.exports = () => 7;`)
	write(t, root, "caller.cjs", `const read = require("./read")
exports.run = () => read();`)
	inv, err := autograph.Scan(root)
	check(t, err)
	if len(inv.Unparsed) != 0 {
		t.Fatal(inv.Unparsed)
	}
	const prefix = "auto:symbol:tools.ts#"
	calls(t, inv, prefix+"Counter.value", prefix+"seed")
	calls(t, inv, prefix+"Counter.read", prefix+"Counter.value")
	calls(t, inv, prefix+"shadow")
	calls(t, inv, prefix+"choose", prefix+"seed")
	calls(t, inv, prefix+"defaulted", prefix+"seed")
	calls(t, inv, "auto:symbol:use.ts#one", prefix+"Counter.read", "auto:symbol:use.ts#unit")
	calls(t, inv, "auto:symbol:use.ts#two", prefix+"Counter", prefix+"Counter.read")
	calls(t, inv, "auto:symbol:caller.cjs#run", "auto:symbol:read.cjs#default")
}

func TestScriptTitlesDoNotShadowDeclarations(t *testing.T) {
	root := t.TempDir()
	write(t, root, "math.js", "export const sum = (a,b) => a+b")
	write(t, root, "test.js", `import { sum } from './math.js'
test('sum', () => sum(2,3))
test('again', () => sum(3,4))
test('other', () => other())
function other() { return sum(4,5) }
`)
	inv, err := autograph.Scan(root)
	check(t, err)
	if len(inv.Unparsed) != 0 {
		t.Fatal(inv.Unparsed)
	}
	for _, id := range []string{"auto:test:test.js#sum", "auto:test:test.js#again", "auto:symbol:test.js#other"} {
		calls(t, inv, id, "auto:symbol:math.js#sum")
	}
	calls(t, inv, "auto:test:test.js#test%20%3E%20other", "auto:symbol:test.js#other")
	write(t, root, "test.js", `test('sum',()=>1); test('sum',()=>2)`)
	inv, err = autograph.Scan(root)
	check(t, err)
	if !slices.Equal(inv.Unparsed, []string{"test.js"}) {
		t.Fatal("duplicate titles were guessed", inv)
	}
}

func TestTypeScriptHeadersTableAndCallbackScope(t *testing.T) {
	root := t.TempDir()
	write(t, root, "rules.ts", `export const cases = [[1, 2, 3]];
export function step(x:number) { return x+1 }
export function unused() { return 2 }
export function pick<T extends {id: number}>(v:T) { return step(v.id) }
export async function read(v:number): Promise<{id:number}> { return {id:step(v)} }
export function mapped(v:number) { return [step(v)].map(unused => unused+1) }
export function outer(v:number) { return [v].map((unused)=>unused+1).length+unused() }
test.each(cases)('adds', (a,b,c)=>expect(a+b).toBe(c))
test('example',()=>read(1))
`)
	inv, err := autograph.Scan(root)
	check(t, err)
	if len(inv.Unparsed) != 0 {
		t.Fatal(inv.Unparsed)
	}
	for _, n := range []string{"pick", "read", "mapped"} {
		calls(t, inv, "auto:symbol:rules.ts#"+n, "auto:symbol:rules.ts#step")
	}
	calls(t, inv, "auto:symbol:rules.ts#outer", "auto:symbol:rules.ts#unused")
	calls(t, inv, "auto:test:rules.ts#adds", "auto:symbol:rules.ts#cases")
	s := memory(t)
	scan(t, s, root)
	edit(t, root, "rules.ts", "1, 2, 3", "1, 2, 4")
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, []string{"auto:symbol:rules.ts#cases", "auto:test:rules.ts#adds", "auto:claim:rules.ts#adds"}) {
		t.Fatal(r)
	}
}

func TestGoInheritedInitializersAndIota(t *testing.T) {
	root := t.TempDir()
	write(t, root, "palette.go", `package palette
const Base = 4
const (
    Red = Base+iota
    Blue
    Yellow = 20
    Green
)
func Color() int { return Blue }
func Alt() int { return Green }
`)
	write(t, root, "color_test.go", `package palette
func TestColor(){_=Color()}
func TestAlt(){_=Alt()}
`)
	inv, err := autograph.Scan(root)
	check(t, err)
	calls(t, inv, "auto:symbol:palette.go#Blue", "auto:symbol:palette.go#Base")
	s := memory(t)
	scan(t, s, root)
	edit(t, root, "palette.go", "Base+iota", "10+Base+iota")
	changed := scan(t, s, root)
	want := []string{"auto:symbol:palette.go#Blue", "auto:symbol:palette.go#Red", "auto:symbol:palette.go#Color", "auto:test:color_test.go#TestColor", "auto:claim:color_test.go#TestColor"}
	if !slices.Equal(changed.StaleCone, want) {
		t.Fatalf("wrong cone for inherited value: %v", changed)
	}
	inv, err = autograph.Scan(root)
	check(t, err)
	_, err = autograph.Rebuild(s, inv)
	check(t, err)
	edit(t, root, "palette.go", "    Blue", "    _\n    Blue")
	r := scan(t, s, root)
	if !slices.Equal(r.StaleCone, slices.Delete(slices.Clone(want), 1, 2)) {
		t.Fatalf("iota position edit reached unrelated constants: %v", r)
	}
}

func TestImportPermutationChangesBindingDigest(t *testing.T) {
	root := t.TempDir()
	write(t, root, "go.mod", "module sample\n")
	write(t, root, "one/values.go", "package values\nfunc Value() int { return 9 }")
	write(t, root, "two/values.go", "package values\nfunc Value() int { return 2 }")
	write(t, root, "run.go", `package main
import a "sample/one"
import b "sample/two"
func Difference() int {return a.Value()-b.Value()}
func Fixed() int {return 3}
`)
	write(t, root, "defs.js", "export const high=9, low=2")
	write(t, root, "run.js", "import {high as a, low as b} from './defs'\nexport function diff(){return a-b}")
	s := memory(t)
	scan(t, s, root)
	edit(t, root, "run.go", "a \"sample/one\"\nimport b", "b \"sample/one\"\nimport a")
	edit(t, root, "run.js", "high as a, low as b", "low as a, high as b")
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, []string{"auto:symbol:run.go#Difference", "auto:symbol:run.js#diff"}) {
		t.Fatal("permuted references disappeared", r)
	}
}

func TestRetiredTitleCannotBlockCurrentSymbol(t *testing.T) {
	root := t.TempDir()
	write(t, root, "a.js", "test('step',()=>1)")
	s := memory(t)
	scan(t, s, root)
	write(t, root, "a.js", "function step(){return 3}\ntest('step',()=>step())")
	inv, err := autograph.Scan(root)
	check(t, err)
	_, err = autograph.Rebuild(s, inv)
	check(t, err)
	c, err := autograph.DeriveClaim(s, "new", "Use `a.js#step` now")
	check(t, err)
	if len(c.Requires) != 1 || c.Requires[0].ID != "auto:symbol:a.js#step" {
		t.Fatal(c)
	}
}
