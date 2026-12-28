package autograph

import (
	"testing"
	"unicode/utf8"
)

// Incomplete edits can arrive at every token boundary. Either reject the
// entire module or produce a self-consistent, serializable inventory.
func FuzzScriptInventory(f *testing.F) {
	for _, seed := range []string{
		`export function verify<T>(x:T) { return /[{}]/.test(String(x)) }`,
		`describe("suite", () => { it.skip("one", () => {}); })`,
		`class A { n = 1; read(){ return this.n } }`,
		`import {run as probe} from "./source"; export default () => probe()`,
		`module.exports = { test: evaluate }`,
		"const label = `literal ${call(1)}`;",
		"export const x = () => { /*",
	} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, source string) {
		if !utf8.ValidString(source) || len(source) > maxSource {
			return
		}
		graph := jsGraph{}
		if !graph.parse("case.ts", []byte(source)) {
			if len(graph) != 0 {
				t.Fatal("retained a partial parse")
			}
			return
		}
		inv := Inventory{Files: map[string]string{"case.ts": digest([]byte(source))}, Symbols: map[string]Symbol{}}
		graph.resolve(inv.Symbols)
		if _, err := inv.facts(); err != nil {
			t.Fatal(err)
		}
	})
}

func TestReceiverReexportCycle(t *testing.T) {
	graph := jsGraph{}
	if !graph.parse("loop.ts", []byte(`import * as self from "./loop"
export const value = new self.value.nested()
export function run() {return value.read()}
`)) {
		t.Fatal("unexpected syntax failure")
	}
	symbols := map[string]Symbol{}
	graph.resolve(symbols)
	if len(symbols) != 2 {
		t.Fatal(symbols)
	}
}
