package repobridge

import (
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func TestGoSymbols(t *testing.T) {
	const path = "src/a #.go"
	const file = "repo:file:src/a%20%23.go"
	const prefix = "repo:symbol:src/a%20%23.go#"
	const head = "package p\ntype Box[T any] struct{ value T }\n"
	const first = "func Identity[T any](v T) T { return v }"
	const sibling = "func (b *Box[T]) Value() T { return b.value }"
	for _, mode := range []string{"map", "git"} {
		t.Run(mode, func(t *testing.T) {
			s := newSlab(t)
			var root, target string
			if mode == "git" {
				root = repo(t)
				target = filepath.Join(root, path)
				check(t, os.WriteFile(target, nil, 0600))
				git(t, root, "add", "--", path)
				check(t, os.WriteFile(filepath.Join(root, "untracked.go"), []byte("broken"), 0600))
			}
			scan := func(data []byte, opts Options) Report {
				t.Helper()
				var r Report
				var err error
				if mode == "git" {
					if data == nil {
						check(t, os.Remove(target))
					} else {
						check(t, os.WriteFile(target, data, 0600))
					}
					r, err = SyncRepoWithOptions(s, root, opts)
				} else {
					r, err = SyncFiles(s, map[string][]byte{path: data}, opts)
				}
				check(t, err)
				return r
			}
			assertFacts := func(wantFile, wantFirst, wantSibling string) {
				t.Helper()
				facts, _, _ := s.Snapshot()
				got := map[string]string{}
				for _, f := range facts {
					got[f.ID] = f.Content
				}
				want := map[string]string{file: wantFile, prefix + "Identity": wantFirst, prefix + "Box.Value": wantSibling}
				if !maps.Equal(got, want) {
					t.Fatalf("got facts %v, want %v", got, want)
				}
			}
			initial := []byte(head + first + "\n" + sibling + "\n")
			if r := scan(initial, Options{}); len(r.Changed) != 1 || r.Changed[0].ID != file {
				t.Fatal("unexpected default discovery", r)
			}
			auto := Options{AutoSymbols: true}
			r := scan(initial, auto)
			if len(r.Changed) != 2 || len(r.Unparsed) != 0 {
				t.Fatal(r)
			}
			assertFacts(digest(initial), digest([]byte(first)), digest([]byte(sibling)))
			claim(t, s, "edited", prefix+"Identity")
			claim(t, s, "unchanged", prefix+"Box.Value")
			edit := []byte(strings.Replace(string(initial), "return v", "return (v)", 1))
			r = scan(edit, auto)
			want := []ecs.Revision{{ID: file, Rev: 2}, {ID: prefix + "Identity", Rev: 2}}
			if !slices.Equal(r.Changed, want) || !slices.Equal(r.StaleCone, []string{"edited"}) {
				t.Fatal("editing one function also changed its sibling", r)
			}
			one := []byte(head + sibling + "\n")
			scan(one, auto)
			assertFacts(digest(one), deleted, digest([]byte(sibling)))
			broken := append(one, "func Incomplete("...)
			r = scan(broken, auto)
			if !slices.Equal(r.Unparsed, []string{path}) || !slices.Contains(r.StaleCone, "unchanged") {
				t.Fatal("partial syntax tree retained", r)
			}
			assertFacts(digest(broken), deleted, deleted)
			if r = scan(broken, auto); len(r.Changed) != 0 || !slices.Equal(r.Unparsed, []string{path}) {
				t.Fatal("replaying broken source", r)
			}
			atLimit := append(one, strings.Repeat(" ", maxGoBytes-len(one))...)
			scan(atLimit, auto)
			assertFacts(digest(atLimit), deleted, digest([]byte(sibling)))
			over := append(atLimit, ' ')
			if r = scan(over, auto); !slices.Equal(r.Unparsed, []string{path}) {
				t.Fatal("oversize source", r)
			}
			assertFacts(digest(over), deleted, deleted)
			scan(initial, auto)
			scan(nil, auto)
			assertFacts(deleted, deleted, deleted)
		})
	}
}

func TestGoSymbolInventory(t *testing.T) {
	s := newSlab(t)
	files := map[string][]byte{
		"z.go":     []byte("package p\nfunc f() {}\nfunc init() {}\nfunc init() {}"),
		"a.go":     []byte("package p\nfunc (X) F() {}\nfunc (*X) F() {}"),
		"b.go":     []byte("package p\nfunc (x Pair[A, B]) F() {}\nfunc (X) F() {}"),
		"c.go":     []byte("invalid"),
		"other.py": []byte("package p\nfunc f() {}"),
	}
	explicit := Symbols{"a.go": {"manual": []byte("value")}, "c.go": {}}
	r, err := SyncFiles(s, files, Options{AutoSymbols: true, Symbols: explicit})
	check(t, err)
	if !slices.Equal(r.Unparsed, []string{"z.go"}) || len(r.Changed) != len(files)+3 {
		t.Fatal(r)
	}
	for _, id := range []string{"repo:symbol:a.go#manual", "repo:symbol:b.go#Pair.F", "repo:symbol:b.go#X.F"} {
		if _, ok := s.CurrentRevision(id); !ok {
			t.Fatal("missing", id)
		}
	}
	r, err = SyncFiles(s, files, Options{AutoSymbols: true})
	check(t, err)
	if !slices.Equal(r.Unparsed, []string{"a.go", "c.go", "z.go"}) ||
		!slices.Equal(r.Changed, []ecs.Revision{{ID: "repo:symbol:a.go#manual", Rev: 2}}) {
		t.Fatal("ambiguous declaration or stale manual symbol", r)
	}
	out, err := json.Marshal(Report{})
	check(t, err)
	if strings.Contains(string(out), "unparsed") {
		t.Fatal("changed default report shape", string(out))
	}
}
