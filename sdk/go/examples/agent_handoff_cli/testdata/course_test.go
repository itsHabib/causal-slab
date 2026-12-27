package catalog

import (
	"testing"
	"testing/fstest"
)

// The pack names and contents exist only in memory.
func TestCourseLookup(t *testing.T) {
	packs := fstest.MapFS{
		"packs/a/pack.json": {Data: []byte(`{"slug":"demo-graphs","order":2}`)},
		"packs/b/pack.json": {Data: []byte(`{"slug":"demo-trees","order":1}`)},
	}
	all, err := LoadAll(packs)
	if err != nil || len(all) != 2 || all[0].Slug != "demo-trees" {
		t.Fatal("expected both courses in catalog order")
	}
	if _, err := BySlug(packs, "demo-graphs"); err != nil {
		t.Fatal("exact lookup failed")
	}
	got, err := BySlug(packs, "  DeMo-GraPhs  ")
	if err != nil || got.Slug != "demo-graphs" {
		t.Fatal("exact lookup passed but mixed-case lookup failed")
	}
}
