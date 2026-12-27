//go:build cgo

package ecs

import "testing"

func checkStoreAppendFailure(t *testing.T, s *Slab) {
	t.Helper()
	j := s.store.db.(*sqliteJournal)
	checkStore(t, j.exec("CREATE TRIGGER refuse BEFORE INSERT ON slab_journal BEGIN SELECT RAISE(ABORT, 'denied'); END"))
	if f, err := s.ObserveFact("file", "two"); err == nil || f.Rev != 0 {
		t.Fatal("insert failure returned a speculative fact")
	}
	if b, err := s.Pack("rejected"); err == nil || b.Prompt != "" {
		t.Fatal("insert failure returned a speculative plan")
	}
	checkStore(t, j.exec("DROP TRIGGER refuse"))
	checkStore(t, j.exec("CREATE TRIGGER skip BEFORE INSERT ON slab_journal BEGIN SELECT RAISE(IGNORE); END"))
	if err := s.PinInvariant("skipped", "not committed"); err == nil || s.StoreRevision() != 1 {
		t.Fatal("ignored insert published a phantom revision")
	}
	checkStore(t, j.exec("DROP TRIGGER skip"))
}
