//go:build !cgo

package ecs

import (
	"errors"
	"testing"
)

func TestStoreUnavailableWithoutCGO(t *testing.T) {
	if _, err := Open("store.db"); !errors.Is(err, ErrStoreUnavailable) {
		t.Fatal(err)
	}
	s, err := NewSlab(4096, 64, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Update(func(tx *Slab) error {
		_, err := tx.ObserveFact("test", "in memory")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.CurrentRevision("test"); !ok || s.StorePath() != "" || s.StoreRevision() != 0 {
		t.Fatal("in-memory slab lost state")
	}
}
