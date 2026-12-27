//go:build !cgo

package ecs

func openJournal(string) (journal, error) { return nil, ErrStoreUnavailable }
