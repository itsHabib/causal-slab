//go:build !cgo

package ecs

func openJournal(string, string) (journal, error) { return nil, ErrStoreUnavailable }
