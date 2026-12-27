//go:build !darwin && !linux && !dragonfly && !freebsd && !netbsd && !openbsd && !windows

package ecs

import "os"

// Fail closed on ports without a process-safe journal lock.
func lockJournal(*os.File, bool) error { return ErrStoreUnavailable }
func syncJournalDir(string) error      { return ErrStoreUnavailable }
