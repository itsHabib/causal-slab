//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package ecs

import (
	"errors"
	"os"
	"path/filepath"
	"syscall"
)

func lockJournal(f *os.File, lock bool) error {
	op := syscall.LOCK_EX
	if !lock {
		op = syscall.LOCK_UN
	}
	for {
		err := syscall.Flock(int(f.Fd()), op)
		if err != syscall.EINTR {
			return err
		}
	}
}

func syncJournalDir(path string) error {
	d, err := os.Open(path)
	if err != nil {
		return err
	}
	return errors.Join(d.Sync(), d.Close())
}

// Directory locks cover creation only. They keep raw descriptors away
// from SQLite files, where closing one can drop a process's record locks.
func lockCreation(path string) (*os.File, error) {
	d, err := os.Open(filepath.Dir(path))
	if err != nil {
		return nil, err
	}
	if err := lockJournal(d, true); err != nil {
		return nil, errors.Join(err, d.Close())
	}
	return d, nil
}
