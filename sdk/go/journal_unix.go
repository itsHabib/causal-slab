//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package ecs

import (
	"errors"
	"os"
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
