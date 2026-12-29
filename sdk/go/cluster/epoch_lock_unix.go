//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package cluster

import (
	"os"
	"syscall"
)

func lockEpochFile(f *os.File, wait bool) error {
	mode := syscall.LOCK_EX
	if !wait {
		mode |= syscall.LOCK_NB
	}
	for {
		err := syscall.Flock(int(f.Fd()), mode)
		if err != syscall.EINTR {
			return err
		}
	}
}
