//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package cluster

import (
	"os"
	"syscall"
)

func lockEpochFile(f *os.File) error {
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err != syscall.EINTR {
			return err
		}
	}
}
