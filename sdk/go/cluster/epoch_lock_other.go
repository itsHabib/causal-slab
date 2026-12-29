//go:build !darwin && !linux && !dragonfly && !freebsd && !netbsd && !openbsd

package cluster

import (
	"errors"
	"os"
)

func lockEpochFile(*os.File, bool) error {
	return errors.New("cluster: epoch WAL needs a platform with exclusive file locking and directory sync")
}
