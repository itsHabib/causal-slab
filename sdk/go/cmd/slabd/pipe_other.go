//go:build !darwin && !linux && !dragonfly && !freebsd && !netbsd && !openbsd

package main

import (
	"errors"
	"os"
)

func pipeEnds(string) (*os.File, *os.File, error) {
	return nil, nil, errors.New("replication needs Unix pipes and durable file locking")
}
