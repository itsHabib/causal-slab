//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package main

import (
	"errors"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func pipeEnds(raw string) (*os.File, *os.File, error) {
	read, write, ok := strings.Cut(raw, ":")
	a, errA := strconv.Atoi(read)
	b, errB := strconv.Atoi(write)
	if !ok || errA != nil || errB != nil || a < 3 || b < 3 || a == b {
		return nil, nil, errors.New("expected distinct readFD:writeFD")
	}
	// Ordinary inherited pipe descriptors may be blocking. Make them
	// pollable before os.NewFile so cancellation interrupts a stalled peer.
	for _, fd := range []int{a, b} {
		var st syscall.Stat_t
		if err := syscall.Fstat(fd, &st); err != nil || st.Mode&syscall.S_IFMT != syscall.S_IFIFO {
			return nil, nil, errors.New("expected OS pipes")
		}
	}
	for _, fd := range []int{a, b} {
		if err := syscall.SetNonblock(fd, true); err != nil {
			return nil, nil, err
		}
	}
	r, w := os.NewFile(uintptr(a), "replica-in"), os.NewFile(uintptr(b), "replica-out")
	if r.SetReadDeadline(time.Time{}) != nil || w.SetWriteDeadline(time.Time{}) != nil {
		r.Close()
		w.Close()
		return nil, nil, errors.New("replica pipes must support deadlines")
	}
	return r, w, nil
}
