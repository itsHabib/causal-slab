package ecs

import (
	"os"
	"syscall"
	"unsafe"
)

var (
	kernel32     = syscall.NewLazyDLL("kernel32.dll")
	lockFileEx   = kernel32.NewProc("LockFileEx")
	unlockFileEx = kernel32.NewProc("UnlockFileEx")
)

// Use a byte beyond EOF so a concurrent format probe can read the header.
func lockJournal(f *os.File, lock bool) error {
	return lockByte(f, lock, 0)
}

func lockByte(f *os.File, lock bool, offset uint32) error {
	o := syscall.Overlapped{OffsetHigh: 0x7fffffff, Offset: offset}
	var ok uintptr
	var err error
	if lock {
		const exclusive = 2
		ok, _, err = lockFileEx.Call(f.Fd(), exclusive, 0, 1, 0, uintptr(unsafe.Pointer(&o)))
	} else {
		ok, _, err = unlockFileEx.Call(f.Fd(), 0, 1, 0, uintptr(unsafe.Pointer(&o)))
	}
	if ok == 0 {
		return err
	}
	return nil
}

// Windows flushes file data with File.Sync. There is no directory fsync.
func syncJournalDir(string) error { return nil }

// Windows byte-range locks are per handle. Reserve a second byte for
// initialization so the new journal can lock its first byte independently.
func lockCreation(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0600)
	if err != nil {
		return nil, err
	}
	if err := lockByte(f, true, 1); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}
