//go:build !cgo

package ecs

func openJournal(path, session string) (journal, error) {
	return openFileJournal(path, session, true)
}
