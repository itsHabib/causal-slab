//go:build !cgo

package ecs

func openBackend(path, session string) (journal, error) {
	return openFileJournal(path, session, true)
}
