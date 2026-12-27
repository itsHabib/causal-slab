package ecs

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// Exercise the native format even in -race builds. Open must retain the
// format across rebuilds, including a journal with no commits yet.
func TestJournalReopenAcrossBuilds(t *testing.T) {
	path := filepath.Join(t.TempDir(), "native.db")
	j, err := openFileJournal(path, "root", true)
	if err != nil {
		t.Fatal(err)
	}
	if err := j.close(); err != nil {
		t.Fatal(err)
	}
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if _, err = s.ObserveFact("spec", "v1"); err != nil {
		t.Fatal(err)
	}
	if err = s.Close(); err != nil {
		t.Fatal(err)
	}
	j, err = openFileJournal(path, "root", false)
	if err != nil {
		t.Fatal(err)
	}
	defer j.close()
	head, _, err := j.latest()
	if err != nil || head.revision != 1 {
		t.Fatalf("reopen got %+v, %v", head, err)
	}
	s, err = Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if s.StoreRevision() != 1 {
		t.Fatal("lost first revision")
	}
	if _, err = s.ObserveFact("spec", "v2"); err != nil {
		t.Fatal(err)
	}
	head, _, err = j.latest()
	if err != nil || head.revision != 2 {
		t.Fatalf("refresh got %+v, %v", head, err)
	}
}

// Every prefix of the second append must recover exactly the first state.
// Test the scanner directly to avoid doing hundreds of fsyncs.
func TestJournalEveryCrashBoundary(t *testing.T) {
	path := filepath.Join(t.TempDir(), "crash.db")
	db, err := openFileJournal(path, "root", true)
	if err != nil {
		t.Fatal(err)
	}
	defer db.close()
	j := db.(*fileJournal)
	one := `{"session":"root","revision":1}`
	two := `{"session":"root","revision":2,"payload":"SLABEND1"}`
	old := journalHead{1, digest(one)}
	if err = db.append(journalHead{}, one, old.checksum); err != nil {
		t.Fatal(err)
	}
	st, err := j.f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	if err = db.append(old, two, digest(two)); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for n := st.Size(); n < int64(len(raw)); n++ {
		r, end, err := j.head(n)
		if err != nil || r.journalHead != old || r.data != one || end != st.Size() {
			t.Fatalf("cut %d: revision=%d, end=%d, err=%v", n, r.revision, end, err)
		}
	}
	// A damaged marker, length, checksum, payload or footer is not a crash.
	for _, offset := range []int64{0, 8, 16, 24, headerSize, int64(len(raw)) - st.Size() - 1} {
		i := st.Size() + offset
		if _, err := j.f.WriteAt([]byte{raw[i] ^ 1}, i); err != nil {
			t.Fatal(err)
		}
		if _, _, err = db.latest(); !errors.Is(err, ErrStoreCorrupt) {
			t.Fatalf("damage at %d: %v", i, err)
		}
		if err = db.append(old, two, digest(two)); !errors.Is(err, ErrStoreCorrupt) {
			t.Fatalf("append after damage at %d: %v", i, err)
		}
		if _, err := j.f.WriteAt(raw[i:i+1], i); err != nil {
			t.Fatal(err)
		}
	}
	after, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(after, raw) {
		t.Fatalf("altered journal, %v", err)
	}
}

// Concurrent openers must initialize one file, even if the caller has
// already created it (for example with CreateTemp).
func TestJournalConcurrentFirstOpen(t *testing.T) {
	for _, name := range []string{"empty", "new"} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "created.db")
			if name == "empty" {
				if err := os.WriteFile(path, nil, 0600); err != nil {
					t.Fatal(err)
				}
			}
			start := make(chan struct{})
			results := make(chan error, 4)
			for range cap(results) {
				go func() {
					<-start
					s, err := Open(path)
					if err == nil {
						err = s.Close()
					}
					results <- err
				}()
			}
			close(start)
			for range cap(results) {
				if err := <-results; err != nil {
					t.Error(err)
				}
			}
		})
	}
}

func TestJournalHeaderAndSequence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sequence.db")
	j, err := openFileJournal(path, "root", true)
	if err != nil {
		t.Fatal(err)
	}
	defer j.close()
	record := `{"session":"root","revision":1}`
	if err := j.append(journalHead{}, record, digest(record)); err != nil {
		t.Fatal(err)
	}
	first, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	peer, err := openFileJournal(path, "peer", false)
	if err != nil {
		t.Fatal(err)
	}
	defer peer.close()
	other := `{"session":"peer","revision":1}`
	if err := peer.append(journalHead{}, other, digest(other)); err != nil {
		t.Fatal(err)
	}
	head := journalHead{1, digest(record)}
	second := `{"session":"root","revision":2}`
	if err := j.append(head, second, digest(second)); err != nil {
		t.Fatal(err)
	}
	if got, _, err := j.latest(); err != nil || got.revision != 2 {
		t.Fatalf("interleaved: %+v, %v", got, err)
	}
	f := j.(*fileJournal).f
	if _, err := f.WriteAt([]byte("wrongfmt"), 0); err != nil {
		t.Fatal(err)
	}
	if _, _, err := j.latest(); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatalf("damaged file header: %v", err)
	}
	if _, err := f.WriteAt(first[:fileHeaderSize], 0); err != nil {
		t.Fatal(err)
	}
	end, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteAt(first[fileHeaderSize:], end.Size()); err != nil {
		t.Fatal(err)
	}
	if _, _, err := j.latest(); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatalf("replayed revision: %v", err)
	}
	if err := j.append(head, second, digest(second)); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatalf("append after replay: %v", err)
	}
	if _, err := f.WriteAt([]byte(frameMagic[:2]), end.Size()+int64(len(first)-fileHeaderSize)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := j.latest(); !errors.Is(err, ErrStoreCorrupt) {
		t.Fatalf("replay before torn tail: %v", err)
	}
}
