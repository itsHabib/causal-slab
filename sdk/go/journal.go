package ecs

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Native journals hold the same snapshot JSON as SQLite. Each record is
// [magic | size | ^size | SHA-256] [snapshot] [size | end magic]. The
// repeated length lets readers seek backwards from EOF. An incomplete
// last write has no valid footer and is never visible as a new revision.
const (
	fileMagic      = "CSLABW01"
	fileHeaderSize = 8
	frameMagic     = "SNAPSHOT"
	endMagic       = "SLABEND1"
	headerSize     = 8 + 8 + 8 + 32
	footerSize     = 8 + 8
	overhead       = headerSize + footerSize
)

type fileJournal struct {
	f       *os.File
	session string
}

// A static process and a SQLite process can race to create the same file.
// Their runtime locks are independent. Only the O_EXCL winner may initialize
// the format. Stat an existing file without disturbing SQLite's POSIX locks.
func reserveJournal(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0600)
	if !errors.Is(err, os.ErrExist) {
		return f, err
	}
	deadline := time.Now().Add(250 * time.Millisecond)
	for {
		st, err := os.Stat(path)
		if err != nil {
			return nil, err
		}
		if !st.Mode().IsRegular() {
			return nil, errors.New("ecs: journal requires a regular file")
		}
		if st.Size() > 0 {
			return nil, nil
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("%w: empty file, retry once initialized or choose a new path", ErrStoreUnavailable)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func openFileJournal(path, session string, create bool) (journal, error) {
	var f *os.File
	var err error
	if create {
		f, err = reserveJournal(path)
		if err != nil {
			return nil, err
		}
	}
	fresh := f != nil
	if !fresh {
		f, err = os.OpenFile(path, os.O_RDWR, 0)
		if err != nil {
			return nil, err
		}
	}
	j := &fileJournal{f: f, session: session}
	if err := j.locked(func(size int64) error {
		if size == 0 && fresh {
			if _, err := f.WriteAt([]byte(fileMagic), 0); err != nil {
				return err
			}
			if err := f.Sync(); err != nil {
				return err
			}
			return syncJournalDir(filepath.Dir(path))
		}
		return j.checkMagic()
	}); err != nil {
		return nil, errors.Join(err, f.Close())
	}
	return j, nil
}

func (j *fileJournal) checkMagic() error {
	var magic [fileHeaderSize]byte
	if _, err := j.f.ReadAt(magic[:], 0); err != nil && err != io.EOF {
		return err
	}
	if string(magic[:]) == "SQLite f" {
		return fmt.Errorf("%w: existing SQLite database needs a SQLite-enabled build", ErrStoreUnavailable)
	}
	if string(magic[:]) != fileMagic {
		return fmt.Errorf("%w: unknown journal format", ErrStoreCorrupt)
	}
	return nil
}

func (j *fileJournal) close() error { return j.f.Close() }

// Slab.mu serializes calls on a handle. The OS lock serializes separate
// handles and processes and is released by the kernel on process death.
func (j *fileJournal) locked(fn func(int64) error) (err error) {
	if err = lockJournal(j.f, true); err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lockJournal(j.f, false)) }()
	st, err := j.f.Stat()
	if err != nil {
		return err
	}
	if !st.Mode().IsRegular() {
		return errors.New("ecs: journal requires a regular file")
	}
	current, err := os.Stat(j.f.Name())
	if err != nil {
		return err
	}
	if !os.SameFile(st, current) {
		return fmt.Errorf("%w: journal file replaced", ErrStoreCorrupt)
	}
	return fn(st.Size())
}

type frame struct {
	journalHead
	session, data string
}

func footer(n uint64) []byte {
	return append(binary.LittleEndian.AppendUint64(nil, n), endMagic...)
}

// readFrame returns next == start only for a torn final append. Damaged
// complete records are errors, including a flipped bit in the size field.
func (j *fileJournal) readFrame(start, end int64) (frame, int64, error) {
	var h [headerSize]byte
	have := min(end-start, int64(headerSize))
	if _, err := j.f.ReadAt(h[:have], start); err != nil {
		return frame{}, start, err
	}
	if string(h[:min(have, 8)]) != frameMagic[:min(have, 8)] {
		return frame{}, start, fmt.Errorf("%w: frame marker at %d", ErrStoreCorrupt, start)
	}
	if have < 24 {
		return frame{}, start, nil
	}
	n := binary.LittleEndian.Uint64(h[8:16])
	if n == 0 || n != ^binary.LittleEndian.Uint64(h[16:24]) {
		return frame{}, start, fmt.Errorf("%w: frame size at %d", ErrStoreCorrupt, start)
	}
	if have < headerSize || n > uint64(end-start-headerSize) {
		return frame{}, start, nil
	}
	// Stream from disk instead of trusting an on-disk size as an allocation.
	var buf strings.Builder
	if _, err := io.CopyN(&buf, io.NewSectionReader(j.f, start+headerSize, int64(n)), int64(n)); err != nil {
		return frame{}, start, err
	}
	data := buf.String()
	sum := hex.EncodeToString(h[24:])
	if digest(data) != sum {
		return frame{}, start, fmt.Errorf("%w: checksum at %d", ErrStoreCorrupt, start)
	}
	pos := start + headerSize + int64(n)
	var tail [footerSize]byte
	count := min(end-pos, int64(footerSize))
	if _, err := j.f.ReadAt(tail[:count], pos); err != nil {
		return frame{}, start, err
	}
	if !bytes.Equal(tail[:count], footer(n)[:count]) {
		return frame{}, start, fmt.Errorf("%w: commit marker at %d", ErrStoreCorrupt, start)
	}
	if count < footerSize {
		return frame{}, start, nil
	}
	var meta struct {
		Session  string
		Revision int64
	}
	if err := json.Unmarshal([]byte(data), &meta); err != nil || meta.Session == "" || meta.Revision <= 0 {
		return frame{}, start, fmt.Errorf("%w: metadata at %d", ErrStoreCorrupt, start)
	}
	return frame{journalHead{meta.Revision, sum}, meta.Session, data}, pos + footerSize, nil
}

// Find the latest complete snapshot for this session. Check its two newest
// revisions, even if other sessions wrote between them. When the last
// footer is missing or invalid we must distinguish a tear from damage.
func (j *fileJournal) head(size int64) (frame, int64, error) {
	if err := j.checkMagic(); err != nil {
		return frame{}, 0, err
	}
	var newest frame
	for end := size; end > fileHeaderSize; {
		var tail [footerSize]byte
		if end-fileHeaderSize < overhead {
			return j.scan(size)
		}
		if _, err := j.f.ReadAt(tail[:], end-footerSize); err != nil {
			return frame{}, 0, err
		}
		n := binary.LittleEndian.Uint64(tail[:8])
		if string(tail[8:]) != endMagic || n > uint64(end-fileHeaderSize-overhead) {
			return j.scan(size)
		}
		start := end - overhead - int64(n)
		r, next, err := j.readFrame(start, end)
		if err != nil || next != end {
			// A partial payload can itself end with the marker bytes.
			return j.scan(size)
		}
		if r.session == j.session {
			if newest.revision != 0 {
				if r.revision != newest.revision-1 {
					return frame{}, 0, fmt.Errorf("%w: invalid revision sequence", ErrStoreCorrupt)
				}
				return newest, size, nil
			}
			newest = r
		}
		end = start
	}
	if newest.revision > 1 {
		return frame{}, 0, fmt.Errorf("%w: missing previous revision", ErrStoreCorrupt)
	}
	return newest, size, nil
}

func (j *fileJournal) scan(size int64) (frame, int64, error) {
	var last frame
	pos := int64(fileHeaderSize)
	for pos < size {
		r, next, err := j.readFrame(pos, size)
		if err != nil {
			return frame{}, 0, err
		}
		if next == pos {
			break
		}
		if r.session == j.session {
			if r.revision != last.revision+1 {
				return frame{}, 0, fmt.Errorf("%w: invalid revision sequence", ErrStoreCorrupt)
			}
			last = r
		}
		pos = next
	}
	return last, pos, nil
}

func (j *fileJournal) latest() (h journalHead, data string, err error) {
	err = j.locked(func(size int64) error {
		r, _, err := j.head(size)
		h, data = r.journalHead, r.data
		return err
	})
	return
}

func (j *fileJournal) append(previous journalHead, data, checksum string) error {
	n := uint64(len(data))
	raw := make([]byte, 0, len(data)+overhead)
	raw = append(raw, frameMagic...)
	raw = binary.LittleEndian.AppendUint64(raw, n)
	raw = binary.LittleEndian.AppendUint64(raw, ^n)
	raw, err := hex.AppendDecode(raw, []byte(checksum))
	if err != nil || len(raw) != headerSize {
		return ErrStoreCorrupt
	}
	raw = append(raw, data...)
	raw = append(raw, footer(n)...)
	return j.locked(func(size int64) error {
		r, pos, err := j.head(size)
		if err != nil {
			return err
		}
		if err = previous.match(r.journalHead); err != nil {
			return err
		}
		if pos < size {
			// Discard only the uncommitted suffix, under the writer lock.
			if err = j.f.Truncate(pos); err != nil {
				return err
			}
			if err = j.f.Sync(); err != nil {
				return err
			}
		}
		if _, err = j.f.WriteAt(raw, pos); err == nil {
			err = j.f.Sync()
		}
		if err != nil {
			return errors.Join(err, j.f.Truncate(pos), j.f.Sync())
		}
		return nil
	})
}
