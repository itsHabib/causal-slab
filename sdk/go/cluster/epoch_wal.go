package cluster

import (
	"bufio"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
)

// Every frame starts with magic/version, length and its complement, LSN,
// history ID, kind and CRC32C of the preceding fields and the payload.
// The segment header binds the file to a writer and the last compacted LSN.
// A group becomes replayable only at its final matching barrier.
const (
	segment byte = 1 + iota
	boot
	register
	link
	invalidate
	commit
	factState
	barrier
	snapshot
	termPromote // TERM_PROMOTE, durably advances both leader term and boot generation
	replicaSegment
	installSegment // one self-contained checkpoint during standby installation
	frameSize      = 41
	maxSnapshot    = 256 << 20
	maxGroup       = 64
)

var (
	castagnoli = crc32.MakeTable(crc32.Castagnoli)
	errWAL     = errors.New("cluster: corrupt or mismatched epoch log")
)

type epochWAL struct {
	f          *os.File
	path       string
	history    [16]byte
	identity   string
	snapshot   string
	checkpoint os.FileInfo
	size       int64
	replicated bool
	bounds     []walBound // segment base followed by committed group boundaries
}

type walBound struct {
	lsn, term uint64
	end       int64
}

func (w *epochWAL) mark(lsn, term uint64) {
	if w.replicated {
		w.bounds = append(w.bounds, walBound{lsn, term, w.size})
	}
}

func (w *epochWAL) header(lsn uint64) []byte {
	kind := segment
	if w.replicated {
		kind = replicaSegment
	}
	return w.frame(nil, lsn, kind, []byte(w.identity))
}

type walFrame struct {
	history [16]byte
	seq     uint64
	kind    byte
	data    []byte
}

func (w *epochWAL) frame(buf []byte, seq uint64, kind byte, data []byte) []byte {
	start := len(buf)
	buf = append(buf, "CSW1"...)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(len(data)))
	buf = binary.LittleEndian.AppendUint32(buf, ^uint32(len(data)))
	buf = binary.LittleEndian.AppendUint64(buf, seq)
	buf = append(buf, w.history[:]...)
	buf = append(buf, kind)
	crc := crc32.Update(crc32.Checksum(buf[start:], castagnoli), castagnoli, data)
	buf = binary.LittleEndian.AppendUint32(buf, crc)
	return append(buf, data...)
}

func readFrame(r io.Reader, limit int) (walFrame, error) {
	var h [frameSize]byte
	var f walFrame
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return f, err
	}
	n := binary.LittleEndian.Uint32(h[4:8])
	if string(h[:4]) != "CSW1" || n > uint32(limit) || n != ^binary.LittleEndian.Uint32(h[8:12]) {
		return f, errWAL
	}
	f.seq = binary.LittleEndian.Uint64(h[12:20])
	copy(f.history[:], h[20:36])
	f.kind = h[36]
	f.data = make([]byte, n)
	if _, err := io.ReadFull(r, f.data); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return f, err
	}
	crc := crc32.Update(crc32.Checksum(h[:37], castagnoli), castagnoli, f.data)
	if crc != binary.LittleEndian.Uint32(h[37:]) {
		return f, errWAL
	}
	return f, nil
}

// Names are length-prefixed UTF-8 (at most 128 bytes). The rest of a
// commit payload is the value. Registration uses the rest for parent IDs.
func (c change) encode() []byte {
	switch c.kind {
	case termPromote:
		return binary.LittleEndian.AppendUint64(nil, c.term)
	case boot:
		return nil
	case factState:
		return []byte(c.value)
	}
	b := append([]byte{byte(len(c.id))}, c.id...)
	for _, p := range c.parents {
		b = append(append(b, byte(len(p))), p...)
	}
	return append(b, c.value...)
}

func (f walFrame) decode() (change, error) {
	c := change{kind: f.kind}
	b := f.data
	switch f.kind {
	case termPromote:
		if len(b) != 8 {
			return c, errWAL
		}
		c.term = binary.LittleEndian.Uint64(b)
		return c, nil
	case boot:
		if len(b) != 0 {
			return c, errWAL
		}
		return c, nil
	case factState:
		c.value = string(b)
		return c, nil
	}
	if len(b) == 0 || int(b[0]) >= len(b) {
		return c, errWAL
	}
	n := int(b[0]) + 1
	c.id, b = string(b[1:n]), b[n:]
	switch f.kind {
	case register:
		for len(b) > 0 {
			if int(b[0]) >= len(b) || len(c.parents) >= maxInputs {
				return c, errWAL
			}
			n = int(b[0]) + 1
			c.parents = append(c.parents, string(b[1:n]))
			b = b[n:]
		}
	case link, commit:
		c.value = string(b)
	case invalidate:
		if len(b) != 0 {
			return c, errWAL
		}
	default:
		return c, errWAL
	}
	return c, nil
}

func (w *epochWAL) appendGroup(last, term uint64, ops []change) error {
	if err := w.checkPath(); err != nil {
		return err
	}
	if w.checkpoint != nil {
		if err := w.checkSnapshot(); err != nil {
			return err
		}
	}
	var data []byte
	first := last - uint64(len(ops)) + 1
	for i, op := range ops {
		data = w.frame(data, first+uint64(i), op.kind, op.encode())
	}
	data = w.frame(data, last, barrier, []byte{byte(len(ops))})
	if err := w.appendBytes(data); err != nil {
		return err
	}
	w.mark(last, term)
	return nil
}

func (w *epochWAL) appendBytes(data []byte) error {
	if _, err := w.f.WriteAt(data, w.size); err != nil {
		return err
	}
	w.size += int64(len(data))
	return w.f.Sync()
}

func openWAL(c Config, g *epochGraph, history [16]byte) (_ *epochWAL, torn int64, err error) {
	path, err := filepath.Abs(c.WAL)
	if err != nil {
		return nil, 0, err
	}
	w := &epochWAL{path: path, identity: c.ID + "\x00" + c.Cluster, replicated: c.Role != ""}
	if c.Snapshot != "" {
		w.snapshot, err = filepath.Abs(c.Snapshot)
		if err != nil {
			return nil, 0, err
		}
		if w.snapshot == path {
			return nil, 0, errWAL
		}
	}
	// Reject special files and aliases before any truncation or rotation.
	if st, e := os.Lstat(path); e == nil && !st.Mode().IsRegular() {
		return nil, 0, errWAL
	}
	w.f, err = os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, 0, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, w.f.Close())
		}
	}()
	if err = lockEpochFile(w.f, false); err != nil {
		return nil, 0, err
	}
	st, err := w.f.Stat()
	if err != nil {
		return nil, 0, err
	}
	w.size = st.Size()
	if err = w.checkPath(); err != nil {
		return nil, 0, err
	}
	if st.Size() == 0 {
		w.history = history
		if history == ([16]byte{}) {
			if _, err = rand.Read(w.history[:]); err != nil {
				return nil, 0, err
			}
		}
		if err = w.loadSnapshot(g); err != nil {
			return nil, 0, err
		}
		if w.checkpoint != nil {
			return nil, 0, errWAL
		}
		header := w.header(0)
		if _, err = w.f.WriteAt(header, 0); err != nil {
			return nil, 0, err
		}
		w.size = int64(len(header))
		w.mark(0, 0)
		if w.replicated {
			if err = w.f.Sync(); err != nil {
				return nil, 0, err
			}
		}
		// The first boot sync will also flush the new segment header.
		if err = syncParent(path); err != nil {
			return nil, 0, err
		}
		return w, 0, nil
	}
	r := bufio.NewReaderSize(w.f, 64<<10)
	header, err := readFrame(r, 257)
	if err != nil || string(header.data) != w.identity ||
		(!w.replicated && header.kind != segment) ||
		(w.replicated && header.kind != replicaSegment && header.kind != installSegment) ||
		(history != ([16]byte{}) && history != header.history) {
		return nil, 0, errWAL
	}
	w.history = header.history
	w.size = int64(frameSize + len(header.data))
	if err = w.loadSnapshot(g); err != nil {
		return nil, 0, err
	}
	if header.kind == installSegment {
		// Recovery can see either the old pair or the complete embedded base.
		// Refinish the two normal checkpoint renames before serving.
		base, e := readFrame(r, maxSnapshot)
		if e != nil || w.size+int64(frameSize+len(base.data)) != st.Size() ||
			base.seq != header.seq || w.decodeCheckpoint(base, g) != nil {
			return nil, 0, errWAL
		}
		w.size = st.Size()
		if err = w.compact(g); err != nil {
			return nil, 0, err
		}
		return w, 0, nil
	}
	// A checkpoint can be newer than the on-disk segment header after
	// interrupted compaction. Only index boundaries at or after its LSN.
	if header.seq == g.sequence() {
		w.mark(header.seq, g.Term)
	}
	if err = w.replay(r, g, header.seq); err != nil {
		return nil, 0, err
	}
	torn = st.Size() - w.size
	if torn > 0 {
		// The boot barrier syncs both this truncate and the new generation.
		if err = w.f.Truncate(w.size); err != nil {
			return nil, 0, err
		}
	}
	return w, torn, nil
}

func (w *epochWAL) checkPath() error {
	file, err := w.f.Stat()
	if err != nil {
		return err
	}
	path, err := os.Lstat(w.path)
	if err != nil {
		return err
	}
	if !file.Mode().IsRegular() || !os.SameFile(file, path) || file.Size() != w.size {
		return errWAL
	}
	return nil
}

func (w *epochWAL) loadSnapshot(g *epochGraph) error {
	if w.snapshot == "" {
		return nil
	}
	st, err := os.Lstat(w.snapshot)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !st.Mode().IsRegular() || st.Size() > maxSnapshot+frameSize {
		return errWAL
	}
	f, err := os.Open(w.snapshot)
	if err != nil {
		return err
	}
	defer f.Close()
	frame, err := readFrame(f, maxSnapshot)
	if err != nil || frame.kind != snapshot || frame.history != w.history || int64(frameSize+len(frame.data)) != st.Size() {
		return errWAL
	}
	if err := w.decodeCheckpoint(frame, g); err != nil {
		return err
	}
	w.checkpoint = st
	return nil
}

func (w *epochWAL) decodeCheckpoint(frame walFrame, g *epochGraph) error {
	var snap epochGraph
	if frame.kind != snapshot || frame.history != w.history || decodeJSON(frame.data, &snap) != nil || snap.sequence() != frame.seq || snap.restore(g.Facts.Cluster) != nil ||
		w.replicated != (snap.Term > 0) {
		return errWAL
	}
	*g = snap
	return nil
}

// A new checkpoint must never silently overwrite someone else's file.
func (w *epochWAL) checkSnapshot() error {
	st, err := os.Lstat(w.snapshot)
	if errors.Is(err, os.ErrNotExist) && w.checkpoint == nil {
		return nil
	}
	if err != nil {
		return err
	}
	if w.checkpoint == nil || !os.SameFile(st, w.checkpoint) || st.Size() != w.checkpoint.Size() ||
		!st.ModTime().Equal(w.checkpoint.ModTime()) {
		return errWAL
	}
	return nil
}

func (w *epochWAL) replay(r io.Reader, g *epochGraph, base uint64) error {
	checkpoint := g.sequence()
	if base > checkpoint {
		return fmt.Errorf("%w: missing or old snapshot", errWAL)
	}
	seq, offset := base, w.size
	var pending []change
	for {
		f, err := readFrame(r, maxRPCBytes)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			break
		}
		if err != nil {
			return fmt.Errorf("WAL byte %d: %w", offset, err)
		}
		offset += int64(frameSize + len(f.data))
		if f.history != w.history {
			return errWAL
		}
		if f.kind != barrier {
			if (!w.replicated && f.kind == termPromote) || (w.replicated && seq == 0 && len(pending) == 0 && f.kind != termPromote) ||
				len(pending) >= maxGroup || f.seq != seq+uint64(len(pending))+1 {
				return errWAL
			}
			op, err := f.decode()
			if err != nil {
				return err
			}
			pending = append(pending, op)
			continue
		}
		if len(pending) == 0 || len(f.data) != 1 || int(f.data[0]) != len(pending) || f.seq != seq+uint64(len(pending)) {
			return errWAL
		}
		// A crash between the two renames leaves a newer snapshot over
		// the original log. Verify its prefix but never apply it twice.
		if f.seq > checkpoint {
			if seq < checkpoint {
				return errWAL
			}
			for _, op := range pending {
				changed, err := g.apply(op, nil)
				if err != nil || !changed {
					return errWAL
				}
			}
		}
		seq, w.size = f.seq, offset
		if seq >= checkpoint {
			w.mark(seq, g.Term)
		}
		pending = pending[:0]
	}
	if seq != g.sequence() {
		return errWAL
	}
	return nil
}

func syncParent(path string) error {
	dir, err := os.Open(filepath.Dir(path))
	if err != nil {
		return err
	}
	return errors.Join(dir.Sync(), dir.Close())
}

// Rename a synced file in the same directory, then sync the directory.
// Lock the replacement WAL before publishing it. The old lock remains held
// until the new name is durable, including across a second writer's open.
func replaceFile(path string, data []byte, locked bool) (*os.File, error) {
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*.tmp")
	if err != nil {
		return nil, err
	}
	name := f.Name()
	defer os.Remove(name)
	if locked {
		err = lockEpochFile(f, false)
	}
	if err == nil {
		_, err = f.Write(data)
	}
	if err == nil {
		err = f.Sync()
	}
	if err == nil {
		err = os.Rename(name, path)
	}
	if err == nil {
		err = syncParent(path)
	}
	if err != nil || !locked {
		return nil, errors.Join(err, f.Close())
	}
	return f, nil
}

func (w *epochWAL) compact(g *epochGraph) error {
	if err := w.checkPath(); err != nil {
		return err
	}
	data, err := json.Marshal(g)
	if err != nil {
		return err
	}
	if len(data) > maxSnapshot {
		return errors.New("cluster: snapshot too large")
	}
	// Different authorities may accidentally request the same brand new
	// snapshot name. Serialize the check and rename on the containing directory.
	dir, err := os.Open(filepath.Dir(w.snapshot))
	if err != nil {
		return err
	}
	defer dir.Close()
	if err = lockEpochFile(dir, true); err != nil {
		return err
	}
	if err = w.checkSnapshot(); err != nil {
		return err
	}
	if _, err = replaceFile(w.snapshot, w.frame(nil, g.sequence(), snapshot, data), false); err != nil {
		return err
	}
	w.checkpoint, err = os.Lstat(w.snapshot)
	if err != nil {
		return err
	}
	header := w.header(g.sequence())
	next, err := replaceFile(w.path, header, true)
	if err != nil {
		return err
	}
	old := w.f
	w.f, w.size = next, int64(len(header))
	w.bounds = nil
	w.mark(g.sequence(), g.Term)
	return old.Close()
}
