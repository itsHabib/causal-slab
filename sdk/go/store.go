package ecs

import (
	"errors"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"
)

var (
	// ErrStoreConflict means a different writer committed first. Refresh and
	// re-evaluate the operation against the new evidence before retrying.
	ErrStoreConflict    = errors.New("ecs: store revision conflict")
	ErrStoreClosed      = errors.New("ecs: store closed")
	ErrStoreCorrupt     = errors.New("ecs: invalid journal")
	ErrStoreUnavailable = errors.New("ecs: durable storage requires cgo and system SQLite")
)

type journalHead struct {
	revision int64
	checksum string
}

type journal interface {
	latest() (journalHead, string, error)
	append(previous journalHead, snapshot string, checksum string) error
	close() error
}

type slabStore struct {
	db     journal
	path   string
	head   journalHead
	extras snapshotExtras
}

// Open opens or creates the root session in a SQLite WAL file. New sessions
// start at revision zero with an 8192-token budget and 64-token pages.
// Writes are synchronous. Readers see this handle's last committed snapshot
// until Refresh. Call Close to release the database connection.
func Open(path string) (*Slab, error) {
	if !validText(path) || strings.ContainsRune(path, 0) || path == ":memory:" {
		return nil, errors.New("ecs: Open requires a database file path")
	}
	path, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	db, err := openJournal(path)
	if err != nil {
		return nil, err
	}
	s, err := NewSlab(8192, 64, "")
	if err != nil {
		return nil, errors.Join(err, db.close())
	}
	s.store = &slabStore{db: db, path: path}
	s.owner = s
	if err := s.Refresh(); err != nil {
		return nil, errors.Join(err, s.Close())
	}
	return s, nil
}

// StorePath reports the absolute path of the database, or "" for an in-memory slab.
func (s *Slab) StorePath() string {
	if s.store == nil {
		return ""
	}
	return s.store.path
}

// StoreRevision reports this handle's committed journal revision. It is
// independent of individual node revisions and zero for an in-memory slab.
func (s *Slab) StoreRevision() int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.store == nil {
		return 0
	}
	return s.store.head.revision
}

// Close is idempotent. The last snapshot remains readable. In-memory slabs
// have no resource to close.
func (s *Slab) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.store == nil || s.store.db == nil {
		return nil
	}
	if err := s.store.db.close(); err != nil {
		return err
	}
	s.store.db = nil
	return nil
}

// Refresh replaces graph and prompt state together from the latest committed
// revision. On error the previous snapshot remains intact.
func (s *Slab) Refresh() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.store
	if st == nil {
		return nil
	}
	if st.db == nil {
		return ErrStoreClosed
	}
	head, data, err := st.db.latest()
	if err != nil {
		return err
	}
	if head == st.head {
		return nil
	}
	if head.revision <= st.head.revision {
		return fmt.Errorf("%w: revision %d replaced or rolled back", ErrStoreCorrupt, st.head.revision)
	}
	next, extras, err := decodeSnapshot(data, head.revision)
	if err != nil {
		return fmt.Errorf("%w at revision %d: %w", ErrStoreCorrupt, head.revision, err)
	}
	s.copyFrom(next)
	st.head, st.extras = head, extras
	return nil
}

// Update runs fn once on a private working copy. Use only the supplied slab
// inside fn, since the original is locked. Returning an error discards all
// changes. Successful writes, including Pack, commit as one journal revision.
// A read-only transaction checks for a conflict without adding a revision.
func (s *Slab) Update(fn func(*Slab) error) error {
	if fn == nil {
		return errors.New("ecs: Update needs a callback")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.store
	if st != nil && st.db == nil {
		return ErrStoreClosed
	}
	graph := NewEpistemicGraph()
	tx := &Slab{EpistemicGraph: graph}
	tx.copyFrom(s)
	if err := fn(tx); err != nil {
		return err
	}
	if tx.EpistemicGraph != graph {
		return errors.New("ecs: cannot replace the graph inside Update")
	}
	tx.mu.RLock()
	defer tx.mu.RUnlock()
	if st != nil {
		if !tx.dirty {
			head, _, err := st.db.latest()
			if err != nil {
				return err
			}
			return st.head.match(head)
		}
		data, err := encodeSnapshot(tx, st.head.revision+1, st.extras)
		if err != nil {
			return err
		}
		sum := digest(data)
		if err := st.db.append(st.head, data, sum); err != nil {
			return err
		}
		st.head = journalHead{st.head.revision + 1, sum}
	}
	if tx.dirty {
		s.copyFrom(tx)
		s.dirty = true
	}
	return nil
}

func (h journalHead) match(current journalHead) error {
	if h.revision != current.revision {
		return fmt.Errorf("%w: expected %d, found %d", ErrStoreConflict, h.revision, current.revision)
	}
	if h.checksum != current.checksum {
		return fmt.Errorf("%w: revision %d was overwritten", ErrStoreCorrupt, h.revision)
	}
	return nil
}

// Do not expose a speculative result when the journal commit failed.
func durableWrite[T any](s *Slab, fn func(*Slab) (T, error)) (T, error) {
	var result T
	err := s.Update(func(tx *Slab) error {
		var err error
		result, err = fn(tx)
		return err
	})
	if err != nil {
		var zero T
		return zero, err
	}
	return result, nil
}

// The embedded graph's identity and mutex never change. Readers may hold a
// reference to it across transactions. Node values (including their pins)
// are immutable internally, but DAG masks and indexes are edited in place.
func (s *Slab) copyFrom(src *Slab) {
	s.facts, s.invariants = maps.Clone(src.facts), maps.Clone(src.invariants)
	s.claims, s.ruledOut = maps.Clone(src.claims), maps.Clone(src.ruledOut)
	s.pending = maps.Clone(src.pending)
	s.dag = PackedDAG{
		ids:      slices.Clone(src.dag.ids),
		index:    maps.Clone(src.dag.index),
		children: maps.Clone(src.dag.children),
	}
	for id, mask := range s.dag.children {
		s.dag.children[id] = slices.Clone(mask)
	}
	s.budget, s.cacheSalt = src.budget, src.cacheSalt
	s.snapshot, s.delta, s.live = src.snapshot, src.delta, maps.Clone(src.live)
	s.deadBytes, s.cumulativeDeadBytes = src.deadBytes, src.cumulativeDeadBytes
	s.planner = src.planner.clone()
}

func (p *KVBlockTablePlanner) clone() *KVBlockTablePlanner {
	return &KVBlockTablePlanner{
		blockSize: p.blockSize,
		tokenizer: p.tokenizer,
		rootHash:  p.rootHash,
		previous:  slices.Clone(p.previous),
	}
}
