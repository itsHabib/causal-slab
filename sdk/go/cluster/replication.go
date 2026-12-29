package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"sort"
	"time"
)

// FrameTransport delivers one probe or one bounded chunk of a WAL stream.
// A success must describe the far end's durable, barrier-verified position.
// Node, HTTP and paired OS pipes implement the same protocol.
type FrameTransport interface {
	Exchange(context.Context, FrameBatch) (ReplicaProgress, error)
}

type FrameBatch struct {
	Leader, InstanceID, HistoryID string
	LeaderTerm, After, Through    uint64
	BaseTerm                      uint64 // term at the start of Frames, after any checkpoint
	Probe                         bool
	Snapshot, Frames              []byte `json:"-"`
}

type ReplicaProgress struct {
	ID, HistoryID          string
	LeaderTerm, AppliedLSN uint64
}

var errPending = &RPCError{Code: StorageCode, Message: "cluster: awaiting replica acknowledgement, retry epoch_sync"}

// ReplicateFrom returns a complete group-aligned chunk after lsn. Continue
// from Through. A compacted prefix is replaced by a framed checkpoint.
// Exchange rejects an offset from a divergent term. Use SyncReplicas for
// former primaries so the probe can request a full rebase at the same LSN.
func (n *Node) ReplicateFrom(lsn uint64) (FrameBatch, error) {
	s := n.epochs
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.repl == nil {
		return FrameBatch{}, errFence
	}
	if err := s.requirePrimary(); err != nil {
		return FrameBatch{}, err
	}
	return s.frames(lsn, false)
}

func (s *epochStore) source() FrameBatch {
	return FrameBatch{Leader: s.repl.id, InstanceID: s.instance, HistoryID: s.repl.history, LeaderTerm: s.graph.Term}
}

func (s *epochStore) frames(after uint64, rebase bool) (FrameBatch, error) {
	b := s.source()
	b.After = after
	w := s.wal
	if err := w.checkPath(); err != nil {
		return b, err
	}
	if rebase {
		// A previous primary can have an unacknowledged, divergent tail
		// even at the same LSN. Do not splice across a term boundary.
		data, err := json.Marshal(&s.graph)
		if err != nil || len(data) > maxSnapshot {
			return b, errWAL
		}
		b.BaseTerm = s.graph.Term
		b.Through = s.graph.sequence()
		b.Snapshot = w.frame(nil, b.Through, snapshot, data)
		return b, nil
	}
	bounds := w.bounds
	if after < bounds[0].lsn {
		if err := w.checkSnapshot(); err != nil {
			return b, err
		}
		data, err := os.ReadFile(w.snapshot)
		if err != nil {
			return b, err
		}
		b.Snapshot = data
		after = bounds[0].lsn
	}
	i := sort.Search(len(bounds), func(i int) bool { return bounds[i].lsn >= after })
	if i == len(bounds) || bounds[i].lsn != after {
		return b, errWAL
	}
	j := i
	for j+1 < len(bounds) && bounds[j+1].end-bounds[i].end <= maxRPCBytes {
		j++
	}
	if j == i && j+1 < len(bounds) {
		return b, errWAL
	}
	b.BaseTerm, b.Through = bounds[i].term, bounds[j].lsn
	if j > i {
		b.Frames = make([]byte, bounds[j].end-bounds[i].end)
		if _, err := w.f.ReadAt(b.Frames, bounds[i].end); err != nil {
			return b, err
		}
	}
	return b, nil
}

// installBase first publishes a self-contained replacement WAL. A crash
// during the subsequent normal snapshot rotation leaves either this segment
// or a complete, ordinary snapshot/segment pair. No in-place truncation.
func (w *epochWAL) installBase(data []byte, g *epochGraph) error {
	if err := w.checkPath(); err != nil {
		return err
	}
	if err := w.checkSnapshot(); err != nil {
		return err
	}
	header := w.frame(nil, g.sequence(), installSegment, []byte(w.identity))
	next, err := replaceFile(w.path, append(header, data...), true)
	if err != nil {
		return err
	}
	old := w.f
	w.f, w.size = next, int64(len(header)+len(data))
	if err = old.Close(); err != nil {
		return err
	}
	return w.compact(g)
}

// Stage replay on detached vertices so even a semantically invalid final
// operation cannot publish a prefix. Parent slices are capacity-clipped,
// reverse edges are only appended, and fact changes replace the whole state.
func (g *epochGraph) stage() epochGraph {
	next := *g
	next.children = maps.Clone(g.children)
	next.Nodes = make(map[string]*vertex, len(g.Nodes))
	vertices := make([]vertex, len(g.Nodes))
	for id, v := range g.Nodes {
		copy := &vertices[len(next.Nodes)]
		*copy = *v
		copy.Parents = v.Parents[:len(v.Parents):len(v.Parents)]
		next.Nodes[id] = copy
	}
	return next
}

func (s *epochStore) install(b FrameBatch) error {
	w := s.wal
	if b.After != s.graph.sequence() || len(b.Frames) > maxRPCBytes ||
		len(b.Snapshot) > maxSnapshot+frameSize || b.Through > maxCounter {
		return errWAL
	}
	base := s.graph
	if len(b.Snapshot) != 0 {
		input := bytes.NewReader(b.Snapshot)
		f, err := readFrame(input, maxSnapshot)
		if err != nil || input.Len() != 0 || w.decodeCheckpoint(f, &base) != nil ||
			base.Term < s.graph.Term || base.Term == s.graph.Term && base.sequence() <= b.After {
			return errWAL
		}
	}
	if b.BaseTerm != base.Term {
		return errWAL
	}
	if b.Through == b.After && len(b.Frames) == 0 && len(b.Snapshot) == 0 {
		if b.LeaderTerm != base.Term {
			return errWAL
		}
		return nil
	}
	next := base.stage()
	// Disk recovery tolerates a torn tail. An RPC must *end* on a barrier.
	test := epochWAL{history: w.history, replicated: true}
	if err := test.replay(bytes.NewReader(b.Frames), &next, base.sequence()); err != nil ||
		test.size != int64(len(b.Frames)) || next.sequence() != b.Through ||
		next.Term == 0 || next.Term > b.LeaderTerm {
		return errWAL
	}
	if len(b.Snapshot) != 0 {
		if err := w.installBase(b.Snapshot, &base); err != nil {
			return s.stop(err)
		}
	}
	if len(b.Frames) != 0 {
		if err := w.checkPath(); err != nil {
			return s.stop(err)
		}
		if err := w.checkSnapshot(); err != nil {
			return s.stop(err)
		}
		start := w.size
		if err := w.appendBytes(b.Frames); err != nil {
			return s.stop(err)
		}
		for _, bound := range test.bounds {
			w.bounds = append(w.bounds, walBound{bound.lsn, bound.term, start + bound.end})
		}
	}
	s.graph, s.pending = next, false
	return nil
}

// Exchange is the receiving end. The same shared fence serializes installation
// with promotion, including a stream already in flight from a dead leader.
func (n *Node) Exchange(ctx context.Context, b FrameBatch) (ReplicaProgress, error) {
	s := n.epochs
	var p ReplicaProgress
	if s.repl == nil {
		return p, errFence
	}
	if b.Leader == n.id {
		return p, notPrimary(n.id)
	}
	// A promotion can reverse the direction of an outstanding exchange.
	// Avoid two writers waiting on one another's locks in embedded mode.
	for {
		if n.mu.TryLock() {
			if s.mu.TryLock() {
				break
			}
			n.mu.Unlock()
		}
		f, err := s.repl.read()
		if err != nil {
			return p, err
		}
		if f.Instance != b.InstanceID {
			return p, notPrimary(f.Leader)
		}
		select {
		case <-ctx.Done():
			return p, ctx.Err()
		case <-time.After(time.Millisecond):
		}
	}
	defer n.mu.Unlock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return p, err
	}
	if s.fault != nil {
		return p, s.fault
	}
	err := s.repl.locked(false, func(f fenceRecord) error {
		if f.Leader == n.id || f.Leader != b.Leader || f.Instance != b.InstanceID ||
			f.Term != b.LeaderTerm || b.HistoryID != s.repl.history {
			return notPrimary(f.Leader)
		}
		if err := s.wal.checkPath(); err != nil {
			return err
		}
		if err := s.wal.checkSnapshot(); err != nil {
			return err
		}
		if !b.Probe {
			if err := s.install(b); err != nil {
				return err
			}
			if err := n.refreshFacts(); err != nil {
				return err
			}
		}
		p = ReplicaProgress{ID: n.id, HistoryID: s.repl.history, LeaderTerm: s.graph.Term, AppliedLSN: s.graph.sequence()}
		return nil
	})
	return p, err
}

func (n *Node) refreshFacts() error {
	// After rebase the same writer can reuse a revision that was never
	// confirmed. Its old and new values then have identical vector clocks.
	if maps.Equal(n.state.Clock, n.epochs.graph.Facts.Clock) &&
		maps.Equal(n.state.Records, n.epochs.graph.Facts.Records) {
		return nil
	}
	n.state = n.epochs.graph.Facts
	if err := n.cacheStateJSON(n.state); err != nil {
		return n.epochs.stop(err)
	}
	return nil
}

func (s *epochStore) send(target FrameTransport) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), s.repl.timeout)
	defer cancel()
	probe := s.source()
	probe.Probe = true
	p, err := target.Exchange(ctx, probe)
	if err != nil {
		return "", err
	}
	if !validName(p.ID) || p.ID == s.repl.id || p.HistoryID != probe.HistoryID || p.LeaderTerm > probe.LeaderTerm {
		return "", errFence
	}
	for p.AppliedLSN != s.graph.sequence() || p.LeaderTerm != probe.LeaderTerm {
		b, err := s.frames(p.AppliedLSN, p.LeaderTerm != 0 && p.LeaderTerm < probe.LeaderTerm)
		if err != nil {
			return "", err
		}
		ack, err := target.Exchange(ctx, b)
		if err != nil {
			return "", err
		}
		if ack.ID != p.ID || ack.HistoryID != probe.HistoryID || ack.AppliedLSN != b.Through ||
			ack.LeaderTerm < p.LeaderTerm || ack.LeaderTerm > probe.LeaderTerm ||
			(ack.AppliedLSN <= p.AppliedLSN && ack.LeaderTerm == p.LeaderTerm) {
			return "", errFence
		}
		p = ack
	}
	return p.ID, nil
}

func (s *epochStore) replicate(need int) (int, error) {
	seen := make(map[string]bool)
	var failures []error
	for _, target := range s.repl.targets {
		id, err := s.send(target)
		if err != nil {
			failures = append(failures, err)
			continue
		}
		seen[id] = true
	}
	if len(seen) < need {
		return len(seen), fmt.Errorf("cluster: %d distinct standby acknowledgements, need %d: %w", len(seen), need, errors.Join(append(failures, ErrBehind)...))
	}
	return len(seen), nil
}

func (s *epochStore) confirm(f fenceRecord) error {
	if !s.owns(f) || f.LSN > s.graph.sequence() {
		return errFence
	}
	if f.LSN != s.graph.sequence() {
		f.LSN = s.graph.sequence()
		if err := s.repl.save(f); err != nil {
			return s.stop(err)
		}
	}
	s.pending = false
	return nil
}

func (s *epochStore) executeReplicated(group []*epochWrite) error {
	if s.fault != nil {
		return s.fault
	}
	before := s.graph.sequence()
	err := s.repl.locked(false, func(f fenceRecord) error {
		if !s.owns(f) {
			return notPrimary(f.Leader)
		}
		if s.pending {
			return errPending
		}
		s.executeLocal(group)
		if s.fault != nil {
			return s.fault
		}
		if before == s.graph.sequence() {
			return nil
		}
		s.pending = true
		if s.repl.required == 0 {
			return s.confirm(f)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if s.pending {
		if _, err = s.replicate(s.repl.required); err == nil {
			err = s.repl.locked(false, s.confirm)
		}
		// Do not redirect a write that might have been committed. The
		// caller must inspect its target after the uncertainty is resolved.
		if err != nil {
			return &RPCError{Code: StorageCode, Message: err.Error()}
		}
	}
	for _, req := range group {
		if req.err == nil {
			req.receipt.AppliedLSN = s.graph.sequence()
		}
	}
	return nil
}

// SyncReplicas also resolves an interrupted acknowledgement. An ordinary
// write waits for the configured quorum. An explicit sync checks every peer.
func (n *Node) SyncReplicas() (EpochInfo, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	s := n.epochs
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.repl == nil {
		return EpochInfo{}, errFence
	}
	if err := s.requirePrimary(); err != nil && err != errPending {
		return EpochInfo{}, err
	}
	confirmed, syncErr := s.replicate(len(s.repl.targets))
	if s.pending && confirmed >= s.repl.required {
		if err := s.repl.locked(false, s.confirm); err != nil {
			return EpochInfo{}, err
		}
		if err := n.refreshFacts(); err != nil {
			return EpochInfo{}, err
		}
	}
	if syncErr != nil {
		return EpochInfo{}, syncErr
	}
	return s.liveInfo()
}
