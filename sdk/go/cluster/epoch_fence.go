package cluster

import (
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"path/filepath"
	"time"
)

// Both hosts must see the same durable witness and the same exclusive locks.
// Each writer rechecks its incarnation *inside* the lock. Never hold it while
// waiting for a network peer, which needs the lock to install data.
type fenceRecord struct {
	Cluster, Leader, Instance string
	History                   [16]byte
	Term, LSN                 uint64
}

type replication struct {
	id, cluster, path string
	history           string
	targets           []FrameTransport
	required          int
	timeout           time.Duration
}

var errFence = errors.New("cluster: missing, damaged or mismatched replication fence")

func newInstance() (string, error) {
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(nonce[:]), nil
}

func (r *replication) read() (fenceRecord, error) {
	var f fenceRecord
	st, err := os.Lstat(r.path)
	if err != nil {
		return f, err
	}
	if !st.Mode().IsRegular() || st.Size() < 5 || st.Size() > 4096 {
		return f, errFence
	}
	b, err := os.ReadFile(r.path)
	if err != nil {
		return f, err
	}
	if len(b) < 5 || len(b) > 4096 || binary.LittleEndian.Uint32(b) != crc32.Checksum(b[4:], castagnoli) ||
		decodeJSON(b[4:], &f) != nil || f.Cluster != r.cluster || !validName(f.Leader) ||
		len(f.Instance) != 32 || f.History == ([16]byte{}) || f.Term == 0 || f.LSN < f.Term || f.LSN > maxCounter ||
		r.history != "" && r.history != hex.EncodeToString(f.History[:]) {
		return f, errFence
	}
	return f, nil
}

func (r *replication) save(f fenceRecord) error {
	b, err := json.Marshal(f)
	if err != nil {
		return err
	}
	data := binary.LittleEndian.AppendUint32(nil, crc32.Checksum(b, castagnoli))
	_, err = replaceFile(r.path, append(data, b...), false)
	return err
}

// The lock's inode stays fixed while the record is atomically replaced.
// Only a fresh primary can create it. Losing the record is not an election.
func (r *replication) locked(bootstrap bool, fn func(fenceRecord) error) error {
	path := r.path + ".lock"
	flags := os.O_RDWR
	if bootstrap {
		flags |= os.O_CREATE | os.O_EXCL
	}
	lock, err := os.OpenFile(path, flags, 0600)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err = lockEpochFile(lock, true); err != nil {
		return err
	}
	st, err := os.Lstat(path)
	if err != nil {
		return err
	}
	held, err := lock.Stat()
	if err != nil || !st.Mode().IsRegular() || !os.SameFile(st, held) || st.Size() != 0 {
		return errFence
	}
	f, err := r.read()
	if bootstrap {
		if !errors.Is(err, os.ErrNotExist) {
			return errFence
		}
	} else if err != nil {
		return err
	}
	return fn(f)
}

func (s *epochStore) openReplica(c Config) error {
	if (c.Role != "primary" && c.Role != "standby") || c.Fence == "" || c.WAL == "" || c.Snapshot == "" ||
		c.ReplicaTimeout < 0 || len(c.Replicas) >= maxWriters || len(c.Peers) > 0 {
		return errors.New("cluster: replicated roles need a WAL, snapshot and shared fence, without gossip peers")
	}
	r := &replication{id: c.ID, cluster: c.Cluster, targets: c.Replicas, timeout: c.ReplicaTimeout}
	if r.timeout == 0 {
		r.timeout = 5 * time.Second
	}
	for _, t := range r.targets {
		if t == nil {
			return errors.New("cluster: nil replication target")
		}
	}
	switch c.Replication {
	case "async":
	case "", "sync-standby", "quorum":
		if len(c.Replicas) == 0 {
			return errors.New("cluster: configure replication targets or explicitly select async")
		}
		r.required = len(c.Replicas)
		if c.Replication == "quorum" {
			r.required = (len(c.Replicas) + 1) / 2
		}
	default:
		return errors.New("cluster: expected async, sync-standby or quorum")
	}
	path, err := filepath.Abs(c.Fence)
	if err != nil {
		return err
	}
	for _, file := range []string{c.WAL, c.Snapshot} {
		p, err := filepath.Abs(file)
		if err != nil || p == path || p == path+".lock" {
			return errFence
		}
	}
	r.path, s.repl = path, r
	_, recordErr := os.Lstat(path)
	_, walErr := os.Lstat(c.WAL)
	bootstrap := c.Role == "primary" && errors.Is(recordErr, os.ErrNotExist) && errors.Is(walErr, os.ErrNotExist)
	err = r.locked(bootstrap, func(f fenceRecord) error {
		if !bootstrap && f.Leader == c.ID && (c.Role != "primary" || errors.Is(walErr, os.ErrNotExist)) {
			return errFence
		}
		var err error
		s.wal, s.truncated, err = openWAL(c, &s.graph, f.History)
		if err != nil {
			return err
		}
		r.history = hex.EncodeToString(s.wal.history[:])
		if bootstrap {
			if s.graph.sequence() != 0 {
				return errFence
			}
			f = fenceRecord{Cluster: c.Cluster, History: s.wal.history}
			return s.advance(f)
		}
		if s.graph.Term > f.Term {
			return errFence
		}
		// Even --role primary cannot reacquire an authority that moved.
		if f.Leader != c.ID {
			// A recovered complete tail may have reached the file cache but
			// missed its sync. Make it durable before reporting it as applied.
			return s.wal.f.Sync()
		}
		op := change{kind: boot}
		if s.graph.Term+1 == f.Term && s.graph.sequence()+1 == f.LSN {
			// A process died between reservation and the promotion barrier.
			op = change{kind: termPromote, term: f.Term}
		} else if s.graph.Term != f.Term || s.graph.sequence() < f.LSN {
			return errFence
		}
		if err := s.barrier(op); err != nil {
			return err
		}
		f.Instance = s.instance
		if r.required == 0 {
			f.LSN = s.graph.sequence()
		} else if s.graph.sequence() > f.LSN {
			// Recovery may include an unacknowledged group. Until the
			// replicas confirm it, even a no-op retry must not succeed.
			s.pending = true
		}
		return r.save(f)
	})
	if err != nil && s.wal != nil {
		return errors.Join(err, s.wal.f.Close())
	}
	return err
}

func (s *epochStore) barrier(op change) error {
	if _, err := s.graph.apply(op, nil); err != nil {
		return err
	}
	return s.wal.appendGroup(s.graph.sequence(), s.graph.Term, []change{op})
}

func (s *epochStore) advance(f fenceRecord) error {
	if s.graph.sequence() >= maxCounter {
		return errGraph
	}
	f.Leader, f.Instance, f.Term, f.LSN = s.repl.id, s.instance, f.Term+1, s.graph.sequence()+1
	// Reserve the term durably first. A crash here leaves no authorized
	// writer until this member finishes the pending promotion on restart.
	if err := s.repl.save(f); err != nil {
		return err
	}
	return s.barrier(change{kind: termPromote, term: f.Term})
}

// Promote changes the authority only at the requested next term. A delayed
// administrative retry cannot trigger a second election. Every confirmed
// write, including an async write, must be present on the candidate.
func (n *Node) Promote(minTerm uint64) (EpochInfo, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	s := n.epochs
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.fault != nil {
		return EpochInfo{}, s.fault
	}
	if s.repl == nil {
		return EpochInfo{}, errFence
	}
	err := s.repl.locked(false, func(f fenceRecord) error {
		if err := s.wal.checkPath(); err != nil {
			return err
		}
		if err := s.wal.checkSnapshot(); err != nil {
			return err
		}
		if f.Leader == n.id || f.Term+1 != minTerm || f.Term != s.graph.Term || s.graph.sequence() < f.LSN || s.pending {
			return fmt.Errorf("%w: promotion requires term %d and LSN %d", ErrBehind, f.Term+1, f.LSN)
		}
		instance, err := newInstance()
		if err != nil {
			return err
		}
		s.instance = instance
		if err = s.advance(f); err != nil {
			return s.stop(err)
		}
		return nil
	})
	if err != nil {
		return EpochInfo{}, err
	}
	return s.liveInfo()
}

func (s *epochStore) owns(f fenceRecord) bool {
	return f.Leader == s.repl.id && f.Instance == s.instance && f.Term == s.graph.Term
}

func notPrimary(leader string) error {
	return &RPCError{Code: NotPrimaryCode, Message: "NOT_PRIMARY", LeaderHint: leader}
}

func (s *epochStore) requirePrimary() error {
	if s.fault != nil {
		return s.fault
	}
	if s.repl == nil {
		return nil
	}
	f, err := s.repl.read()
	if err != nil {
		return err
	}
	if !s.owns(f) {
		return notPrimary(f.Leader)
	}
	if s.pending {
		return errPending
	}
	return nil
}

func (s *epochStore) writable() error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.requirePrimary()
}

// Call under the graph lock so the watermark and payload describe one cut.
func (s *epochStore) liveInfo() (EpochInfo, error) {
	if s.fault != nil {
		return EpochInfo{}, s.fault
	}
	info := s.info()
	if s.repl != nil {
		f, err := s.repl.read()
		if err != nil {
			return EpochInfo{}, err
		}
		info.Role, info.LeaderHint = "standby", f.Leader
		if s.owns(f) {
			if s.pending {
				return EpochInfo{}, errPending
			}
			info.Role = "primary"
		}
		info.LeaderTerm, info.AppliedLSN, info.HistoryID = s.graph.Term, s.graph.sequence(), s.repl.history
	}
	return info, nil
}
