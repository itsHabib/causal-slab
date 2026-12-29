package cluster

import (
	"encoding/json"
	"errors"
	"sync"
	"time"
)

// One lock spans guard comparison, state transition and the durable barrier.
// A failed sync has an unknown outcome. Stop serving this graph until replay.
type epochStore struct {
	mu                    sync.RWMutex
	graph                 epochGraph
	instance              string
	recoveryNS, truncated int64
	wal                   *epochWAL
	fault                 error
	repl                  *replication
	pending               bool // local group awaiting durable replica acknowledgements

	batch   bool
	queueMu sync.Mutex
	waiting *writeGroup
}

type epochWrite struct {
	op      change
	guard   *Observation
	facts   *State
	receipt Receipt
	err     error
}

type writeGroup struct {
	requests []*epochWrite
	done     chan struct{}
}

func openEpochs(c Config, initial State) (*epochStore, error) {
	start := time.Now()
	if c.WAL == "" && c.Snapshot != "" || c.Journal != "" && c.WAL != "" ||
		c.Sync != "" && c.Sync != "always" && c.Sync != "batch" {
		return nil, errors.New("cluster: use --wal with optional --snapshot and --sync=always|batch, or --journal")
	}
	instance, err := newInstance()
	if err != nil {
		return nil, err
	}
	s := &epochStore{
		graph:    epochGraph{Nodes: make(map[string]*vertex), children: make(map[string][]string), Facts: initial},
		instance: instance, batch: c.WAL != "" && c.Sync == "batch",
	}
	if c.Role != "" || c.Fence != "" || c.Replication != "" || len(c.Replicas) > 0 {
		if err := s.openReplica(c); err != nil {
			return nil, err
		}
		s.recoveryNS = time.Since(start).Nanoseconds()
		return s, nil
	}
	if c.WAL != "" {
		s.wal, s.truncated, err = openWAL(c, &s.graph, [16]byte{})
		if err != nil {
			return nil, err
		}
	}
	if _, err := s.write(change{kind: boot}, nil, nil); err != nil {
		return nil, errors.Join(err, s.close())
	}
	s.recoveryNS = time.Since(start).Nanoseconds()
	return s, nil
}

func (s *epochStore) info() EpochInfo {
	return EpochInfo{InstanceID: s.instance, BootGen: s.graph.Boot, ServerInstanceEpoch: s.graph.Epoch,
		Nodes: len(s.graph.Nodes), RecoveryNS: s.recoveryNS, TruncatedBytes: s.truncated}
}

// The fact and routing APIs must fail closed too. In particular a retry of
// an old value cannot be acknowledged while the durable state is uncertain.
func (s *epochStore) status() error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.pending {
		return errPending
	}
	return s.fault
}

func (s *epochStore) observe(ids []string) ([]Observation, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	info, err := s.liveInfo()
	if err != nil {
		return nil, err
	}
	if s.pending {
		return nil, errPending
	}
	out := make([]Observation, len(ids))
	for i, id := range ids {
		o, err := s.graph.observe(id, s.instance)
		if err != nil {
			return nil, err
		}
		o.LeaderTerm, o.AppliedLSN, o.HistoryID, o.Role = info.LeaderTerm, info.AppliedLSN, info.HistoryID, info.Role
		out[i] = o
	}
	if len(ids) > 1 {
		raw, err := json.Marshal(out)
		if err != nil || len(raw) > maxRPCBytes-256 {
			return nil, errors.New("cluster: split observation batch")
		}
	}
	return out, nil
}

func (s *epochStore) write(op change, guard *Observation, facts *State) (Receipt, error) {
	req := &epochWrite{op: op, guard: guard, facts: facts}
	if !s.batch {
		s.mu.Lock()
		s.execute([]*epochWrite{req})
		s.mu.Unlock()
		return req.receipt, req.err
	}

	// Group only callers already waiting for the preceding sync. The first
	// waiter takes the lock for its group. No timer or background flusher.
	s.queueMu.Lock()
	group := s.waiting
	leader := group == nil || len(group.requests) == maxGroup
	if leader {
		group = &writeGroup{done: make(chan struct{})}
		s.waiting = group
	}
	group.requests = append(group.requests, req)
	s.queueMu.Unlock()

	if leader {
		s.mu.Lock()
		s.queueMu.Lock()
		if group == s.waiting {
			s.waiting = nil
		}
		s.queueMu.Unlock()
		s.execute(group.requests)
		s.mu.Unlock()
		close(group.done)
	} else {
		<-group.done
	}
	return req.receipt, req.err
}

func (s *epochStore) execute(group []*epochWrite) {
	if s.repl == nil {
		s.executeLocal(group)
		return
	}
	if err := s.executeReplicated(group); err != nil {
		for _, req := range group {
			req.receipt, req.err = Receipt{}, err
		}
	}
}

func (s *epochStore) executeLocal(group []*epochWrite) {
	var ops []change
	for _, req := range group {
		if s.fault != nil {
			req.err = s.fault
			continue
		}
		if req.guard != nil {
			if s.repl != nil && (req.guard.HistoryID != s.repl.history || req.guard.Role != "primary" ||
				req.guard.AppliedLSN == 0 || req.guard.AppliedLSN > s.graph.sequence()) {
				req.err = errStale
				continue
			}
			if req.err = s.graph.check(*req.guard, s.instance); req.err != nil {
				continue
			}
		}
		changed, err := s.graph.apply(req.op, req.facts)
		if err != nil {
			req.err = err
			continue
		}
		if changed && s.wal != nil {
			ops = append(ops, req.op)
		}
		req.receipt.ServerInstanceEpoch = s.graph.Epoch
		if s.repl != nil {
			req.receipt.Role = "primary"
			req.receipt.HistoryID = s.repl.history
			req.receipt.LeaderTerm = s.graph.Term
		}
		if v := s.graph.Nodes[req.op.id]; v != nil {
			req.receipt.CausalEpoch = v.Epoch
		}
	}
	if len(ops) > 0 {
		if err := s.wal.appendGroup(s.graph.sequence(), s.graph.Term, ops); err != nil {
			s.stop(err)
			for _, req := range group {
				req.receipt, req.err = Receipt{}, s.fault
			}
		}
	}
}

func (s *epochStore) stop(err error) error {
	s.fault = &RPCError{Code: StorageCode, Message: err.Error()}
	return s.fault
}

func (s *epochStore) compact() error {
	compact := func(f fenceRecord) error {
		if s.repl != nil && !s.owns(f) {
			return notPrimary(f.Leader)
		}
		if err := s.wal.compact(&s.graph); err != nil {
			return s.stop(err)
		}
		return nil
	}
	if s.repl != nil {
		return s.repl.locked(false, compact)
	}
	return compact(fenceRecord{})
}

func (s *epochStore) close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.fault = ErrClosed
	if s.wal != nil {
		return s.wal.f.Close()
	}
	return nil
}
