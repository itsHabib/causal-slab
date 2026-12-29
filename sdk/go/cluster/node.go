package cluster

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"sync"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// Config describes one routing node and the other workers in its cache pool.
// All workers must use the same tokenizer, cache namespace and 64-token pages.
type Config struct {
	ID             string
	Cluster        string // default "default"
	Peers          []string
	Journal        string           // optional, one dedicated file per node
	WAL            string           // optional, local durable epochs and replicated facts
	Snapshot       string           // optional atomic checkpoint for WAL compaction
	Sync           string           // "always" (default) or "batch"
	Role           string           // initial role: primary, standby, or "" for standalone
	Fence          string           // shared, durable term and acknowledgement record
	Replicas       []FrameTransport // destinations when this member is primary
	Replication    string           // async, sync-standby (all), or quorum
	ReplicaTimeout time.Duration    // timeout per replica exchange
	SlotsPerWorker int              // default 4
	CachePages     int              // per worker, default 4096
	LeaseTTL       time.Duration    // default 30s
}

// Node combines a multiwriter causal store and a local cache-affinity router.
// Share a node across goroutines. A router owns its reservations and cache
// estimates locally. Gossip exchanges facts and falsifications. A primary
// also streams the epoch graph and guarded results to its standbys.
type Node struct {
	id        string
	mu        sync.RWMutex
	state     State
	stateJSON json.RawMessage
	journal   *ecs.Slab
	epochs    *epochStore
	pool      *workerPool
	closed    bool
}

// Envelope binds an exchange or checkpoint to the node that made it.
type Envelope struct {
	Node       string `json:"node"`
	Boot       string `json:"boot,omitempty"` // cache generation, never restored
	Ready      bool   `json:"ready"`          // local inference worker is accepting requests
	State      State  `json:"state"`
	Role       string `json:"role,omitempty"`
	LeaderTerm uint64 `json:"leader_term,omitempty"`
	AppliedLSN uint64 `json:"applied_lsn,omitempty"`
	HistoryID  string `json:"history_id,omitempty"`
}

const stateKey = "cluster:state"

// NewNode starts a node with just its local worker available. A successful
// Sync or explicit ReportWorker makes another worker eligible. New processes
// always start with cold cache estimates.
func NewNode(c Config) (*Node, error) {
	if c.Cluster == "" {
		c.Cluster = "default"
	}
	if !validName(c.ID) || !validName(c.Cluster) {
		return nil, errors.New("cluster: expected valid node and cluster names")
	}
	pool, err := newWorkerPool(c)
	if err != nil {
		return nil, err
	}
	n := &Node{
		id: c.ID, pool: pool,
		state: State{Cluster: c.Cluster, Clock: Vector{}, Records: map[string]Record{}},
	}
	if c.Journal != "" && (c.WAL != "" || c.Snapshot != "") {
		return nil, errors.New("cluster: choose --journal or --wal")
	}
	if c.Journal != "" {
		n.journal, err = ecs.Open(c.Journal)
		if err != nil {
			return nil, err
		}
		if err := n.restore(); err != nil {
			return nil, errors.Join(err, n.journal.Close())
		}
	}
	n.epochs, err = openEpochs(c, n.state)
	if err == nil {
		n.state = n.epochs.graph.Facts
		err = n.cacheStateJSON(n.state)
	}
	if err != nil {
		if n.epochs != nil {
			err = errors.Join(err, n.epochs.close())
		}
		if n.journal != nil {
			return nil, errors.Join(err, n.journal.Close())
		}
		return nil, err
	}
	return n, nil
}

func (n *Node) cacheStateJSON(s State) error {
	raw, err := json.Marshal(s)
	if err != nil {
		return err
	}
	n.stateJSON = raw
	return nil
}

// snapshotRaw returns the pre-marshaled JSON of the committed state under RLock.
func (n *Node) snapshotRaw(floor Vector) (json.RawMessage, error) {
	n.mu.RLock()
	defer n.mu.RUnlock()
	if err := n.epochs.status(); err != nil {
		return nil, err
	}
	if !floor.valid() || !n.state.Clock.Covers(floor) {
		return nil, ErrBehind
	}
	return n.stateJSON, nil
}

// Clock returns the node's committed revision vector after verifying floor.
func (n *Node) Clock(floor Vector) (Vector, error) {
	n.mu.RLock()
	defer n.mu.RUnlock()
	if err := n.epochs.status(); err != nil {
		return nil, err
	}
	if !floor.valid() || !n.state.Clock.Covers(floor) {
		return nil, ErrBehind
	}
	return maps.Clone(n.state.Clock), nil
}

func (n *Node) restore() error {
	if n.journal.StoreRevision() == 0 {
		return n.persist(n.state)
	}
	facts, _, _, rejected := n.journal.SnapshotWithRuledOut()
	values := make(map[string]string, len(facts))
	for _, f := range facts {
		values[f.ID] = f.Content
	}
	if values[stateKey] == "" {
		return errors.New("cluster: use a dedicated node journal")
	}
	var e Envelope
	if err := decodeJSON([]byte(values[stateKey]), &e); err != nil || e.Node != n.id {
		return errors.New("cluster: invalid checkpoint or different node identity")
	}
	if err := e.State.validate(n.state.Cluster); err != nil {
		return err
	}
	// Detect out-of-band writes to the projected graph. Silently trusting
	// only the metadata would let the recorder disagree with served reads.
	ledger := make(map[string]ecs.RuledOut, len(rejected))
	for _, r := range rejected {
		ledger[r.ID] = r
	}
	for id, r := range e.State.Records {
		if r.RuledOut() {
			item := ledger["cluster:ruled:"+id]
			if item.FalsifyingTrace != r.FalsifyingTrace || item.Description != r.Description {
				return errors.New("cluster: journal tombstone disagrees with checkpoint")
			}
		}
		if values[id] != r.factContent() {
			return errors.New("cluster: journal fact disagrees with checkpoint")
		}
	}
	n.state = e.State
	return nil
}

// Snapshot returns detached state. Pass the last clock seen by the requesting
// client to reject reads from a node behind that causal frontier.
func (n *Node) Snapshot(floor Vector) (State, error) {
	n.mu.RLock()
	defer n.mu.RUnlock()
	if err := n.epochs.status(); err != nil {
		return State{}, err
	}
	if !floor.valid() || !n.state.Clock.Covers(floor) {
		return State{}, ErrBehind
	}
	return n.state.clone(), nil
}

// Observe writes a fact or returns ErrRuledOut for a tombstoned ID.
func (n *Node) Observe(id, content string) (Vector, error) {
	return n.write(id, Record{Content: content})
}

// RuleOut permanently retires the ID. A concurrent observation loses even
// when delivered after the tombstone. A new trace may replace the old one.
func (n *Node) RuleOut(id, description, trace string) (Vector, error) {
	if description == "" {
		description = id
	}
	return n.write(id, Record{Description: description, FalsifyingTrace: trace})
}

func (n *Node) write(id string, r Record) (Vector, error) {
	if err := n.epochs.writable(); err != nil {
		return nil, err
	}
	if !r.valid(id) {
		return nil, errors.New("cluster: invalid record ID, content or failure trace")
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	if err := n.epochs.status(); err != nil {
		return nil, err
	}
	old := n.state.Records[id]
	if old.RuledOut() && !r.RuledOut() {
		return nil, ErrRuledOut
	}
	if old.sameValue(r) {
		return maps.Clone(n.state.Clock), nil
	}
	next := n.state.clone()
	next.Clock[n.id]++
	if !next.Clock.valid() {
		return nil, errors.New("cluster: writer count or revision limit exceeded")
	}
	r.Writer, r.Revision, r.Tick = n.id, next.Clock[n.id], next.Clock.sum()
	next.Records[id] = r
	next.RecordCount = len(next.Records)
	if err := n.commit(next); err != nil {
		return nil, err
	}
	return maps.Clone(next.Clock), nil
}

// Merge joins a cumulative peer snapshot atomically. Out-of-order deliveries
// and retries do not add journal revisions. It returns the merged state.
func (n *Node) Merge(peer State) (State, error) {
	if err := n.epochs.writable(); err != nil {
		return State{}, err
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	if err := n.epochs.status(); err != nil {
		return State{}, err
	}
	if err := peer.validate(n.state.Cluster); err != nil {
		return State{}, err
	}
	next, err := n.state.join(peer, n.id)
	if err != nil {
		return State{}, err
	}
	if !maps.Equal(next.Clock, n.state.Clock) || !maps.Equal(next.Records, n.state.Records) {
		if err := n.commit(next); err != nil {
			return State{}, err
		}
	}
	return next.clone(), nil
}

func (n *Node) commit(next State) error {
	rawState, err := json.Marshal(next)
	if err != nil {
		return err
	}
	if err := n.persist(next); err != nil {
		return err
	}
	// Replicated writes invalidate registered inputs in the same WAL barrier
	// as the vector and winning records. The old journal remains independent.
	if _, err = n.epochs.write(change{kind: factState, value: string(rawState)}, nil, &next); err != nil {
		return err
	}
	n.state = next
	n.stateJSON = rawState
	return nil
}

func (r Record) factContent() string {
	if r.RuledOut() {
		return retiredValue
	}
	return r.Content
}

// Commit the replication metadata and its ordinary ECS projection in the same
// transaction. The fact slot and falsification slot use distinct node kinds
// even if a peer had already written the ID as a live fact.
func (n *Node) persist(next State) error {
	data, err := json.Marshal(Envelope{Node: n.id, State: next})
	if err != nil {
		return err
	}
	if len(data) > maxRPCBytes/2 {
		return fmt.Errorf("cluster: state exceeds %d bytes", maxRPCBytes/2)
	}
	if n.journal == nil {
		return nil
	}
	return n.journal.Update(func(tx *ecs.Slab) error {
		for id, r := range next.Records {
			old := n.state.Records[id]
			if r.sameValue(old) && (!r.RuledOut() || r.Writer == old.Writer) {
				continue
			}
			if r.RuledOut() {
				// An explicit empty slice clears the defeated writer's pins.
				// Omit evidence only for a new trace of our own prior failure.
				evidence := []ecs.Revision{}
				if r.Writer == n.id && old.RuledOut() && old.Writer == n.id {
					evidence = nil
				}
				if r.Writer == n.id && old.Content != "" {
					// A remote writer might have seen a different concurrent
					// value. Only pin the local predecessor for a local write.
					if prior, ok := tx.CurrentRevision(id); ok {
						evidence = append(evidence, prior)
					}
				}
				if err := tx.RuleOut("cluster:ruled:"+id, r.Description, r.FalsifyingTrace, evidence...); err != nil {
					return err
				}
			}
			if _, err := tx.ObserveFact(id, r.factContent()); err != nil {
				return err
			}
		}
		_, err := tx.ObserveFact(stateKey, string(data))
		return err
	})
}

// Flush records the most recent completed prefix per worker in the local
// journal. It runs off the routing path and never advances the causal clock.
func (n *Node) Flush() error {
	n.mu.Lock()
	defer n.mu.Unlock()
	if err := n.epochs.status(); err != nil {
		return err
	}
	return n.flush()
}

func (n *Node) flush() error {
	if n.journal == nil {
		return nil
	}
	samples, version := n.pool.samples()
	if len(samples) == 0 {
		return nil
	}
	err := n.journal.Update(func(tx *ecs.Slab) error {
		for id, sample := range samples {
			data, err := json.Marshal(sample)
			if err != nil {
				return err
			}
			if _, err = tx.ObserveFact("cluster:kv:"+id, string(data)); err != nil {
				return err
			}
		}
		return nil
	})
	if err == nil {
		n.pool.flushed(version)
	}
	return err
}

// Close stops new work, flushes the final telemetry and closes the journal.
func (n *Node) Close() error {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.closed {
		return nil
	}
	n.closed = true
	n.pool.close()
	epochErr := n.epochs.close()
	if n.journal == nil {
		return epochErr
	}
	return errors.Join(epochErr, n.flush(), n.journal.Close())
}
