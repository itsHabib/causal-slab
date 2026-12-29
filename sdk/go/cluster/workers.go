package cluster

import (
	"container/list"
	"errors"
	"maps"
	"math/rand/v2"
	"slices"
	"strconv"
	"sync"
	"time"
)

// PrefixBlockSize is the number of serving-model tokens per full page.
// Supply chained hashes from a planner with this block size.
const PrefixBlockSize = 64

var ErrNoWorker = errors.New("cluster: no fresh worker with spare capacity")

// Reservation covers one request. Ticket is scoped to this routing process.
// Reused is the length of the contiguous resident prefix estimated at admission.
type Reservation struct {
	Ticket string `json:"ticket"`
	Worker string `json:"worker"`
	Blocks int    `json:"blocks"`
	Reused int    `json:"reused"`
}

// WorkerSample describes the most recent successfully completed prefix.
// Invalidated counts pages of the preceding sample past the first mismatch.
// Reused can include older resident pages. Neither is a GPU measurement.
type WorkerSample struct {
	BlockSize   int      `json:"block_size"`
	Hashes      []string `json:"hashes"`
	Reused      int      `json:"reused"`
	Invalidated int      `json:"invalidated"`
}

type worker struct {
	online  bool
	boot    string
	clock   Vector
	probe   uint64
	load    int
	pending int
	cache   map[string]*list.Element
	lru     list.List
	last    WorkerSample
}

type lease struct {
	Reservation
	prefix  []string
	expires time.Time
}

type workerPool struct {
	mu      sync.Mutex
	local   string
	members map[string]*worker
	ring    *PrefixAffinityRouter
	slots   int
	pages   int
	ttl     time.Duration
	leases  map[string]lease
	boot    string
	serial  uint64
	version uint64
	saved   uint64
	closed  bool
}

func newBoot() string { return strconv.FormatUint(rand.Uint64(), 36) + "-" }

func newWorkerPool(c Config) (*workerPool, error) {
	if c.SlotsPerWorker == 0 {
		c.SlotsPerWorker = 4
	}
	if c.CachePages == 0 {
		c.CachePages = 4096
	}
	if c.LeaseTTL == 0 {
		c.LeaseTTL = 30 * time.Second
	}
	if len(c.Peers) >= maxWriters || c.SlotsPerWorker < 1 || c.SlotsPerWorker > 4096 ||
		c.CachePages < 1 || c.CachePages > 65536 || c.LeaseTTL < 0 {
		return nil, errors.New("cluster: invalid worker count, capacity or lease TTL")
	}
	ids := append([]string{c.ID}, c.Peers...)
	members := make(map[string]*worker, len(ids))
	for _, id := range ids {
		if !validName(id) {
			return nil, errors.New("cluster: invalid worker name")
		}
		members[id] = &worker{online: id == c.ID, cache: make(map[string]*list.Element)}
	}
	ring, err := NewPrefixAffinityRouter(ids, RouterOptions{
		ConcurrentAgents: len(ids) * c.SlotsPerWorker, CapacityFactor: 1,
	})
	if err != nil {
		return nil, err
	}
	return &workerPool{
		local: c.ID, members: members, ring: ring, leases: make(map[string]lease),
		slots: c.SlotsPerWorker, pages: c.CachePages, ttl: c.LeaseTTL,
		boot: newBoot(),
	}, nil
}

func (p *workerPool) close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
}

// ReportWorker is for embedders with an external health monitor. A worker
// behind this node's clock is excluded immediately, even if it has a hit.
// For the local worker the committed clock is always authoritative.
func (n *Node) ReportWorker(id string, clock Vector) error {
	if err := n.epochs.writable(); err != nil {
		return err
	}
	return n.pool.report(id, true, clock, 0, "")
}

// MarkDown evicts a failed worker and abandons its outstanding reservations.
// The next Route needs no network round-trip or hash-ring rebuild.
func (n *Node) MarkDown(id string) error {
	if err := n.epochs.writable(); err != nil {
		return err
	}
	return n.pool.report(id, false, nil, 0, "")
}

// A late heartbeat cannot resurrect a worker taken down by a newer report.
func (p *workerPool) beginProbe(id string) (uint64, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return 0, ErrClosed
	}
	w := p.members[id]
	if w == nil || id == p.local {
		return 0, errors.New("cluster: unknown peer")
	}
	w.probe++
	return w.probe, nil
}

func (p *workerPool) report(id string, online bool, v Vector, probe uint64, boot string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return ErrClosed
	}
	w := p.members[id]
	if w == nil || !v.valid() {
		return errors.New("cluster: invalid worker or clock")
	}
	if probe != 0 && probe != w.probe {
		return nil
	}
	w.probe++
	// Change the local cache generation even if the inference worker is
	// restarted without restarting this router and between two peer polls.
	if id == p.local && w.online && !online {
		p.boot = newBoot()
	}
	restarted := boot != "" && w.boot != boot
	if !online || restarted || id != p.local && !v.Covers(w.clock) {
		for k, l := range p.leases {
			if l.Worker == id {
				delete(p.leases, k)
			}
		}
		w.load, w.pending = 0, 0
		w.lru.Init()
		clear(w.cache)
		if len(w.last.Hashes) != 0 {
			w.last = WorkerSample{BlockSize: PrefixBlockSize, Hashes: []string{}, Invalidated: len(w.last.Hashes)}
			p.version++
		}
	}
	w.online = online
	if id != p.local {
		w.clock = maps.Clone(v)
		if boot != "" {
			w.boot = boot
		}
	}
	return nil
}

func (p *workerPool) release(l lease) {
	w := p.members[l.Worker]
	w.load--
	w.pending -= l.Blocks
	delete(p.leases, l.Ticket)
}

// Route reserves capacity on a worker covering both this node's committed
// vector and floor. Supply complete, frozen prefix hashes only. The longest
// resident prefix wins; equal matches use the existing consistent hash ring.
func (n *Node) Route(prefix []string, floor Vector) (Reservation, error) {
	// Admit against the same clock as the graph, even between the durable
	// fact transition and the update of the legacy JSON cache.
	n.epochs.mu.RLock()
	defer n.epochs.mu.RUnlock()
	if err := n.epochs.requirePrimary(); err != nil {
		return Reservation{}, err
	}
	local := n.epochs.graph.Facts.Clock
	p := n.pool
	if len(prefix) > p.pages || !floor.valid() {
		return Reservation{}, errors.New("cluster: oversized prefix or invalid clock")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return Reservation{}, ErrClosed
	}
	now := time.Now()
	for _, l := range p.leases {
		if !l.expires.After(now) {
			p.release(l)
		}
	}
	best := -1
	loads := make(map[string]int, len(p.members))
	for id, w := range p.members {
		loads[id] = p.slots
		clock := w.clock
		if id == p.local {
			clock = local
		}
		if !w.online || w.load >= p.slots || w.pending+len(prefix) > p.pages ||
			!clock.Covers(local) || !clock.Covers(floor) {
			continue
		}
		hits := 0
		for hits < len(prefix) && w.cache[prefix[hits]] != nil {
			hits++
		}
		if hits > best {
			for previous := range loads {
				loads[previous] = p.slots
			}
			best = hits
		}
		if hits == best {
			loads[id] = w.load
		}
	}
	if best < 0 {
		return Reservation{}, ErrNoWorker
	}
	id, err := p.ring.RouteWithLoads(prefix, loads)
	if err != nil {
		return Reservation{}, err
	}
	w := p.members[id]
	w.load++
	w.pending += len(prefix)
	p.serial++
	r := Reservation{
		Ticket: p.boot + strconv.FormatUint(p.serial, 36), Worker: id,
		Blocks: len(prefix), Reused: best,
	}
	p.leases[r.Ticket] = lease{r, slices.Clone(prefix), now.Add(p.ttl)}
	return r, nil
}

// Complete releases the reservation. Only successful completions populate the
// bounded worker-local LRU. Requests cannot hit one another's unfinished pages.
func (n *Node) Complete(ticket string, success bool) error {
	if err := n.epochs.writable(); err != nil {
		return err
	}
	p := n.pool
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return ErrClosed
	}
	l, ok := p.leases[ticket]
	if ok {
		p.release(l)
	}
	if !ok || !l.expires.After(time.Now()) {
		return errors.New("cluster: unknown or expired ticket")
	}
	if !success {
		return nil
	}
	w := p.members[l.Worker]
	for _, hash := range l.prefix {
		if e := w.cache[hash]; e != nil {
			w.lru.MoveToFront(e)
		} else {
			w.cache[hash] = w.lru.PushFront(hash)
			if w.lru.Len() > p.pages {
				delete(w.cache, w.lru.Remove(w.lru.Back()).(string))
			}
		}
	}
	previous := w.last.Hashes
	common := 0
	for common < min(len(previous), len(l.prefix)) && previous[common] == l.prefix[common] {
		common++
	}
	w.last = WorkerSample{
		BlockSize: PrefixBlockSize, Hashes: append([]string{}, l.prefix...),
		Reused: l.Reused, Invalidated: len(previous) - common,
	}
	p.version++
	return nil
}

func (p *workerPool) samples() (map[string]WorkerSample, uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.version == p.saved {
		return nil, p.version
	}
	result := make(map[string]WorkerSample)
	for id, w := range p.members {
		if w.last.BlockSize != 0 {
			result[id] = w.last // immutable, replaced on completion
		}
	}
	return result, p.version
}

func (p *workerPool) flushed(version uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.saved = version
}
