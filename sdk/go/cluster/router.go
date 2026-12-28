// Package cluster replicates revisioned facts and failed fixes across writers
// and routes frozen prefixes to healthy workers. Node serves JSON-RPC over
// streams or HTTP. ShardReplica retains the single-writer invalidation protocol
// for a frozen graph generation.
package cluster

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"maps"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

// RouterOptions sets placement policy. The zero value uses a load factor
// of 1.25, live request counts and 128 virtual nodes per worker.
type RouterOptions struct {
	CapacityFactor   float64
	ConcurrentAgents int // optional batch size for a fixed capacity
	VirtualNodes     int
}

type point struct {
	digest, worker string
}

// PrefixAffinityRouter reserves slots on workers sharing a model, tokenizer
// and cache namespace. A single router should own each pool's reservations.
type PrefixAffinityRouter struct {
	mu    sync.Mutex
	opts  RouterOptions
	ring  []point
	loads map[string]int

	// First worker to accept each recent prefix, including those that
	// overflowed their ring primary. Bounded to one entry per ring point.
	placements map[string]*list.Element
	recent     list.List
}

// NewPrefixAffinityRouter builds a ring independent of worker list order.
func NewPrefixAffinityRouter(workers []string, opts RouterOptions) (*PrefixAffinityRouter, error) {
	if opts.CapacityFactor == 0 {
		opts.CapacityFactor = 1.25
	}
	if opts.VirtualNodes == 0 {
		opts.VirtualNodes = 128
	}
	if len(workers) == 0 || !(opts.CapacityFactor >= 1 && opts.CapacityFactor <= 1<<53) ||
		opts.ConcurrentAgents < 0 || opts.VirtualNodes < 1 || opts.VirtualNodes > 4096 {
		return nil, errors.New("cluster: invalid workers or router options")
	}
	r := &PrefixAffinityRouter{
		opts: opts, loads: make(map[string]int), placements: make(map[string]*list.Element),
	}
	for _, w := range workers {
		if _, exists := r.loads[w]; exists || strings.TrimSpace(w) == "" || !utf8.ValidString(w) {
			return nil, errors.New("cluster: workers must be distinct non-empty strings")
		}
		r.loads[w] = 0
		for i := range opts.VirtualNodes {
			key := sha256.Sum256([]byte("ecs-ring-v1\x00" + w + "\x00" + strconv.Itoa(i)))
			r.ring = append(r.ring, point{hex.EncodeToString(key[:]), w})
		}
	}
	sort.Slice(r.ring, func(i, j int) bool {
		a, b := r.ring[i], r.ring[j]
		return a.digest < b.digest || a.digest == b.digest && a.worker < b.worker
	})
	return r, nil
}

// Capacity returns the per-worker limit given the post-admission request count.
func (r *PrefixAffinityRouter) Capacity(inFlight int) int {
	if r.opts.ConcurrentAgents > 0 {
		inFlight = r.opts.ConcurrentAgents
	}
	if inFlight <= 0 {
		return 0
	}
	n := len(r.ring) / r.opts.VirtualNodes
	limit := math.Ceil(r.opts.CapacityFactor * float64(inFlight) / float64(n))
	if limit >= math.MaxInt {
		return math.MaxInt
	}
	return int(limit)
}

// Loads returns a copy of outstanding reservations by worker.
func (r *PrefixAffinityRouter) Loads() map[string]int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return maps.Clone(r.loads)
}

func lowerHex(s string, n int) bool {
	if len(s) != n {
		return false
	}
	for _, c := range s {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

func (r *PrefixAffinityRouter) pick(prefixHashes []string, loads map[string]int) (string, error) {
	for _, h := range prefixHashes {
		if !lowerHex(h, 64) {
			return "", errors.New("cluster: expected lowercase SHA-256 block hashes")
		}
	}
	total := 1
	for w, n := range loads {
		if _, ok := r.loads[w]; !ok || n < 0 || n > math.MaxInt-total {
			return "", errors.New("cluster: invalid worker load")
		}
		total += n
	}
	limit := r.Capacity(total)
	if len(prefixHashes) == 0 {
		best := ""
		for w := range r.loads {
			if best == "" || loads[w] < loads[best] || loads[w] == loads[best] && w < best {
				best = w
			}
		}
		if loads[best] < limit {
			return best, nil
		}
	} else {
		// The last chained digest commits to all preceding L0/L1 blocks.
		key := prefixHashes[len(prefixHashes)-1]
		if slot := r.placements[key]; slot != nil {
			preferred := slot.Value.(point).worker
			if loads[preferred] < limit {
				return preferred, nil
			}
		}
		start := sort.Search(len(r.ring), func(i int) bool { return r.ring[i].digest >= key })
		for offset := range r.ring {
			w := r.ring[(start+offset)%len(r.ring)].worker
			if loads[w] < limit {
				return w, nil
			}
		}
	}
	return "", errors.New("cluster: all workers are at capacity")
}

// Route selects without reserving. Pass only complete frozen block hashes,
// such as bundle.PrefixHashes. Empty prefixes use the least-loaded worker.
func (r *PrefixAffinityRouter) Route(prefixHashes []string) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.pick(prefixHashes, r.loads)
}

// RouteWithLoads selects from an external snapshot. Missing counters mean idle.
func (r *PrefixAffinityRouter) RouteWithLoads(prefixHashes []string, loads map[string]int) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.pick(prefixHashes, loads)
}

// Reserve selects and charges one request atomically. Release it on completion.
func (r *PrefixAffinityRouter) Reserve(prefixHashes []string) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	w, err := r.pick(prefixHashes, r.loads)
	if err != nil {
		return "", err
	}
	r.loads[w]++
	if len(prefixHashes) > 0 {
		key := prefixHashes[len(prefixHashes)-1]
		if slot := r.placements[key]; slot != nil {
			// An extra concurrent copy must not displace the original.
			r.recent.MoveToFront(slot)
		} else {
			r.placements[key] = r.recent.PushFront(point{key, w})
			if r.recent.Len() > len(r.ring) {
				old := r.recent.Remove(r.recent.Back()).(point)
				delete(r.placements, old.digest)
			}
		}
	}
	return w, nil
}

// Release returns one reserved slot.
func (r *PrefixAffinityRouter) Release(worker string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.loads[worker] == 0 {
		return errors.New("cluster: worker has no outstanding reservation")
	}
	r.loads[worker]--
	return nil
}
