// Command swarm16-worker executes one shard of the incident benchmark.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math/bits"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

const (
	facts = 64
	nodes = 256
)

type operation struct {
	Seq    int    `json:"seq"`
	Op     string `json:"op"`
	Target string `json:"target"`
	Kind   string `json:"kind"`
	Epoch  int    `json:"epoch"`
}

func (op operation) isWrite() bool { return op.Kind == "observe" || op.Kind == "rule_out" }

type shard struct {
	Worker, Workers int
	Nodes           []struct {
		ID       string
		Requires []int
	}
	Ops []operation
}

type event struct {
	operation
	Worker     int    `json:"worker"`
	Stale      bool   `json:"stale"`
	Blocked    bool   `json:"blocked"`
	RuledOut   bool   `json:"ruled_out"`
	Recomputed int    `json:"recomputed"`
	Clock      uint64 `json:"clock"`
}

type report struct {
	Worker     int       `json:"worker"`
	Language   string    `json:"language"`
	Mode       string    `json:"mode"`
	Latencies  []float64 `json:"latencies_us"`
	Completed  int       `json:"ops_completed"`
	Actions    int       `json:"actions_executed"`
	Stale      int       `json:"stale_actions_executed"`
	Blocked    int       `json:"stale_actions_blocked"`
	Recomputed int       `json:"nodes_recomputed"`
	Skipped    int       `json:"nodes_skipped_clean"`
	Retries    int       `json:"ruled_out_retries"`
	Prevented  int       `json:"ruled_out_prevented"`
	Timeline   []event   `json:"timeline"`
}

type worker struct {
	in          shard
	out         report
	client      *cluster.Client
	clock       cluster.Vector
	syncedClock cluster.Vector
	lastState   cluster.State
	dag         *ecs.PackedDAG
	index  map[string]int
	dirty  [nodes / 64]uint64
	// Keep the execution oracle independent of the invalidation algorithm.
	roots   [nodes]uint64
	current [facts]uint64
	pins    [nodes][facts]uint64
	// Append-only derivations in naive mode never replace a queued plan.
	history [nodes][][]uint64
}

func (w *worker) prepare() error {
	if len(w.in.Nodes) != nodes || w.in.Worker < 0 || w.in.Worker >= w.in.Workers {
		return errors.New("invalid shard size or worker")
	}
	w.index = make(map[string]int, nodes)
	graph := make([]ecs.DerivedClaimNode, nodes)
	for i, n := range w.in.Nodes {
		w.index[n.ID] = i
		graph[i].ID = n.ID
		if i < facts {
			w.roots[i] = 1 << i
		}
		for _, p := range n.Requires {
			if i < facts || p < 0 || p >= i {
				return fmt.Errorf("invalid edge %d -> %d", p, i)
			}
			w.roots[i] |= w.roots[p]
			graph[i].Requires = append(graph[i].Requires, ecs.Revision{ID: graph[p].ID, Rev: 1})
		}
		if w.roots[i] == 0 {
			return fmt.Errorf("no upstream facts for %s", n.ID)
		}
	}
	var err error
	w.dag, err = ecs.NewPackedDAG(graph)
	if err != nil {
		return err
	}
	w.clock = cluster.Vector{}
	if _, _, err := w.snapshot(true); err != nil {
		return err
	}
	for i := facts; i < nodes; i++ {
		w.pin(i)
	}
	return nil
}

func (w *worker) pin(i int) {
	for mask := w.roots[i]; mask != 0; mask &= mask - 1 {
		f := bits.TrailingZeros64(mask)
		w.pins[i][f] = w.current[f]
	}
}

func (w *worker) stale(i int) bool {
	for mask := w.roots[i]; mask != 0; mask &= mask - 1 {
		f := bits.TrailingZeros64(mask)
		if w.pins[i][f] != w.current[f] {
			return true
		}
	}
	return false
}

// Demand only dirty ancestors. Clearing a bit also deduplicates diamond joins.
func (w *worker) repair(i int) {
	bit := uint64(1) << (i % 64)
	if w.dirty[i/64]&bit == 0 {
		return
	}
	for _, p := range w.in.Nodes[i].Requires {
		w.repair(p)
	}
	w.pin(i)
	w.dirty[i/64] &^= bit
	w.out.Recomputed++
}

func (w *worker) snapshot(initial bool) (cluster.State, bool, error) {
	if !initial && len(w.syncedClock) > 0 {
		var head struct {
			Node  string         `json:"node"`
			Clock cluster.Vector `json:"clock"`
		}
		if err := w.client.Call(context.Background(), "clock", map[string]cluster.Vector{"min_clock": w.clock}, &head); err != nil {
			return cluster.State{}, false, err
		}
		if !head.Clock.Covers(w.clock) {
			return cluster.State{}, false, errors.New("clock behind causal fence")
		}
		w.clock = head.Clock
		if maps.Equal(head.Clock, w.syncedClock) {
			return w.lastState, false, nil
		}
	}
	var reply cluster.Envelope
	err := w.client.Call(context.Background(), "state", map[string]cluster.Vector{"min_clock": w.clock}, &reply)
	s := reply.State
	if err != nil {
		return s, false, err
	}
	if !s.Clock.Covers(w.clock) || s.RecordCount != len(s.Records) {
		return s, false, errors.New("incomplete or unfenced snapshot")
	}
	w.clock = s.Clock
	w.syncedClock = s.Clock
	w.lastState = s
	changed := false
	for f, n := range w.in.Nodes[:facts] {
		r := s.Records[n.ID]
		if r.Revision == 0 || r.Revision < w.current[f] || r.RuledOut() {
			return s, false, fmt.Errorf("invalid fact %s", n.ID)
		}
		if r.Revision != w.current[f] {
			changed = true
			w.current[f] = r.Revision
			if !initial && w.out.Mode == "causal_slab" {
				for j, word := range w.dag.Descendants(n.ID) {
					w.dirty[j] |= word
				}
			}
		}
	}
	return s, changed, nil
}

func (w *worker) read(e *event) error {
	if e.Kind == "retry" && w.out.Mode == "naive" {
		params := map[string]string{"id": e.Target, "content": "retry"}
		err := w.client.Call(context.Background(), "observe", params, nil)
		var rejection *cluster.RPCError
		if !errors.As(err, &rejection) || rejection.Code != -32002 {
			return fmt.Errorf("expected ruled-out rejection for %s, got %v", e.Target, err)
		}
		w.out.Retries++
		e.RuledOut = true
		return nil
	}
	s, changed, err := w.snapshot(false)
	if err != nil {
		return err
	}
	m := &w.out
	before := m.Recomputed
	i, found := w.index[e.Target]
	clean := false
	if e.Kind != "retry" {
		if !found || i < facts || (e.Kind == "execute") != (i >= 192) {
			return fmt.Errorf("invalid target %q", e.Target)
		}
		clean = !w.stale(i)
		e.Stale = e.Kind == "execute" && !clean
	}
	if m.Mode == "full_reverify" && changed {
		for j := facts; j < nodes; j++ {
			w.pin(j)
			m.Recomputed++
		}
	} else if m.Mode == "causal_slab" && e.Kind != "retry" {
		w.repair(i)
	}
	e.Recomputed = m.Recomputed - before
	if clean && m.Mode != "naive" && e.Recomputed == 0 {
		m.Skipped++
	}
	switch e.Kind {
	case "retry":
		e.RuledOut = s.Records[e.Target].RuledOut()
		if !e.RuledOut {
			return fmt.Errorf("missing rule_out for %s", e.Target)
		}
		m.Prevented++
	case "derive":
		// Reuse a freshly recomputed claim. Count only preventive work.
		if m.Mode == "naive" {
			var pins []uint64
			for mask := w.roots[i]; mask != 0; mask &= mask - 1 {
				pins = append(pins, w.current[bits.TrailingZeros64(mask)])
			}
			w.history[i] = append(w.history[i], pins)
		} else if e.Recomputed == 0 {
			w.pin(i)
		}
	case "execute":
		m.Actions++
		if w.stale(i) {
			m.Stale++
		} else if e.Stale {
			e.Blocked = true
			m.Blocked++
		}
	default:
		return fmt.Errorf("unknown operation kind %q", e.Kind)
	}
	return nil
}

func (w *worker) write(op operation) error {
	params := map[string]string{"id": op.Target}
	if op.Kind == "observe" {
		params["content"] = fmt.Sprintf("sample-%d", op.Seq)
	} else {
		params["description"] = "failed fix"
		params["falsifying_trace"] = "probe failed"
	}
	var reply struct{ Clock cluster.Vector }
	if err := w.client.Call(context.Background(), op.Kind, params, &reply); err != nil {
		return err
	}
	if !reply.Clock.Covers(w.clock) {
		return errors.New("write response behind previous clock")
	}
	w.clock = reply.Clock
	return nil
}

func (w *worker) step(op operation) error {
	start := time.Now()
	m := &w.out
	e := event{operation: op, Worker: w.in.Worker}
	var err error
	if op.isWrite() {
		err = w.write(op)
	} else {
		err = w.read(&e)
	}
	if err != nil {
		return fmt.Errorf("op %d: %w", op.Seq, err)
	}
	m.Latencies = append(m.Latencies, float64(time.Since(start).Nanoseconds())/1000)
	m.Completed++
	if op.Seq%37 == 0 || op.Seq == 1 || op.Target == "fix:000" || op.Target == "fix:100" || op.Target == "fix:200" {
		e.Clock = w.clock["swarm"]
		m.Timeline = append(m.Timeline, e)
	}
	return nil
}

// Each phase uses new marker names. No worker can mistake a fast peer's next
// round for the current one or change a fact during a peer's execution phase.
func (w *worker) barrier(dir, phase string) error {
	marker := func(i int) string {
		return filepath.Join(dir, fmt.Sprintf("%s.%d", phase, i))
	}
	f, err := os.OpenFile(marker(w.in.Worker), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	waitFor := []string{filepath.Join(dir, "start")}
	if phase != "ready" {
		waitFor = make([]string, w.in.Workers)
		for i := range waitFor {
			waitFor[i] = marker(i)
		}
	}
	deadline := time.Now().Add(60 * time.Second)
	for _, path := range waitFor {
		for {
			_, err := os.Stat(path)
			if err == nil {
				break
			}
			if !errors.Is(err, os.ErrNotExist) || time.Now().After(deadline) {
				return fmt.Errorf("barrier %s: %w", phase, err)
			}
			time.Sleep(time.Millisecond)
		}
	}
	return nil
}

func (w *worker) run(dir string) error {
	if err := w.prepare(); err != nil {
		return err
	}
	phase := "ready"
	for _, op := range w.in.Ops {
		next := "reads"
		if op.isWrite() {
			next = "writes"
		}
		next = fmt.Sprintf("%s.%d", next, op.Epoch)
		if phase != next {
			if err := w.barrier(dir, phase); err != nil {
				return err
			}
			phase = next
		}
		if err := w.step(op); err != nil {
			return err
		}
	}
	return w.barrier(dir, phase)
}

// In socket-restricted environments the coordinator forwards newline-framed
// requests to Node.ServeJSON. Keep the same RPC encoder and decoder.
type stream struct{ *bufio.Reader }

func (s stream) RoundTrip(r *http.Request) (*http.Response, error) {
	defer r.Body.Close()
	if _, err := io.Copy(os.Stdout, r.Body); err != nil {
		return nil, err
	}
	if _, err := fmt.Fprintln(os.Stdout); err != nil {
		return nil, err
	}
	line, err := s.ReadString('\n')
	if err != nil {
		return nil, err
	}
	return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(line))}, nil
}

func verifyWAL(path string) error {
	if _, err := os.Stat(path); err != nil {
		return err
	}
	db, err := ecs.Open(path)
	if err != nil {
		return err
	}
	defer db.Close()
	f, c, _, r := db.SnapshotWithRuledOut()
	if db.StoreRevision() != 2 || len(f) != 1 || f[0].ID != "probe" || f[0].Rev != 2 || f[0].Content != "down" ||
		len(c) != 1 || c[0].ID != "ready" || !slices.Equal(c[0].Requires, []ecs.Revision{{ID: "probe", Rev: 1}}) ||
		!slices.Equal(db.StaleCone(), []string{"ready"}) || len(r) != 1 || r[0].ID != "fix" || r[0].FalsifyingTrace != "probe failed" {
		return errors.New("unexpected persisted probe, claim or failed fix")
	}
	return nil
}

func run() error {
	input := flag.String("input", "", "JSON worker shard")
	url := flag.String("url", "", "slabd URL or stdio")
	mode := flag.String("mode", "", "naive, full_reverify, or causal_slab")
	dir := flag.String("barrier", "", "shared synchronization directory")
	output := flag.String("out", "", "worker report path")
	serve := flag.Bool("serve-stdio", false, "serve a single in-memory node on stdin/stdout")
	wal := flag.String("verify-wal", "", "check the Python WAL fixture with a cgo build")
	flag.Parse()
	if *serve {
		n, err := cluster.NewNode(cluster.Config{ID: "swarm"})
		if err != nil {
			return err
		}
		defer n.Close()
		return n.ServeJSON(struct {
			io.Reader
			io.Writer
		}{os.Stdin, os.Stdout})
	}
	if *wal != "" {
		return verifyWAL(*wal)
	}
	if *input == "" || *url == "" || *dir == "" || *output == "" || (*mode != "naive" && *mode != "full_reverify" && *mode != "causal_slab") {
		return errors.New("expected --input --url --mode --barrier --out")
	}
	raw, err := os.ReadFile(*input)
	if err != nil {
		return err
	}
	w := &worker{}
	if err := json.Unmarshal(raw, &w.in); err != nil {
		return err
	}
	w.out = report{Worker: w.in.Worker, Language: "go", Mode: *mode, Latencies: make([]float64, 0, len(w.in.Ops)), Timeline: []event{}}
	var transport http.RoundTripper
	if *url == "stdio" {
		*url = "http://localhost"
		transport = stream{bufio.NewReader(os.Stdin)}
	}
	w.client, err = cluster.NewClient(*url, transport)
	if err != nil {
		return err
	}
	if err := w.run(*dir); err != nil {
		return err
	}
	raw, err = json.Marshal(w.out)
	if err != nil {
		return err
	}
	return os.WriteFile(*output, raw, 0600)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "swarm16-worker:", err)
		os.Exit(1)
	}
}
