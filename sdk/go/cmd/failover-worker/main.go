// Command failover-worker runs one result chain for failover_chaos_swarm.py.
// stdin/stdout carry only coordination and evidence. Graph traffic uses the
// multi-endpoint SDK over a separate pipe pair per server, or over HTTP.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
)

func connect() (*slab.Client, error) {
	if urls := os.Getenv("SLAB_URLS"); urls != "" {
		return slab.NewMultiClient(strings.Split(urls, ","), nil)
	}
	var streams []slab.Streams
	for _, endpoint := range strings.Split(os.Getenv("SLAB_PIPES"), ",") {
		r, w, ok := strings.Cut(endpoint, ":")
		in, er := strconv.Atoi(r)
		out, ew := strconv.Atoi(w)
		if !ok || er != nil || ew != nil || in < 3 || out < 3 || in == out {
			return nil, errors.New("expected read:write descriptor pairs in SLAB_PIPES")
		}
		streams = append(streams, slab.Streams{
			Reader: os.NewFile(uintptr(in), "reply"),
			Writer: os.NewFile(uintptr(out), "request"),
		})
	}
	return slab.NewMultiStream(streams...)
}

// The supervisor checks the complete sequence, including receipts and the
// transition from the last observation in one term to the first in the next.
type report struct {
	Committed int         `json:"committed"`
	Rejected  int         `json:"rejected"`
	History   string      `json:"history"`
	Marks     [][2]uint64 `json:"marks"`
}

func (r *report) sample(history, role string, term, lsn uint64) error {
	if r.History == "" {
		r.History = history
	}
	if history == "" || history != r.History || role != "primary" {
		return fmt.Errorf("unexpected history %q or role %q", history, role)
	}
	r.Marks = append(r.Marks, [2]uint64{term, lsn})
	return nil
}

func (r *report) receipt(a slab.Receipt) error {
	return r.sample(a.HistoryID, a.Role, a.LeaderTerm, a.AppliedLSN)
}

func (r *report) observation(o slab.Observation) error {
	return r.sample(o.HistoryID, o.Role, o.LeaderTerm, o.AppliedLSN)
}

func run() error {
	worker := flag.Int("worker", -1, "chain index")
	rounds := flag.Int("rounds", 400, "commits per chain")
	flag.Parse()
	if *worker < 0 || *worker >= 4 || *rounds < 5 || *rounds > 511 {
		return errors.New("invalid worker index or rounds")
	}
	client, err := connect()
	if err != nil {
		return err
	}
	defer client.Close()
	ctx := context.Background()
	output := json.NewEncoder(os.Stdout)
	var stats report
	parent, previous := "seed", "17"
	for i := range *rounds {
		id := fmt.Sprintf("result:%d:%d", *worker, i)
		registered, err := client.Register(ctx, id, parent)
		if err != nil {
			return err
		}
		if err := stats.receipt(registered); err != nil {
			return err
		}
		for {
			pair, err := client.BatchObserve(ctx, parent, id)
			if err != nil {
				return err
			}
			for _, o := range pair {
				if err := stats.observation(o); err != nil {
					return err
				}
			}
			input, pin := pair[0], pair[1]
			v, err := strconv.ParseInt(input.Value, 10, 64)
			if err != nil || !input.Fresh || input.Value != previous || pin.Fresh || pin.Inputs[parent] != input.CausalEpoch {
				return fmt.Errorf("missing input or repeated output for %s", id)
			}
			value := strconv.FormatInt((v*48271+int64(*worker+1))%2147483647, 10)
			if i == *rounds*(stats.Rejected+1)/5 {
				// Hold this actual observation and computed value while the
				// supervisor kills the primary. Never refresh an old pin.
				if err := output.Encode(stats); err != nil {
					return err
				}
				stats.Marks = nil
				var command string
				if _, err := fmt.Scanln(&command); err != nil || command != "commit" {
					return errors.New("lost supervisor")
				}
				if _, err = client.CommitIfFresh(ctx, pin, value); !errors.Is(err, slab.ErrStale) {
					return fmt.Errorf("expected stale rejection for %s, got %v", id, err)
				}
				stats.Rejected++
				continue // observe and recompute after the definitive rejection
			}
			ack, err := client.CommitIfFresh(ctx, pin, value)
			if err != nil {
				return err
			}
			if err := stats.receipt(ack); err != nil {
				return err
			}
			stats.Committed++
			parent, previous = id, value
			break
		}
	}
	last, err := client.Observe(ctx, parent)
	if err != nil {
		return err
	}
	if err := stats.observation(last); err != nil {
		return err
	}
	if !last.Fresh || last.Value != previous {
		return errors.New("final read lost acknowledged value")
	}
	return output.Encode(stats)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "failover-worker:", err)
		os.Exit(1)
	}
}
