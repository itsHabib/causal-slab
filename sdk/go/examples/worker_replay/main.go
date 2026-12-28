// Command worker_replay records why a request with a warm prefix went to
// a cold worker. It exchanges real node snapshots directly, without sockets.
package main

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func main() {
	out := flag.String("out", "workers.html", "offline replay destination")
	flag.Parse()
	if err := record(*out); err != nil {
		log.Fatal(err)
	}
	fmt.Println(*out)
}

func record(out string) error {
	dir, err := os.MkdirTemp("", "worker-replay-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	db := filepath.Join(dir, "writer.db")
	writer, err := cluster.NewNode(cluster.Config{
		ID: "writer", Peers: []string{"reviewer"}, SlotsPerWorker: 1, Journal: db,
	})
	if err != nil {
		return err
	}
	err = exercise(writer)
	if err := errors.Join(err, writer.Close()); err != nil {
		return err
	}
	return ecs.ExportStudio(db, out)
}

// Exchange the same cumulative snapshots carried by the gossip RPC.
func exchange(writer, reviewer *cluster.Node) error {
	local, err := writer.Snapshot(nil)
	if err != nil {
		return err
	}
	remote, err := reviewer.Merge(local)
	if err != nil {
		return err
	}
	if _, err = writer.Merge(remote); err != nil {
		return err
	}
	return writer.ReportWorker("reviewer", remote.Clock)
}

func exercise(writer *cluster.Node) (err error) {
	reviewer, err := cluster.NewNode(cluster.Config{ID: "reviewer"})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, reviewer.Close()) }()
	planner, err := ecs.NewKVBlockTablePlanner(cluster.PrefixBlockSize, "example")
	if err != nil {
		return err
	}
	tokens := make([]uint32, 12*cluster.PrefixBlockSize)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	original := planner.HashBlocks(tokens)
	request := func(worker string) error {
		r, err := writer.Route(original, nil)
		if err != nil {
			return err
		}
		if r.Worker != worker || r.Reused != 0 {
			return fmt.Errorf("expected a cold request on %s, got %+v", worker, r)
		}
		fmt.Printf("%s starts cold\n", worker)
		if err := writer.Complete(r.Ticket, true); err != nil {
			return err
		}
		return writer.Flush()
	}

	// During maintenance only the reviewer's inference worker is online.
	if _, err = writer.Observe("short-write", "Accept any positive byte count"); err != nil {
		return err
	}
	if err = exchange(writer, reviewer); err != nil {
		return err
	}
	if err = writer.MarkDown("writer"); err != nil {
		return err
	}
	if err = request("reviewer"); err != nil {
		return err
	}
	if err = writer.ReportWorker("writer", nil); err != nil {
		return err
	}

	// A partition separates a local edit from the reviewer's failing test.
	// The only worker with the whole prefix is now missing the edit.
	if _, err = writer.Observe("save-rule", "Require the exact byte count"); err != nil {
		return err
	}
	if _, err = reviewer.RuleOut("short-write", "Accept any positive byte count", "Saved 5 bytes, expected 20"); err != nil {
		return err
	}
	if err = request("writer"); err != nil {
		return err
	}
	if err = exchange(writer, reviewer); err != nil {
		return err
	}

	// Hold both requests in flight. Each worker has one slot and both have
	// the original prefix. Different edits break their chains at different pages.
	var batch []cluster.Reservation
	for _, keep := range []int{10, 8} {
		tokens[keep*cluster.PrefixBlockSize]++
		r, err := writer.Route(planner.HashBlocks(tokens), nil)
		if err != nil {
			return err
		}
		if r.Reused != keep {
			return fmt.Errorf("expected %d resident pages, got %d", keep, r.Reused)
		}
		fmt.Printf("%s reused %d of %d pages\n", r.Worker, r.Reused, r.Blocks)
		batch = append(batch, r)
	}
	for _, r := range batch {
		if err := writer.Complete(r.Ticket, true); err != nil {
			return err
		}
	}
	return nil // Close flushes both worker samples.
}
