// Command crash-worker speaks JSON-RPC over pipes through the crash supervisor.
// It has no knowledge of the kill schedule and never refreshes a rejected pin.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"

	slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
)

func run() error {
	worker := flag.Int("worker", -1, "worker index")
	rounds := flag.Int("rounds", 400, "number of decisions")
	flag.Parse()
	if *worker < 0 || *worker >= 8 || *rounds < 1 {
		return errors.New("invalid worker or rounds")
	}
	c := slab.NewStream(os.Stdin, os.Stdout)
	defer c.Close()
	ctx := context.Background()
	stale := 0
	for i := range *rounds {
		id := fmt.Sprintf("action:%03d", *worker*8+i%8)
		pin, err := c.Observe(ctx, id)
		if err != nil {
			return err
		}
		var inputs uint64
		for _, v := range pin.Inputs {
			inputs += v
		}
		result := fmt.Sprintf("%d/%d/%d/%d", *worker, i, pin.CausalEpoch, inputs)
		_, err = c.CommitIfFresh(ctx, pin, result)
		if errors.Is(err, slab.ErrStale) {
			stale++
		} else if err != nil {
			return err
		}
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]int{"ok": *rounds - stale, "stale": stale})
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
