// Command route shows the checks to repeat after an API route changes.
package main

import (
	"fmt"
	"log"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func main() {
	mem, err := ecs.NewSlab(4096, 64, "project-a")
	if err != nil {
		log.Fatal(err)
	}
	file, err := mem.ObserveFact("routes", "GET /orders")
	if err != nil {
		log.Fatal(err)
	}
	route, err := mem.DeriveClaim("endpoint", "GET lists orders", file.Ref())
	if err != nil {
		log.Fatal(err)
	}
	if _, err := mem.DeriveClaim("client", "The client can list orders", route.Ref()); err != nil {
		log.Fatal(err)
	}

	pool, err := cluster.NewPrefixAffinityRouter([]string{"gpu-a", "gpu-b"}, cluster.RouterOptions{})
	if err != nil {
		log.Fatal(err)
	}
	for _, query := range []string{"Which endpoint?", "Can the client list orders?"} {
		turn, err := mem.Pack(query)
		if err != nil {
			log.Fatal(err)
		}
		worker, err := pool.Reserve(turn.PrefixHashes)
		if err != nil {
			log.Fatal(err)
		}
		// A serving adapter would send turn.Prompt to worker here.
		fmt.Printf("%s  %d matching blocks  %q\n", worker, turn.KV.ReusedVRAMBlocks, query)
		if err := pool.Release(worker); err != nil {
			log.Fatal(err)
		}
	}

	if _, err := mem.ObserveFact("routes", "POST /orders/search"); err != nil {
		log.Fatal(err)
	}
	fmt.Println("Recheck in order", mem.SpeculativeWaves())
}
