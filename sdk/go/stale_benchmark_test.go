package ecs_test

import (
	"slices"
	"strconv"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// Mirror measure_pure_c_17node_swarm_ns in bench/distributed_cloud_swarm.py.
// Claims 0–12 reference claims or facts 13–16. Changing fact 13 reaches
// claims 0–5 and 12. The Go index returns the mask without ordering waves.
func BenchmarkStaleCone17(b *testing.B) {
	parents := [][]int{
		{13}, {0}, {0}, {13, 14}, {3}, {3},
		{15}, {6}, {6}, {16}, {9}, {9}, {13, 16},
	}
	claims := make([]ecs.DerivedClaimNode, len(parents))
	for i, deps := range parents {
		claims[i].ID = strconv.Itoa(i)
		for _, id := range deps {
			claims[i].Requires = append(claims[i].Requires, ecs.Revision{ID: strconv.Itoa(id), Rev: 1})
		}
	}
	dag, err := ecs.NewPackedDAG(claims)
	if err != nil {
		b.Fatal(err)
	}

	var mask []uint64
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		mask = dag.Descendants("13")
	}
	b.StopTimer()
	if !slices.Equal(mask, []uint64{0x103f}) {
		b.Fatalf("got mask %x, want claims 0–5 and 12", mask)
	}
}
