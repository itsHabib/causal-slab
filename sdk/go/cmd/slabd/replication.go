package main

import (
	"context"
	"errors"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func (c *config) destinations(transport http.RoundTripper) error {
	if c.replicas == "" {
		return nil
	}
	for _, item := range strings.Split(c.replicas, ",") {
		var target cluster.FrameTransport
		if fds, ok := strings.CutPrefix(item, "pipe:"); ok {
			r, w, err := pipeEnds(fds)
			if err != nil {
				return err
			}
			target = cluster.NewPipeTransport(r, w)
		} else {
			var err error
			target, err = cluster.NewHTTPTransport(item, transport)
			if err != nil {
				return err
			}
		}
		c.node.Replicas = append(c.node.Replicas, target)
	}
	return nil
}

func (c config) stream(ctx context.Context, node *cluster.Node) {
	ticker := time.NewTicker(c.interval)
	defer ticker.Stop()
	var failed bool
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			_, err := node.SyncReplicas()
			var rpc *cluster.RPCError
			if errors.As(err, &rpc) && rpc.Code == cluster.NotPrimaryCode {
				continue
			}
			if err != nil && !failed {
				log.Printf("replication: %v", err)
			}
			failed = err != nil
		}
	}
}
