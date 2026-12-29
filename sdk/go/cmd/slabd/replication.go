package main

import (
	"context"
	"errors"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func pipeEnds(raw string) (*os.File, *os.File, error) {
	read, write, ok := strings.Cut(raw, ":")
	a, errA := strconv.Atoi(read)
	b, errB := strconv.Atoi(write)
	if !ok || errA != nil || errB != nil || a < 3 || b < 3 || a == b {
		return nil, nil, errors.New("expected distinct readFD:writeFD")
	}
	r, w := os.NewFile(uintptr(a), "replica-in"), os.NewFile(uintptr(b), "replica-out")
	for _, f := range []*os.File{r, w} {
		st, err := f.Stat()
		if err != nil || st.Mode()&os.ModeNamedPipe == 0 {
			return nil, nil, errors.New("expected OS pipes")
		}
	}
	return r, w, nil
}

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
