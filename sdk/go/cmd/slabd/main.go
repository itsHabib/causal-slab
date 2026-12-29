// Command slabd serves a Causal Slab node over HTTP JSON-RPC on trusted links.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

type config struct {
	node      cluster.Config
	listen    string
	stdio     bool
	replicaIn string
	replicas  string
	clients   map[string]*cluster.Client
	interval  time.Duration
	timeout   time.Duration
}

func parseArgs(args []string, output io.Writer, transport http.RoundTripper) (config, error) {
	var c config
	var peers string
	fs := flag.NewFlagSet("slabd", flag.ContinueOnError)
	fs.SetOutput(output)
	fs.StringVar(&c.listen, "listen", "127.0.0.1:8796", "trusted HTTP address (host:port or unix:/path)")
	fs.StringVar(&c.node.ID, "id", "", "unique stable writer ID (default: listen address)")
	fs.StringVar(&c.node.Cluster, "cluster", "default", "replication group")
	fs.StringVar(&peers, "peers", "", "comma-separated host:port or id=http://host:port peers")
	fs.StringVar(&c.node.Journal, "journal", "", "dedicated local journal file (default: memory only)")
	fs.StringVar(&c.node.WAL, "wal", "", "dedicated CRC32C epoch and fact log")
	fs.StringVar(&c.node.Snapshot, "snapshot", "", "atomic checkpoint file for epoch_compact (requires --wal)")
	fs.StringVar(&c.node.Sync, "sync", "always", "WAL sync policy: always or batch")
	fs.StringVar(&c.node.Role, "role", "", "primary or standby (default: standalone)")
	fs.StringVar(&c.node.Fence, "fence", "", "shared durable term and confirmed LSN file")
	fs.StringVar(&c.node.Replication, "replication", "", "sync-standby (default), quorum, or async")
	fs.StringVar(&c.replicas, "replicas", "", "comma-separated HTTP(S) roots, unix:///path or pipe:readFD:writeFD")
	fs.StringVar(&c.replicaIn, "replica-in", "", "comma-separated readFD:writeFD pairs for inbound replication streams")
	fs.DurationVar(&c.node.ReplicaTimeout, "replica-timeout", 5*time.Second, "deadline per standby")
	fs.BoolVar(&c.stdio, "stdio", false, "serve newline-delimited JSON-RPC on stdin/stdout instead of TCP")
	fs.IntVar(&c.node.SlotsPerWorker, "slots", 4, "concurrent reservations per worker")
	fs.IntVar(&c.node.CachePages, "cache-pages", 4096, "estimated resident 64-token blocks per worker")
	fs.DurationVar(&c.node.LeaseTTL, "lease-ttl", 30*time.Second, "abandon uncompleted reservations after this duration")
	fs.DurationVar(&c.interval, "interval", time.Second, "peer exchange and telemetry flush interval")
	fs.DurationVar(&c.timeout, "timeout", 500*time.Millisecond, "deadline for one peer exchange")
	if err := fs.Parse(args); err != nil {
		return c, err
	}
	if fs.NArg() != 0 || c.interval <= 0 || c.timeout <= 0 || c.node.LeaseTTL <= 0 ||
		c.node.SlotsPerWorker < 1 || c.node.CachePages < 1 {
		return c, errors.New("expected flags only, positive durations and positive capacities")
	}
	if c.stdio && peers != "" {
		return c, errors.New("--stdio cannot poll peers")
	}
	if c.node.WAL == "" && c.node.Snapshot != "" || c.node.WAL != "" && c.node.Journal != "" ||
		c.node.Sync != "batch" && c.node.Sync != "always" {
		return c, errors.New("use --wal with optional --snapshot and --sync=always|batch, or --journal")
	}
	if c.replicaIn != "" && c.node.Role == "" || c.node.ReplicaTimeout <= 0 ||
		(c.node.Role != "" && (c.node.ID == "" || peers != "")) {
		return c, errors.New("replication requires an explicit --id, --role and no --peers")
	}
	if _, _, err := net.SplitHostPort(c.listen); err != nil && !strings.HasPrefix(c.listen, "unix:/") {
		return c, err
	}
	if c.node.ID == "" {
		c.node.ID = c.listen
	}
	c.clients = make(map[string]*cluster.Client)
	if peers == "" {
		return c, nil
	}
	for _, item := range strings.Split(peers, ",") {
		id, root, named := strings.Cut(strings.TrimSpace(item), "=")
		if !named {
			root = id
		}
		if !strings.Contains(root, "://") {
			root = "http://" + root
		}
		client, err := cluster.NewClient(root, transport)
		if err != nil {
			return c, err
		}
		if !named {
			u, _ := url.Parse(root) // validated by NewClient
			id = u.Host
		}
		if id == "" || id == c.node.ID || c.clients[id] != nil {
			return c, errors.New("expected distinct peer IDs excluding this node")
		}
		c.clients[id] = client
		c.node.Peers = append(c.node.Peers, id)
	}
	return c, nil
}

// Each peer has an independent deadline. One partition must not delay all
// the healthy peers or the process's local telemetry checkpoints.
func (c config) maintain(ctx context.Context, node *cluster.Node) {
	var wg sync.WaitGroup
	for id, peer := range c.clients {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ticker := time.NewTicker(c.interval)
			defer ticker.Stop()
			var failed bool
			for ctx.Err() == nil {
				call, cancel := context.WithTimeout(ctx, c.timeout)
				err := node.Sync(call, id, peer)
				cancel()
				if ctx.Err() != nil {
					return
				}
				if err != nil && !failed {
					log.Printf("peer %s unavailable: %v", id, err)
				} else if err == nil && failed {
					log.Printf("peer %s available", id)
				}
				failed = err != nil
				select {
				case <-ctx.Done():
					return
				case <-ticker.C:
				}
			}
		}()
	}
	ticker := time.NewTicker(c.interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			wg.Wait()
			return
		case <-ticker.C:
			if err := node.Flush(); err != nil {
				log.Printf("checkpoint: %v", err)
			}
		}
	}
}

// serve accepts any listener, including an in-memory transport. run owns the
// single TCP bind. Drain requests and join peer loops before closing the store.
func serve(ctx context.Context, ln net.Listener, c config, node *cluster.Node) error {
	server := &http.Server{
		Handler: node, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second,
		WriteTimeout: 30 * time.Second, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 16 << 10,
	}
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		c.maintain(ctx, node)
	}()
	stopped := make(chan error, 1)
	go func() { stopped <- server.Serve(ln) }()
	var serveErr error
	select {
	case serveErr = <-stopped:
	case <-ctx.Done():
	}
	cancel()
	drain, stop := context.WithTimeout(context.Background(), 5*time.Second)
	err := server.Shutdown(drain)
	stop()
	if err != nil {
		err = errors.Join(err, server.Close())
	}
	if serveErr == nil { // Serve always returns a non-nil error.
		serveErr = <-stopped
	}
	<-done
	if errors.Is(serveErr, http.ErrServerClosed) {
		return err
	}
	return errors.Join(serveErr, err)
}

func run() (err error) {
	c, err := parseArgs(os.Args[1:], os.Stderr, nil)
	if err != nil {
		return err
	}
	if err = c.destinations(nil); err != nil {
		return err
	}
	var incoming [][2]*os.File
	if c.replicaIn != "" {
		for _, pair := range strings.Split(c.replicaIn, ",") {
			in, out, err := pipeEnds(pair)
			if err != nil {
				return err
			}
			incoming = append(incoming, [2]*os.File{in, out})
		}
	}
	node, err := cluster.NewNode(c.node)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, node.Close()) }()
	streamCtx, stopStream := context.WithCancel(context.Background())
	defer stopStream()
	for _, stream := range incoming {
		go func(in, out *os.File) {
			defer in.Close()
			defer out.Close()
			if err := node.ServeReplication(in, out); err != nil {
				log.Printf("inbound replica stream: %v", err)
			}
		}(stream[0], stream[1])
	}
	if len(c.node.Replicas) > 0 {
		go c.stream(streamCtx, node)
	}
	if c.stdio {
		return node.ServeJSON(struct {
			io.Reader
			io.Writer
		}{os.Stdin, os.Stdout})
	}
	network, address := "tcp", c.listen
	if path, ok := strings.CutPrefix(address, "unix:"); ok {
		network, address = "unix", path
	}
	ln, err := net.Listen(network, address)
	if err != nil {
		return err
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	log.Printf("node %s listening on %s/rpc (trusted peers only)", c.node.ID, ln.Addr())
	return serve(ctx, ln, c, node)
}

func main() {
	if err := run(); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, "slabd:", err)
		os.Exit(1)
	}
}
