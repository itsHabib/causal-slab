package ecs_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os/exec"
	"slices"
	"strings"
	"testing"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

// Each request goes to a real WSGI application over a private pair of pipes.
type wsgiTransport struct {
	send *json.Encoder
	recv *json.Decoder
}

func (w wsgiTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	var data []byte
	if req.Body != nil {
		defer req.Body.Close()
		var err error
		data, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
	}
	err := w.send.Encode(map[string]string{
		"host":   req.URL.Host,
		"method": req.Method, "path": req.URL.Path, "body": string(data),
		"account": req.Header.Get("X-API-Key"), "type": req.Header.Get("Content-Type"),
		"min_epoch": req.Header.Get("X-ECS-Min-Epoch"),
	})
	if err != nil {
		return nil, err
	}
	var reply struct {
		Status int
		Body   string
	}
	if err := w.recv.Decode(&reply); err != nil {
		return nil, err
	}
	return &http.Response{StatusCode: reply.Status, Body: io.NopCloser(strings.NewReader(reply.Body)), Header: make(http.Header)}, nil
}

func TestCloudClientPythonWSGI(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "python3", "-B", "testdata/wsgi.py")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	input, err := cmd.StdinPipe()
	coreOK(t, err)
	output, err := cmd.StdoutPipe()
	coreOK(t, err)
	coreOK(t, cmd.Start())
	defer func() {
		if err := input.Close(); err != nil {
			t.Error(err)
		}
		if err := cmd.Wait(); err != nil {
			t.Errorf("WSGI bridge: %v: %s", err, stderr.String())
		}
	}()
	client, err := ecs.NewCloudClient("https://example.invalid", "test", wsgiTransport{json.NewEncoder(input), json.NewDecoder(output)})
	coreOK(t, err)
	slab, err := client.CreateSlab(ctx, ecs.SlabOptions{PageSize: 64})
	coreOK(t, err)
	t.Run("snapshot places parents before children", func(t *testing.T) {
		demo, err := client.CreateSlab(ctx, ecs.SlabOptions{})
		coreOK(t, err)
		m := ecs.NewEpistemicGraph()
		routes := graphFact(t, m, "routes", "GET /orders")
		endpoint := graphClaim(t, m, "endpoint", routes.Ref())
		graphClaim(t, m, "client", endpoint.Ref())
		facts, claims, _ := m.Snapshot()
		_, err = client.Ingest(ctx, demo.SlabID, facts, claims)
		coreOK(t, err)
		if claims[0].ID != "client" {
			t.Fatal("Ingest reordered caller-owned claims")
		}
	})

	g := ecs.NewEpistemicGraph()
	f := graphFact(t, g, "build", "queued")
	docs := graphFact(t, g, "docs", "published")
	a, err := g.DeriveClaim("a", "waiting", f.Ref())
	coreOK(t, err)
	b, err := g.DeriveClaim("β", "blocked", a.Ref())
	coreOK(t, err)
	stable, err := g.DeriveClaim("stable", "available", docs.Ref())
	coreOK(t, err)
	_, err = client.Ingest(ctx, slab.SlabID, []ecs.FactNode{f, docs}, []ecs.DerivedClaimNode{a, b, stable})
	coreOK(t, err)
	compiled, err := client.Post(ctx, slab.SlabID, "compile", map[string]string{"provider": "vllm"})
	coreOK(t, err)
	var request struct{ Prompt string }
	coreOK(t, json.Unmarshal(compiled.CompiledPayload, &request))
	kv, err := client.Post(ctx, slab.SlabID, "kv-plan", nil)
	coreOK(t, err)
	planner, err := ecs.NewKVBlockTablePlanner(64, "")
	coreOK(t, err)
	if kv.KVPlan == nil || len(kv.KVPlan.BlockHashes) == 0 || !slices.Equal(kv.KVPlan.BlockHashes, planner.BlockHashes(request.Prompt)) {
		t.Fatal("compiled vLLM prompt and stored plan differ")
	}
	_, err = client.Ingest(ctx, slab.SlabID, []ecs.FactNode{{ID: f.ID, Content: "complete"}}, nil)
	coreOK(t, err)
	_, err = client.Ingest(ctx, slab.SlabID, nil, []ecs.DerivedClaimNode{a})
	var status *ecs.CloudError
	if !errors.As(err, &status) || status.StatusCode != 422 {
		t.Fatalf("old revision accepted: %v", err)
	}
	handover, err := client.Post(ctx, slab.SlabID, "handover", map[string]string{"next_action": "Check build output"})
	coreOK(t, err)
	if handover.Capsule == nil || !handover.Capsule.Verify([]byte("ecs-interop-fixture"), slab.SlabID) || !slices.Equal(handover.Capsule.StaleInvalidatedIDs, []string{"a", "β"}) {
		t.Fatal("invalid handover or stale read")
	}

	// The replica holds the original snapshot. Invalidate on the Go side
	// and require the writer's epoch before the gossip packet arrives.
	writer, err := cluster.NewShardReplica("project", g, true)
	coreOK(t, err)
	initial, err := client.ReadClaim(ctx, "project", "β", 0)
	coreOK(t, err)
	if initial.Epoch != 0 || initial.Claim.Claim != "blocked" || !slices.Equal(initial.Claim.Requires, b.Requires) {
		t.Fatalf("bad initial claim or missing pins: %+v", initial)
	}
	packet, err := writer.Invalidate(f.ID)
	coreOK(t, err)
	if got, err := client.ReadClaim(ctx, "project", "β", packet.Epoch); got != nil || !errors.Is(err, ecs.ErrStaleEpoch) {
		t.Fatalf("lagging replica served claim: %v", err)
	}
	reply, err := client.Post(ctx, "project", "gossip", packet)
	coreOK(t, err)
	if !reply.Applied || reply.Epoch == nil || *reply.Epoch != packet.Epoch {
		t.Fatal("gossip not applied")
	}
	if got, err := client.ReadClaim(ctx, "project", "β", 0); got != nil || !errors.Is(err, ecs.ErrStaleClaim) {
		t.Fatalf("invalidated claim survived: %v", err)
	}
	got, err := client.ReadClaim(ctx, "project", "stable", 0)
	coreOK(t, err)
	if got.Epoch != packet.Epoch || got.Claim.Claim != "available" {
		t.Fatal("unaffected claim lost")
	}
}
