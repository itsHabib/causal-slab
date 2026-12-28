package ecs_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/cluster"
)

func loopbackAvailable(t *testing.T) bool {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		if os.Getenv("ECS_TEST_LIVE_HTTP") != "1" && (errors.Is(err, syscall.EPERM) || errors.Is(err, syscall.EACCES)) {
			t.Logf("loopback TCP bind blocked by sandbox (%v); pipe WSGI coverage runs in TestCloudClientPythonWSGI", err)
			return false
		}
		t.Fatalf("bind 127.0.0.1:0: %v", err)
	}
	coreOK(t, ln.Close())
	return true
}

func TestCloudClientLiveLoopbackHTTP(t *testing.T) {
	offline := os.Getenv("ECS_TEST_OFFLINE") == "1"
	if !offline && !loopbackAvailable(t) {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, "python3", "-B", "testdata/live_http_cluster.py")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	stdin, err := cmd.StdinPipe()
	coreOK(t, err)
	stdout, err := cmd.StdoutPipe()
	coreOK(t, err)
	coreOK(t, cmd.Start())
	defer func() {
		if err := stdin.Close(); err != nil {
			t.Errorf("close live cluster stdin: %v", err)
		}
		if err := cmd.Wait(); err != nil {
			t.Errorf("live HTTP cluster exit: %v: %s", err, stderr.String())
		}
	}()

	reader := bufio.NewReader(stdout)
	line, err := reader.ReadBytes('\n')
	if err != nil {
		t.Fatalf("read live cluster startup banner: %v: %s", err, stderr.String())
	}
	var boot struct {
		ServiceURL     string            `json:"service_url"`
		APIKey         string            `json:"api_key"`
		Workers        map[string]string `json:"workers"`
		ExpectedRoutes []string          `json:"expected_routes"`
	}
	coreOK(t, json.Unmarshal(line, &boot))
	if !strings.HasPrefix(boot.ServiceURL, "http://127.0.0.1:") || len(boot.Workers) != 4 {
		t.Fatalf("unexpected live cluster endpoints: %+v", boot)
	}

	// Keep the wire assertions identical with or without loopback permission.
	var transport http.RoundTripper
	if offline {
		transport = wsgiTransport{json.NewEncoder(stdin), json.NewDecoder(reader)}
	}
	client, err := ecs.NewCloudClient(boot.ServiceURL, boot.APIKey, transport)
	coreOK(t, err)

	slab, err := client.CreateSlab(ctx, ecs.SlabOptions{BudgetTokens: 8192, PageSize: 64})
	coreOK(t, err)

	localSlab, err := ecs.NewSlab(8192, 64, "")
	coreOK(t, err)
	coreOK(t, localSlab.PinInvariant("policy", "Verify signed session token"))
	routesFact := graphFact(t, localSlab.EpistemicGraph, "routes", "GET /orders\n"+strings.Repeat("handler_v1 = true\n", 10))
	docsFact := graphFact(t, localSlab.EpistemicGraph, "docs", "Orders API v1 reference published")
	endpointClaim, err := localSlab.DeriveClaim("endpoint", "GET /orders lists orders", routesFact.Ref())
	coreOK(t, err)
	clientClaim, err := localSlab.DeriveClaim("client_β", "Client calls GET /orders", endpointClaim.Ref())
	coreOK(t, err)
	docsClaim, err := localSlab.DeriveClaim("docs_ok", "Docs match published API", docsFact.Ref())
	coreOK(t, err)
	coreOK(t, localSlab.RuleOut("hyp:cdn", "CDN cached 405", "direct origin probe returned 405", routesFact.Ref()))

	// 1. Ingest invariant + negative-memory rule_out + facts + revision-pinned claims over live HTTP.
	_, err = client.Post(ctx, slab.SlabID, "ingest", map[string]any{
		"invariants": []map[string]string{{"id": "policy", "predicate": "Verify signed session token"}},
	})
	coreOK(t, err)
	facts, claims, _ := localSlab.Snapshot()
	ingested, err := client.Ingest(ctx, slab.SlabID, facts, claims)
	coreOK(t, err)
	if !slices.Equal(ingested.ValidClaimIDs, []string{clientClaim.ID, docsClaim.ID, endpointClaim.ID}) {
		t.Fatalf("unexpected valid claims after live ingest: %v", ingested.ValidClaimIDs)
	}
	_, err = client.Post(ctx, slab.SlabID, "ingest", map[string]any{
		"kind":             "rule_out",
		"id":               "hyp:cdn",
		"description":      "CDN cached 405",
		"falsifying_trace": "direct origin probe returned 405",
		"evidence":         []string{routesFact.ID},
	})
	coreOK(t, err)

	// 2. Compile vLLM payload + KV block plan over live TCP and verify SHA-256 block chain parity.
	const query = "Can the client list orders?"
	compiled, err := client.Post(ctx, slab.SlabID, "compile", map[string]any{"provider": "vllm", "query": query})
	coreOK(t, err)
	var vllmPayload struct {
		Prompt string `json:"prompt"`
	}
	coreOK(t, json.Unmarshal(compiled.CompiledPayload, &vllmPayload))
	kvResp, err := client.Post(ctx, slab.SlabID, "kv-plan", map[string]any{"query": query, "remember": true})
	coreOK(t, err)
	planner64, err := ecs.NewKVBlockTablePlanner(64, "")
	coreOK(t, err)
	wantBlocks := planner64.BlockHashes(vllmPayload.Prompt)
	if kvResp.KVPlan == nil || len(wantBlocks) < 3 || !slices.Equal(kvResp.KVPlan.BlockHashes, wantBlocks) {
		t.Fatalf("live kv-plan block mismatch: got %v, want %v", kvResp.KVPlan, wantBlocks)
	}

	// 3. Multi-node PrefixAffinityRouter parity + bounded-load routing across the 4 live worker URLs.
	workerNames := []string{"gpu-0", "gpu-1", "gpu-2", "gpu-3"}
	router, err := cluster.NewPrefixAffinityRouter(workerNames, cluster.RouterOptions{
		CapacityFactor:   1.25,
		ConcurrentAgents: 16,
	})
	coreOK(t, err)
	wirePlanner, err := ecs.NewKVBlockTablePlanner(16, "live-wire")
	coreOK(t, err)
	if len(boot.ExpectedRoutes) != 16 {
		t.Fatalf("expected 16 reference routes, got %d", len(boot.ExpectedRoutes))
	}
	replicaClients := make(map[string]*ecs.CloudClient, len(workerNames))
	for _, name := range workerNames {
		rc, err := ecs.NewCloudClient(boot.Workers[name], "", transport)
		coreOK(t, err)
		replicaClients[name] = rc
	}
	reserved := make([]string, 16)
	for i := range 16 {
		prefix := wirePlanner.BlockHashes(fmt.Sprintf("shared L0/L1 prefix group %d padded block text", i%3))
		w, err := router.Reserve(prefix)
		coreOK(t, err)
		if w != boot.ExpectedRoutes[i] {
			t.Fatalf("route %d mismatch: Go=%s Python=%s", i, w, boot.ExpectedRoutes[i])
		}
		if gotLoad := router.Loads()[w]; gotLoad > 5 {
			t.Fatalf("worker %s exceeded bounded-load cap 5: %d", w, gotLoad)
		}
		reserved[i] = w
		// Touch the routed worker's live HTTP replica endpoint (including URL-escaped Unicode claim ID "β").
		read, err := replicaClients[w].ReadClaim(ctx, "project", "β", 0)
		coreOK(t, err)
		if read.Epoch != 0 || read.Claim.Claim != "blocked" {
			t.Fatalf("unexpected initial replica read on %s: %+v", w, read)
		}
	}
	for _, w := range reserved {
		coreOK(t, router.Release(w))
	}

	// 4. Mutate fact r1 -> r2, enforce HTTP 422 on stale dependency pin, check waves, and verify HMAC HandoverCapsule.
	routesV2 := graphFact(t, localSlab.EpistemicGraph, "routes", "POST /orders/search\n"+strings.Repeat("handler_v2 = true\n", 10))
	afterEdit, err := client.Ingest(ctx, slab.SlabID, []ecs.FactNode{routesV2}, nil)
	coreOK(t, err)
	if !slices.Equal(afterEdit.StaleClaimIDs, []string{endpointClaim.ID, clientClaim.ID}) ||
		!slices.Equal(afterEdit.ValidClaimIDs, []string{docsClaim.ID}) {
		t.Fatalf("unexpected post-mutation state: valid=%v stale=%v", afterEdit.ValidClaimIDs, afterEdit.StaleClaimIDs)
	}
	staleAttempt := ecs.DerivedClaimNode{
		ID:       "stale_reader",
		Claim:    "derived from obsolete r1",
		Requires: []ecs.Revision{routesFact.Ref()},
		Status:   ecs.ClaimValid,
	}
	_, err = client.Ingest(ctx, slab.SlabID, nil, []ecs.DerivedClaimNode{staleAttempt})
	var cloudErr *ecs.CloudError
	if !errors.As(err, &cloudErr) || cloudErr.StatusCode != 422 {
		t.Fatalf("expected HTTP 422 read-skew rejection on stale r1 pin, got %v", err)
	}

	specPlan, err := client.Post(ctx, slab.SlabID, "speculative-plan", nil)
	coreOK(t, err)
	if !slices.EqualFunc(specPlan.Waves, localSlab.SpeculativeWaves(), slices.Equal) {
		t.Fatalf("speculative waves mismatch: remote=%v local=%v", specPlan.Waves, localSlab.SpeculativeWaves())
	}

	handover, err := client.Post(ctx, slab.SlabID, "handover", map[string]any{
		"budget_tokens": 4096,
		"next_action":   "Update client to POST /orders/search",
	})
	coreOK(t, err)
	secret := []byte("ecs-interop-fixture")
	if handover.Capsule == nil || !handover.Capsule.Verify(secret, slab.SlabID) {
		t.Fatalf("live HMAC HandoverCapsule verification failed: %+v", handover.Capsule)
	}
	if !slices.Equal(handover.Capsule.StaleInvalidatedIDs, []string{clientClaim.ID, endpointClaim.ID}) ||
		len(handover.Capsule.ValidClaims) != 1 || handover.Capsule.ValidClaims[0].ID != docsClaim.ID ||
		len(handover.Capsule.RuledOut) != 1 || handover.Capsule.RuledOut[0].ID != "hyp:cdn" ||
		!strings.Contains(handover.Capsule.RenderedPrompt, "direct origin probe returned 405") {
		t.Fatalf("unexpected capsule contents: %+v", handover.Capsule)
	}
	tampered := *handover.Capsule
	tampered.RenderedPrompt += " "
	if tampered.Verify(secret, slab.SlabID) || handover.Capsule.Verify(secret, "other-slab") {
		t.Fatal("tampered or cross-slab capsule verified")
	}

	// 5. Multi-node epoch-fenced read-skew & bitset InvalidationGossip across all 4 live TCP ShardReplicas.
	replicaGraph := ecs.NewEpistemicGraph()
	coreOK(t, replicaGraph.PinInvariant("policy", "Verify signed session token"))
	buildFact := graphFact(t, replicaGraph, "build", "queued")
	repDocs := graphFact(t, replicaGraph, "docs", "published")
	coreOK(t, replicaGraph.RuleOut("hyp:cache", "stale CDN", "direct origin probe also failed", buildFact.Ref()))
	claimA, err := replicaGraph.DeriveClaim("a", "waiting", buildFact.Ref(), ecs.Revision{ID: "policy", Rev: 1})
	coreOK(t, err)
	_, err = replicaGraph.DeriveClaim("β", "blocked", claimA.Ref())
	coreOK(t, err)
	_, err = replicaGraph.DeriveClaim("stable", "available", repDocs.Ref())
	coreOK(t, err)

	writer, err := cluster.NewShardReplica("project", replicaGraph, true)
	coreOK(t, err)
	packet, err := writer.Invalidate(buildFact.ID)
	coreOK(t, err)

	for _, name := range workerNames {
		rc := replicaClients[name]
		if got, err := rc.ReadClaim(ctx, "project", "β", packet.Epoch); got != nil || !errors.Is(err, ecs.ErrStaleEpoch) {
			t.Fatalf("worker %s served stale epoch before gossip: %+v %v", name, got, err)
		}
		// Client must retain the monotonic epoch floor even when caller passes minEpoch=0.
		if got, err := rc.ReadClaim(ctx, "project", "stable", 0); got != nil || !errors.Is(err, ecs.ErrStaleEpoch) {
			t.Fatalf("worker %s bypassed client epoch floor: %+v %v", name, got, err)
		}
		ack, err := rc.Post(ctx, "project", "gossip", packet)
		coreOK(t, err)
		if !ack.Applied || ack.Epoch == nil || *ack.Epoch != packet.Epoch {
			t.Fatalf("worker %s did not apply gossip: %+v", name, ack)
		}
		dup, err := rc.Post(ctx, "project", "gossip", packet)
		coreOK(t, err)
		if dup.Applied || dup.Epoch == nil || *dup.Epoch != packet.Epoch {
			t.Fatalf("worker %s non-idempotent duplicate gossip: %+v", name, dup)
		}
		if got, err := rc.ReadClaim(ctx, "project", "β", 0); got != nil || !errors.Is(err, ecs.ErrStaleClaim) {
			t.Fatalf("worker %s served invalidated claim after gossip: %+v %v", name, got, err)
		}
		okRead, err := rc.ReadClaim(ctx, "project", "stable", packet.Epoch)
		coreOK(t, err)
		if okRead.Epoch != packet.Epoch || okRead.Claim.Claim != "available" {
			t.Fatalf("worker %s corrupted unaffected claim: %+v", name, okRead)
		}
	}
}
