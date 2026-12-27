package ecs

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"strings"
	"testing"
	"time"
)

type cloudTransport func(*http.Request) (*http.Response, error)

func (f cloudTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		defer req.Body.Close()
	}
	return f(req)
}

func transportClient(t *testing.T, transport cloudTransport) *CloudClient {
	t.Helper()
	c, err := NewCloudClient("https://cloud.example/edge/", "fixture", transport)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func cloudHTTP(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}

func cloudClaim(slabID, claimID string, epoch uint64) string {
	return fmt.Sprintf(`{"slab_id":%q,"epoch":%d,"claim":{"id":%q,"claim":"derived","rev":1,"status":"VALID"}}`, slabID, epoch, claimID)
}

func TestCloudSlabServiceAndRevisionPins(t *testing.T) {
	ctx := context.Background()
	calls := 0
	c := transportClient(t, func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Method != "POST" || r.Header.Get("X-API-Key") != "fixture" ||
			r.Header.Get("Content-Type") != "application/json" || r.Header.Get("Accept") != "application/json" {
			t.Fatal("missing service headers or wrong method")
		}
		data, err := io.ReadAll(r.Body)
		if err != nil || int64(len(data)) != r.ContentLength {
			t.Fatalf("expected explicit content length: %v", err)
		}
		switch r.URL.Path {
		case "/edge/v1/slabs":
			if string(data) != `{"page_size":64}` {
				t.Fatalf("unexpected slab options: %s", data)
			}
			return cloudHTTP(201, `{"slab_id":"s","tier":"trial"}`), nil
		case "/edge/v1/slabs/s/ingest":
			var input struct {
				Facts  []FactNode `json:"facts"`
				Claims []struct {
					DependsOn json.RawMessage `json:"depends_on"`
				} `json:"claims"`
			}
			if err := json.Unmarshal(data, &input); err != nil || len(input.Facts) != 1 ||
				input.Facts[0].Content != "v1" || len(input.Claims) != 1 ||
				string(input.Claims[0].DependsOn) != `[["f",1]]` {
				t.Fatalf("lost revision pins: %s, %v", data, err)
			}
			return cloudHTTP(200, `{"slab_id":"s","valid_claim_ids":["c"]}`), nil
		case "/edge/v1/slabs/s/compile":
			if string(data) != `{"provider":"vllm"}` {
				t.Fatalf("unexpected compile: %s", data)
			}
			return cloudHTTP(200, `{"slab_id":"s","compiled_payload":{"prompt":"hi"}}`), nil
		default:
			t.Fatalf("unexpected route: %s", r.URL)
			return nil, errors.New("unexpected route")
		}
	})
	s, err := c.CreateSlab(ctx, SlabOptions{PageSize: 64})
	if err != nil || s.SlabID != "s" || s.Epoch != nil {
		t.Fatalf("create: %v %v", s, err)
	}
	fact := FactNode{ID: "f", Rev: 1, Content: "v1"}
	claim := DerivedClaimNode{ID: "c", Claim: "ok", Requires: []Revision{fact.Ref()}, Status: ClaimValid}
	got, err := c.Ingest(ctx, s.SlabID, []FactNode{fact}, []DerivedClaimNode{claim})
	if err != nil || len(got.ValidClaimIDs) != 1 || got.ValidClaimIDs[0] != "c" {
		t.Fatalf("ingest: %v %v", got, err)
	}
	claim.Status = ClaimStale
	if _, err := c.Ingest(ctx, "s", nil, []DerivedClaimNode{claim}); !errors.Is(err, ErrStaleClaim) {
		t.Fatalf("expected local stale rejection: %v", err)
	}
	claim.Status = ClaimValid
	claim.Requires[0].Rev = 0
	if _, err := c.Ingest(ctx, "s", nil, []DerivedClaimNode{claim}); !errors.Is(err, ErrStaleRevision) {
		t.Fatalf("expected bad dependency rejection: %v", err)
	}
	for _, fenced := range []bool{false, true} {
		if fenced {
			c.Fence("s", 1)
		}
		out, err := c.Post(ctx, "s", "compile", map[string]any{"provider": "vllm"})
		if fenced {
			if out != nil || !errors.Is(err, ErrStaleEpoch) {
				t.Fatalf("unfenced response escaped after invalidation: %v %v", out, err)
			}
		} else if err != nil || string(out.CompiledPayload) != `{"prompt":"hi"}` {
			t.Fatalf("compile: %v %v", out, err)
		}
	}
	if calls != 4 {
		t.Fatalf("%d requests, want 4", calls)
	}
}

func TestCloudEpochFence(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(2026122701))
	for i := 0; i < 64; i++ {
		// Include epochs outside the exact integer range of a JSON float.
		e := rng.Uint64() >> 1
		if i == 0 {
			e = ^uint64(0) - 1
		}
		served := e
		c := transportClient(t, func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.Path != "/edge/v1/slabs/s/claims/c" ||
				r.Header.Get("X-ECS-Min-Epoch") != fmt.Sprint(e+1) {
				t.Fatalf("wrong request for epoch %d: %s %s", e+1, r.Method, r.URL)
			}
			return cloudHTTP(200, cloudClaim("s", "c", served)), nil
		})
		c.Fence("s", e+1)
		c.Fence("s", e)
		c.Fence("other", ^uint64(0))
		if got, err := c.ReadClaim(ctx, "s", "c", e); got != nil || !errors.Is(err, ErrStaleEpoch) {
			t.Fatalf("witness %d accepted stale epoch %d: %v %v", i, e, got, err)
		}
		served++
		if got, err := c.ReadClaim(ctx, "s", "c", 0); err != nil || got.Epoch != e+1 || got.Claim.ID != "c" {
			t.Fatalf("witness %d rejected current epoch: %v %v", i, got, err)
		}
	}
}

func TestCloudDelayedReadLosesToNewerEpoch(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	started, resume := make(chan struct{}), make(chan struct{})
	c := transportClient(t, func(r *http.Request) (*http.Response, error) {
		if strings.HasSuffix(r.URL.Path, "/old") {
			close(started)
			select {
			case <-resume:
				return cloudHTTP(200, cloudClaim("s", "old", 1)), nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		return cloudHTTP(200, cloudClaim("s", "new", 2)), nil
	})
	done := make(chan error, 1)
	go func() {
		out, err := c.ReadClaim(ctx, "s", "old", 1)
		if out != nil {
			err = fmt.Errorf("stale claim escaped: %v", out)
		}
		done <- err
	}()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if _, err := c.ReadClaim(ctx, "s", "new", 1); err != nil {
		t.Fatal(err)
	}
	close(resume)
	if err := <-done; !errors.Is(err, ErrStaleEpoch) {
		t.Fatalf("expected an in-flight read to fail: %v", err)
	}
}

func TestCloudClaimIdentityAndNegativeReplies(t *testing.T) {
	ok := cloudClaim("s", "c", 0)
	for _, invalid := range []string{
		cloudClaim("other", "c", 0),
		cloudClaim("s", "wrong", 0),
		strings.Replace(ok, `"epoch":0,`, "", 1),
		strings.Replace(ok, `"epoch":0`, `"epoch":null`, 1),
		strings.Replace(ok, `"epoch":0`, `"epoch":-1`, 1),
		strings.Replace(ok, "VALID", "STALE", 1),
		strings.Replace(ok, `"rev":1`, `"rev":0`, 1),
		ok + "{}",
	} {
		c := transportClient(t, func(*http.Request) (*http.Response, error) {
			return cloudHTTP(200, invalid), nil
		})
		if got, err := c.ReadClaim(context.Background(), "s", "c", 0); err == nil || got != nil {
			t.Fatalf("accepted invalid response: %s", invalid)
		}
	}

	calls := 0
	c := transportClient(t, func(*http.Request) (*http.Response, error) {
		calls++
		switch calls {
		case 1:
			return cloudHTTP(409, `{"error":"stale_claim","slab_id":"s","epoch":2}`), nil
		case 2:
			return cloudHTTP(200, cloudClaim("s", "c", 1)), nil
		case 3:
			return cloudHTTP(409, `{"error":"stale_epoch","slab_id":"s","epoch":2,"required_epoch":3}`), nil
		default:
			return cloudHTTP(200, cloudClaim("s", "c", 2)), nil
		}
	})
	for _, want := range []error{ErrStaleClaim, ErrStaleEpoch, ErrStaleEpoch, ErrStaleEpoch} {
		if out, err := c.ReadClaim(context.Background(), "s", "c", 0); out != nil || !errors.Is(err, want) {
			t.Fatalf("want %v, got %v %v", want, out, err)
		}
	}
}

func TestCloudRejectsAmbiguousClaimBatches(t *testing.T) {
	c := transportClient(t, func(*http.Request) (*http.Response, error) {
		t.Fatal("invalid batch reached the server")
		return nil, errors.New("invalid batch")
	})
	a := DerivedClaimNode{ID: "a", Claim: "first", Requires: []Revision{{ID: "b", Rev: 1}}}
	b := DerivedClaimNode{ID: "b", Claim: "second", Requires: []Revision{{ID: "a", Rev: 1}}}
	for _, batch := range [][]DerivedClaimNode{{a, a}, {a, b}} {
		if _, err := c.Ingest(context.Background(), "s", nil, batch); err == nil {
			t.Fatal("accepted duplicate or cyclic claims")
		}
	}
}

func TestCloudReadRetryRefreshesFence(t *testing.T) {
	var c *CloudClient
	calls := 0
	c = transportClient(t, func(r *http.Request) (*http.Response, error) {
		calls++
		switch calls {
		case 1:
			c.Fence("s", 2)
			return cloudHTTP(503, "unavailable"), nil
		case 2:
			return nil, io.ErrUnexpectedEOF
		}
		if r.Header.Get("X-ECS-Min-Epoch") != "2" {
			t.Fatal("retry failed to carry the newer fence")
		}
		return cloudHTTP(200, cloudClaim("s", "c", 2)), nil
	})
	start := time.Now()
	out, err := c.ReadClaim(context.Background(), "s", "c", 0)
	if err != nil || out.Epoch != 2 || calls != 3 || time.Since(start) < 150*time.Millisecond {
		t.Fatalf("expected two backed-off retries, got %d attempts: %v %v", calls, out, err)
	}
}

func TestCloudNoReplayOfMutationsOrPermanentFailures(t *testing.T) {
	ctx := context.Background()
	for _, status := range []int{307, 422, 429, 503} {
		calls := 0
		c := transportClient(t, func(*http.Request) (*http.Response, error) {
			calls++
			resp := cloudHTTP(status, `{"error":"epistemic_graph_rejected","detail":"stale dependency"}`)
			if status == 307 {
				resp.Header.Set("Location", "https://other.example/")
			}
			return resp, nil
		})
		var err error
		if status == 503 || status == 422 {
			_, err = c.Post(ctx, "s", "ingest", map[string]any{"kind": "fact"})
		} else {
			_, err = c.ReadClaim(ctx, "s", "c", 0)
		}
		var problem *CloudError
		if calls != 1 || !errors.As(err, &problem) || problem.StatusCode != status {
			t.Fatalf("HTTP %d: %d requests, err %v", status, calls, err)
		}
	}
}

func TestCloudContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls := 0
	c := transportClient(t, func(*http.Request) (*http.Response, error) {
		calls++
		cancel()
		return cloudHTTP(503, "offline"), nil
	})
	for i := 0; i < 2; i++ {
		if out, err := c.ReadClaim(ctx, "s", "c", 0); out != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("expected cancellation, got %v %v", out, err)
		}
	}
	if calls != 1 {
		t.Fatalf("retried canceled context %d times", calls-1)
	}
}

func TestCloudGossipFencesEvenIfDeliveryFails(t *testing.T) {
	ctx := context.Background()
	var message struct {
		SlabID string `json:"slab_id"`
		Epoch  uint64 `json:"epoch"`
	}
	message.SlabID, message.Epoch = "s", 7
	c := transportClient(t, func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/edge/v1/slabs/s/gossip":
			if r.Method != "POST" || r.Header.Get("X-ECS-Min-Epoch") != fmt.Sprint(message.Epoch) {
				t.Fatal("missing gossip fence")
			}
			if message.Epoch == 8 {
				return nil, io.ErrUnexpectedEOF
			}
			return cloudHTTP(200, `{"slab_id":"s","epoch":7,"applied":true}`), nil
		default:
			return cloudHTTP(200, cloudClaim("s", "c", 7)), nil
		}
	})
	reply, err := c.Post(ctx, "s", "gossip", message)
	if err != nil || !reply.Applied || reply.Epoch == nil || *reply.Epoch != 7 {
		t.Fatalf("gossip acknowledgment: %v %v", reply, err)
	}
	message.Epoch++
	if _, err := c.Post(ctx, "s", "gossip", message); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("expected delivery failure: %v", err)
	}
	if out, err := c.ReadClaim(ctx, "s", "c", 0); out != nil || !errors.Is(err, ErrStaleEpoch) {
		t.Fatalf("stale claim after failed delivery: %v %v", out, err)
	}
}
