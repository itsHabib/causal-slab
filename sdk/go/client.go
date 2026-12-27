package ecs

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	// ErrStaleEpoch reports that the replica could not prove it met the slab's fence.
	ErrStaleEpoch = errors.New("ecs: missing or stale replica epoch")
	// ErrStaleClaim reports that a claim is no longer valid at the serving replica.
	ErrStaleClaim = errors.New("ecs: stale claim")
)

// CloudError carries an HTTP failure. Detail may contain application data.
type CloudError struct {
	StatusCode int
	Code       string
	Detail     string
	RetryAfter string // raw Retry-After header
}

func (e *CloudError) Error() string {
	return fmt.Sprintf("ecs: HTTP %d %s", e.StatusCode, e.Code)
}

func (e *CloudError) Unwrap() error {
	if e.StatusCode == http.StatusConflict {
		switch e.Code {
		case "stale_epoch":
			return ErrStaleEpoch
		case "stale_claim":
			return ErrStaleClaim
		}
	}
	return nil
}

// CloudClient talks to ECS Cloud and epoch-aware replicas. Share a client
// across concurrent requests for one tenant so all reads see the same fences.
// Construct it with NewCloudClient. Do not copy it after first use.
type CloudClient struct {
	baseURL string
	apiKey  string
	http    *http.Client
	mu      sync.Mutex
	epochs  map[string]uint64
}

// NewCloudClient accepts an HTTP(S) service root and optional API key. A nil
// transport uses http.DefaultTransport. Redirects are never followed.
func NewCloudClient(baseURL, apiKey string, transport http.RoundTripper) (*CloudClient, error) {
	u, err := url.Parse(baseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" ||
		u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return nil, errors.New("ecs: expected HTTP(S) service root without credentials, query or fragment")
	}
	return &CloudClient{
		baseURL: strings.TrimRight(u.String(), "/"),
		apiKey:  apiKey,
		epochs:  make(map[string]uint64),
		http: &http.Client{
			Transport:     transport,
			Timeout:       30 * time.Second,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}, nil
}

// Fence raises the minimum acceptable epoch for one slab. Call this on receipt
// of an invalidation, even while reads are in flight. Epoch zero also requires
// subsequent responses to carry an explicit epoch. A fence controls what
// this client will return. Legacy servers do not enforce it on writes, so pin
// claim dependencies explicitly with Ingest.
func (c *CloudClient) Fence(slabID string, epoch uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.epochs[slabID] = max(epoch, c.epochs[slabID])
}

// Recheck after decoding the body, under the same lock used by Fence. Merely
// sending the floor at dispatch time would let a slow old read race a new one.
func (c *CloudClient) accept(slabID string, epoch *uint64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	floor, fenced := c.epochs[slabID]
	if fenced && (epoch == nil || *epoch < floor) {
		return fmt.Errorf("%w: require at least %d", ErrStaleEpoch, floor)
	}
	if epoch != nil {
		c.epochs[slabID] = *epoch
	}
	return nil
}

// ClaimRead pairs the returned claim with the epoch it was read at.
type ClaimRead struct {
	SlabID string           `json:"slab_id"`
	Epoch  uint64           `json:"epoch"`
	Claim  DerivedClaimNode `json:"claim"`
}

// ReadClaim reads from an epoch-aware replica. It never returns a stale claim
// or silently falls back to an unfenced server. Transient failures get at
// most two retries, after 50 ms and 100 ms, within the caller's context.
func (c *CloudClient) ReadClaim(ctx context.Context, slabID, claimID string, minEpoch uint64) (*ClaimRead, error) {
	if !validSegment(slabID) || !validSegment(claimID) {
		return nil, errors.New("ecs: expected one path segment per slab and claim ID")
	}
	c.Fence(slabID, minEpoch)
	path := "/v1/slabs/" + url.PathEscape(slabID) + "/claims/" + url.PathEscape(claimID)
	data, err := c.request(ctx, http.MethodGet, path, slabID, nil)
	if err != nil {
		return nil, err
	}
	var reply struct {
		SlabID string           `json:"slab_id"`
		Epoch  *uint64          `json:"epoch"`
		Claim  DerivedClaimNode `json:"claim"`
	}
	if err := json.Unmarshal(data, &reply); err != nil {
		return nil, fmt.Errorf("ecs: decode claim: %w", err)
	}
	if reply.SlabID != slabID || reply.Claim.ID != claimID {
		return nil, errors.New("ecs: replica returned a different slab or claim")
	}
	if err := c.accept(slabID, reply.Epoch); err != nil {
		return nil, err
	}
	if reply.Claim.Status != ClaimValid || reply.Claim.Rev < 1 || !validText(reply.Claim.Claim) {
		return nil, ErrStaleClaim
	}
	return &ClaimRead{SlabID: slabID, Epoch: *reply.Epoch, Claim: reply.Claim}, nil
}

// SlabOptions uses the server's defaults for zero-valued fields.
type SlabOptions struct {
	BudgetTokens int    `json:"budget_tokens,omitempty"`
	Profile      string `json:"profile,omitempty"`
	PageSize     int    `json:"page_size,omitempty"`
}

// SlabResponse exposes common ECS fields and the complete response for
// provider-specific payloads, quota and telemetry. Legacy servers omit Epoch.
type SlabResponse struct {
	SlabID          string           `json:"slab_id"`
	Epoch           *uint64          `json:"epoch"`
	ValidClaimIDs   []string         `json:"valid_claim_ids"`
	StaleClaimIDs   []string         `json:"stale_claim_ids"`
	CompiledPayload json.RawMessage  `json:"compiled_payload"`
	Capsule         *HandoverCapsule `json:"capsule"`
	KVPlan          *KVBlockPlan     `json:"kv_plan"`
	Waves           [][]string       `json:"waves"`
	Applied         bool             `json:"applied"`
	Raw             json.RawMessage  `json:"-"`
}

// CreateSlab creates a new ephemeral ECS Cloud slab.
func (c *CloudClient) CreateSlab(ctx context.Context, options SlabOptions) (*SlabResponse, error) {
	return c.post(ctx, "", "", options)
}

// The server reads a batch sequentially. Snapshot returns ID order, which
// can put a child before its parent. Visit in-batch dependencies first and
// leave references to already stored nodes for the server to validate.
func orderClaims(claims []DerivedClaimNode) ([]DerivedClaimNode, error) {
	index := make(map[string]int, len(claims))
	for i, c := range claims {
		if _, exists := index[c.ID]; exists {
			return nil, fmt.Errorf("ecs: duplicate claim %q in batch", c.ID)
		}
		index[c.ID] = i
	}
	const (
		visiting = 1
		complete = 2
	)
	state := make([]uint8, len(claims))
	ordered := make([]DerivedClaimNode, 0, len(claims))
	var visit func(int) error
	visit = func(i int) error {
		switch state[i] {
		case complete:
			return nil
		case visiting:
			return fmt.Errorf("ecs: cyclic dependency at %q", claims[i].ID)
		}
		state[i] = visiting
		for _, pin := range claims[i].Requires {
			if j, ok := index[pin.ID]; ok {
				if err := visit(j); err != nil {
					return err
				}
			}
		}
		state[i] = complete
		ordered = append(ordered, claims[i])
		return nil
	}
	for i := range claims {
		if err := visit(i); err != nil {
			return nil, err
		}
	}
	return ordered, nil
}

// Ingest sends facts and claims with their exact dependency revisions. It
// accepts one entry per claim in any order and submits parents first. ECS
// Cloud rejects outdated pins atomically with HTTP 422. Only submit facts
// when the sender owns the observation, as the service assigns its revision.
func (c *CloudClient) Ingest(ctx context.Context, slabID string, facts []FactNode, claims []DerivedClaimNode) (*SlabResponse, error) {
	body := make(map[string]any)
	if len(facts) > 0 {
		items := make([]map[string]string, len(facts))
		for i, fact := range facts {
			items[i] = map[string]string{"id": fact.ID, "content": fact.Content}
		}
		body["facts"] = items
	}
	if len(claims) > 0 {
		ordered, err := orderClaims(claims)
		if err != nil {
			return nil, err
		}
		items := make([]map[string]any, len(ordered))
		for i, claim := range ordered {
			if (claim.Status != "" && claim.Status != ClaimValid) || len(claim.Requires) == 0 {
				return nil, ErrStaleClaim
			}
			for _, pin := range claim.Requires {
				if !validNodeID(pin.ID) || pin.Rev < 1 {
					return nil, ErrStaleRevision
				}
			}
			items[i] = map[string]any{"id": claim.ID, "claim": claim.Claim, "depends_on": claim.Requires}
		}
		body["claims"] = items
	}
	return c.Post(ctx, slabID, "ingest", body)
}

// Post sends a service-native JSON object to a slab endpoint. For claims,
// prefer Ingest so revisions are pinned. For replica gossip, pass a trusted
// cluster.InvalidationGossip. Its epoch fences reads even if delivery fails.
// Metered or mutating operations are never automatically replayed.
func (c *CloudClient) Post(ctx context.Context, slabID, action string, body any) (*SlabResponse, error) {
	if !validSegment(slabID) {
		return nil, errors.New("ecs: invalid slab ID")
	}
	switch action {
	case "ingest", "compile", "speculative-plan", "handover", "kv-plan", "gossip":
	default:
		return nil, errors.New("ecs: unsupported slab action")
	}
	if body == nil {
		body = map[string]any{}
	}
	return c.post(ctx, slabID, action, body)
}

func validSegment(id string) bool {
	return validText(id) && id != "." && id != ".." && !strings.ContainsAny(id, "/\\")
}

func (c *CloudClient) post(ctx context.Context, slabID, action string, body any) (*SlabResponse, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	path := "/v1/slabs"
	if slabID != "" {
		path += "/" + url.PathEscape(slabID) + "/" + action
	}
	if action == "gossip" {
		// Read the exact epoch going on the wire without importing the
		// cluster package, which itself depends on this client.
		var packet struct {
			SlabID string `json:"slab_id"`
			Epoch  uint64 `json:"epoch"`
		}
		if err := json.Unmarshal(payload, &packet); err != nil || packet.SlabID != slabID || packet.Epoch == 0 {
			return nil, errors.New("ecs: gossip needs a matching slab ID and positive epoch")
		}
		c.Fence(slabID, packet.Epoch)
	}
	data, err := c.request(ctx, http.MethodPost, path, slabID, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	var reply SlabResponse
	if err := json.Unmarshal(data, &reply); err != nil {
		return nil, fmt.Errorf("ecs: decode slab response: %w", err)
	}
	if !validSegment(reply.SlabID) || (slabID != "" && reply.SlabID != slabID) {
		return nil, errors.New("ecs: missing or mismatched response slab ID")
	}
	if err := c.accept(reply.SlabID, reply.Epoch); err != nil {
		return nil, err
	}
	reply.Raw = data
	return &reply, nil
}

func (c *CloudClient) request(ctx context.Context, method, path, slabID string, body io.Reader) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("X-API-Key", c.apiKey)
	}

	for attempt := 0; ; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		r := req.Clone(ctx)
		c.mu.Lock()
		floor, fenced := c.epochs[slabID]
		c.mu.Unlock()
		if fenced {
			r.Header.Set("X-ECS-Min-Epoch", strconv.FormatUint(floor, 10))
		}
		data, retry, err := c.attempt(r, slabID)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !retry || method != http.MethodGet || attempt >= 2 {
			return data, err
		}
		timer := time.NewTimer((50 * time.Millisecond) << attempt)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}

// attempt closes each response before backoff. Honor explicit Retry-After
// instructions by leaving scheduling to the caller (quota resets can take hours).
func (c *CloudClient) attempt(req *http.Request, slabID string) ([]byte, bool, error) {
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, true, err
	}
	defer resp.Body.Close()
	const limit = 64 << 20
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, true, err
	}
	if len(data) > limit {
		return nil, false, errors.New("ecs: response exceeds 64 MiB")
	}
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return data, false, nil
	}
	var problem struct {
		Code          string  `json:"error"`
		Detail        string  `json:"detail"`
		SlabID        string  `json:"slab_id"`
		Epoch         *uint64 `json:"epoch"`
		RequiredEpoch uint64  `json:"required_epoch"`
	}
	if err := json.Unmarshal(data, &problem); err != nil {
		problem.Code = http.StatusText(resp.StatusCode)
	} else if resp.StatusCode == http.StatusConflict && slabID != "" && problem.SlabID == slabID && problem.Epoch != nil {
		// A newer replica may know the claim is stale before older replicas do.
		c.Fence(slabID, max(*problem.Epoch, problem.RequiredEpoch))
	}
	failure := &CloudError{
		StatusCode: resp.StatusCode, Code: problem.Code, Detail: problem.Detail,
		RetryAfter: resp.Header.Get("Retry-After"),
	}
	switch resp.StatusCode {
	case 408, 500, 502, 503, 504:
		return nil, failure.RetryAfter == "", failure
	}
	return nil, false, failure
}
