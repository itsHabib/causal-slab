package cluster

import (
	"bufio"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"net/http"
	"unicode/utf8"

	"github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

const maxRPCBytes = wire.MaxBytes

// RPCError carries a JSON-RPC 2.0 error. Application errors use -320xx.
type RPCError = wire.RPCError

func decodeJSON(raw []byte, v any) error { return wire.Decode(raw, v) }

func validRPCID(id json.RawMessage) bool {
	return len(id) == 0 || string(id) == "null" || id[0] == '"' || id[0] == '-' || id[0] >= '0' && id[0] <= '9'
}

func encodeResponse(id json.RawMessage, result any, failure *RPCError) []byte {
	r := wire.Response{JSONRPC: "2.0", ID: id, Error: failure}
	if failure == nil {
		var err error
		r.Result, err = json.Marshal(result)
		if err != nil {
			r.Error = &RPCError{Code: -32603, Message: "Internal error"}
		}
	}
	// ID came from a validated request. The other fields are plain JSON.
	raw, _ := json.Marshal(r)
	return raw
}

// HandleRPC handles a single JSON-RPC 2.0 request without a network. A
// notification is applied but produces no reply. Batches are not supported.
func (n *Node) HandleRPC(raw []byte) []byte {
	if len(raw) > maxRPCBytes || !utf8.Valid(raw) || !json.Valid(raw) {
		return encodeResponse(nil, nil, &RPCError{Code: -32700, Message: "Parse error"})
	}
	var r wire.Request
	if err := decodeJSON(raw, &r); err != nil || r.JSONRPC != "2.0" || r.Method == "" || !validRPCID(r.ID) {
		return encodeResponse(nil, nil, &RPCError{Code: -32600, Message: "Invalid Request"})
	}
	if len(r.ID) == 0 && r.Method == "route" {
		// A notification cannot receive a ticket to release the reservation.
		return nil
	}
	result, err := n.dispatch(r.Method, r.Params)
	if len(r.ID) == 0 {
		return nil
	}
	if err == nil {
		return encodeResponse(r.ID, result, nil)
	}
	var rpc *RPCError
	if !errors.As(err, &rpc) {
		code := -32000
		switch {
		case errors.Is(err, ErrBehind):
			code = -32001
		case errors.Is(err, ErrRuledOut):
			code = -32002
		case errors.Is(err, ErrNoWorker):
			code = -32003
		}
		rpc = &RPCError{Code: code, Message: err.Error()}
	}
	return encodeResponse(r.ID, nil, rpc)
}

type rawEnvelope struct {
	Node  string          `json:"node"`
	Boot  string          `json:"boot,omitempty"`
	Ready bool            `json:"ready"`
	State json.RawMessage `json:"state"`
}

func (n *Node) envelope(s State) Envelope {
	n.pool.mu.Lock()
	defer n.pool.mu.Unlock()
	return Envelope{Node: n.id, Boot: n.pool.boot, Ready: n.pool.members[n.id].online, State: s}
}

func (n *Node) rawEnvelope(s json.RawMessage) rawEnvelope {
	n.pool.mu.Lock()
	defer n.pool.mu.Unlock()
	return rawEnvelope{Node: n.id, Boot: n.pool.boot, Ready: n.pool.members[n.id].online, State: s}
}

// In replica mode sample the fact cache and the applied position under the
// same locks used by Exchange. Standbys cannot accept routing reservations.
func (n *Node) replicaRead(method string, floor Vector) (any, error) {
	n.mu.RLock()
	defer n.mu.RUnlock()
	s := n.epochs
	s.mu.RLock()
	defer s.mu.RUnlock()
	info, err := s.liveInfo()
	if err != nil {
		return nil, err
	}
	if s.pending {
		return nil, errPending
	}
	if !floor.valid() || !n.state.Clock.Covers(floor) {
		return nil, ErrBehind
	}
	out := map[string]any{"node": n.id, "role": info.Role, "history_id": info.HistoryID,
		"leader_term": info.LeaderTerm, "applied_lsn": info.AppliedLSN}
	if method == "clock" {
		out["clock"] = n.state.Clock
	} else {
		raw := n.rawEnvelope(n.stateJSON)
		out["state"], out["boot"], out["ready"] = raw.State, raw.Boot, raw.Ready && info.Role == "primary"
	}
	return out, nil
}

func (n *Node) dispatch(method string, params json.RawMessage) (any, error) {
	invalid := &RPCError{Code: -32602, Message: "Invalid params"}
	if len(params) == 0 {
		params = json.RawMessage("{}")
	}
	if params[0] != '{' {
		return nil, invalid
	}
	switch method {
	case "observe", "rule_out", "gossip", "route", "complete", "worker_down", "worker_up":
		if err := n.epochs.writable(); err != nil {
			return nil, err
		}
	}
	switch method {
	case "observe":
		var p struct {
			ID      string `json:"id"`
			Content string `json:"content"`
		}
		if decodeJSON(params, &p) != nil || p.ID == "" || p.Content == "" {
			return nil, invalid
		}
		clock, err := n.Observe(p.ID, p.Content)
		return map[string]Vector{"clock": clock}, err
	case "rule_out":
		var p struct {
			ID              string `json:"id"`
			Description     string `json:"description"`
			FalsifyingTrace string `json:"falsifying_trace"`
		}
		if decodeJSON(params, &p) != nil || p.ID == "" || p.FalsifyingTrace == "" {
			return nil, invalid
		}
		clock, err := n.RuleOut(p.ID, p.Description, p.FalsifyingTrace)
		return map[string]Vector{"clock": clock}, err
	case "clock", "state":
		var p struct {
			Floor Vector `json:"min_clock"`
		}
		if decodeJSON(params, &p) != nil {
			return nil, invalid
		}
		if n.epochs.repl != nil {
			return n.replicaRead(method, p.Floor)
		}
		if method == "clock" {
			clock, err := n.Clock(p.Floor)
			if err != nil {
				return nil, err
			}
			return map[string]any{"node": n.id, "clock": clock}, nil
		}
		raw, err := n.snapshotRaw(p.Floor)
		if err != nil {
			return nil, err
		}
		return n.rawEnvelope(raw), nil
	case "gossip":
		var p State
		if decodeJSON(params, &p) != nil {
			return nil, invalid
		}
		s, err := n.Merge(p)
		return n.envelope(s), err
	case "route":
		var p struct {
			Prefix []string `json:"prefix_hashes"`
			Floor  Vector   `json:"min_clock"`
		}
		if decodeJSON(params, &p) != nil || p.Prefix == nil {
			return nil, invalid
		}
		return n.Route(p.Prefix, p.Floor)
	case "complete":
		var p struct {
			Ticket  string `json:"ticket"`
			Success *bool  `json:"success"`
		}
		if decodeJSON(params, &p) != nil || p.Ticket == "" || p.Success == nil {
			return nil, invalid
		}
		return true, n.Complete(p.Ticket, *p.Success)
	case "worker_down", "worker_up":
		var p struct {
			Worker string `json:"worker"`
		}
		if decodeJSON(params, &p) != nil || p.Worker == "" {
			return nil, invalid
		}
		if method == "worker_up" {
			// Only a fresh round trip may make a remote worker eligible.
			if p.Worker != n.id {
				return nil, invalid
			}
			return true, n.ReportWorker(n.id, nil)
		}
		return true, n.MarkDown(p.Worker)
	default:
		return n.epochRPC(method, params)
	}
}

// ServeJSON serves one JSON-RPC request per newline over a caller-owned duplex
// stream, such as net.Pipe. Close the stream to interrupt an idle read.
func (n *Node) ServeJSON(conn io.ReadWriter) error {
	scan := bufio.NewScanner(conn)
	scan.Buffer(make([]byte, 4096), maxRPCBytes+1)
	for scan.Scan() {
		if raw := n.HandleRPC(scan.Bytes()); raw != nil {
			line := append(raw, '\n')
			if count, err := conn.Write(line); err != nil {
				return err
			} else if count != len(line) {
				return io.ErrShortWrite
			}
		}
	}
	return scan.Err()
}

// ServeHTTP exposes POST /rpc on trusted links. It never listens on a port.
// Place authentication and transport security ahead of this handler.
func (n *Node) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	switch {
	case r.URL.Path == "/replicate" && n.epochs.repl != nil:
		n.serveFrames(w, r)
		return
	case r.URL.Path != "/rpc":
		http.NotFound(w, r)
		return
	case r.Method != http.MethodPost:
		w.Header().Set("Allow", http.MethodPost)
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	case r.Header.Get("Origin") != "":
		http.Error(w, "browser requests rejected", http.StatusForbidden)
		return
	}
	if typ, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); typ != "application/json" {
		http.Error(w, "application/json required", http.StatusUnsupportedMediaType)
		return
	}
	if r.Body == nil || r.ContentLength > maxRPCBytes {
		http.Error(w, "expected a body up to 8 MiB", http.StatusRequestEntityTooLarge)
		return
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxRPCBytes+1))
	if err != nil {
		http.Error(w, "could not read body", http.StatusBadRequest)
		return
	}
	if len(raw) > maxRPCBytes {
		http.Error(w, "request too large", http.StatusRequestEntityTooLarge)
		return
	}
	reply := n.HandleRPC(raw)
	if reply == nil {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(reply)
}
