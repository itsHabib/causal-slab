package cluster

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"sync"
	"time"
)

// Small length-prefixed JSON envelopes carry the control fields. The two
// payloads follow verbatim, avoiding base64 expansion and the RPC size limit.
type frameHeader struct {
	FrameBatch
	SnapshotBytes, WALBytes int
}

type frameReply struct {
	ReplicaProgress
	ForInstance string
	Error       *RPCError
}

func envelope(v any) ([]byte, error) {
	data, err := json.Marshal(v)
	if err != nil || len(data) > 4096 {
		return nil, errWAL
	}
	return append(binary.BigEndian.AppendUint32(nil, uint32(len(data))), data...), nil
}

func readPayload(r io.Reader, b []byte) error {
	_, err := io.ReadFull(r, b)
	if err == io.EOF {
		return io.ErrUnexpectedEOF
	}
	return err
}

func readEnvelope(r io.Reader, v any) error {
	var size uint32
	if err := binary.Read(r, binary.BigEndian, &size); err != nil {
		return err
	}
	if size == 0 || size > 4096 {
		return errWAL
	}
	data := make([]byte, size)
	if err := readPayload(r, data); err != nil {
		return err
	}
	return decodeJSON(data, v)
}

func frameReader(b FrameBatch) (io.Reader, error) {
	h, err := envelope(frameHeader{b, len(b.Snapshot), len(b.Frames)})
	if err != nil {
		return nil, err
	}
	return io.MultiReader(bytes.NewReader(h), bytes.NewReader(b.Snapshot), bytes.NewReader(b.Frames)), nil
}

func readBatch(r io.Reader) (FrameBatch, error) {
	var h frameHeader
	if err := readEnvelope(r, &h); err != nil {
		return FrameBatch{}, err
	}
	if h.SnapshotBytes < 0 || h.SnapshotBytes > maxSnapshot+frameSize || h.WALBytes < 0 || h.WALBytes > maxRPCBytes ||
		h.Probe && (h.SnapshotBytes != 0 || h.WALBytes != 0) {
		return FrameBatch{}, errWAL
	}
	h.Snapshot = make([]byte, h.SnapshotBytes)
	h.Frames = make([]byte, h.WALBytes)
	if err := readPayload(r, h.Snapshot); err != nil {
		return FrameBatch{}, err
	}
	if err := readPayload(r, h.Frames); err != nil {
		return FrameBatch{}, err
	}
	return h.FrameBatch, nil
}

func (n *Node) reply(ctx context.Context, b FrameBatch, w io.Writer) error {
	p, err := n.Exchange(ctx, b)
	reply := frameReply{ReplicaProgress: p, ForInstance: b.InstanceID}
	if err != nil && !errors.As(err, &reply.Error) {
		reply.Error = &RPCError{Code: -32000, Message: err.Error()}
	}
	data, err := envelope(reply)
	if err != nil {
		return err
	}
	_, err = io.Copy(w, bytes.NewReader(data))
	return err
}

func readReply(r io.Reader, instance string) (ReplicaProgress, error) {
	// A supervisor can keep both ends of an OS pipe open across SIGKILL.
	// Skip whole replies owed to dead incarnations, even successful ones.
	// Each incarnation has at most one outstanding request on this stream.
	var reply frameReply
	for {
		reply = frameReply{}
		if err := readEnvelope(r, &reply); err != nil {
			return ReplicaProgress{}, err
		}
		if reply.ForInstance == instance {
			break
		}
	}
	if reply.Error != nil {
		return ReplicaProgress{}, reply.Error
	}
	if !validName(reply.ID) || (reply.LeaderTerm == 0) != (reply.AppliedLSN == 0) {
		return ReplicaProgress{}, errWAL
	}
	return reply.ReplicaProgress, nil
}

type pipeFrames struct {
	mu     sync.Mutex
	in     io.ReadCloser
	out    io.WriteCloser
	broken bool
}

// NewPipeTransport connects two dedicated pipes. A cancelled or incomplete
// exchange poisons the stream so a delayed reply can never count as an ack.
// Closing the supplied ends must interrupt a blocked read or write.
func NewPipeTransport(in io.ReadCloser, out io.WriteCloser) FrameTransport {
	return &pipeFrames{in: in, out: out}
}

func (t *pipeFrames) Exchange(ctx context.Context, b FrameBatch) (ReplicaProgress, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.broken {
		return ReplicaProgress{}, io.ErrClosedPipe
	}
	if err := ctx.Err(); err != nil {
		return ReplicaProgress{}, err
	}
	r, err := frameReader(b)
	if err != nil {
		return ReplicaProgress{}, err
	}
	stop := context.AfterFunc(ctx, func() { t.in.Close(); t.out.Close() })
	defer func() {
		if !stop() {
			t.broken = true
		}
	}()
	if _, err = io.Copy(t.out, r); err != nil {
		t.broken = true
		return ReplicaProgress{}, err
	}
	p, err := readReply(t.in, b.InstanceID)
	var fault *RPCError
	if err != nil && !errors.As(err, &fault) {
		t.broken = true
	}
	return p, err
}

// ServeReplication serves the receiving end of a dedicated duplex stream.
func (n *Node) ServeReplication(in io.Reader, out io.Writer) error {
	for {
		b, err := readBatch(in)
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if err = n.reply(context.Background(), b, out); err != nil {
			return err
		}
	}
}

type httpFrames struct {
	endpoint string
	client   *http.Client
}

// NewHTTPTransport accepts HTTP(S) roots and unix:///path endpoints. Keep
// links private and authenticated. A redirect must never forward the WAL.
func NewHTTPTransport(root string, transport http.RoundTripper) (FrameTransport, error) {
	u, err := url.Parse(root)
	if err != nil || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return nil, errFence
	}
	if u.Scheme == "unix" && u.Host == "" && len(u.Path) > 1 && u.Path[0] == '/' {
		socket := u.Path
		transport = &http.Transport{IdleConnTimeout: 30 * time.Second, DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "unix", socket)
		}}
		u.Scheme, u.Host = "http", "local"
	} else if u.Scheme != "http" && u.Scheme != "https" || u.Hostname() == "" || u.Path != "" && u.Path != "/" {
		return nil, errors.New("cluster: expected replica HTTP(S) root or Unix socket")
	}
	u.Path, u.RawPath = "/replicate", ""
	if transport == nil {
		transport = &http.Transport{IdleConnTimeout: 30 * time.Second}
	}
	return &httpFrames{endpoint: u.String(), client: &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}, nil
}

func (t *httpFrames) Exchange(ctx context.Context, b FrameBatch) (ReplicaProgress, error) {
	body, err := frameReader(b)
	if err != nil {
		return ReplicaProgress{}, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", t.endpoint, body)
	if err != nil {
		return ReplicaProgress{}, err
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	r, err := t.client.Do(req)
	if err != nil {
		return ReplicaProgress{}, err
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		return ReplicaProgress{}, fmt.Errorf("replica HTTP %d", r.StatusCode)
	}
	p, err := readReply(r.Body, b.InstanceID)
	if n, e := io.Copy(io.Discard, io.LimitReader(r.Body, 1)); e != nil || n != 0 {
		return ReplicaProgress{}, errWAL
	}
	return p, err
}

func (n *Node) serveFrames(w http.ResponseWriter, r *http.Request) {
	if r.Method != "POST" || r.Header.Get("Origin") != "" || r.Header.Get("Content-Type") != "application/octet-stream" || r.Body == nil {
		http.Error(w, "expected binary POST", http.StatusBadRequest)
		return
	}
	b, err := readBatch(r.Body)
	if err == nil {
		if n, e := io.Copy(io.Discard, io.LimitReader(r.Body, 1)); e != nil || n != 0 {
			err = errWAL
		}
	}
	if err != nil {
		http.Error(w, "bad replication batch", http.StatusBadRequest)
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	if err = n.reply(r.Context(), b, w); err != nil {
		http.Error(w, "replica write failed", http.StatusInternalServerError)
	}
}
