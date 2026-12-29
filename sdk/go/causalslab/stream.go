package causalslab

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"os/exec"
	"slices"
	"sync"
	"time"

	"github.com/itsHabib/causal-slab/sdk/go/internal/wire"
)

// Start runs a private slabd --stdio process. The context bounds its
// lifetime. For a shared daemon use NewClient with its HTTP endpoint.
func Start(ctx context.Context, executable string, args ...string) (*Client, error) {
	cmd := exec.CommandContext(ctx, executable, append(slices.Clip(args), "--stdio")...)
	cmd.Stderr = os.Stderr
	in, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdinPipe()
	if err != nil {
		in.Close()
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		return nil, err
	}
	c := NewStream(in, out)
	c.close = func() error { return errors.Join(out.Close(), cmd.Wait()) }
	if _, err = c.Info(ctx); err != nil {
		return nil, errors.Join(err, c.Close())
	}
	return c, nil
}

// NewStream uses caller-owned, newline-delimited JSON-RPC streams. It
// serializes calls and never reuses a broken pipe. Close the input to
// interrupt a blocked read on a stream without deadline support.
func NewStream(in io.Reader, out io.Writer) *Client {
	s := &stream{in: in, out: out, lines: bufio.NewScanner(in)}
	s.lines.Buffer(make([]byte, 4096), wire.MaxBytes+1)
	// ScanLines also accepts an unterminated token on EOF. A daemon killed
	// during a reply has not finished the frame, even if it looks like JSON.
	s.lines.Split(func(data []byte, atEOF bool) (int, []byte, error) {
		if i := bytes.IndexByte(data, '\n'); i >= 0 {
			return i + 1, data[:i], nil
		}
		if atEOF && len(data) > 0 {
			return 0, nil, io.ErrUnexpectedEOF
		}
		return 0, nil, nil
	})
	rpc, err := NewClient("http://stdio.invalid", s)
	if err != nil {
		panic(err)
	} // fixed, valid RPC root
	rpc.reconnect = false
	return rpc
}

type stream struct {
	mu    sync.Mutex
	in    io.Reader
	out   io.Writer
	lines *bufio.Scanner
	fault error
}

func (s *stream) RoundTrip(r *http.Request) (*http.Response, error) {
	defer r.Body.Close()
	data, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.fault != nil {
		return nil, s.fault
	}
	if err = r.Context().Err(); err != nil {
		return nil, err
	}
	if deadline, ok := r.Context().Deadline(); ok {
		if in, ok := s.in.(interface{ SetReadDeadline(time.Time) error }); ok {
			_ = in.SetReadDeadline(deadline)
		}
		if out, ok := s.out.(interface{ SetWriteDeadline(time.Time) error }); ok {
			_ = out.SetWriteDeadline(deadline)
		}
	}
	data = append(data, '\n')
	if n, e := s.out.Write(data); e != nil || n != len(data) {
		if e == nil {
			e = io.ErrShortWrite
		}
		s.fault = e
		return nil, e
	}
	if !s.lines.Scan() {
		s.fault = s.lines.Err()
		if s.fault == nil {
			s.fault = io.ErrUnexpectedEOF
		}
		return nil, s.fault
	}
	reply := bytes.Clone(s.lines.Bytes())
	return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(bytes.NewReader(reply)), Request: r}, nil
}
