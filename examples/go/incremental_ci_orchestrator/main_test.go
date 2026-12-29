package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestRerunMatchesUncachedTests(t *testing.T) {
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	result, err := demo(ctx, dir)
	if err != nil {
		t.Fatal(err)
	}
	if result.skipped != 14 || len(result.verdicts) != 16 || result.rejected <= 0 {
		t.Fatal(result)
	}
	t.Log("stale commit round trip", result.rejected)

	cmd := exec.CommandContext(ctx, "go", "test", "-p", "2", "-count=1", "-json", "./api/...")
	cmd.Dir = dir
	cmd.Env = append(cmd.Environ(), "GOWORK=off", "GOPROXY=off", "CGO_ENABLED=0", "GOTOOLCHAIN=local")
	raw, err := cmd.Output()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 1 {
		t.Fatalf("expected boundary failure: %v\n%s", err, raw)
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	outcomes := make(map[string]string)
	for {
		var event struct{ Package, Test, Action string }
		err := decoder.Decode(&event)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if event.Test == "TestLimit" && (event.Action == "fail" || event.Action == "pass") {
			name := strings.TrimPrefix(event.Package, "example.org/limits/api/")
			outcomes["test/"+name] = strings.ToUpper(event.Action)
		}
	}
	if len(outcomes) != len(services) {
		t.Fatalf("incomplete full run: %v", outcomes)
	}
	for key, want := range outcomes {
		if got := result.verdicts[key]; got != want {
			t.Errorf("%s: cached %q, full %q", key, got, want)
		}
	}
}
