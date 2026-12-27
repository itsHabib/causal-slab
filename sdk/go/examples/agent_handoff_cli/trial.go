package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

//go:embed testdata/course_test.go
var courseTest []byte

type trial struct {
	mode, id, core, testFile, testName string
	good, bad, hypothesis, assertion   string
	files                              []string
}

var sdk = trial{
	mode: "sdk", id: "hyp:clip-capacity", core: "kv.go", testFile: "kv_test.go", testName: "TestKVChainAndTail",
	good: "slices.Clone(hashes)", bad: "slices.Clip(hashes)",
	hypothesis: "Clipping capacity protects saved block hashes from caller edits",
	assertion:  "partial pages cannot be reused:",
	files: []string{"go.mod", "kv.go", "kv_test.go", "tokenizer.go", "graph.go", "graph_test.go",
		"slab.go", "capsule.go", "store.go", "store_snapshot.go", "sqlite_nocgo.go",
		"journal.go", "journal_unix.go", "journal_windows.go", "journal_other.go"},
}

var course = trial{
	mode: "course", id: "hyp:trim-only", core: "internal/catalog/catalog.go",
	testFile: "internal/catalog/course_test.go", testName: "TestCourseLookup",
	good: "strings.ToLower(slug)", bad: "strings.TrimSpace(slug)",
	hypothesis: "Trimming whitespace alone handles mixed-case course lookups",
	assertion:  "exact lookup passed but mixed-case lookup failed",
	files: []string{"go.mod", "internal/catalog/catalog.go", "internal/catalog/directory.go",
		"internal/catalog/seal.go", "internal/catalog/seal_test.go"},
}

// Stage a small, explicit file set in a new Git repository. No Git or Go
// commands run in the source checkout. The index holds the rejected candidate.
func (t trial) stage(src, repo string) ([]byte, error) {
	if err := os.Mkdir(repo, 0700); err != nil {
		return nil, err
	}
	for _, name := range t.files {
		source := src
		for _, part := range strings.Split(name, "/") {
			source = filepath.Join(source, part)
			info, err := os.Lstat(source)
			if err != nil {
				return nil, err
			}
			if !info.IsDir() && !info.Mode().IsRegular() {
				return nil, fmt.Errorf("refusing non-regular source %s", name)
			}
		}
		data, err := os.ReadFile(source)
		if err != nil {
			return nil, err
		}
		dst := filepath.Join(repo, name)
		if err := os.MkdirAll(filepath.Dir(dst), 0700); err != nil {
			return nil, err
		}
		if err := os.WriteFile(dst, data, 0600); err != nil {
			return nil, err
		}
	}
	add := append([]string{"add", "-f", "--"}, t.files...)
	if t.mode == course.mode {
		add = append(add, t.testFile)
		if err := os.WriteFile(filepath.Join(repo, t.testFile), courseTest, 0600); err != nil {
			return nil, err
		}
	}
	fixed, err := t.inject(repo)
	if err != nil {
		return nil, err
	}
	for _, args := range [][]string{{"init", "-q", "--template="}, add} {
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		for _, v := range cmd.Environ() {
			if !strings.HasPrefix(v, "GIT_") {
				cmd.Env = append(cmd.Env, v)
			}
		}
		cmd.Env = append(cmd.Env, "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL="+os.DevNull)
		if out, err := cmd.CombinedOutput(); err != nil {
			return nil, fmt.Errorf("git %s: %w: %s", args[0], err, out)
		}
	}
	return fixed, nil
}

func (t trial) inject(repo string) ([]byte, error) {
	path := filepath.Join(repo, t.core)
	good, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if bytes.Count(good, []byte(t.good)) != 1 {
		return nil, fmt.Errorf("%s changed: expected exactly one %q", t.core, t.good)
	}
	bad := bytes.Replace(good, []byte(t.good), []byte(t.bad), 1)
	return good, os.WriteFile(path, bad, 0600)
}

type verdict struct {
	trace  string
	passed int
}

// Require a named assertion failure, not just a nonzero exit. The regression
// run must actually execute that test and at least one other package test.
func (t trial) check(repo string, regression bool) (verdict, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	args := []string{"test", "-json", "-count=1", "-mod=readonly"}
	if !regression {
		args = append(args, "-run", "^"+t.testName+"$")
	}
	cmd := exec.CommandContext(ctx, "go", append(args, ".")...)
	cmd.Dir = filepath.Join(repo, filepath.Dir(t.testFile))
	cmd.Env = append(cmd.Environ(), "GOWORK=off", "GOTOOLCHAIN=local", "GOPROXY=off",
		"GOSUMDB=off", "CGO_ENABLED=0", "GOENV=off", "GOFLAGS=")
	if t.mode == course.mode {
		// Keep build artifacts for the opt-in checkout disposable too.
		cmd.Env = append(cmd.Env, "GOCACHE="+filepath.Join(filepath.Dir(repo), "course-cache"))
	}
	raw, runErr := cmd.Output()
	if ctx.Err() != nil {
		return verdict{}, ctx.Err()
	}
	return t.parse(bytes.NewReader(raw), runErr, regression)
}

func (t trial) parse(raw io.Reader, runErr error, regression bool) (verdict, error) {
	var v verdict
	var status string
	dec := json.NewDecoder(raw)
	for {
		var event struct{ Action, Test, Output string }
		if err := dec.Decode(&event); errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return verdict{}, fmt.Errorf("invalid go test event: %w", err)
		}
		if event.Action == "pass" && event.Test != "" && !strings.Contains(event.Test, "/") {
			v.passed++
		}
		if event.Test == t.testName {
			switch event.Action {
			case "output":
				if i := strings.Index(event.Output, t.assertion); i >= 0 {
					v.trace = strings.TrimSpace(event.Output[i:])
				}
			case "fail", "pass", "skip":
				status = event.Action
			}
		}
	}
	if regression && runErr == nil && status == "pass" && v.passed >= 2 {
		return v, nil
	}
	var exit *exec.ExitError
	if !regression && errors.As(runErr, &exit) && exit.ExitCode() == 1 && status == "fail" &&
		v.trace != "" && (t.mode != sdk.mode || strings.Contains(v.trace, "ReusedVRAMBlocks:0 ")) {
		return v, nil
	}
	return verdict{}, fmt.Errorf("unexpected go test result for %s: status=%q passed=%d regression=%t error=%v", t.testName, status, v.passed, regression, runErr)
}
