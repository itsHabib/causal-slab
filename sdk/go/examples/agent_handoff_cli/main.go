// Command agent_handoff_cli debugs a deliberately introduced regression in
// a disposable Git working tree. Run from sdk/go with a local Go toolchain,
// Git, cgo and SQLite. Only pass a trusted CLI checkout to --course-root.
package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) == 3 && os.Args[1] == "--agent2" {
		t := sdk
		if os.Args[2] == course.mode {
			t = course
		} else if os.Args[2] != sdk.mode {
			log.Fatal("unknown trial")
		}
		key := make([]byte, 32)
		if _, err := io.ReadFull(os.Stdin, key); err != nil {
			log.Fatal(err)
		}
		root, err := os.Getwd()
		if err != nil {
			log.Fatal(err)
		}
		last, err := t.resume(root, key)
		if err != nil {
			log.Fatal(err)
		}
		if err := json.NewEncoder(os.Stdout).Encode(last); err != nil {
			log.Fatal(err)
		}
		return
	}
	src := flag.String("course-root", "", "run tests in a disposable copy of a trusted Go course CLI catalog")
	flag.Parse()
	t, root := sdk, "."
	if *src != "" {
		t, root = course, *src
	}
	if err := t.run(root, os.Stdout); err != nil {
		log.Fatal(err)
	}
}

func (t trial) run(src string, out io.Writer) (err error) {
	root, err := os.MkdirTemp("", "ecs-handoff-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(root)) }()
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		return err
	}
	turns, err := t.scout(root, src, key)
	if err != nil {
		return err
	}

	// Only the one-use key travels on the pipe. The child has to reload
	// the capsule, graph and prior KV plan from disk in its own process.
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "--agent2", t.mode)
	cmd.Dir, cmd.Stdin, cmd.Stderr = root, bytes.NewReader(key), os.Stderr
	data, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("agent 2: %w", err)
	}
	var last turn
	if err := json.Unmarshal(data, &last); err != nil {
		return err
	}
	if last.PID <= 0 || last.PID == os.Getpid() {
		return errors.New("agent 2 did not start cold")
	}
	return report(out, append(turns, last))
}

// Cross-check the planner with the common prefix of actual token IDs.
// TotalBlocks includes the partial tail, which is never a reusable block.
func report(out io.Writer, turns []turn) error {
	codec := ecs.CodeTokenizer{}
	var previous []uint32
	for i, t := range turns {
		ids := codec.Encode(t.Bundle.Prompt)
		p := t.Bundle.KV
		common := 0
		for common < len(ids) && common < len(previous) && ids[common] == previous[common] {
			common++
		}
		if p.BlockSize <= 0 || p.TotalTokens != len(ids) || len(p.BlockHashes) != len(ids)/p.BlockSize ||
			p.PartialTailTokens != len(ids)%p.BlockSize || p.ReusedVRAMBlocks != common/p.BlockSize {
			return fmt.Errorf("turn %d: KV plan disagrees with token IDs", i+1)
		}
		agent := 1
		if t.PID != os.Getpid() {
			agent = 2
		}
		if _, err := fmt.Fprintf(out, "turn=%d agent=%d %s | %s tokens=%d block_size=%d reusable_complete=%d/%d tail_tokens=%d\n",
			i+1, agent, t.Note, codec.ID(), len(ids), p.BlockSize, p.ReusedVRAMBlocks, len(p.BlockHashes), p.PartialTailTokens); err != nil {
			return err
		}
		previous = ids
	}
	return nil
}
