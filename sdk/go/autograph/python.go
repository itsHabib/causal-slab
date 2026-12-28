package autograph

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/itsHabib/causal-slab/sdk/go/internal/pyexec"
)

//go:embed python_ast.py
var pythonAST string

// parsePython starts at most one isolated interpreter per scan. Only source
// bytes cross the pipe. Python cannot import packages from the project.
func parsePython(files map[string][]byte, inv *Inventory) error {
	if len(files) == 0 {
		return nil
	}
	cmd, err := pyexec.Command(pythonAST)
	if err != nil {
		return fmt.Errorf("autograph: scanning Python files: %w", err)
	}
	data, err := json.Marshal(files)
	if err != nil {
		return err
	}
	cmd.Stdin = bytes.NewReader(data)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("autograph: Python parser failed: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	var result struct {
		Symbols  map[string]Symbol `json:"symbols"`
		Unparsed []string          `json:"unparsed"`
	}
	if err := json.Unmarshal(out, &result); err != nil {
		return fmt.Errorf("autograph: Python parser output: %w", err)
	}
	if result.Symbols == nil || result.Unparsed == nil {
		return errors.New("autograph: incomplete Python inventory")
	}
	for id, s := range result.Symbols {
		inv.Symbols[id] = s
	}
	inv.Unparsed = append(inv.Unparsed, result.Unparsed...)
	return nil
}
