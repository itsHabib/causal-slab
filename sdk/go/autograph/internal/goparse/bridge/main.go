// Command bridge accepts source bytes from the Python SDK over stdin.
// Paths are identifiers only. This process never opens the scanned directory.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path"
	"slices"
	"unicode/utf8"

	"github.com/itsHabib/causal-slab/sdk/go/autograph/internal/goparse"
)

func main() {
	var files map[string][]byte
	if err := json.NewDecoder(os.Stdin).Decode(&files); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	slices.Sort(names)
	g := goparse.New()
	symbols := map[string]goparse.Symbol{}
	unparsed := []string{}
	for _, name := range names {
		src := files[name]
		if path.Base(name) == "go.mod" {
			g.Module(path.Dir(name), src)
		} else if !utf8.Valid(src) || !g.Parse(name, src) {
			unparsed = append(unparsed, name)
		}
	}
	g.Resolve(symbols)
	if err := json.NewEncoder(os.Stdout).Encode(map[string]any{"symbols": symbols, "unparsed": unparsed}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
