// Package autograph turns source declarations and their statically resolved
// references into revision-pinned Slab claims. It never builds, imports or
// executes the scanned project. Keep a separate session per repository.
package autograph

import (
	"crypto/sha256"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/itsHabib/causal-slab/sdk/go/autograph/internal/goparse"
)

// Inventory is a complete scan. File keys are raw relative slash paths.
// Symbol keys and call targets are escaped, path-qualified claim IDs.
// Neither source nor absolute paths are retained.
type Inventory struct {
	Files    map[string]string `json:"files"`
	Symbols  map[string]Symbol `json:"symbols"`
	Unparsed []string          `json:"unparsed"`
}

// Symbol lists a declaration digest and resolved local references.
type Symbol = goparse.Symbol

const (
	filePrefix   = "auto:file:"
	bodyPrefix   = "auto:body:"
	symbolPrefix = "auto:symbol:"
	testPrefix   = "auto:test:"
	claimPrefix  = "auto:claim:"
	maxSource    = 1 << 20
)

func sortedKeys[T any](m map[string]T) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}

func digest(data []byte) string                    { return goparse.Digest(data) }
func quote(text string) string                     { return goparse.Quote(text) }
func symbolID(file, name string, test bool) string { return goparse.SymbolID(file, name, test) }

func jsSource(file string) bool { return slices.Contains(jsExtensions, path.Ext(file)) }

func excluded(name string) bool {
	switch strings.ToLower(name) {
	case "node_modules", "dist", "build", "target", "vendor", "__pycache__", "venv", "coverage", "tmp", "temp":
		return true
	}
	return strings.HasPrefix(name, ".")
}

// Scan reads regular Go, Python and JS/TS files, including tests and local edits,
// without requiring Git. Invalid and oversized files still have file digests,
// but export no symbols. A failed read aborts the scan before any Slab write.
func Scan(root string) (Inventory, error) {
	return scan(root, false)
}

// ScanGo returns just the Go portion for use by other language front ends.
func ScanGo(root string) (Inventory, error) {
	return scan(root, true)
}

func scan(root string, goOnly bool) (Inventory, error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return Inventory{}, err
	}
	info, err := os.Lstat(root)
	if err != nil {
		return Inventory{}, err
	}
	if !info.IsDir() {
		return Inventory{}, fmt.Errorf("autograph: root must be a directory, not a link")
	}
	inv := Inventory{Files: map[string]string{}, Symbols: map[string]Symbol{}, Unparsed: []string{}}
	g := goparse.New()
	js := jsGraph{}
	py := map[string][]byte{}
	err = filepath.WalkDir(root, func(target string, item fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if target == root {
			return nil
		}
		name := item.Name()
		if excluded(name) {
			if item.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if !item.Type().IsRegular() || name != "go.mod" && (!managed(name) || goOnly && !strings.HasSuffix(name, ".go")) {
			return nil
		}
		rel, err := filepath.Rel(root, target)
		if err != nil {
			return err
		}
		file := filepath.ToSlash(rel)
		if !utf8.ValidString(file) || strings.ContainsAny(file, ":\\\r\n") {
			return fmt.Errorf("autograph: invalid path %q", file)
		}
		src, sum, err := readSource(root, rel, item)
		if err != nil {
			return err
		}
		if name == "go.mod" {
			g.Module(path.Dir(file), src)
			return nil
		}
		inv.Files[file] = sum
		ok := src != nil && utf8.Valid(src)
		if ok {
			switch {
			case strings.HasSuffix(file, ".py"):
				py[file] = src
			case jsSource(file):
				ok = js.parse(file, src)
			default:
				ok = g.Parse(file, src)
			}
		}
		if !ok {
			inv.Unparsed = append(inv.Unparsed, file)
		}
		return nil
	})
	if err != nil {
		return Inventory{}, err
	}
	g.Resolve(inv.Symbols)
	js.resolve(inv.Symbols)
	if err := parsePython(py, &inv); err != nil {
		return Inventory{}, err
	}
	slices.Sort(inv.Unparsed)
	return inv, nil
}

func readSource(root, rel string, entry fs.DirEntry) ([]byte, string, error) {
	before, err := entry.Info()
	if err != nil {
		return nil, "", err
	}
	if !before.Mode().IsRegular() {
		return nil, "", fmt.Errorf("autograph: file changed while scanning %q", rel)
	}
	f, err := openSource(root, rel)
	if err != nil {
		return nil, "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, "", err
	}
	if !os.SameFile(before, info) {
		return nil, "", fmt.Errorf("autograph: file replaced while opening %q", rel)
	}
	data, err := io.ReadAll(io.LimitReader(f, maxSource+1))
	if err != nil {
		return nil, "", err
	}
	if len(data) <= maxSource {
		return data, digest(data), nil
	}
	h := sha256.New()
	h.Write(data)
	if _, err := io.Copy(h, f); err != nil {
		return nil, "", err
	}
	return nil, fmt.Sprintf("sha256:%x", h.Sum(nil)), nil
}
