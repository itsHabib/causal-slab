// Package repobridge observes Git working files, file maps and test receipts.
// Use one slab per repository. Paths and symbol names remain visible in IDs,
// but only hashes of source bytes are stored. The bridge owns the repo:file:,
// repo:symbol: and test: ID prefixes.
package repobridge

import (
	"cmp"
	"crypto/sha256"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

const (
	fileID   = "repo:file:"
	symbolID = "repo:symbol:"
	deleted  = "deleted"
)

// Symbols gives the complete symbol inventory for each supplied file.
// The values are source bytes that will be hashed independently of the file.
type Symbols map[string]map[string][]byte

// Options controls file and symbol discovery.
type Options struct {
	Snapshot bool // Missing paths count as deletions in a complete snapshot.
	Symbols  Symbols
	// AutoSymbols hashes individual .go declarations (Func or Type.Method)
	// from func through the end of the declaration, up to 1 MiB per file.
	// An explicit Symbols entry, even an empty one, overrides discovery.
	AutoSymbols bool
	// Paths restricts Git scans to literal relative files or directory trees.
	// Missing files outside this scope keep their revisions. Nil scans all.
	Paths []string
}

// Report contains the exact new revisions, sorted by ID, and all current
// stale claims in verification wave order. Replaying a scan empties Changed.
type Report struct {
	Changed   []ecs.Revision `json:"changed"`
	StaleCone []string       `json:"stale_cone"`
	// Unparsed lists sorted paths where discovery failed due to size,
	// syntax or ambiguous names. File hashes remain, old symbols retire.
	Unparsed []string `json:"unparsed,omitempty"`
}

func update(s *ecs.Slab, fn func(*ecs.Slab, *Report) error) (Report, error) {
	result := Report{Changed: []ecs.Revision{}}
	err := s.Update(func(tx *ecs.Slab) error {
		if err := fn(tx, &result); err != nil {
			return err
		}
		result.StaleCone = tx.StaleCone()
		return nil
	})
	if err != nil {
		return Report{}, err
	}
	slices.SortFunc(result.Changed, func(a, b ecs.Revision) int { return cmp.Compare(a.ID, b.ID) })
	return result, nil
}

func validName(name string) bool {
	return utf8.ValidString(name) && strings.TrimSpace(name) != "" &&
		!strings.ContainsFunc(name, func(r rune) bool { return r < 32 || r == 127 })
}

func validID(id string) bool {
	return validName(id) && !strings.Contains(id, "@r") && !strings.ContainsAny(id, ",[]|")
}

// Match Python's quote(path) with '/' safe, including in symbol names.
func quote(name string) string {
	const hex = "0123456789ABCDEF"
	var out strings.Builder
	for i := 0; i < len(name); i++ {
		c := name[i]
		if 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || strings.IndexByte("/-._~", c) >= 0 {
			out.WriteByte(c)
		} else {
			out.WriteByte('%')
			out.WriteByte(hex[c>>4])
			out.WriteByte(hex[c&15])
		}
	}
	return out.String()
}

func digest(data []byte) string { return fmt.Sprintf("sha256:%x", sha256.Sum256(data)) }

// SyncFiles ingests a partial map of relative slash paths by default.
// A nil slice marks a deletion. A non-nil empty slice is a live empty file.
func SyncFiles(s *ecs.Slab, files map[string][]byte, opts Options) (Report, error) {
	if opts.Paths != nil {
		return Report{}, errors.New("repobridge: Paths is only for Git scans")
	}
	filter, err := fileFilter("", s.StorePath())
	if err != nil {
		return Report{}, err
	}
	observed := make(map[string]fileObservation, len(files))
	for path, data := range files {
		ok, err := filter(path)
		if err != nil {
			return Report{}, err
		}
		if !ok {
			continue
		}
		if data == nil {
			observed[path] = fileObservation{digest: deleted}
		} else {
			observed[path] = observeFile(data, opts.autoGo(path))
		}
	}
	return apply(s, observed, opts)
}

// Reconcile against graph facts so that a fresh process can resume a scan.
func apply(s *ecs.Slab, files map[string]fileObservation, opts Options) (Report, error) {
	var keys []string
	for _, path := range opts.Paths {
		keys = append(keys, quote(path))
	}
	updates := make(map[string]string, len(files))
	refresh := map[string]bool{}
	var unparsed []string
	for path, file := range files {
		key := quote(path)
		updates[fileID+key] = file.digest
		if file.unparsed {
			unparsed = append(unparsed, path)
		}
		if file.symbols != nil || file.unparsed {
			refresh[key] = true
		}
		for name, hash := range file.symbols {
			updates[symbolID+key+"#"+quote(name)] = hash
		}
	}
	slices.Sort(unparsed)
	for path, members := range opts.Symbols {
		if file, ok := files[path]; !ok || file.digest == deleted {
			return Report{}, errors.New("repobridge: symbols require a live file in the same scan")
		}
		key := quote(path)
		refresh[key] = true
		for name, source := range members {
			if !validName(name) {
				return Report{}, errors.New("repobridge: invalid symbol name")
			}
			updates[symbolID+key+"#"+quote(name)] = digest(source)
		}
	}
	return update(s, func(tx *ecs.Slab, result *Report) error {
		result.Unparsed = unparsed
		facts, _, _ := tx.Snapshot()
		previous := make(map[string]string, len(facts))
		for _, f := range facts {
			previous[f.ID] = f.Content
			if path, ok := strings.CutPrefix(f.ID, fileID); ok {
				if _, present := updates[f.ID]; opts.Snapshot && !present && selected(path, keys) {
					updates[f.ID] = deleted
				}
				if value, present := updates[f.ID]; present && value != f.Content {
					refresh[path] = true
				}
			}
		}
		// Retire missing symbols for changed files or a fresh inventory.
		for _, f := range facts {
			if rest, ok := strings.CutPrefix(f.ID, symbolID); ok {
				path, _, _ := strings.Cut(rest, "#")
				if _, present := updates[f.ID]; refresh[path] && !present {
					updates[f.ID] = deleted
				}
			}
		}
		for _, id := range sortedKeys(updates) {
			value := updates[id]
			if old, ok := previous[id]; old == value || !ok && value == deleted {
				continue
			}
			f, err := tx.ObserveFact(id, value)
			if err != nil {
				return err
			}
			result.Changed = append(result.Changed, f.Ref())
		}
		return nil
	})
}

func sortedKeys(values map[string]string) []string {
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}

// TestReceipt is evidence supplied by the caller. A failure requires a trace.
// Set HypothesisID only if this test actually disproves that hypothesis.
// The ledger will retain that trace verbatim. Supply only shareable details.
type TestReceipt struct {
	Name         string            `json:"name"`
	Passed       bool              `json:"passed"`
	Trace        string            `json:"trace,omitempty"`
	HypothesisID string            `json:"hypothesis_id,omitempty"`
	Description  string            `json:"description,omitempty"`
	Invariants   map[string]string `json:"invariants,omitempty"`
}

// RecordTest records a result without executing a command or inferring a cause.
// A later pass preserves prior falsifications. Explicit invariants are pinned
// independently of the outcome.
func RecordTest(s *ecs.Slab, r TestReceipt) (Report, error) {
	if !validName(r.Name) || !utf8.ValidString(r.Trace) || !r.Passed && strings.TrimSpace(r.Trace) == "" {
		return Report{}, errors.New("repobridge: expected a test name and failure trace")
	}
	id := "test:" + quote(r.Name)
	if !utf8.ValidString(r.Description) || strings.ContainsAny(r.Description, "\r\n") || strings.Contains(r.Description, " | trace=") {
		return Report{}, errors.New("repobridge: expected a single-line hypothesis description")
	}
	if r.HypothesisID != "" && (!validID(r.HypothesisID) || r.HypothesisID == id) || r.HypothesisID == "" && r.Description != "" {
		return Report{}, errors.New("repobridge: expected a distinct hypothesis ID")
	}
	for key, predicate := range r.Invariants {
		if !validID(key) || key == id || key == r.HypothesisID || !utf8.ValidString(predicate) || strings.TrimSpace(predicate) == "" {
			return Report{}, errors.New("repobridge: expected a distinct invariant ID and non-empty predicate")
		}
	}
	content := "passed"
	if !r.Passed {
		content = "failed " + digest([]byte(r.Trace))
	}
	return update(s, func(tx *ecs.Slab, result *Report) error {
		for _, key := range sortedKeys(r.Invariants) {
			old, _ := tx.CurrentRevision(key)
			if err := tx.PinInvariant(key, r.Invariants[key]); err != nil {
				return err
			}
			ref, _ := tx.CurrentRevision(key)
			if old != ref {
				result.Changed = append(result.Changed, ref)
			}
		}
		old, _ := tx.CurrentRevision(id)
		fact, err := tx.ObserveFact(id, content)
		if err != nil {
			return err
		}
		if old != fact.Ref() {
			result.Changed = append(result.Changed, fact.Ref())
		}
		if r.Passed || r.HypothesisID == "" {
			return nil
		}
		_, _, _, ledger := tx.SnapshotWithRuledOut()
		for _, h := range ledger {
			if h.ID == r.HypothesisID && h.FalsifyingTrace == r.Trace &&
				(r.Description == "" || h.Description == r.Description) &&
				len(h.EvidenceRefs) == 1 && h.EvidenceRefs[0] == fact.Ref() {
				return nil
			}
		}
		if err := tx.RuleOut(r.HypothesisID, r.Description, r.Trace, fact.Ref()); err != nil {
			return err
		}
		ref, _ := tx.CurrentRevision(r.HypothesisID)
		result.Changed = append(result.Changed, ref)
		return nil
	})
}
