package ecs

import (
	"crypto/sha256"
	_ "embed"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// The Python wheel ships these same three assets. All code and styles in
// the resulting document are authorized by their exact byte hashes.
//
//go:embed studio/recorder.html
var studioTemplate string

//go:embed studio/recorder.js
var studioJS string

//go:embed studio/recorder.css
var studioCSS string

// StudioOptions selects the same session as OpenWithOptions.
type StudioOptions struct {
	SessionID string
}

// ExportStudio writes an offline HTML replay of a native or SQLite journal.
// A static build uses Python's sqlite3 module only for SQLite input.
// Paths, claims and failed-fix traces remain
// visible. Prompt text, fact bodies, cache salts and block hashes stay local.
func ExportStudio(path, out string, options ...StudioOptions) error {
	session := "root"
	if len(options) > 1 {
		return errors.New("ecs: expected at most one set of studio options")
	}
	if len(options) == 1 && options[0].SessionID != "" {
		session = options[0].SessionID
	}
	if !validText(session) || strings.ContainsRune(session, 0) {
		return errors.New("ecs: invalid journal session")
	}
	stat, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !stat.Mode().IsRegular() {
		return errors.New("ecs: expected a regular journal")
	}
	ext := strings.ToLower(filepath.Ext(out))
	if ext != ".html" && ext != ".htm" {
		return errors.New("ecs: choose an HTML output file")
	}
	if dest, err := os.Lstat(out); err == nil {
		if !dest.Mode().IsRegular() || os.SameFile(stat, dest) {
			return errors.New("ecs: choose a separate HTML output file")
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	r := recording{Version: 1, Session: session}
	if err := studioRows(path, session, r.add); err != nil {
		return err
	}
	if len(r.Frames) == 0 {
		return fmt.Errorf("ecs: no committed revisions for session %q", session)
	}
	raw, err := json.Marshal(r)
	if err != nil {
		return err
	}
	page := strings.ReplaceAll(studioTemplate, "\r\n", "\n")
	for _, asset := range []struct{ name, content string }{{"CSS", studioCSS}, {"JS", studioJS}} {
		code := strings.ReplaceAll(asset.content, "\r\n", "\n")
		sum := sha256.Sum256([]byte(code))
		page = strings.Replace(page, "__"+asset.name+"_HASH__", base64.StdEncoding.EncodeToString(sum[:]), 1)
		page = strings.Replace(page, "__"+asset.name+"__", code, 1)
	}
	// json.Marshal escapes HTML delimiters, including those in closing tags.
	page = strings.Replace(page, "__RECORDING__", strings.ReplaceAll(string(raw), "://", `:\/\/`), 1)
	f, err := os.CreateTemp(filepath.Dir(out), ".recorder-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.WriteString(page)
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), out)
}

func studioNative(path, session string, visit func(int64, string) error) (err error) {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	j := fileJournal{f: f, session: session}
	return j.locked(func(size int64) error {
		if err := j.checkMagic(); err != nil {
			return err
		}
		for pos := int64(fileHeaderSize); pos < size; {
			row, next, err := j.readFrame(pos, size)
			if err != nil {
				return err
			}
			if next == pos {
				break
			} // An incomplete final append has no commit marker.
			if row.session == session {
				if err := visit(row.revision, row.data); err != nil {
					return err
				}
			}
			pos = next
		}
		return nil
	})
}

type recording struct {
	Version  int           `json:"version"`
	Session  string        `json:"session"`
	Frames   []studioFrame `json:"frames"`
	previous map[string]nodeStamp
	plan     studioRuntime
}

type studioFrame struct {
	Revision int64          `json:"revision"`
	SDK      string         `json:"sdk"`
	Nodes    []studioNode   `json:"nodes"`
	Workers  []studioWorker `json:"workers"`
}

type studioWorker struct {
	ID          string `json:"id"`
	BlockSize   int    `json:"block_size"`
	Blocks      int    `json:"blocks"`
	Frozen      *int   `json:"frozen"`
	Reused      int    `json:"reused"`
	Invalidated int    `json:"invalidated"`
}

type nodeStamp struct {
	rev    int
	status string
}

type studioNode struct {
	ID             string     `json:"id"`
	Kind           string     `json:"kind"`
	Rev            int        `json:"rev"`
	Digest         string     `json:"digest,omitempty"`
	Outcome        string     `json:"outcome,omitempty"`
	Deleted        bool       `json:"deleted,omitempty"`
	Status         string     `json:"status,omitempty"`
	Text           string     `json:"text,omitempty"`
	Requires       []Revision `json:"requires,omitempty"`
	Trace          string     `json:"trace,omitempty"`
	InvalidationNS *int64     `json:"invalidation_ns,omitempty"`
}

type studioRuntime struct {
	SDK            string           `json:"sdk"`
	InvalidationNS map[string]int64 `json:"invalidation_ns"`
	Last           []string         `json:"last_hashes"`
	Previous       []string         `json:"previous"`
	Prefix         []string         `json:"prefix"`
	Frozen         *int             `json:"frozen_blocks"`
	Turn           int              `json:"turn"`
}

func validBlocks(hashes []string) bool {
	for _, h := range hashes {
		if len(h) != 64 || strings.ToLower(h) != h {
			return false
		}
		if _, err := hex.DecodeString(h); err != nil {
			return false
		}
	}
	return true
}

func (f *studioFrame) worker(w studioWorker) error {
	if w.ID == "" || w.BlockSize < 1 || w.Reused < 0 || w.Invalidated < 0 || w.Reused > w.Blocks ||
		w.Frozen != nil && (*w.Frozen < 0 || *w.Frozen > w.Blocks) {
		return fmt.Errorf("%w: invalid worker observation", ErrStoreCorrupt)
	}
	f.Workers = append(f.Workers, w)
	return nil
}

func (r *recording) add(revision int64, data string) error {
	var doc storedSnapshot
	if _, err := readFields([]byte(data), &doc, "version session revision page_size facts invariants claims hypotheses runtime"); err != nil {
		return err
	}
	if doc.Version != 1 || doc.Revision != revision || doc.Session != r.Session || revision != int64(len(r.Frames))+1 || doc.PageSize < 1 {
		return fmt.Errorf("%w: journal revision sequence or version", ErrStoreCorrupt)
	}
	g := NewEpistemicGraph()
	if err := doc.loadGraph(g, make(map[string]nodeExtras)); err != nil {
		return fmt.Errorf("%w: %w", ErrStoreCorrupt, err)
	}
	var rt studioRuntime
	if err := json.Unmarshal(doc.Runtime, &rt); err != nil || rt.SDK == "" || rt.Turn < 0 {
		return fmt.Errorf("%w: invalid runtime", ErrStoreCorrupt)
	}
	for _, elapsed := range rt.InvalidationNS {
		if elapsed < 0 {
			return fmt.Errorf("%w: negative invalidation duration", ErrStoreCorrupt)
		}
	}
	frame := studioFrame{revision, rt.SDK, []studioNode{}, []studioWorker{}}
	current := make(map[string]nodeStamp)
	changed := func(id string, rev int, status string) bool {
		current[id] = nodeStamp{rev, status}
		return r.previous[id] != current[id]
	}
	appendNode := func(n studioNode) {
		if elapsed, ok := rt.InvalidationNS[n.ID]; ok {
			n.InvalidationNS = &elapsed
		}
		frame.Nodes = append(frame.Nodes, n)
	}
	for _, f := range byID(g.facts) {
		if !changed(f.ID, f.Rev, "") || f.ID == "cluster:state" {
			continue
		}
		if id, found := strings.CutPrefix(f.ID, "cluster:kv:"); found {
			var kv struct {
				BlockSize   int      `json:"block_size"`
				Hashes      []string `json:"hashes"`
				Reused      int      `json:"reused"`
				Invalidated int      `json:"invalidated"`
			}
			if err := json.Unmarshal([]byte(f.Content), &kv); err != nil || !validBlocks(kv.Hashes) {
				return fmt.Errorf("%w: bad prefix sample", ErrStoreCorrupt)
			}
			n := len(kv.Hashes)
			if err := frame.worker(studioWorker{id, kv.BlockSize, n, &n, kv.Reused, kv.Invalidated}); err != nil {
				return err
			}
			continue
		}
		deleted := f.Content == "deleted" && (strings.HasPrefix(f.ID, "repo:") || strings.HasPrefix(f.ID, "auto:"))
		node := studioNode{ID: f.ID, Rev: f.Rev, Kind: "fact", Digest: f.SourceHash[:12], Deleted: deleted}
		if strings.HasPrefix(f.ID, "test:") {
			if f.Content == "passed" {
				node.Outcome = "Passed"
			} else if digest, ok := strings.CutPrefix(f.Content, "failed sha256:"); ok && validBlocks([]string{digest}) {
				node.Outcome = "Failed"
			}
		}
		appendNode(node)
	}
	for _, i := range byID(g.invariants) {
		if changed(i.ID, i.Rev, "") {
			appendNode(studioNode{ID: i.ID, Rev: i.Rev, Kind: "invariant", Digest: i.PinHash[:12]})
		}
	}
	for _, c := range byID(g.claims) {
		if changed(c.ID, c.Rev, c.Status) {
			appendNode(studioNode{ID: c.ID, Rev: c.Rev, Kind: "claim", Status: c.Status, Text: c.Claim, Requires: c.Requires})
		}
	}
	for _, raw := range doc.Hypotheses {
		var h storedHypothesis
		if err := json.Unmarshal(raw, &h); err != nil {
			return err
		}
		if changed(h.ID, h.Rev, h.Status) {
			n := studioNode{ID: h.ID, Rev: h.Rev, Kind: "hypothesis", Status: h.Status, Text: h.Description, Requires: h.EvidenceRefs}
			if h.Status == "FALSIFIED" {
				n.Trace = h.FalsifyingTrace
			}
			appendNode(n)
		}
	}
	if rt.SDK == "python" {
		rt.Last = rt.Previous
	}
	if !validBlocks(rt.Last) || !slices.Equal(rt.Prefix, rt.Last[:min(len(rt.Prefix), len(rt.Last))]) {
		return fmt.Errorf("%w: bad block hashes", ErrStoreCorrupt)
	}
	previous := r.plan
	if rt.SDK != previous.SDK {
		previous = studioRuntime{}
	}
	if rt.Frozen != nil || !slices.Equal(previous.Last, rt.Last) || rt.Turn > 0 && rt.Turn != previous.Turn {
		matched := 0
		for matched < len(rt.Last) && matched < len(previous.Last) && rt.Last[matched] == previous.Last[matched] {
			matched++
		}
		frozen := rt.Frozen
		if rt.Prefix != nil {
			n := len(rt.Prefix)
			frozen = &n
		}
		if err := frame.worker(studioWorker{"local · " + rt.SDK, doc.PageSize, len(rt.Last), frozen, matched, len(previous.Last) - matched}); err != nil {
			return err
		}
	}
	r.Frames = append(r.Frames, frame)
	r.plan, r.previous = rt, current
	return nil
}
