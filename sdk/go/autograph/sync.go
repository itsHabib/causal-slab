package autograph

import (
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"slices"
	"strings"
	"unicode/utf8"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// Report describes one atomic scan. Changed lists fact revisions. StaleCone
// includes previously unresolved claims in verification order. Deferred lists
// new declarations that cannot yet pin a stale or deferred dependency.
type Report struct {
	Changed   []ecs.Revision `json:"changed"`
	StaleCone []string       `json:"stale_cone"`
	Unparsed  []string       `json:"unparsed,omitempty"`
	Deferred  []string       `json:"deferred,omitempty"`
	Symbols   int            `json:"symbols"`
	Tests     int            `json:"tests"`
}

// AutographSync scans the project and installs new dependency proofs in
// one update. Edited bodies invalidate old proofs. Scanning again never
// silently certifies stale evidence or declares a passing test.
func AutographSync(s *ecs.Slab, repoRoot string) (Report, error) {
	inventory, err := Scan(repoRoot)
	if err != nil {
		return Report{}, err
	}
	return Sync(s, inventory)
}

// Sync applies a complete inventory. Partial scans must be merged first.
func Sync(s *ecs.Slab, inventory Inventory) (Report, error) {
	return apply(s, inventory, false)
}

// Rebuild re-derives stale static links in a complete current inventory.
// It never revalidates agent claims or claims about deleted code.
func Rebuild(s *ecs.Slab, inventory Inventory) (Report, error) {
	return apply(s, inventory, true)
}

func managed(file string) bool {
	return strings.HasSuffix(file, ".go") || strings.HasSuffix(file, ".py") || jsSource(file)
}

func suffix(id string) string {
	if name, ok := strings.CutPrefix(id, symbolPrefix); ok {
		return name
	}
	return strings.TrimPrefix(id, testPrefix)
}

func validDigest(sum string) bool {
	if len(sum) != 71 || !strings.HasPrefix(sum, "sha256:") || strings.ToLower(sum) != sum {
		return false
	}
	_, err := hex.DecodeString(sum[7:])
	return err == nil
}

// The file digest tracks inventory changes. Each declaration pins its own
// body to keep edits to unrelated siblings independent.
// Include resolved IDs to catch import retargeting with identical body bytes.
func (inv Inventory) facts() (map[string]string, error) {
	if inv.Files == nil || inv.Symbols == nil {
		return nil, errors.New("autograph: expected a complete inventory")
	}
	facts := make(map[string]string, len(inv.Files)+len(inv.Symbols))
	for file, hash := range inv.Files {
		if !fs.ValidPath(file) || strings.ContainsAny(file, ":\\\x00\r\n") || !managed(file) || !validDigest(hash) {
			return nil, fmt.Errorf("autograph: invalid file observation %q", file)
		}
		facts[filePrefix+quote(file)] = hash
	}
	unparsed := map[string]bool{}
	for _, file := range inv.Unparsed {
		if inv.Files[file] == "" {
			return nil, fmt.Errorf("autograph: missing unparsed file %q", file)
		}
		unparsed[quote(file)] = true
	}
	for id, symbol := range inv.Symbols {
		key := suffix(id)
		file, name, _ := strings.Cut(key, "#")
		raw, err := url.PathUnescape(name)
		if key == id || unparsed[file] || name == "" || err != nil || !utf8.ValidString(raw) || quote(raw) != name || facts[filePrefix+file] == "" ||
			facts[bodyPrefix+key] != "" || !validDigest(symbol.Digest) {
			return nil, fmt.Errorf("autograph: invalid or duplicate symbol %q", id)
		}
		var content strings.Builder
		if strings.HasPrefix(id, testPrefix) {
			content.WriteString("test ")
		} else {
			content.WriteString("symbol ")
		}
		content.WriteString(symbol.Digest)
		for i, dep := range symbol.Calls {
			if _, ok := inv.Symbols[dep]; !ok || dep == id || i > 0 && dep <= symbol.Calls[i-1] {
				return nil, fmt.Errorf("autograph: expected sorted, distinct, resolved references for %q", id)
			}
			content.WriteByte('\n')
			content.WriteString(dep)
		}
		facts[bodyPrefix+key] = content.String()
	}
	return facts, nil
}

func managedFact(id string) bool {
	key, ok := strings.CutPrefix(id, filePrefix)
	if !ok {
		key, ok = strings.CutPrefix(id, bodyPrefix)
	}
	file, _, _ := strings.Cut(key, "#")
	return ok && managed(file)
}

func apply(s *ecs.Slab, inv Inventory, rebuild bool) (Report, error) {
	if s == nil || s.EpistemicGraph == nil {
		return Report{}, errors.New("autograph: expected a slab")
	}
	facts, err := inv.facts()
	if err != nil {
		return Report{}, err
	}
	r := Report{Changed: []ecs.Revision{}, Symbols: len(inv.Symbols), Unparsed: slices.Clone(inv.Unparsed)}
	slices.Sort(r.Unparsed)
	plans := dependencies(inv.Symbols)
	err = s.Update(func(tx *ecs.Slab) error {
		previous, _, _ := tx.Snapshot()
		for _, f := range previous {
			if !managedFact(f.ID) {
				continue
			}
			if _, ok := facts[f.ID]; !ok {
				facts[f.ID] = "deleted"
			}
			if facts[f.ID] == f.Content {
				delete(facts, f.ID)
			}
		}
		for _, id := range sortedKeys(facts) {
			node, err := tx.ObserveFact(id, facts[id])
			if err != nil {
				return err
			}
			r.Changed = append(r.Changed, node.Ref())
		}
		for _, p := range plans {
			if strings.HasPrefix(p.id, testPrefix) {
				r.Tests++
			}
			if old, ok := tx.Claim(p.id); ok && (!rebuild || old.Status == ecs.ClaimValid) {
				continue
			}
			refs := make([]ecs.Revision, 0, len(p.parents))
			for _, parent := range p.parents {
				ref, ok := tx.CurrentRevision(parent)
				c, _ := tx.Claim(parent)
				if !ok || c.Status == ecs.ClaimStale {
					break
				}
				refs = append(refs, ref)
			}
			if len(refs) != len(p.parents) {
				r.Deferred = append(r.Deferred, p.id)
				continue
			}
			if _, err := tx.DeriveClaim(p.id, p.text, refs...); err != nil {
				return err
			}
		}
		r.StaleCone = tx.StaleCone()
		slices.Sort(r.Deferred)
		return nil
	})
	if err != nil {
		return Report{}, err
	}
	return r, nil
}

type plan struct {
	id, text string
	parents  []string
}

// Tarjan's algorithm emits strongly connected components in dependency
// order. Each member of a recursive group pins all of the group's bodies
// and outgoing references, avoiding cycles without losing invalidation.
func dependencies(symbols map[string]Symbol) []plan {
	var result []plan
	var stack []string
	index := map[string]int{}
	low := map[string]int{}
	active := map[string]bool{}
	var visit func(string)
	visit = func(id string) {
		index[id] = len(index) + 1
		low[id] = index[id]
		stack = append(stack, id)
		active[id] = true
		for _, dep := range symbols[id].Calls {
			if index[dep] == 0 {
				visit(dep)
				low[id] = min(low[id], low[dep])
			} else if active[dep] {
				low[id] = min(low[id], index[dep])
			}
		}
		if low[id] != index[id] {
			return
		}
		members := map[string]bool{}
		for {
			last := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			active[last] = false
			members[last] = true
			if id == last {
				break
			}
		}
		parents := map[string]bool{}
		for member := range members {
			parents[bodyPrefix+suffix(member)] = true
			for _, dep := range symbols[member].Calls {
				if !members[dep] {
					parents[dep] = true
				}
			}
		}
		pins := sortedKeys(parents)
		for _, member := range sortedKeys(members) {
			name := suffix(member)
			if strings.HasPrefix(member, testPrefix) {
				result = append(result, plan{member, "Test " + name, pins},
					plan{claimPrefix + name, "Static coverage of " + name, []string{member}})
			} else {
				result = append(result, plan{member, "Declaration " + name, pins})
			}
		}
	}
	for _, id := range sortedKeys(symbols) {
		if index[id] == 0 {
			visit(id)
		}
	}
	return result
}
