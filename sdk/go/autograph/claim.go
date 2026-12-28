package autograph

import (
	"errors"
	"fmt"
	"net/url"
	"regexp"
	"slices"
	"strings"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

var claimWords = regexp.MustCompile("[\\pL\\pN_$]+(\\.[\\pL\\pN_$]+)*")

// DeriveClaim pins an agent's statement to the declarations and tests named
// in its text. Surround names with backticks to restrict matching to those
// mentions. Qualify ambiguous names as file#name inside backticks. Unknown,
// ambiguous or stale evidence returns an error.
func DeriveClaim(s *ecs.Slab, id, text string) (ecs.DerivedClaimNode, error) {
	if s == nil || s.EpistemicGraph == nil || strings.HasPrefix(id, "auto:") {
		return ecs.DerivedClaimNode{}, errors.New("autograph: expected a slab and a non-reserved claim ID")
	}
	var result ecs.DerivedClaimNode
	err := s.Update(func(tx *ecs.Slab) error {
		facts, claims, _ := tx.Snapshot()
		live := make(map[string]bool)
		for _, f := range facts {
			if key, ok := strings.CutPrefix(f.ID, bodyPrefix); ok {
				if kind, _, present := strings.Cut(f.Content, " "); present {
					live["auto:"+kind+":"+key] = true
				}
			}
		}
		names := map[string]map[string]ecs.Revision{}
		for _, c := range claims {
			key := suffix(c.ID)
			if c.ID == key || !live[c.ID] {
				continue
			}
			escaped, title, _ := strings.Cut(key, "#")
			file, _ := url.PathUnescape(escaped)
			name, _ := url.PathUnescape(title)
			if name == "" {
				continue
			}
			for _, alias := range []string{name, file + "#" + name, key, c.ID} {
				if names[alias] == nil {
					names[alias] = map[string]ecs.Revision{}
				}
				names[alias][c.ID] = c.Ref()
			}
		}
		mentions := strings.Split(text, "`")
		if len(mentions)%2 == 0 {
			return errors.New("autograph: unmatched backtick")
		}
		wanted := map[string]bool{}
		if len(mentions) > 1 {
			for i := 1; i < len(mentions); i += 2 {
				wanted[mentions[i]] = true
			}
		} else {
			for _, name := range claimWords.FindAllString(text, -1) {
				if len(names[name]) != 0 {
					wanted[name] = true
				}
			}
		}
		if len(wanted) == 0 {
			return errors.New("autograph: name a scanned symbol or test in the claim")
		}
		selected := map[string]ecs.Revision{}
		for _, name := range sortedKeys(wanted) {
			if len(names[name]) != 1 {
				return fmt.Errorf("autograph: unknown or ambiguous name %q, qualify it as file#name", name)
			}
			for key, ref := range names[name] {
				selected[key] = ref
			}
		}
		pins := make([]ecs.Revision, 0, len(selected))
		for _, key := range sortedKeys(selected) {
			pins = append(pins, selected[key])
		}
		if old, ok := tx.Claim(id); ok && old.Status == ecs.ClaimValid && old.Claim == text && slices.Equal(old.Requires, pins) {
			result = old
			return nil
		}
		var err error
		result, err = tx.DeriveClaim(id, text, pins...)
		return err
	})
	if err != nil {
		return ecs.DerivedClaimNode{}, err
	}
	return result, nil
}
