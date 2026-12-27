package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/repobridge"
)

const (
	dbName         = "session.db"
	handoffName    = "handoff.json"
	capsuleBudget  = 4096
	coreClaim      = "claim:implementation"
	dependentClaim = "claim:coverage"
	controlClaim   = "claim:test"
)

type turn struct {
	Note   string
	PID    int
	Bundle ecs.PromptBundle
}

func exchange(s *ecs.Slab, query, note string) (turn, error) {
	b, err := s.Pack(query)
	return turn{Note: note, PID: os.Getpid(), Bundle: b}, err
}

func (t trial) derive(s *ecs.Slab, repo string, fixed bool) error {
	code := t.bad
	if fixed {
		code = t.good
	}
	raw, err := os.ReadFile(filepath.Join(repo, t.core))
	if err != nil {
		return err
	}
	if !bytes.Contains(raw, []byte(code)) {
		return fmt.Errorf("missing expected implementation in %s", t.core)
	}
	file, _ := s.CurrentRevision("repo:file:" + t.core)
	impl, err := s.DeriveClaim(coreClaim, t.core+" uses "+code, file)
	if err != nil {
		return err
	}
	test, _ := s.CurrentRevision("repo:file:" + t.testFile)
	if !fixed {
		source, err := os.ReadFile(filepath.Join(repo, t.testFile))
		if err != nil {
			return err
		}
		if !bytes.Contains(source, []byte("func "+t.testName+"(")) {
			return fmt.Errorf("missing %s", t.testName)
		}
		if _, err := s.DeriveClaim(controlClaim, t.testFile+" defines "+t.testName, test); err != nil {
			return err
		}
	}
	refs := []ecs.Revision{impl.Ref(), test}
	statement := t.testName + " exercises " + code
	if fixed {
		result, _ := s.CurrentRevision("test:" + t.testName)
		refs = append(refs, result)
		statement = t.testName + " passed with " + code
	}
	_, err = s.DeriveClaim(dependentClaim, statement, refs...)
	return err
}

func (t trial) scout(root, src string, key []byte) (turns []turn, err error) {
	s, err := ecs.Open(filepath.Join(root, dbName))
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, s.Close()) }()
	repo := filepath.Join(root, "repo")
	fixed, err := t.stage(src, repo)
	if err != nil {
		return nil, err
	}
	if err := s.PinInvariant("inv:regression", "Keep the test unchanged and rerun the package after the fix."); err != nil {
		return nil, err
	}
	initial, err := repobridge.SyncRepo(s, repo, nil)
	if err != nil {
		return nil, err
	}
	if err := t.derive(s, repo, false); err != nil {
		return nil, err
	}
	before, _ := s.CurrentRevision("repo:file:" + t.core)
	_, claims, _ := s.Snapshot()
	first, err := exchange(s, "Test the candidate: "+t.hypothesis,
		fmt.Sprintf("observed=%d files core=%s@r%d candidate=%s claims=%d testing=%q", len(initial.Changed), t.core, before.Rev, t.bad, len(claims), t.hypothesis))
	if err != nil {
		return nil, err
	}

	failed, err := t.check(repo, false)
	if err != nil {
		return nil, err
	}
	// RecordTest calls RuleOut only because this named failure explicitly
	// falsifies the proposed fix. Arbitrary tool errors never enter the ledger.
	if _, err := repobridge.RecordTest(s, repobridge.TestReceipt{
		Name: t.testName, Trace: failed.trace, HypothesisID: t.id, Description: t.hypothesis,
	}); err != nil {
		return nil, err
	}
	result, _ := s.CurrentRevision("test:" + t.testName)
	_, _, _, ledger := s.SnapshotWithRuledOut()
	if len(ledger) != 1 || ledger[0].ID != t.id || !slices.Equal(ledger[0].EvidenceRefs, []ecs.Revision{result}) {
		return nil, errors.New("missing failure evidence pin")
	}
	// Keep the complete assertion in the signed ledger. Display only the
	// observed count from the SDK failure, omitting two long block hashes.
	trace := ledger[0].FalsifyingTrace
	if t.mode == sdk.mode {
		_, counts, _ := strings.Cut(trace, "ReusedVRAMBlocks:")
		count, _, _ := strings.Cut(counts, " ")
		trace = "ReusedVRAMBlocks:" + count + " after the caller edited one returned hash"
	}
	second, err := exchange(s, "Which implementation should replace the failed candidate?",
		fmt.Sprintf("FAIL %s@r%d ruled_out=%s trace=%q", result.ID, result.Rev, t.id, trace))
	if err != nil {
		return nil, err
	}

	if err := os.WriteFile(filepath.Join(repo, t.core), fixed, 0600); err != nil {
		return nil, err
	}
	edit, err := repobridge.SyncRepo(s, repo, nil)
	if err != nil {
		return nil, err
	}
	control, ok := s.Claim(controlClaim)
	if len(edit.Changed) != 1 || edit.Changed[0].ID != before.ID || edit.Changed[0].Rev != before.Rev+1 ||
		!slices.Equal(edit.StaleCone, []string{coreClaim, dependentClaim}) || !ok || control.Status != ecs.ClaimValid {
		return nil, fmt.Errorf("unexpected invalidation: %+v", edit)
	}
	third, err := exchange(s, "Hand off the corrected working tree for regression testing.",
		fmt.Sprintf("restored=%s@r%d fix=%s stale=%v valid=%s", t.core, edit.Changed[0].Rev, t.good, edit.StaleCone, control.ID))
	if err != nil {
		return nil, err
	}
	c, err := s.Handover("agent-2", capsuleBudget)
	if err != nil {
		return nil, err
	}
	if err := c.Sign(key, t.mode, time.Now().UTC().Format(time.RFC3339Nano)); err != nil {
		return nil, err
	}
	data, err := json.Marshal(c)
	if err != nil {
		return nil, err
	}
	// The receiving process is launched only after a successful sync and close.
	file, err := os.OpenFile(filepath.Join(root, handoffName), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return nil, err
	}
	if _, err := file.Write(data); err != nil {
		return nil, errors.Join(err, file.Close())
	}
	if err := errors.Join(file.Sync(), file.Close()); err != nil {
		return nil, err
	}
	third.Note += " signed=" + handoffName
	return []turn{first, second, third}, nil
}

// A genuine signature alone cannot tell us whether the checkout has moved.
// Reconstruct the same bounded capsule from the reopened, rescanned graph.
func (t trial) verify(s *ecs.Slab, repo string, key, data []byte) (ecs.HandoverCapsule, error) {
	var c ecs.HandoverCapsule
	if err := json.Unmarshal(data, &c); err != nil {
		return c, err
	}
	if !c.Verify(key, t.mode) {
		return c, errors.New("invalid handoff signature")
	}
	// Probe on a private copy so a rejected checkout cannot advance the
	// shared journal. Even an unchanged probe checks the revision at exit.
	err := s.Update(func(tx *ecs.Slab) error {
		report, err := repobridge.SyncRepo(tx, repo, nil)
		if err != nil {
			return err
		}
		current, err := tx.Handover("agent-2", capsuleBudget)
		if err != nil {
			return err
		}
		facts, claims, _ := tx.Snapshot()
		if len(report.Changed) != 0 || current.CapsuleHash != c.CapsuleHash ||
			len(c.LiveFacts) != len(facts) || len(c.ValidClaims)+len(c.StaleInvalidatedIDs) != len(claims) {
			return errors.New("handoff differs from current graph or checkout")
		}
		return nil
	})
	return c, err
}

// A fresh agent would try the cheaper candidate first. Count dispatches at
// the execution boundary so an accidental retry cannot pass unnoticed.
func (t trial) dispatch(c ecs.HandoverCapsule, run func(string) (verdict, error)) (verdict, map[string]int, error) {
	attempts := make(map[string]int)
	for _, id := range []string{t.id, "regression"} {
		if slices.ContainsFunc(c.RuledOut, func(h ecs.RuledOut) bool { return h.ID == id }) {
			continue
		}
		attempts[id]++
		v, err := run(id)
		return v, attempts, err
	}
	return verdict{}, attempts, errors.New("no remaining candidate")
}

func (t trial) resume(root string, key []byte) (last turn, err error) {
	data, err := os.ReadFile(filepath.Join(root, handoffName))
	if err != nil {
		return turn{}, err
	}
	s, err := ecs.Open(filepath.Join(root, dbName))
	if err != nil {
		return turn{}, err
	}
	defer func() { err = errors.Join(err, s.Close()) }()
	repo := filepath.Join(root, "repo")
	c, err := t.verify(s, repo, key, data)
	if err != nil {
		return turn{}, err
	}
	v, attempts, err := t.dispatch(c, func(id string) (verdict, error) {
		if id == t.id {
			if _, err := t.inject(repo); err != nil {
				return verdict{}, err
			}
		}
		return t.check(repo, id == "regression")
	})
	if err != nil {
		return turn{}, err
	}
	if attempts[t.id] != 0 || attempts["regression"] != 1 {
		return turn{}, fmt.Errorf("unexpected attempts: %v", attempts)
	}
	if _, err := repobridge.RecordTest(s, repobridge.TestReceipt{Name: t.testName, Passed: true}); err != nil {
		return turn{}, err
	}
	if err := t.derive(s, repo, true); err != nil {
		return turn{}, err
	}
	if len(s.StaleCone()) != 0 {
		return turn{}, errors.New("incomplete re-verification")
	}
	result, _ := s.CurrentRevision("test:" + t.testName)
	_, _, _, ledger := s.SnapshotWithRuledOut()
	if len(ledger) != 1 || len(ledger[0].EvidenceRefs) != 1 || ledger[0].EvidenceRefs[0].ID != result.ID ||
		ledger[0].EvidenceRefs[0].Rev+1 != result.Rev {
		return turn{}, errors.New("the pass did not preserve the original failure pin")
	}
	return exchange(s, "Report the regression result and the rejected alternative.",
		fmt.Sprintf("signature=verified graph=matched skipped=%s retry_attempts=%d PASS %s@r%d package_passes=%d stale=0",
			t.id, attempts[t.id], result.ID, result.Rev, v.passed))
}
