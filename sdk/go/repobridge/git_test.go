package repobridge

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func git(t *testing.T, root string, args ...string) {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	for _, v := range cmd.Environ() {
		if !strings.HasPrefix(v, "GIT_") {
			cmd.Env = append(cmd.Env, v)
		}
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %v: %v: %s", args, err, out)
	}
}

func repo(t *testing.T) string {
	t.Helper()
	root := filepath.Join(t.TempDir(), "repo")
	check(t, os.MkdirAll(filepath.Join(root, "src"), 0755))
	git(t, root, "init", "-q")
	return root
}

func TestTrackedWorkingTree(t *testing.T) {
	root := repo(t)
	s := newSlab(t)
	path := filepath.Join(root, "src", "a b.py")
	check(t, os.WriteFile(path, []byte("private source"), 0600))
	for _, name := range []string{"keep", "cache.db", "copy.tmp", "data.sqlite-wal"} {
		check(t, os.WriteFile(filepath.Join(root, name), []byte("file"), 0600))
	}
	git(t, root, "add", "-f", "--", "src/a b.py", "keep", "cache.db", "copy.tmp", "data.sqlite-wal")
	check(t, os.WriteFile(filepath.Join(root, "untracked"), []byte("untracked"), 0600))
	const key = "repo:file:src/a%20b.py"
	const next = "repo:file:src/next.py"
	scan := func(want ...ecs.Revision) Report {
		t.Helper()
		result, err := SyncRepo(s, root, nil)
		check(t, err)
		if !slices.Equal(result.Changed, want) {
			t.Fatalf("got %v, want %v", result.Changed, want)
		}
		return result
	}
	scan(ecs.Revision{ID: "repo:file:keep", Rev: 1}, ecs.Revision{ID: key, Rev: 1})
	claim(t, s, "root", key)
	claim(t, s, "leaf", "root")
	claim(t, s, "other", "repo:file:keep")
	packed, err := s.Pack("")
	check(t, err)
	if strings.Contains(packed.Prompt, "private source") {
		t.Fatal("source leaked into prompt")
	}
	edit := []byte("unstaged revision")
	check(t, os.WriteFile(path, edit, 0600))
	result := scan(ecs.Revision{ID: key, Rev: 2})
	if !slices.Equal(result.StaleCone, []string{"root", "leaf"}) {
		t.Fatal(result)
	}
	facts, _, _ := s.Snapshot()
	if facts[1].Content != fmt.Sprintf("sha256:%x", sha256.Sum256(edit)) {
		t.Fatal("index bytes used instead of working file")
	}
	scan()
	git(t, root, "mv", "src/a b.py", "src/next.py")
	scan(ecs.Revision{ID: key, Rev: 3}, ecs.Revision{ID: next, Rev: 1})
	check(t, os.Remove(filepath.Join(root, "src", "next.py")))
	scan(ecs.Revision{ID: next, Rev: 2})
	if _, err := SyncRepo(s, filepath.Join(root, "src"), nil); err == nil {
		t.Fatal("accepted Git subdirectory")
	}
	if c, ok := s.Claim("other"); !ok || c.Status != ecs.ClaimValid {
		t.Fatal("unrelated claim lost")
	}
}

func TestSymlinkReplacement(t *testing.T) {
	root := repo(t)
	s := newSlab(t)
	nested := filepath.Join(root, "src", "nested")
	direct := filepath.Join(root, "direct")
	check(t, os.WriteFile(nested, []byte("original"), 0600))
	check(t, os.WriteFile(direct, []byte("original"), 0600))
	git(t, root, "add", "--", "src/nested", "direct")
	_, err := SyncRepo(s, root, nil)
	check(t, err)
	other := filepath.Join(filepath.Dir(root), "other")
	check(t, os.Rename(filepath.Dir(nested), other))
	outside := filepath.Join(other, "nested")
	check(t, os.WriteFile(outside, []byte("outside"), 0600))
	check(t, os.Remove(direct))
	if err := os.Symlink(other, filepath.Dir(nested)); err != nil {
		t.Skipf("filesystem cannot create symlinks: %v", err)
	}
	check(t, os.Symlink(outside, direct))
	result, err := SyncRepo(s, root, nil)
	check(t, err)
	facts, _, _ := s.Snapshot()
	if len(result.Changed) != 2 || facts[0].Content != "deleted" || facts[1].Content != "deleted" {
		t.Fatalf("symlink replacements must retire observations: %v", facts)
	}
}

func TestPersistedBridge(t *testing.T) {
	root := repo(t)
	state := filepath.Join(root, "session")
	source := filepath.Join(root, "src", "source")
	check(t, os.WriteFile(state, nil, 0600))
	check(t, os.WriteFile(source, []byte("draft"), 0600))
	git(t, root, "add", "--", "session", "src/source")
	s, err := ecs.Open(state)
	if errors.Is(err, ecs.ErrStoreUnavailable) {
		t.Skip("SQLite support disabled")
	}
	check(t, err)
	defer s.Close()
	result, err := SyncRepo(s, root, nil)
	check(t, err)
	if len(result.Changed) != 1 || result.Changed[0].ID != "repo:file:src/source" {
		t.Fatalf("store observed itself: %+v", result)
	}
	receipt := TestReceipt{Name: "draft", Trace: "expected final, got draft", HypothesisID: "hyp:final",
		Invariants: map[string]string{"inv:release": "Publish only final copies"}}
	_, err = RecordTest(s, receipt)
	check(t, err)
	if s.StoreRevision() != 2 {
		t.Fatalf("expected one revision per batch, got %d", s.StoreRevision())
	}
	check(t, s.Close())

	reopened, err := ecs.Open(state)
	check(t, err)
	defer reopened.Close()
	files, err := SyncRepo(reopened, root, nil)
	check(t, err)
	tests, err := RecordTest(reopened, receipt)
	check(t, err)
	if len(files.Changed)+len(tests.Changed) != 0 || reopened.StoreRevision() != 2 {
		t.Fatal("replay wrote duplicate observations")
	}
	check(t, os.WriteFile(source, []byte("final"), 0600))
	edit, err := SyncRepo(reopened, root, nil)
	check(t, err)
	if len(edit.Changed) != 1 || edit.Changed[0].Rev != 2 || reopened.StoreRevision() != 3 {
		t.Fatalf("could not resume: %+v", edit)
	}
}

func TestGitScope(t *testing.T) {
	root := repo(t)
	s := newSlab(t)
	pkg := filepath.Join(root, "a b")
	check(t, os.Mkdir(pkg, 0755))
	target := filepath.Join(pkg, "rule.go")
	check(t, os.WriteFile(target, []byte("package a\nfunc Check() bool { return true }\n"), 0600))
	for _, path := range []string{"extra", "a b-more"} {
		check(t, os.WriteFile(filepath.Join(root, path), []byte("first"), 0600))
	}
	git(t, root, "add", "--", "a b/rule.go", "a b-more", "extra")
	opts := Options{Paths: []string{"a b/", "extra"}, AutoSymbols: true}
	r, err := SyncRepoWithOptions(s, root, opts)
	check(t, err)
	const sym = "repo:symbol:a%20b/rule.go#Check"
	const file = "repo:file:a%20b/rule.go"
	if !slices.Equal(r.Changed, []ecs.Revision{{ID: file, Rev: 1}, {ID: "repo:file:extra", Rev: 1}, {ID: sym, Rev: 1}}) || opts.Paths[0] != "a b/" {
		t.Fatal(r, opts)
	}
	claim(t, s, "tested", sym)
	claim(t, s, "separate", "repo:file:extra")
	check(t, os.Remove(target))
	check(t, os.WriteFile(filepath.Join(root, "extra"), []byte("other"), 0600))
	r, err = SyncRepoWithOptions(s, root, Options{Paths: []string{"a b"}})
	check(t, err)
	if !slices.Equal(r.Changed, []ecs.Revision{{ID: file, Rev: 2}, {ID: sym, Rev: 2}}) || !slices.Equal(r.StaleCone, []string{"tested"}) {
		t.Fatal(r)
	}
	for _, paths := range [][]string{{}, {"../other"}, {".git"}, {"/"}, {""}} {
		if _, err := SyncRepoWithOptions(s, root, Options{Paths: paths}); err == nil {
			t.Fatalf("accepted invalid paths %v", paths)
		}
	}
	if _, err := SyncFiles(s, nil, opts); err == nil {
		t.Fatal("unexpectedly ignored paths")
	}
}
