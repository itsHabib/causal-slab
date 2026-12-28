//go:build cgo

package autograph_test

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/autograph"
)

// Each language owns a different stage of one real SQLite history. Repeated
// inventory and sync must not create a second revision just for changing SDKs.
func TestMixedRepositoryHandoff(t *testing.T) {
	root := fixture(t, "dispatch")
	write(t, root, "helpers.py", "raise RuntimeError('do not run this project')\ndef fee(): return 2\n")
	write(t, root, "test_fee.py", "from helpers import fee\ndef test_fee(): assert fee() == 2\n")
	write(t, root, "web/rule.ts", "export const fee = (): number => 2\n")
	write(t, root, "web/rule.test.mjs", "import {fee} from './rule.ts'\ntest('fee', () => expect(fee()).toBe(2))")
	db := filepath.Join(root, "shared.db")
	cli := func(args ...string) []byte {
		t.Helper()
		cmd := exec.Command("python3", append([]string{"-B", "-m", "ecs"}, args...)...)
		cmd.Dir = "../../.."
		out, err := cmd.Output()
		if exit, ok := err.(*exec.ExitError); ok {
			t.Fatalf("ecs %v: %v\n%s", args, err, exit.Stderr)
		}
		check(t, err)
		return out
	}

	var py autograph.Inventory
	check(t, json.Unmarshal(cli("autograph", root, "--inventory"), &py))
	native, err := autograph.Scan(root)
	check(t, err)
	if !reflect.DeepEqual(native, py) || len(py.Unparsed) != 0 {
		t.Fatalf("inventories disagree: Go=%+v\nPython=%+v", native, py)
	}
	calls(t, py, "auto:test:test_fee.py#test_fee", "auto:symbol:helpers.py#fee")
	calls(t, py, "auto:test:web/rule.test.mjs#fee", "auto:symbol:web/rule.ts#fee")
	cli("autograph", root, "--db", db, "--claim-id", "agent:short", "--claim", "TestShortReply covers partial replies")
	s := open(t, db)
	if report := scan(t, s, root); len(report.Changed) != 0 || len(report.StaleCone) != 0 || s.StoreRevision() != 1 {
		t.Fatalf("no-op import wrote a new revision: %+v", report)
	}
	edit(t, root, "limits/rules.go", "== expected", "> 0")
	want := []string{"auto:symbol:limits/rules.go#Complete", "auto:symbol:gate/gate.go#Accept",
		"auto:test:gate/gate_test.go#TestShortReply", "agent:short", "auto:claim:gate/gate_test.go#TestShortReply"}
	if r := scan(t, s, root); !slices.Equal(r.StaleCone, want) || s.StoreRevision() != 2 {
		t.Fatalf("wrong imported graph: %+v", r)
	}
	check(t, s.Close())
	cli("autograph", root, "--db", db, "--rebuild")
	s = open(t, db)
	if !slices.Equal(s.StaleCone(), []string{"agent:short"}) || s.StoreRevision() != 3 {
		t.Fatalf("unintended revalidation after handoff: %v", s.StaleCone())
	}
	check(t, s.Close())
	goOut, pyOut := filepath.Join(root, "go.html"), filepath.Join(root, "python.html")
	check(t, ecs.ExportStudio(db, goOut))
	cli("studio", "--db", db, "--out", pyOut)
	payload := func(file string) any {
		t.Helper()
		page, err := os.ReadFile(file)
		check(t, err)
		_, tail, _ := bytes.Cut(page, []byte(`<script id="recording" type="application/json">`))
		body, _, _ := bytes.Cut(tail, []byte("</script>"))
		var data any
		check(t, json.Unmarshal(body, &data))
		return data
	}
	if !reflect.DeepEqual(payload(goOut), payload(pyOut)) {
		t.Fatal("Go and Python exported different replay data from the same three revisions")
	}
}
