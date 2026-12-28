# Which tests depend on this line?

A writer accepts five bytes when it should have saved twenty. Its caller and test live in different packages. A retry check shares the edited file. Autograph follows local references so you can rerun the affected test, revisit conclusions that cite it and leave the independent retry check alone.

## Try a real edit

From a checkout, run `python3 -B examples/flight_recorder.py`. It tries the edit in a temporary copy of [the Python fixture](../sdk/go/autograph/testdata/python), executes both tests, and records the repair. Open `flight-recorder.html` and follow [the five revisions](studio.md#read-the-timeline).

To scan your own repository, use one journal session per source root. Start with `--inventory` to see exactly which paths and resolved calls are visible. These examples use the unmodified Python fixture and a new journal.

```sh
python3 -B -m ecs autograph sdk/go/autograph/testdata/python --inventory
python3 -B -m ecs autograph sdk/go/autograph/testdata/python --db save.db \
  --claim-id save-complete --claim 'The writer rejects short saves in `TestGate.test_short_reply`.'
python3 -B -m ecs studio --db save.db --out flight-recorder.html
```

Run the middle command again **without the claim arguments** after editing a source file. A scan hashes source and resolves references. It never runs the target's build or tests. Check `unparsed` and `deferred` before relying on the graph. An unchanged scan adds no journal revision.

The equivalent static Go commands run from `sdk/go`. Give a native journal its own file. A cgo build with SQLite can also continue the Python session.

```sh
CGO_ENABLED=0 go run ./cmd/autograph --root autograph/testdata/dispatch --db local.db \
  --claim-id save-complete --claim 'TestShortReply checks partial replies'
CGO_ENABLED=0 go run ./cmd/autograph --root autograph/testdata/dispatch --db local.db
CGO_ENABLED=0 go run ./cmd/slab-studio --db local.db --out flight-recorder.html
```

## In an agent

Use `--session` to keep unrelated graphs separate. A single CLI sync with `--claim-id` and `--claim` is atomic. The SDK calls can also share one transaction.

```python
from causal_slab import ECS, autograph_sync

with ECS.open("checks.db") as slab:
    with slab.transaction():
        report = autograph_sync(slab, "sdk/go/autograph/testdata/python")
        slab.derive_claim("save", "TestGate.test_short_reply covers the writer")
    print(report["stale_cone"])
```

```go
package main

import (
    "fmt"
    "log"

    ecs "github.com/itsHabib/causal-slab/sdk/go"
    "github.com/itsHabib/causal-slab/sdk/go/autograph"
)

func main() {
    s, err := ecs.Open("dispatch.db")
    if err != nil { log.Fatal(err) }
    defer s.Close()
    report, err := autograph.AutographSync(s, "autograph/testdata/dispatch")
    if err != nil { log.Fatal(err) }
    fmt.Println(report.StaleCone)
    _, err = autograph.DeriveClaim(s, "save", "TestShortReply covers the writer")
    if err != nil { log.Fatal(err) }
}
```

- Name a harvested declaration or test in a statement. Backtick-delimited names take precedence over ordinary words. Use `path#name` in backticks to distinguish identical names, for example `gate/gate_test.go#TestShortReply`. Test titles containing spaces need backticks. Every explicit mention must resolve. Ambiguous and stale inputs fail the write.
- After an edit, inspect `changed` and `stale_cone`. The latter includes earlier unresolved claims in verification order. A static coverage claim says a test refers to code. It says nothing about whether the test passed.
- Use `--rebuild`, `autograph_sync(slab, root, rebuild=True)` or `autograph.Rebuild(s, inventory)` to re-derive current **static** links. A new caller waiting on stale evidence is listed in `deferred`. Run affected tests independently, inspect the result and only then reissue a supported agent conclusion. Deleted code and old user conclusions stay stale.
- Explicit [revision pins](ecs.md) remain available for relationships outside the source graph. Use `record_test` or `rule_out` to keep actual failure evidence.

## Why the sibling stays fresh

A scan of `limits/rules.go` records a file digest and separate declaration digests. A change to `Complete` advances only its body and the file. The two tests share the file's location, but neither pins the entire file.

| Graph entry | Role |
|---|---|
| `auto:file:limits/rules.go` | Whole-file digest for inventory and navigation |
| `auto:body:limits/rules.go#Complete` | Digest of this declaration plus its resolved references |
| `auto:symbol:limits/rules.go#Complete` | Pins its body and any declarations it uses |
| `auto:symbol:gate/gate.go#Accept` | Pins its own body and `Complete` |
| `auto:test:gate/gate_test.go#TestShortReply` | Pins the test body and `Accept` |
| `auto:claim:gate/gate_test.go#TestShortReply` and `save` | Two independent conclusions that cite the test |

Each declaration digest includes its resolved local references. Even swapping the names of two imports changes the caller's observation when it still calls both functions. Mutually recursive declarations share their group's body pins and external dependencies. This keeps the slab acyclic and preserves invalidation in either direction. The `auto:` namespace is reserved. File and name components use percent encoding.

## Scope and limits

| Language | What gets resolved |
|---|---|
| Go | `go/parser`, `go/ast` and `go/types` resolve scanned packages, local modules, receivers, declarations and Go test entry points. External packages are stubs. Build constraints and generated output outside the scan are not evaluated. |
| Python | The standard `ast` module resolves module and package imports, relative imports, aliases, decorators, functions, simple assignments, classes, methods and test names. Searches the root and `src` layout. |
| JS / TS | A deterministic token and balanced-group parser follows relative imports, exports, re-exports, common require patterns, declared values, functions, classes and named test blocks. It skips comments and string content and visits template expressions. |

The graph covers statically resolved references, including functions used as values. Reflection, dynamic imports, inferred interface implementations, bundler aliases, runtime test discovery and code generated at execution time can all hide edges. Review the inventory before treating a narrow cone as complete. An invalid file, ambiguous declaration or source over 1 MiB can be marked `unparsed`. The file digest remains and its old bodies are retired. I/O and adapter failures abort before reconciliation.

Both SDKs walk regular files, including untracked edits, without Git. They skip symlinks, hidden names, common dependency directories and build outputs. Choose a trusted, narrow root. The inventory exposes relative paths, identifiers, digests and links. Keep it private. Deletions are inferred from missing paths, so use the same complete scope on each sync. `autograph.ScanGo` and `--inventory --go-only` are for inspection or composition before applying a full inventory.

Python runs the bundled Go parser with local Go 1.22+ only when Go sources are present. Downloads and workspace resolution are disabled. Go invokes the embedded Python parser with an isolated Python 3.10+ only when Python sources are present. The other runtime receives bytes on stdin. JS/TS parsing needs neither Node nor a package install.
