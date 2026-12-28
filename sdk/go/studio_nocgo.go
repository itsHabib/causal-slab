//go:build !cgo

package ecs

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/itsHabib/causal-slab/sdk/go/internal/pyexec"
)

// A static SDK has no SQLite driver. Borrow only the standard library's
// read-only cursor for that input. Stream one row at a time and retain all
// checksum, graph and projection checks in Go. No Python SDK is needed.
const sqliteHistory = `
import json, pathlib, sqlite3, sys
path, session = sys.argv[1:]
db = sqlite3.connect(pathlib.Path(path).resolve().as_uri()+"?mode=ro", uri=True)
try:
    for rev, raw, sha in db.execute(
        "SELECT revision,snapshot,sha256 FROM slab_journal WHERE session=? ORDER BY revision", (session,)):
        print(json.dumps(dict(revision=rev, snapshot=raw, sha256=sha)))
finally:
    db.close()
`

func studioRows(path, session string, visit func(int64, string) error) error {
	if err := studioNative(path, session, visit); !errors.Is(err, ErrStoreUnavailable) {
		return err
	}
	cmd, err := pyexec.Command(sqliteHistory, path, session)
	if err != nil {
		return fmt.Errorf("%w: SQLite export requires cgo or %v", ErrStoreUnavailable, err)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	d := json.NewDecoder(out)
	for {
		var row struct {
			Revision int64  `json:"revision"`
			Data     string `json:"snapshot"`
			Checksum string `json:"sha256"`
		}
		err = d.Decode(&row)
		if errors.Is(err, io.EOF) {
			err = nil
			break
		}
		if err != nil {
			break
		}
		if digest(row.Data) != row.Checksum {
			err = fmt.Errorf("%w: invalid history at revision %d", ErrStoreCorrupt, row.Revision)
			break
		}
		if err = visit(row.Revision, row.Data); err != nil {
			break
		}
	}
	// Close the reader before waiting on a writer that may still have rows.
	_ = out.Close()
	if exit := cmd.Wait(); err == nil && exit != nil {
		return fmt.Errorf("ecs: reading SQLite history: %w: %s", exit, strings.TrimSpace(stderr.String()))
	}
	return err
}
