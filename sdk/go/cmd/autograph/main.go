// Command autograph prints a source inventory or updates a local Slab journal.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
	"github.com/itsHabib/causal-slab/sdk/go/autograph"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return
		}
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, out, stderr io.Writer) error {
	flags := flag.NewFlagSet("autograph", flag.ContinueOnError)
	flags.SetOutput(stderr)
	root := flags.String("root", ".", "directory to scan")
	db := flags.String("db", ".causal-slab.db", "journal path")
	session := flags.String("session", "root", "journal session")
	inventory := flags.Bool("inventory", false, "print the source inventory without opening a journal")
	goOnly := flags.Bool("go-only", false, "limit --inventory to Go declarations")
	rebuild := flags.Bool("rebuild", false, "refresh stale static links, leaving agent claims stale")
	claimID := flags.String("claim-id", "", "ID for a new or rechecked agent statement")
	claim := flags.String("claim", "", "statement naming a scanned test or declaration")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *goOnly && !*inventory || (*claimID == "") != (*claim == "") || *inventory && (*rebuild || *claimID != "") {
		return errors.New("usage: autograph [--root DIR] [--inventory [--go-only] | --db PATH [--session NAME] [--rebuild] [--claim-id ID --claim TEXT]]")
	}
	scan := autograph.Scan
	if *goOnly {
		scan = autograph.ScanGo
	}
	inv, err := scan(*root)
	if err != nil {
		return err
	}
	if *inventory {
		return json.NewEncoder(out).Encode(inv)
	}
	slab, err := ecs.OpenWithOptions(*db, ecs.StoreOptions{SessionID: *session})
	if err != nil {
		return err
	}
	sync := autograph.Sync
	if *rebuild {
		sync = autograph.Rebuild
	}
	var report autograph.Report
	if *claimID == "" {
		report, err = sync(slab, inv)
	} else {
		// A failed or ambiguous claim must not leave half the request in
		// the journal. A successful pair consumes a single revision.
		err = slab.Update(func(tx *ecs.Slab) error {
			var e error
			report, e = sync(tx, inv)
			if e == nil {
				_, e = autograph.DeriveClaim(tx, *claimID, *claim)
			}
			if e == nil {
				report.StaleCone = tx.StaleCone()
			}
			return e
		})
	}
	if err = errors.Join(err, slab.Close()); err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(report)
}
