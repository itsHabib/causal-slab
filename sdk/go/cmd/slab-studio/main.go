// Command slab-studio exports the same offline replay as ecs studio.
package main

import (
	"flag"
	"fmt"
	"os"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

func main() {
	path := flag.String("db", ".causal-slab.db", "Input journal")
	out := flag.String("out", "flight-recorder.html", "Private HTML recording")
	session := flag.String("session", "root", "Journal session")
	flag.Parse()
	if flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}
	if err := ecs.ExportStudio(*path, *out, ecs.StudioOptions{SessionID: *session}); err != nil {
		fmt.Fprintln(os.Stderr, "studio:", err)
		os.Exit(1)
	}
	fmt.Println(*out)
}
