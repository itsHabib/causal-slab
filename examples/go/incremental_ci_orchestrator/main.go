// Command incremental-ci compiles a disposable module. A source edit lands
// after a test binary has been built, just before a worker runs it.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	slab "github.com/itsHabib/causal-slab/sdk/go/causalslab"
)

var services = []string{"upload", "search", "importer", "backup", "index", "queue", "archive", "preview"}

const workers = 4

func put(dir, name, body string) error {
	file := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(file), 0700); err != nil {
		return err
	}
	return os.WriteFile(file, []byte(body), 0600)
}

// Each service has its own size limit and one consumer with a boundary test.
// Real packages let a cold run independently check the incremental verdicts.
func fixture(dir string) error {
	if err := put(dir, "go.mod", "module example.org/limits\n\ngo 1.22\n"); err != nil {
		return err
	}
	for _, name := range services {
		if err := put(dir, "limits/"+name+"/size.go", "package limit\nconst Max = 32\n"); err != nil {
			return err
		}
		if err := put(dir, "api/"+name+"/accept.go", fmt.Sprintf(`package api
import "example.org/limits/limits/%s"
func Accept(size int) bool { return size <= limit.Max }
`, name)); err != nil {
			return err
		}
		if err := put(dir, "api/"+name+"/accept_test.go", `package api
import "testing"
func TestLimit(t *testing.T) {
    if !Accept(32) || Accept(33) { t.Fatal("wrong boundary for a 32-byte request") }
}
`); err != nil {
			return err
		}
	}
	return nil
}

func compile(ctx context.Context, dir string, args ...string) error {
	cmd := exec.CommandContext(ctx, "go", args...)
	cmd.Dir = dir
	cmd.Env = append(cmd.Environ(), "CGO_ENABLED=0", "GOWORK=off", "GOPROXY=off", "GOTOOLCHAIN=local")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("go %v: %w\n%s", args, err, out)
	}
	return nil
}

type runner struct {
	client   *slab.Client
	dir      string
	compiler sync.Mutex // one two-job toolchain, four workers
}

func (r *runner) register(ctx context.Context) error {
	for _, name := range services {
		source, build := "src/"+name, "build/"+name
		if _, err := r.client.Register(ctx, source); err != nil {
			return err
		}
		if _, err := r.client.Register(ctx, build, source); err != nil {
			return err
		}
		if _, err := r.client.Register(ctx, "test/"+name, build); err != nil {
			return err
		}
	}
	return nil
}

type outcome struct {
	id, verdict string
	skipped     bool
	rejected    time.Duration
	err         error
}

func (r *runner) job(ctx context.Context, pin slab.Observation, edit bool) outcome {
	out := outcome{id: pin.ID}
	kind, name, _ := strings.Cut(pin.ID, "/")
	binary := filepath.Join(r.dir, name+".test")
	r.compiler.Lock()
	if kind == "build" {
		out.err = compile(ctx, r.dir, "build", "-p", "2", "./limits/"+name)
	} else {
		out.err = compile(ctx, r.dir, "test", "-p", "2", "-c", "-o", binary, "./api/"+name)
	}
	r.compiler.Unlock()
	if out.err != nil {
		return out
	}

	// Deterministic edit at a genuine producer/consumer boundary. The worker
	// below will get a passing verdict from a now-obsolete executable.
	if edit && pin.ID == "test/upload" {
		if out.err = put(r.dir, "limits/upload/size.go", "package limit\nconst Max = 31\n"); out.err != nil {
			return out
		}
		if _, out.err = r.client.Invalidate(ctx, "src/upload"); out.err != nil {
			return out
		}
	}
	out.verdict = "PASS"
	if kind == "test" {
		cmd := exec.CommandContext(ctx, binary, "-test.v", "-test.run=^TestLimit$")
		cmd.Dir = r.dir
		raw, err := cmd.CombinedOutput()
		text := string(raw)
		var exit *exec.ExitError
		switch {
		case err == nil && strings.Contains(text, "--- PASS: TestLimit "):
		case errors.As(err, &exit) && exit.ExitCode() == 1 && strings.Contains(text, "--- FAIL: TestLimit ") &&
			strings.Contains(text, "wrong boundary for a 32-byte request"):
			out.verdict = "FAIL"
		default:
			out.err = fmt.Errorf("unexpected test output for %s (%v): %s", name, err, text)
			return out
		}
	}
	start := time.Now()
	_, out.err = r.client.CommitIfFresh(ctx, pin, out.verdict)
	if errors.Is(out.err, slab.ErrStale) {
		out.rejected = time.Since(start)
		out.err = nil
	}
	return out
}

// Finish the build wave before observing its tests. A successful build
// changes its downstream pins, so taking both waves up front would be wrong.
func (r *runner) run(ctx context.Context, edit bool) ([]outcome, error) {
	var all []outcome
	for _, kind := range []string{"build", "test"} {
		ids := make([]string, len(services))
		for i, name := range services {
			ids[i] = kind + "/" + name
		}
		pins, err := r.client.BatchObserve(ctx, ids...)
		if err != nil {
			return nil, err
		}
		jobs := make(chan slab.Observation, len(pins))
		results := make(chan outcome, len(pins))
		for _, pin := range pins {
			if pin.Fresh {
				results <- outcome{id: pin.ID, verdict: pin.Value, skipped: true}
			} else {
				jobs <- pin
			}
		}
		close(jobs)
		var wg sync.WaitGroup
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for pin := range jobs {
					results <- r.job(ctx, pin, edit)
				}
			}()
		}
		wg.Wait()
		close(results)
		for result := range results {
			if result.err != nil {
				return nil, result.err
			}
			all = append(all, result)
		}
	}
	return all, nil
}

type report struct {
	rejected time.Duration
	rerun    []string
	skipped  int
	verdicts map[string]string
}

func demo(ctx context.Context, dir string) (rep report, err error) {
	binary := filepath.Join(dir, "slabd")
	if err = compile(ctx, ".", "build", "-p", "2", "-o", binary, "github.com/itsHabib/causal-slab/sdk/go/cmd/slabd"); err != nil {
		return rep, err
	}
	if err = fixture(dir); err != nil {
		return rep, err
	}
	c, err := slab.Start(ctx, binary)
	if err != nil {
		return rep, err
	}
	defer func() { err = errors.Join(err, c.Close()) }()
	r := runner{client: c, dir: dir}
	if err = r.register(ctx); err != nil {
		return rep, err
	}
	first, err := r.run(ctx, true)
	if err != nil {
		return rep, err
	}
	for _, o := range first {
		if o.verdict != "PASS" || (o.rejected > 0) != (o.id == "test/upload") {
			return rep, fmt.Errorf("unexpected cold verdict: %+v", o)
		}
		if o.rejected > 0 {
			rep.rejected = o.rejected
		}
	}
	pin, err := c.Observe(ctx, "test/upload")
	if err != nil {
		return rep, err
	}
	if pin.Fresh || pin.Commits != 0 {
		return rep, errors.New("stale pass became visible")
	}
	second, err := r.run(ctx, false)
	if err != nil {
		return rep, err
	}
	rep.verdicts = make(map[string]string)
	for _, o := range second {
		if o.rejected > 0 {
			return rep, fmt.Errorf("unexpected second rejection of %s", o.id)
		}
		if o.skipped {
			rep.skipped++
		} else {
			rep.rerun = append(rep.rerun, o.id)
		}
		rep.verdicts[o.id] = o.verdict
	}
	slices.Sort(rep.rerun)
	if !slices.Equal(rep.rerun, []string{"build/upload", "test/upload"}) || rep.verdicts["test/upload"] != "FAIL" {
		return rep, fmt.Errorf("missed regression: %+v", rep)
	}
	return rep, nil
}

func run() error {
	maxRejection := flag.Duration("max-rejection", 0, "fail if the stale commit round trip reaches this duration (0 only reports it)")
	flag.Parse()
	dir, err := os.MkdirTemp("", "slab-ci-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	rep, err := demo(ctx, dir)
	if err != nil {
		return err
	}
	fmt.Printf("%d workers. Declined an obsolete PASS for test/upload in %s (commit round trip).\n", workers, rep.rejected)
	fmt.Printf("Reused %d/%d jobs (%.1f%%). Reran %s. TestLimit caught the 32 → 31 regression.\n",
		rep.skipped, len(rep.verdicts), 100*float64(rep.skipped)/float64(len(rep.verdicts)), strings.Join(rep.rerun, ", "))
	if *maxRejection > 0 && rep.rejected >= *maxRejection {
		return fmt.Errorf("stale commit took %s, expected under %s", rep.rejected, *maxRejection)
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
