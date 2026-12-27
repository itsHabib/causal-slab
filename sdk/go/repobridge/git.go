package repobridge

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	ecs "github.com/itsHabib/causal-slab/sdk/go"
)

// Keep the same exclusions for explicit file maps and Git scans.
func fileFilter(root, store string) (func(string) (bool, error), error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	if store != "" {
		store, err = filepath.Abs(store)
		if err != nil {
			return nil, err
		}
	}
	return func(path string) (bool, error) {
		if !validName(path) || strings.ContainsAny(path, "\\:") {
			return false, errors.New("repobridge: expected a relative slash-separated file path")
		}
		parts := strings.Split(strings.ToLower(path), "/")
		ignore := false
		for _, p := range parts {
			switch p {
			case "", ".", "..":
				return false, errors.New("repobridge: expected a relative slash-separated file path")
			case ".git", ".ds_store", "__pycache__", ".tmp", "tmp", "temp":
				ignore = true
			}
			if strings.HasPrefix(p, "._") {
				ignore = true
			}
		}
		if ignore {
			return false, nil
		}
		base := parts[len(parts)-1]
		candidate := filepath.Join(root, filepath.FromSlash(path))
		if candidate == store {
			return false, nil
		}
		for _, suffix := range []string{"-wal", "-shm", "-journal"} {
			if strings.HasSuffix(base, suffix) {
				if candidate == store+suffix {
					return false, nil
				}
				base = strings.TrimSuffix(base, suffix)
				break
			}
		}
		for _, suffix := range []string{"~", ".tmp", ".temp", ".swp", ".swo", ".pyc", ".db", ".sqlite", ".sqlite3"} {
			if strings.HasSuffix(base, suffix) {
				return false, nil
			}
		}
		return true, nil
	}, nil
}

// SyncRepo scans a Git repository root once. It observes tracked working
// bytes, including unstaged edits. Pass nil for symbols to track files alone.
func SyncRepo(s *ecs.Slab, root string, symbols Symbols) (Report, error) {
	return SyncRepoWithOptions(s, root, Options{Symbols: symbols})
}

func selected(path string, roots []string) bool {
	for _, base := range roots {
		if path == base || strings.HasPrefix(path, base+"/") {
			return true
		}
	}
	return roots == nil
}

// SyncRepoWithOptions scans tracked working files with optional Go symbol
// discovery. A Git scan is a complete snapshot within the selected paths.
func SyncRepoWithOptions(s *ecs.Slab, root string, opts Options) (Report, error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return Report{}, err
	}
	for _, item := range []string{root, filepath.Join(root, ".git")} {
		info, err := os.Lstat(item)
		if err != nil {
			return Report{}, err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return Report{}, errors.New("repobridge: expected a Git working tree root")
		}
	}
	filter, err := fileFilter(root, s.StorePath())
	if err != nil {
		return Report{}, err
	}
	if opts.Paths != nil {
		if len(opts.Paths) == 0 {
			return Report{}, errors.New("repobridge: expected at least one selected path")
		}
		paths := make([]string, len(opts.Paths))
		for i, raw := range opts.Paths {
			paths[i] = strings.TrimSuffix(raw, "/")
			ok, err := filter(paths[i])
			if err != nil {
				return Report{}, err
			}
			if !ok {
				return Report{}, errors.New("repobridge: cannot select an excluded path")
			}
		}
		opts.Paths = paths
	}
	cmd := exec.Command("git", "--no-optional-locks", "-c", "core.fsmonitor=false", "ls-files", "--stage", "-z")
	cmd.Dir = root
	for _, v := range cmd.Environ() {
		if !strings.HasPrefix(v, "GIT_") {
			cmd.Env = append(cmd.Env, v)
		}
	}
	index, err := cmd.Output()
	if err != nil {
		return Report{}, fmt.Errorf("repobridge: git ls-files: %w", err)
	}
	files := map[string]fileObservation{}
	for _, item := range bytes.Split(index, []byte{0}) {
		meta, path, ok := strings.Cut(string(item), "\t")
		if !ok || !(strings.HasPrefix(meta, "100644 ") || strings.HasPrefix(meta, "100755 ")) {
			continue
		}
		if !selected(path, opts.Paths) {
			continue
		}
		include, err := filter(path)
		if err != nil {
			return Report{}, err
		}
		if !include || files[path].digest != "" {
			continue
		}
		value, err := workingDigest(root, path, opts.autoGo(path))
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return Report{}, err
		}
		if value.digest != "" {
			files[path] = value
		}
	}
	opts.Snapshot = true
	return apply(s, files, opts)
}

// Read only ordinary files with no link in any relative component. Check
// the opened file's identity before reading even one byte.
func workingDigest(root, path string, auto bool) (fileObservation, error) {
	target := root
	parts := strings.Split(path, "/")
	var info os.FileInfo
	var err error
	for i, part := range parts {
		target = filepath.Join(target, part)
		info, err = os.Lstat(target)
		if err != nil {
			return fileObservation{}, err
		}
		if info.Mode()&os.ModeSymlink != 0 || i < len(parts)-1 && !info.IsDir() {
			return fileObservation{}, nil
		}
	}
	if !info.Mode().IsRegular() {
		return fileObservation{}, nil
	}
	f, err := openTracked(root, filepath.FromSlash(path))
	if err != nil {
		return fileObservation{}, err
	}
	defer f.Close()
	actual, err := f.Stat()
	if err != nil {
		return fileObservation{}, err
	}
	if !os.SameFile(info, actual) {
		return fileObservation{}, errors.New("repobridge: tracked file changed while opening")
	}
	h := sha256.New()
	if auto && actual.Size() <= maxGoBytes {
		// Bound the read even if the file grows after Stat. Hash any
		// oversized prefix and stream the remainder from the same handle.
		data, err := io.ReadAll(io.LimitReader(f, maxGoBytes+1))
		if err != nil {
			return fileObservation{}, err
		}
		if len(data) <= maxGoBytes {
			return observeFile(data, true), nil
		}
		h.Write(data)
	}
	if _, err := io.Copy(h, f); err != nil {
		return fileObservation{}, err
	}
	return fileObservation{digest: fmt.Sprintf("sha256:%x", h.Sum(nil)), unparsed: auto}, nil
}
