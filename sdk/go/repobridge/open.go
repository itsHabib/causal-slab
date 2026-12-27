//go:build go1.24

package repobridge

import "os"

// Enforce containment even if a directory is swapped after Lstat.
func openTracked(root, path string) (*os.File, error) {
	return os.OpenInRoot(root, path)
}
