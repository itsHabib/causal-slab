//go:build !go1.24

package repobridge

import (
	"os"
	"path/filepath"
)

// Go 1.22–1.23 rely on the link and file identity checks in workingDigest.
func openTracked(root, path string) (*os.File, error) {
	return os.Open(filepath.Join(root, path))
}
