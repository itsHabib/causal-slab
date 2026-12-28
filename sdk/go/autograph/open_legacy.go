//go:build !go1.24

package autograph

import (
	"os"
	"path/filepath"
)

// Go 1.22–1.23 use the walk and file identity checks in readSource.
func openSource(root, rel string) (*os.File, error) {
	return os.Open(filepath.Join(root, rel))
}
