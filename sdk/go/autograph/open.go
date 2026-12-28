//go:build go1.24

package autograph

import "os"

// Contain the read even if a directory is replaced mid-scan.
func openSource(root, rel string) (*os.File, error) { return os.OpenInRoot(root, rel) }
