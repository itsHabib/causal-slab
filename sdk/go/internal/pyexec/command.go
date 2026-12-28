// Package pyexec runs bundled standard-library adapters. Isolated mode
// excludes the current directory, user packages and environment overrides.
package pyexec

import (
	"errors"
	"os/exec"
)

func Command(code string, args ...string) (*exec.Cmd, error) {
	exe, err := exec.LookPath("python3")
	if err != nil {
		exe, err = exec.LookPath("python")
		if err != nil {
			return nil, errors.New("expected Python 3.10+ on PATH")
		}
	}
	return exec.Command(exe, append([]string{"-I", "-S", "-B", "-c", code}, args...)...), nil
}
