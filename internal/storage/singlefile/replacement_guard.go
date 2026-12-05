package singlefile

import (
	"fmt"
	"os"
)

func verifyReplacementCandidatePath(candidate *os.File) error {
	// The database directory must be trusted: a path check and a later rename
	// cannot prevent a concurrent writer to that directory from swapping names.
	opened, err := candidate.Stat()
	if err != nil {
		return fmt.Errorf("inspect open replacement candidate: %w", err)
	}
	current, err := os.Lstat(candidate.Name())
	if err != nil {
		return fmt.Errorf("inspect replacement candidate path: %w", err)
	}
	if !os.SameFile(opened, current) {
		return fmt.Errorf("replacement candidate path changed before publication")
	}
	return nil
}
