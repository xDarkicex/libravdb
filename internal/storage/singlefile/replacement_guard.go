package singlefile

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

func createCompactionFile(original *os.File, path string) (_ *os.File, result error) {
	info, err := original.Stat()
	if err != nil {
		return nil, fmt.Errorf("inspect database: %w", err)
	}
	if err := verifyReplacementSource(original, path); err != nil {
		return nil, err
	}
	candidate, err := os.CreateTemp(filepath.Dir(path), ".libravdb-compact-*")
	if err != nil {
		return nil, fmt.Errorf("create compact candidate: %w", err)
	}
	defer func() {
		if result != nil {
			result = errors.Join(result, candidate.Close(), os.Remove(candidate.Name()))
		}
	}()
	if err := candidate.Chmod(info.Mode().Perm()); err != nil {
		return nil, fmt.Errorf("preserve database permissions: %w", err)
	}
	if err := validateReplacementMetadata(original, candidate, path); err != nil {
		return nil, err
	}
	return candidate, nil
}

func validateReplacementMetadata(original, candidate *os.File, path string) error {
	info, err := original.Stat()
	if err != nil {
		return fmt.Errorf("inspect database before publication: %w", err)
	}
	if err := verifyUpgradeOwnership(info, candidate); err != nil {
		return err
	}
	if err := verifyUpgradeExtendedAttributes(original, candidate); err != nil {
		return err
	}
	if err := requirePlainFileMetadata(candidate); err != nil {
		return err
	}
	if err := verifyReplacementCandidatePath(candidate); err != nil {
		return err
	}
	return verifyReplacementSource(original, path)
}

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

func verifyReplacementSource(original *os.File, path string) error {
	info, err := original.Stat()
	if err != nil {
		return fmt.Errorf("inspect database before replacement: %w", err)
	}
	if err := requireSingleLink(info); err != nil {
		return err
	}
	if err := requirePlainFileMetadata(original); err != nil {
		return err
	}
	current, err := os.Lstat(path)
	if err != nil {
		return fmt.Errorf("inspect database path before replacement: %w", err)
	}
	if !os.SameFile(info, current) {
		return fmt.Errorf("database path changed during replacement")
	}
	return nil
}
