package singlefile

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// openExistingFenced upgrades legacy files on a separate inode while New holds
// the original inode's commit lock. Recovery is performed before publication.
func (e *Engine) openExistingFenced() error {
	header, err := e.readHeaderAllowLegacy()
	if err != nil {
		return err
	}
	if string(header.Magic[:]) == fileMagic {
		if err := e.openExisting(); err != nil {
			return err
		}
		if err := e.writesAvailable(); err != nil {
			return err
		}
		// A previous opener may have renamed this file and failed to sync the
		// directory. Do not acknowledge writes until that rename is durable.
		if err := syncDatabaseParent(e.path); err != nil {
			return fmt.Errorf("sync database directory on open: %w", err)
		}
		return nil
	}
	return e.upgradeLegacyFile(header)
}

func (e *Engine) upgradeLegacyFile(header *fileHeader) (result error) {
	original, originalPath := e.file, e.path
	info, err := inspectLegacyUpgradeSource(original)
	if err != nil {
		return err
	}
	candidate, err := os.CreateTemp(filepath.Dir(originalPath), ".libravdb-upgrade-*")
	if err != nil {
		return fmt.Errorf("create upgrade candidate: %w", err)
	}
	candidatePath := candidate.Name()
	e.file, e.path = candidate, candidatePath
	published := false
	defer func() {
		if !published {
			closeErr := e.file.Close()
			removeErr := os.Remove(candidatePath)
			if errors.Is(removeErr, os.ErrNotExist) {
				removeErr = nil
			}
			e.file, e.path = original, originalPath
			result = errors.Join(result, closeErr, removeErr)
		}
	}()
	if err := lockUpgradeCandidate(candidate); err != nil {
		return fmt.Errorf("lock upgrade candidate: %w", err)
	}
	if err := writeUpgradeCopy(original, candidate, info, header); err != nil {
		return err
	}
	if err := e.openExisting(); err != nil {
		return fmt.Errorf("recover upgrade candidate: %w", err)
	}
	if err := e.writesAvailable(); err != nil {
		return fmt.Errorf("recover upgrade candidate: %w", err)
	}
	published, err = e.publishUpgradeCandidate(original, originalPath, candidatePath)
	return err
}

func inspectLegacyUpgradeSource(original *os.File) (os.FileInfo, error) {
	info, err := original.Stat()
	if err != nil {
		return nil, fmt.Errorf("inspect legacy database: %w", err)
	}
	if err := requireSingleLink(info); err != nil {
		return nil, err
	}
	if err := requirePlainFileMetadata(original); err != nil {
		return nil, err
	}
	return info, nil
}

func createCompactionFile(original *os.File, path string) (_ *os.File, result error) {
	info, err := inspectLegacyUpgradeSource(original)
	if err != nil {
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

func (e *Engine) publishUpgradeCandidate(original *os.File, originalPath, candidatePath string) (bool, error) {
	if err := validateReplacementMetadata(original, e.file, originalPath); err != nil {
		return false, err
	}
	if err := e.file.Sync(); err != nil {
		return false, fmt.Errorf("sync upgrade candidate: %w", err)
	}
	if err := replaceDatabaseFile(candidatePath, originalPath); err != nil {
		return false, fmt.Errorf("publish upgrade candidate: %w", err)
	}
	e.path = originalPath
	if err := original.Close(); err != nil {
		return true, fmt.Errorf("close legacy database after upgrade: %w", err)
	}
	if err := syncDatabaseParent(originalPath); err != nil {
		return true, fmt.Errorf("sync upgrade directory: %w", err)
	}
	return true, nil
}

func validateReplacementMetadata(original, candidate *os.File, originalPath string) error {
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
	return verifyUpgradePath(original, originalPath)
}

func writeUpgradeCopy(original, candidate *os.File, info os.FileInfo, header *fileHeader) error {
	if err := candidate.Chmod(info.Mode().Perm()); err != nil {
		return fmt.Errorf("preserve database permissions: %w", err)
	}
	if err := verifyUpgradeOwnership(info, candidate); err != nil {
		return err
	}
	if err := requirePlainFileMetadata(candidate); err != nil {
		return err
	}
	if _, err := io.Copy(candidate, io.NewSectionReader(original, 0, info.Size())); err != nil {
		return fmt.Errorf("copy legacy database: %w", err)
	}
	copy(header.Magic[:], fileMagic)
	if err := writeFixedPage(candidate, 0, encodeHeader(header, make([]byte, pageSize))); err != nil {
		return fmt.Errorf("fence upgrade candidate: %w", err)
	}
	return nil
}

func verifyUpgradePath(original *os.File, path string) error {
	info, err := original.Stat()
	if err != nil {
		return fmt.Errorf("inspect legacy database before upgrade: %w", err)
	}
	if err := requireSingleLink(info); err != nil {
		return err
	}
	if err := requirePlainFileMetadata(original); err != nil {
		return err
	}
	current, err := os.Lstat(path)
	if err != nil {
		return fmt.Errorf("inspect database path before upgrade: %w", err)
	}
	if !os.SameFile(info, current) {
		return fmt.Errorf("database path changed during upgrade")
	}
	return nil
}
