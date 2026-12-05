package singlefile

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

var removeMigrationMarkerFile = os.Remove

func migrationMarkerPath(dbPath string) string {
	return dbPath + ".upgrade.pending"
}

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
		return recoverPendingMigration(e.path)
	}
	return e.upgradeLegacyFile(header)
}

func (e *Engine) upgradeLegacyFile(header *fileHeader) (result error) {
	original, originalPath := e.file, e.path
	info, err := inspectLegacyUpgradeSource(original)
	if err != nil {
		return err
	}
	candidate, err := createTempDatabaseFile(filepath.Dir(originalPath), ".libravdb-upgrade-")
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
	if err := requireSingleLink(original, info); err != nil {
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
	candidate, err := createTempDatabaseFile(filepath.Dir(path), ".libravdb-compact-")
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
	if err := armMigrationMarker(originalPath); err != nil {
		return false, err
	}
	if err := replaceDatabaseFile(candidatePath, originalPath); err != nil {
		cleanupErr := cleanupUnpublishedMigrationMarker(original, originalPath)
		return false, errors.Join(fmt.Errorf("publish upgrade candidate: %w", err), cleanupErr)
	}
	e.path = originalPath
	if err := original.Close(); err != nil {
		return true, fmt.Errorf("close legacy database after upgrade: %w", err)
	}
	if err := syncDatabaseParent(originalPath); err != nil {
		return true, fmt.Errorf("sync upgrade directory: %w", err)
	}
	if err := removeMigrationMarker(migrationMarkerPath(originalPath)); err != nil {
		return true, err
	}
	return true, nil
}

func armMigrationMarker(dbPath string) error {
	markerPath := migrationMarkerPath(dbPath)
	marker, err := openDatabaseFile(markerPath, os.O_RDWR|os.O_CREATE, 0600)
	if err != nil {
		return fmt.Errorf("create migration marker: %w", err)
	}
	if err := verifyMigrationMarkerOpen(marker, markerPath); err != nil {
		return errors.Join(err, marker.Close())
	}
	syncErr := marker.Sync()
	closeErr := marker.Close()
	if err := errors.Join(syncErr, closeErr); err != nil {
		return errors.Join(fmt.Errorf("sync migration marker: %w", err), removeMigrationMarker(markerPath))
	}
	if err := syncDatabaseParent(markerPath); err != nil {
		return errors.Join(fmt.Errorf("sync migration marker directory: %w", err), removeMigrationMarker(markerPath))
	}
	return nil
}

func verifyMigrationMarkerOpen(marker *os.File, markerPath string) error {
	info, err := marker.Stat()
	if err != nil {
		return fmt.Errorf("inspect migration marker: %w", err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("migration marker is not a regular file")
	}
	if err := verifyMarkerLinkCount(markerPath, info); err != nil {
		return err
	}
	pathInfo, err := os.Lstat(markerPath)
	if err != nil {
		return fmt.Errorf("inspect migration marker path: %w", err)
	}
	if !os.SameFile(info, pathInfo) {
		return fmt.Errorf("migration marker path changed during upgrade")
	}
	return nil
}

func recoverPendingMigration(dbPath string) error {
	markerPath := migrationMarkerPath(dbPath)
	info, err := os.Lstat(markerPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect migration marker: %w", err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("migration marker is not a regular file")
	}
	if err := verifyMarkerLinkCount(markerPath, info); err != nil {
		return err
	}
	if err := syncDatabaseParent(dbPath); err != nil {
		return fmt.Errorf("sync database directory on open: %w", err)
	}
	return removeMigrationMarker(markerPath)
}

func removeMigrationMarker(markerPath string) error {
	info, err := os.Lstat(markerPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect migration marker before removal: %w", err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("migration marker is not a regular file")
	}
	if err := verifyMarkerLinkCount(markerPath, info); err != nil {
		return err
	}
	if err := removeMigrationMarkerFile(markerPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove migration marker: %w", err)
	}
	return nil
}

func cleanupUnpublishedMigrationMarker(original *os.File, originalPath string) error {
	origInfo, err := original.Stat()
	if err != nil {
		return nil
	}
	curInfo, err := os.Lstat(originalPath)
	if err != nil || !os.SameFile(origInfo, curInfo) {
		return nil
	}
	return removeMigrationMarker(migrationMarkerPath(originalPath))
}

func validateReplacementMetadata(original, candidate *os.File, originalPath string) error {
	info, err := original.Stat()
	if err != nil {
		return fmt.Errorf("inspect database before publication: %w", err)
	}
	if err := verifyUpgradeOwnership(original, info, candidate); err != nil {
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
	if err := verifyUpgradeOwnership(original, info, candidate); err != nil {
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
	if err := requireSingleLink(original, info); err != nil {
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
