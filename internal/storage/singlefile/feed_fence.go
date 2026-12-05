package singlefile

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
)

const (
	migrationMarkerMagic   = "LVDBMGR1"
	migrationMarkerVersion = uint32(1)
	migrationMarkerSize    = 24 // 8 magic + 4 version + 8 fileID + 4 crc32c
)

var removeMigrationMarkerFile = os.Remove

func migrationMarkerPath(dbPath string) string {
	return dbPath + ".upgrade.pending"
}

func encodeMigrationMarker(fileID uint64) [migrationMarkerSize]byte {
	var buf [migrationMarkerSize]byte
	copy(buf[0:8], migrationMarkerMagic)
	binary.LittleEndian.PutUint32(buf[8:12], migrationMarkerVersion)
	binary.LittleEndian.PutUint64(buf[12:20], fileID)
	binary.LittleEndian.PutUint32(buf[20:24], crc32.Checksum(buf[:20], castagnoli))
	return buf
}

func validateMigrationMarkerPayload(data []byte, expectedFileID uint64) error {
	if len(data) != migrationMarkerSize {
		return fmt.Errorf("migration marker has unexpected size %d", len(data))
	}
	if string(data[0:8]) != migrationMarkerMagic {
		return fmt.Errorf("migration marker has invalid magic")
	}
	if version := binary.LittleEndian.Uint32(data[8:12]); version != migrationMarkerVersion {
		return fmt.Errorf("migration marker has unsupported version %d", version)
	}
	if got := binary.LittleEndian.Uint32(data[20:24]); got != crc32.Checksum(data[:20], castagnoli) {
		return fmt.Errorf("migration marker has invalid checksum")
	}
	if got := binary.LittleEndian.Uint64(data[12:20]); got != expectedFileID {
		return fmt.Errorf("migration marker belongs to a different database")
	}
	return nil
}

// openExistingFenced upgrades legacy files on a separate inode while New holds
// the original inode's commit lock. Recovery is performed before publication.
func (e *Engine) openExistingFenced() error {
	header, err := e.readHeaderAllowLegacy()
	if err != nil {
		return err
	}
	if string(header.Magic[:]) == fileMagic {
		if err := e.openExistingWithHeader(header); err != nil {
			return err
		}
		if err := e.writesAvailable(); err != nil {
			return err
		}
		return recoverPendingMigration(e.path, e.fileID)
	}
	return e.upgradeLegacyFile(header)
}

func (e *Engine) upgradeLegacyFile(header *fileHeader) (result error) {
	original, originalPath := e.file, e.path
	fileID := header.FileID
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
	published, err = e.publishUpgradeCandidate(original, originalPath, candidatePath, fileID)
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

func (e *Engine) publishUpgradeCandidate(original *os.File, originalPath, candidatePath string, fileID uint64) (bool, error) {
	if err := validateReplacementMetadata(original, e.file, originalPath); err != nil {
		return false, err
	}
	if err := e.file.Sync(); err != nil {
		return false, fmt.Errorf("sync upgrade candidate: %w", err)
	}
	if err := armMigrationMarker(originalPath, fileID); err != nil {
		return false, err
	}
	if err := replaceDatabaseFile(candidatePath, originalPath); err != nil {
		cleanupErr := cleanupUnpublishedMigrationMarker(original, originalPath, fileID)
		return false, errors.Join(fmt.Errorf("publish upgrade candidate: %w", err), cleanupErr)
	}
	e.path = originalPath
	if err := original.Close(); err != nil {
		return true, fmt.Errorf("close legacy database after upgrade: %w", err)
	}
	if err := syncDatabaseParent(originalPath); err != nil {
		return true, fmt.Errorf("sync upgrade directory: %w", err)
	}
	if err := removeValidatedMigrationMarker(migrationMarkerPath(originalPath), fileID); err != nil {
		return true, err
	}
	return true, nil
}

func armMigrationMarker(dbPath string, fileID uint64) error {
	markerPath := migrationMarkerPath(dbPath)
	marker, err := openDatabaseFile(markerPath, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0600)
	if errors.Is(err, os.ErrExist) {
		return reuseValidatedMigrationMarker(markerPath, fileID)
	}
	if err != nil {
		return fmt.Errorf("create migration marker: %w", err)
	}
	return finalizeCreatedMigrationMarker(marker, markerPath, fileID)
}

func finalizeCreatedMigrationMarker(marker *os.File, markerPath string, fileID uint64) error {
	info, err := verifyMigrationMarkerOpen(marker, markerPath)
	if err != nil {
		return errors.Join(err, marker.Close())
	}
	payload := encodeMigrationMarker(fileID)
	_, writeErr := marker.Write(payload[:])
	var syncErr error
	if writeErr == nil {
		syncErr = marker.Sync()
	}
	closeErr := marker.Close()
	if err := errors.Join(writeErr, syncErr, closeErr); err != nil {
		return errors.Join(fmt.Errorf("sync migration marker: %w", err), removeMarkerIfSameFile(markerPath, info))
	}
	if err := syncDatabaseParent(markerPath); err != nil {
		return errors.Join(fmt.Errorf("sync migration marker directory: %w", err), removeMarkerIfSameFile(markerPath, info))
	}
	return nil
}

func reuseValidatedMigrationMarker(markerPath string, fileID uint64) error {
	if _, err := openValidatedMigrationMarker(markerPath, fileID, true); err != nil {
		return fmt.Errorf("existing migration marker is invalid: %w", err)
	}
	if err := syncDatabaseParent(markerPath); err != nil {
		return fmt.Errorf("sync migration marker directory: %w", err)
	}
	return nil
}

func precheckMigrationMarkerPath(markerPath string) (os.FileInfo, error) {
	info, err := os.Lstat(markerPath)
	if err != nil {
		return nil, fmt.Errorf("inspect migration marker: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("migration marker is not a regular file")
	}
	if err := verifyMarkerLinkCount(markerPath, info); err != nil {
		return nil, err
	}
	return info, nil
}

func openValidatedMigrationMarker(markerPath string, fileID uint64, syncFile bool) (os.FileInfo, error) {
	if _, err := precheckMigrationMarkerPath(markerPath); err != nil {
		return nil, err
	}
	marker, err := openDatabaseFile(markerPath, os.O_RDONLY|oNonBlock, 0)
	if err != nil {
		return nil, fmt.Errorf("open migration marker: %w", err)
	}
	info, err := verifyMigrationMarkerOpen(marker, markerPath)
	if err != nil {
		return nil, errors.Join(err, marker.Close())
	}
	data, readErr := readMigrationMarkerBytes(marker)
	if readErr != nil {
		return nil, errors.Join(readErr, marker.Close())
	}
	if err := validateMigrationMarkerPayload(data, fileID); err != nil {
		return nil, errors.Join(err, marker.Close())
	}
	var syncErr error
	if syncFile {
		syncErr = marker.Sync()
	}
	if err := errors.Join(syncErr, marker.Close()); err != nil {
		return nil, fmt.Errorf("sync migration marker: %w", err)
	}
	return info, nil
}

func readMigrationMarkerBytes(marker *os.File) ([]byte, error) {
	var buf [migrationMarkerSize + 1]byte
	n, err := io.ReadFull(marker, buf[:])
	if err != nil && !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrUnexpectedEOF) {
		return nil, fmt.Errorf("read migration marker: %w", err)
	}
	return buf[:n], nil
}

func verifyMigrationMarkerOpen(marker *os.File, markerPath string) (os.FileInfo, error) {
	info, err := marker.Stat()
	if err != nil {
		return nil, fmt.Errorf("inspect migration marker: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("migration marker is not a regular file")
	}
	if err := verifyMarkerLinkCount(markerPath, info); err != nil {
		return nil, err
	}
	pathInfo, err := os.Lstat(markerPath)
	if err != nil {
		return nil, fmt.Errorf("inspect migration marker path: %w", err)
	}
	if !os.SameFile(info, pathInfo) {
		return nil, fmt.Errorf("migration marker path changed during upgrade")
	}
	return info, nil
}

func recoverPendingMigration(dbPath string, fileID uint64) error {
	markerPath := migrationMarkerPath(dbPath)
	if _, err := os.Lstat(markerPath); errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		return fmt.Errorf("inspect migration marker: %w", err)
	}
	info, err := openValidatedMigrationMarker(markerPath, fileID, false)
	if err != nil {
		return err
	}
	if err := syncDatabaseParent(dbPath); err != nil {
		return fmt.Errorf("sync database directory on open: %w", err)
	}
	return removeMarkerIfSameFile(markerPath, info)
}

func removeValidatedMigrationMarker(markerPath string, fileID uint64) error {
	if _, err := os.Lstat(markerPath); errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		return fmt.Errorf("inspect migration marker before removal: %w", err)
	}
	info, err := openValidatedMigrationMarker(markerPath, fileID, false)
	if err != nil {
		return err
	}
	return removeMarkerIfSameFile(markerPath, info)
}

func removeMarkerIfSameFile(markerPath string, expected os.FileInfo) error {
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
	if !os.SameFile(expected, info) {
		return fmt.Errorf("migration marker changed before removal")
	}
	if err := removeMigrationMarkerFile(markerPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove migration marker: %w", err)
	}
	return nil
}

func cleanupUnpublishedMigrationMarker(original *os.File, originalPath string, fileID uint64) error {
	origInfo, err := original.Stat()
	if err != nil {
		return nil
	}
	curInfo, err := os.Lstat(originalPath)
	if err != nil || !os.SameFile(origInfo, curInfo) {
		return nil
	}
	return removeValidatedMigrationMarker(migrationMarkerPath(originalPath), fileID)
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
	if err := verifyReplacementCandidatePath(candidate); err != nil {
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
