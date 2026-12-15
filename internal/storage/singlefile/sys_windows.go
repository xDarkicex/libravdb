//go:build windows

package singlefile

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"golang.org/x/sys/windows"
)

const (
	defaultCommitWindow    = 250 * time.Microsecond
	defaultMaxCommitWindow = 500 * time.Microsecond
	oNonBlock              = 0
	windowsShareAll        = windows.FILE_SHARE_READ | windows.FILE_SHARE_WRITE | windows.FILE_SHARE_DELETE

	// Lock a 1-byte sentinel at (1<<63)-2 so mandatory Windows byte-range locks
	// serialize committers across handles and processes without colliding with
	// concurrent reads or writes anywhere in real database offsets.
	windowsLockOffsetLow  uint32 = 0xFFFFFFFE
	windowsLockOffsetHigh uint32 = 0x7FFFFFFF

	windowsSecurityFlags = windows.OWNER_SECURITY_INFORMATION |
		windows.GROUP_SECURITY_INFORMATION |
		windows.DACL_SECURITY_INFORMATION
)

func windowsCommitLockOverlapped() *windows.Overlapped {
	return &windows.Overlapped{
		Offset:     windowsLockOffsetLow,
		OffsetHigh: windowsLockOffsetHigh,
	}
}

// Query the current path once. os.Stat followed by os.SameFile otherwise
// looks up attributes and then opens the path again to obtain its file ID.
func storeFileIdentity(file *os.File, path string) (int64, bool, error) {
	defer runtime.KeepAlive(file)
	var held, current windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(windows.Handle(file.Fd()), &held); err != nil {
		return 0, false, err
	}
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return 0, false, err
	}
	h, err := windows.CreateFile(name, 0, windowsShareAll, nil, windows.OPEN_EXISTING, windows.FILE_FLAG_OPEN_REPARSE_POINT, 0)
	if err != nil {
		return 0, false, &os.PathError{Op: "open", Path: path, Err: err}
	}
	err = windows.GetFileInformationByHandle(h, &current)
	if err := errors.Join(err, windows.CloseHandle(h)); err != nil {
		return 0, false, err
	}
	size := int64(held.FileSizeHigh)<<32 | int64(held.FileSizeLow)
	return size, held.VolumeSerialNumber == current.VolumeSerialNumber &&
		held.FileIndexHigh == current.FileIndexHigh && held.FileIndexLow == current.FileIndexLow, nil
}

func openDatabaseFile(path string, flag int, _ os.FileMode) (*os.File, error) {
	disposition := uint32(windows.OPEN_EXISTING)
	if flag&(os.O_CREATE|os.O_EXCL) == os.O_CREATE|os.O_EXCL {
		disposition = windows.CREATE_NEW
	} else if flag&os.O_CREATE != 0 {
		disposition = windows.OPEN_ALWAYS
	}
	return openWindowsRegularFile(path, windows.GENERIC_READ|windows.GENERIC_WRITE, disposition)
}

func openWindowsRegularFile(path string, access, disposition uint32) (*os.File, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	h, err := windows.CreateFile(
		name,
		access,
		windowsShareAll,
		nil,
		disposition,
		windows.FILE_ATTRIBUTE_NORMAL|windows.FILE_FLAG_OPEN_REPARSE_POINT,
		0,
	)
	if err != nil {
		return nil, &os.PathError{Op: "open", Path: path, Err: err}
	}
	var info windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(h, &info); err != nil {
		return nil, errors.Join(&os.PathError{Op: "stat", Path: path, Err: err}, windows.CloseHandle(h))
	}
	if info.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT != 0 {
		return nil, errors.Join(&os.PathError{Op: "open", Path: path, Err: fmt.Errorf("reparse point not allowed")}, windows.CloseHandle(h))
	}
	if info.FileAttributes&windows.FILE_ATTRIBUTE_DIRECTORY != 0 {
		return nil, errors.Join(&os.PathError{Op: "open", Path: path, Err: fmt.Errorf("is a directory")}, windows.CloseHandle(h))
	}
	return os.NewFile(uintptr(h), path), nil
}

func createTempDatabaseFile(dir, prefix string) (*os.File, error) {
	var raw [8]byte
	for range 64 {
		if _, err := rand.Read(raw[:]); err != nil {
			return nil, fmt.Errorf("generate temp database name: %w", err)
		}
		candidatePath := filepath.Join(dir, prefix+hex.EncodeToString(raw[:]))
		// Do not request DELETE on the candidate handle: it is promoted to
		// Engine.file, and holding DELETE access would reject standard readers
		// opened without FILE_SHARE_DELETE (ERROR_SHARING_VIOLATION).
		f, err := openWindowsRegularFile(
			candidatePath,
			windows.GENERIC_READ|windows.GENERIC_WRITE,
			windows.CREATE_NEW,
		)
		if err == nil {
			return f, nil
		}
		if !errors.Is(err, windows.ERROR_FILE_EXISTS) && !errors.Is(err, os.ErrExist) {
			return nil, err
		}
	}
	return nil, fmt.Errorf("create temp database file: too many name collisions")
}

func lockFileExclusive(file *os.File) error {
	defer runtime.KeepAlive(file)
	return windows.LockFileEx(
		windows.Handle(file.Fd()),
		windows.LOCKFILE_EXCLUSIVE_LOCK,
		0,
		1,
		0,
		windowsCommitLockOverlapped(),
	)
}

func tryLockFileExclusive(file *os.File) error {
	defer runtime.KeepAlive(file)
	return windows.LockFileEx(
		windows.Handle(file.Fd()),
		windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY,
		0,
		1,
		0,
		windowsCommitLockOverlapped(),
	)
}

func unlockFileHandle(file *os.File) error {
	defer runtime.KeepAlive(file)
	return windows.UnlockFileEx(
		windows.Handle(file.Fd()),
		0,
		1,
		0,
		windowsCommitLockOverlapped(),
	)
}

func requireSingleLink(file *os.File, _ os.FileInfo) error {
	defer runtime.KeepAlive(file)
	var info windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(windows.Handle(file.Fd()), &info); err != nil {
		return fmt.Errorf("inspect database link count: %w", err)
	}
	if info.NumberOfLinks != 1 {
		return fmt.Errorf("database upgrade requires exactly one hard link")
	}
	return nil
}

func verifyMarkerLinkCount(markerPath string, _ os.FileInfo) error {
	name, err := windows.UTF16PtrFromString(markerPath)
	if err != nil {
		return fmt.Errorf("inspect migration marker path: %w", err)
	}
	h, err := windows.CreateFile(
		name,
		windows.FILE_READ_ATTRIBUTES,
		windowsShareAll,
		nil,
		windows.OPEN_EXISTING,
		windows.FILE_FLAG_OPEN_REPARSE_POINT,
		0,
	)
	if err != nil {
		return fmt.Errorf("inspect migration marker link count: %w", err)
	}
	var info windows.ByHandleFileInformation
	statErr := windows.GetFileInformationByHandle(h, &info)
	closeErr := windows.CloseHandle(h)
	if err := errors.Join(statErr, closeErr); err != nil {
		return fmt.Errorf("inspect migration marker link count: %w", err)
	}
	if info.FileAttributes&(windows.FILE_ATTRIBUTE_REPARSE_POINT|windows.FILE_ATTRIBUTE_DIRECTORY) != 0 {
		return fmt.Errorf("migration marker is not a regular file")
	}
	if info.NumberOfLinks != 1 {
		return fmt.Errorf("migration marker must have a single hard link")
	}
	return nil
}

func lockUpgradeCandidate(file *os.File) error {
	return lockFileExclusive(file)
}

func verifyUpgradeOwnership(originalFile *os.File, original os.FileInfo, candidate *os.File) error {
	candInfo, err := candidate.Stat()
	if err != nil {
		return fmt.Errorf("inspect upgrade candidate: %w", err)
	}
	if original.Mode().Perm() != candInfo.Mode().Perm() {
		return fmt.Errorf("database upgrade cannot preserve file permissions")
	}
	origSD, err := readFileSecurityDescriptor(originalFile)
	if err != nil {
		return fmt.Errorf("inspect database security descriptor: %w", err)
	}
	candSD, err := readFileSecurityDescriptor(candidate)
	if err != nil {
		return fmt.Errorf("inspect upgrade candidate security descriptor: %w", err)
	}
	if origSD == "" || origSD != candSD {
		return fmt.Errorf("database upgrade cannot preserve ownership or ACL")
	}
	return nil
}

func readFileSecurityDescriptor(file *os.File) (string, error) {
	defer runtime.KeepAlive(file)
	sd, err := windows.GetSecurityInfo(
		windows.Handle(file.Fd()),
		windows.SE_FILE_OBJECT,
		windowsSecurityFlags,
	)
	if err != nil {
		return "", err
	}
	if !sd.IsValid() {
		return "", fmt.Errorf("invalid security descriptor")
	}
	return sd.String(), nil
}
