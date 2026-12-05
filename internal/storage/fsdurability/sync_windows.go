//go:build windows

package fsdurability

import (
	"errors"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/windows"
)

// ReplaceFile atomically replaces newPath with oldPath.
//
// On Windows 10 1809+ NTFS it uses SetFileInformationByHandle(FileRenameInfoEx)
// with POSIX semantics so cooperative handles opened with FILE_SHARE_DELETE can
// remain open and locked across replacement, then flushes the renamed file.
// When FileRenameInfoEx is unsupported by the filesystem or OS, it falls back
// to MoveFileEx with MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH.
func ReplaceFile(oldPath, newPath string) error {
	absNew, err := filepath.Abs(newPath)
	if err != nil {
		return err
	}
	fallback, err := replaceFilePOSIX(oldPath, absNew)
	if err == nil {
		return nil
	}
	if fallback {
		return moveFileWriteThrough(oldPath, absNew)
	}
	return err
}

func replaceFilePOSIX(oldPath, absNew string) (bool, error) {
	oldName, err := windows.UTF16PtrFromString(oldPath)
	if err != nil {
		return false, err
	}
	buf, err := encodeFileRenameInfoEx(
		absNew,
		fileRenameFlagReplaceIfExists|fileRenameFlagPOSIXSemantics,
		int(unsafe.Sizeof(uintptr(0))),
	)
	if err != nil {
		return false, err
	}
	h, err := windows.CreateFile(
		oldName,
		windows.DELETE|windows.FILE_WRITE_DATA,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE,
		nil,
		windows.OPEN_EXISTING,
		windows.FILE_FLAG_OPEN_REPARSE_POINT,
		0,
	)
	if err != nil {
		return false, err
	}
	renameErr := windows.SetFileInformationByHandle(
		h,
		windows.FileRenameInfoEx,
		&buf[0],
		uint32(len(buf)),
	)
	if renameErr != nil {
		closeErr := windows.CloseHandle(h)
		return isRenameExUnsupported(renameErr) && closeErr == nil, errors.Join(renameErr, closeErr)
	}
	flushErr := windows.FlushFileBuffers(h)
	closeErr := windows.CloseHandle(h)
	return false, errors.Join(flushErr, closeErr)
}

func moveFileWriteThrough(oldPath, newPath string) error {
	oldName, err := windows.UTF16PtrFromString(oldPath)
	if err != nil {
		return err
	}
	newName, err := windows.UTF16PtrFromString(newPath)
	if err != nil {
		return err
	}
	return windows.MoveFileEx(
		oldName,
		newName,
		windows.MOVEFILE_REPLACE_EXISTING|windows.MOVEFILE_WRITE_THROUGH,
	)
}

func isRenameExUnsupported(err error) bool {
	return errors.Is(err, windows.ERROR_INVALID_PARAMETER) ||
		errors.Is(err, windows.ERROR_NOT_SUPPORTED) ||
		errors.Is(err, windows.ERROR_INVALID_FUNCTION)
}

// SyncParent is covered by ReplaceFile's flush/write-through semantics for
// renames. File.Sync flushes newly created file contents; Windows does not
// expose a portable non-privileged directory fsync equivalent to POSIX.
func SyncParent(string) error { return nil }
