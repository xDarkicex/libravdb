//go:build windows

package singlefile

import (
	"fmt"
	"os"
	"runtime"

	"golang.org/x/sys/windows"
)

func requirePlainFileMetadata(file *os.File) error {
	defer runtime.KeepAlive(file)
	var info windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(windows.Handle(file.Fd()), &info); err != nil {
		return fmt.Errorf("inspect database file attributes: %w", err)
	}
	if !isPlainWindowsAttributes(info.FileAttributes) {
		return fmt.Errorf("database upgrade cannot preserve special Windows file attributes")
	}
	return nil
}
