//go:build windows

package singlefile

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"

	"golang.org/x/sys/windows"
)

const maxStreamInfoBuffer = 1 << 20

func verifyUpgradeExtendedAttributes(original, candidate *os.File) error {
	before, err := listAlternateDataStreams(original)
	if err != nil {
		return err
	}
	after, err := listAlternateDataStreams(candidate)
	if err != nil {
		return err
	}
	if len(before) > 0 || len(after) > 0 {
		return fmt.Errorf("database upgrade cannot preserve alternate data streams")
	}
	return nil
}

func listAlternateDataStreams(file *os.File) ([]string, error) {
	defer runtime.KeepAlive(file)
	buf, err := queryStreamInfoBuffer(windows.Handle(file.Fd()))
	if err != nil {
		return nil, err
	}
	streams, err := parseWindowsStreamNames(buf)
	if err != nil {
		return nil, fmt.Errorf("parse database streams: %w", err)
	}
	slices.Sort(streams)
	return streams, nil
}

func queryStreamInfoBuffer(h windows.Handle) ([]byte, error) {
	size := 4096
	for size <= maxStreamInfoBuffer {
		buf := make([]byte, size)
		err := windows.GetFileInformationByHandleEx(
			h,
			windows.FileStreamInfo,
			&buf[0],
			uint32(len(buf)),
		)
		if err == nil {
			return buf, nil
		}
		if errors.Is(err, windows.ERROR_HANDLE_EOF) {
			return nil, nil
		}
		if !errors.Is(err, windows.ERROR_MORE_DATA) && !errors.Is(err, windows.ERROR_INSUFFICIENT_BUFFER) {
			return nil, fmt.Errorf("inspect database streams: %w", err)
		}
		size *= 2
	}
	return nil, fmt.Errorf("inspect database streams: buffer limit exceeded")
}
