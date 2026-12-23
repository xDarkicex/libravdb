package singlefile

import (
	"os"

	"golang.org/x/sys/unix"
)

func cloneForPack(src *os.File, path string) (*os.File, error) {
	dst, err := createCompactionFile(src, path)
	if err != nil {
		return nil, err
	}
	if err = unix.IoctlFileClone(int(dst.Fd()), int(src.Fd())); err != nil {
		dst.Close()
		os.Remove(dst.Name())
		return nil, err
	}
	return dst, nil
}
