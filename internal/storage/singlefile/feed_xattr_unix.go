//go:build darwin || linux

package singlefile

import (
	"bytes"
	"fmt"
	"os"
	"strings"

	"golang.org/x/sys/unix"
)

func verifyUpgradeExtendedAttributes(original, candidate *os.File) error {
	before, err := upgradeXattrs(original)
	if err != nil {
		return err
	}
	after, err := upgradeXattrs(candidate)
	if err != nil {
		return err
	}
	if len(before) != len(after) {
		return fmt.Errorf("database upgrade cannot preserve extended attributes")
	}
	for name, value := range before {
		other, ok := after[name]
		if !ok || !bytes.Equal(value, other) {
			return fmt.Errorf("database upgrade cannot preserve extended attribute %q", name)
		}
	}
	return nil
}

func upgradeXattrs(file *os.File) (map[string][]byte, error) {
	fd := int(file.Fd())
	size, err := unix.Flistxattr(fd, nil)
	if err != nil {
		return nil, fmt.Errorf("inspect database attributes: %w", err)
	}
	names := make([]byte, size)
	if size > 0 {
		size, err = unix.Flistxattr(fd, names)
		if err != nil {
			return nil, fmt.Errorf("list database attributes: %w", err)
		}
		names = names[:size]
	}
	attributes := make(map[string][]byte)
	for _, name := range strings.Split(strings.TrimRight(string(names), "\x00"), "\x00") {
		if name == "" {
			continue
		}
		value, err := upgradeXattrValue(fd, name)
		if err != nil {
			return nil, err
		}
		attributes[name] = value
	}
	return attributes, nil
}

func upgradeXattrValue(fd int, name string) ([]byte, error) {
	size, err := unix.Fgetxattr(fd, name, nil)
	if err != nil {
		return nil, fmt.Errorf("inspect database attribute %q: %w", name, err)
	}
	value := make([]byte, size)
	if size == 0 {
		return value, nil
	}
	size, err = unix.Fgetxattr(fd, name, value)
	if err != nil {
		return nil, fmt.Errorf("read database attribute %q: %w", name, err)
	}
	return value[:size], nil
}
