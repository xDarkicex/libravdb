//go:build linux

package singlefile

import "os"

// Linux POSIX ACLs are extended attributes and are rejected along with other
// metadata that an inode replacement would otherwise silently discard.
func requirePlainFileMetadata(file *os.File) error {
	return nil
}
