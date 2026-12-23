package singlefile

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestReplaceUnlocksMappedInode(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store")
	e := coordinationEngine(t, path)
	region := mapSnapshot(e.file, 0, 4096)
	if region == nil {
		t.Fatal("could not map original store")
	}
	defer runtime.KeepAlive(region)

	peer, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer peer.Close()
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	// A stale peer must acquire the old lock before it can detect the rename.
	if err := tryLockFileExclusive(peer); err != nil {
		t.Fatalf("peer cannot lock original inode after replacement: %v", err)
	}
}
