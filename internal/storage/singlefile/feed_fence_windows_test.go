//go:build windows

package singlefile

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestFeedFenceWindowsLockExAllowsConcurrentReads(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lock.db")
	if err := os.WriteFile(path, []byte("LIBRAFDB-test-payload"), 0600); err != nil {
		t.Fatal(err)
	}
	first, err := openDatabaseFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = first.Close() })
	second, err := openDatabaseFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = second.Close() })

	if err := lockFileExclusive(first); err != nil {
		t.Fatalf("lockFileExclusive(first): %v", err)
	}
	t.Cleanup(func() { _ = unlockFileHandle(first) })

	if err := tryLockFileExclusive(second); err == nil {
		t.Fatal("expected second handle tryLockFileExclusive to fail while first holds lock")
	}
	buf := make([]byte, 8)
	if _, err := second.ReadAt(buf, 0); err != nil {
		t.Fatalf("ReadAt on unlocked data offset failed under sentinel lock: %v", err)
	}
	if string(buf) != "LIBRAFDB" {
		t.Fatalf("ReadAt = %q, want LIBRAFDB", string(buf))
	}
}

func TestFeedFenceWindowsNonShareDeleteHandleBlocksUpgradeSafely(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// os.OpenFile on Windows omits FILE_SHARE_DELETE, simulating a non-cooperating process.
	nonCoop, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		_ = nonCoop.Close()
		t.Fatal("expected upgrade to fail while non-FILE_SHARE_DELETE handle is open")
	}
	if err := nonCoop.Close(); err != nil {
		t.Fatal(err)
	}
	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(before, after) {
		t.Fatal("legacy file modified despite refused upgrade")
	}
	assertMarkerAbsent(t, path)

	upgraded := coordinationEngine(t, path)
	if got := len(feedRead(t, upgraded, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after non-cooperating handle closed, want 2", got)
	}
}

func TestFeedFenceWindowsRejectsAlternateDataStream(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	if err := os.WriteFile(path+":custom", []byte("extra"), 0600); err != nil {
		t.Skipf("alternate data streams unavailable on test filesystem: %v", err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("expected upgrade to refuse file with alternate data stream")
	}
	assertFileMagic(t, path, legacyFileMagic)
}
