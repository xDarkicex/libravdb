//go:build !windows

package singlefile

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"os"
	"path/filepath"
	"reflect"
	"syscall"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func makeLegacyFeed(t *testing.T) (string, string) {
	t.Helper()
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	feedWrite(t, e, 2)
	path := e.path
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	copy(data[:8], legacyFileMagic)
	binary.LittleEndian.PutUint32(data[96:100], crc32.Checksum(data[:96], castagnoli))
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path, cursor
}

func TestFeedFencePreservesCursor(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	got := feedRead(t, e, cursor, 10)
	if len(got.Rows.Operations) != 2 {
		t.Fatalf("got %d changes, want 2", len(got.Rows.Operations))
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, path)
	again := feedRead(t, reopened, cursor, 10)
	if !reflect.DeepEqual(got, again) {
		t.Fatalf("cursor changed after reopen: got %+v, want %+v", again, got)
	}
}

func TestFeedFenceRejectsHardLink(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	alias := filepath.Join(filepath.Dir(path), "alias.db")
	if err := os.Link(path, alias); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("opened a legacy database with multiple hard links")
	}
}

func TestFeedFenceFailedPublicationLeavesOriginal(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	original := replaceDatabaseFile
	replaceDatabaseFile = func(string, string) error { return errors.New("injected publish failure") }
	_, err = New(path)
	replaceDatabaseFile = original
	if err == nil {
		t.Fatal("expected publication failure")
	}
	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(before, after) {
		t.Fatal("legacy file changed after failed publication")
	}
	e := coordinationEngine(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after retry, want 2", got)
	}
}

func TestFeedFenceDirectorySyncFailureReopens(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	syncDatabaseParent = func(string) error { return errors.New("injected directory sync failure") }
	_, err := New(path)
	if err == nil {
		t.Fatal("expected directory sync failure")
	}
	assertFeedFileUnlocked(t, path)
	if _, err := New(path); err == nil {
		t.Fatal("reopen acknowledged before the parent directory was synced")
	}
	syncDatabaseParent = original
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data[:8]) != fileMagic {
		t.Fatalf("got header %q after publication", data[:8])
	}
	e := coordinationEngine(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after reopen, want 2", got)
	}
}

func assertFeedFileUnlocked(t *testing.T, path string) {
	t.Helper()
	file, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		file.Close()
		t.Fatalf("failed open left replacement locked: %v", err)
	}
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_UN); err != nil {
		file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestFeedFenceRejectsSymlink(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	alias := filepath.Join(filepath.Dir(path), "symlink.db")
	if err := os.Symlink(path, alias); err != nil {
		t.Fatal(err)
	}
	if _, err := New(alias); err == nil {
		t.Fatal("opened database through symlink")
	}
}

func TestFeedCompactPreservesPrivateMode(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	if err := os.Chmod(path, 0600); err != nil {
		t.Fatal(err)
	}
	e := coordinationEngine(t, path)
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("compaction changed private mode to %04o", info.Mode().Perm())
	}
}

func TestFeedCompactDoesNotFollowSidecarSymlink(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	victim := filepath.Join(filepath.Dir(path), "unrelated")
	original := []byte("unrelated data")
	if err := os.WriteFile(victim, original, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(victim, path+".compact"); err != nil {
		t.Fatal(err)
	}
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	after, err := os.ReadFile(victim)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(after, original) {
		t.Fatal("compaction overwrote an unrelated symlink target")
	}
	info, err := os.Lstat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		t.Fatal("compaction installed a symlink at the database path")
	}
}

func TestFeedCompactSyncFailureDisablesWrites(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	syncDatabaseParent = func(string) error { return errors.New("injected directory sync failure") }
	err := e.Compact()
	syncDatabaseParent = original
	if err == nil {
		t.Fatal("expected compact directory sync failure")
	}
	if err := e.createCollection("after_failure", storage.CollectionConfig{Dimension: 1}); err == nil {
		t.Fatal("accepted write after failed compact directory sync")
	}
}

func TestFeedCompactSyncFailureFencesOtherOpenHandle(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	writer := coordinationEngine(t, path)
	other := coordinationEngine(t, path)
	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	syncDatabaseParent = func(string) error { return errors.New("injected directory sync failure") }
	if err := writer.Compact(); err == nil {
		t.Fatal("expected compaction directory sync failure")
	}
	if err := other.createCollection("other_writer", storage.CollectionConfig{Dimension: 1}); err == nil {
		t.Fatal("other handle wrote before syncing the replacement directory")
	}
	syncDatabaseParent = original
}

func TestFeedFailedOpenReleasesRecoveryAllocations(t *testing.T) {
	rd, err := newReverseDirectory(32)
	if err != nil {
		t.Fatal(err)
	}
	collection := &persistedCollection{Config: storage.CollectionConfig{Dimension: 1}}
	if err := collection.initVectorSFL(); err != nil {
		rd.close()
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	e := &Engine{cancel: cancel, reverseDir: rd, state: &persistedState{Collections: map[string]*persistedCollection{"rows": collection}}}
	e.releaseFailedOpen()
	assertFailedOpenReleased(t, e, rd, collection)
	if ctx.Err() == nil {
		t.Fatal("failed open did not cancel its context")
	}
}

func assertFailedOpenReleased(t *testing.T, e *Engine, rd *reverseDirectory, collection *persistedCollection) {
	t.Helper()
	if e.reverseDir != nil || rd.hash != nil || rd.pool != nil {
		t.Fatal("failed open retained reverse-directory allocations")
	}
	if collection.vectorSFLs != nil || collection.vectorSlots != nil || collection.vectorSlotSegments != nil {
		t.Fatal("failed open retained vector slabs")
	}
}
