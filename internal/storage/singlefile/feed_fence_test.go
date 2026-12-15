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
	"runtime"
	"sync/atomic"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func readTestFileID(t *testing.T, path string) uint64 {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) < 24 {
		t.Fatalf("database header too short: %d bytes", len(data))
	}
	return binary.LittleEndian.Uint64(data[16:24])
}

func writeValidTestMarker(t *testing.T, dbPath string, fileID uint64) {
	t.Helper()
	payload := encodeMigrationMarker(fileID)
	if err := os.WriteFile(migrationMarkerPath(dbPath), payload[:], 0600); err != nil {
		t.Fatal(err)
	}
}

func makeLegacyFeed(t *testing.T) (string, string) {
	t.Helper()
	return makeFeedWithMagic(t, legacyFileMagic)
}

func makeFeedWithMagic(t *testing.T, magic string) (string, string) {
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
	copy(data[:8], magic)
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
	t.Cleanup(func() { replaceDatabaseFile = original })
	replaceDatabaseFile = func(string, string) error { return errors.New("injected publish failure") }
	_, err = New(path)
	replaceDatabaseFile = original
	if err == nil {
		t.Fatal("expected publication failure")
	}
	assertMarkerAbsent(t, path)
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
	var calls int
	syncDatabaseParent = func(target string) error {
		calls++
		if calls == 1 {
			return original(target)
		}
		return errors.New("injected post-rename directory sync failure")
	}
	if _, err := New(path); err == nil {
		t.Fatal("expected post-rename directory sync failure")
	}
	assertFeedFileUnlocked(t, path)
	assertMarkerExists(t, path)
	if _, err := New(path); err == nil {
		t.Fatal("reopen acknowledged before the parent directory was synced")
	}
	assertMarkerExists(t, path)
	syncDatabaseParent = original
	assertFileMagic(t, path, fileMagic)
	e := coordinationEngine(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after reopen, want 2", got)
	}
	assertMarkerAbsent(t, path)
}

func TestFeedFenceOrdinaryOpenSkipsParentSync(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	assertMarkerAbsent(t, path)

	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	var syncCalls int
	syncDatabaseParent = func(target string) error {
		syncCalls++
		return original(target)
	}
	reopened := coordinationEngine(t, path)
	if syncCalls != 0 {
		t.Fatalf("ordinary reopen called syncDatabaseParent %d times, want 0", syncCalls)
	}
	if got := len(feedRead(t, reopened, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes on ordinary reopen, want 2", got)
	}
}

func TestFeedFencePreRenameMarkerSyncFailureLeavesLegacy(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	syncDatabaseParent = func(string) error { return errors.New("injected pre-rename marker sync failure") }
	if _, err := New(path); err == nil {
		t.Fatal("expected pre-rename marker sync failure")
	}
	syncDatabaseParent = original
	assertFeedFileUnlocked(t, path)
	assertMarkerAbsent(t, path)
	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(before, after) {
		t.Fatal("legacy file changed after pre-rename marker sync failure")
	}
	e := coordinationEngine(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after retry, want 2", got)
	}
}

func TestFeedFenceCrashBeforeRenameStaleMarkerRetry(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	writeValidTestMarker(t, path, readTestFileID(t, path))
	e := coordinationEngine(t, path)
	assertMarkerAbsent(t, path)
	assertFileMagic(t, path, fileMagic)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after valid-marker upgrade retry, want 2", got)
	}
}

func TestFeedFenceStaleMarkerOnUpgradedDBRecoversOnce(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	writeValidTestMarker(t, path, readTestFileID(t, path))
	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	var syncCalls int
	syncDatabaseParent = func(target string) error {
		syncCalls++
		return original(target)
	}
	first := coordinationEngine(t, path)
	if syncCalls != 1 {
		t.Fatalf("recovery open called syncDatabaseParent %d times, want 1", syncCalls)
	}
	assertMarkerAbsent(t, path)
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	second := coordinationEngine(t, path)
	if syncCalls != 1 {
		t.Fatalf("subsequent ordinary open called syncDatabaseParent (total %d), want 1", syncCalls)
	}
	if got := len(feedRead(t, second, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after recovery, want 2", got)
	}
}

func TestFeedFenceUnremovableMarkerFailsClosed(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	originalRemove := removeMigrationMarkerFile
	t.Cleanup(func() { removeMigrationMarkerFile = originalRemove })
	removeMigrationMarkerFile = func(string) error { return errors.New("injected marker remove failure") }
	if _, err := New(path); err == nil {
		t.Fatal("expected failure when migration marker cannot be removed")
	}
	assertFeedFileUnlocked(t, path)
	assertMarkerExists(t, path)
	if _, err := New(path); err == nil {
		t.Fatal("reopen succeeded despite unremovable migration marker")
	}
	removeMigrationMarkerFile = originalRemove
	e := coordinationEngine(t, path)
	assertMarkerAbsent(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after marker removal recovery, want 2", got)
	}
}

func TestFeedFenceAmbiguousRenameFailurePreservesMarker(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	originalReplace := replaceDatabaseFile
	originalSync := syncDatabaseParent
	t.Cleanup(func() {
		replaceDatabaseFile = originalReplace
		syncDatabaseParent = originalSync
	})
	replaceDatabaseFile = func(oldPath, newPath string) error {
		if err := originalReplace(oldPath, newPath); err != nil {
			return err
		}
		return errors.New("injected ambiguous post-rename error")
	}
	if _, err := New(path); err == nil {
		t.Fatal("expected ambiguous rename failure")
	}
	replaceDatabaseFile = originalReplace
	assertMarkerExists(t, path)
	assertFileMagic(t, path, fileMagic)

	syncDatabaseParent = func(string) error { return errors.New("sync still failing") }
	if _, err := New(path); err == nil {
		t.Fatal("reopen succeeded while directory sync still failed after ambiguous rename")
	}
	syncDatabaseParent = originalSync
	e := coordinationEngine(t, path)
	assertMarkerAbsent(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after recovery, want 2", got)
	}
}

func TestFeedFenceRejectsUnsafeMarkerPaths(t *testing.T) {
	t.Run("symlink_on_upgrade", testRejectsSymlinkMarkerOnUpgrade)
	t.Run("symlink_on_upgraded_open", testRejectsSymlinkMarkerOnUpgradedOpen)
	t.Run("directory_marker", testRejectsDirectoryMarker)
	t.Run("hardlink_marker", testRejectsHardLinkMarker)
}

func testRejectsSymlinkMarkerOnUpgrade(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	victim := filepath.Join(filepath.Dir(path), "victim")
	if err := os.WriteFile(victim, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	createTestSymlink(t, victim, migrationMarkerPath(path))
	if _, err := New(path); err == nil {
		t.Fatal("upgrade accepted symlink at migration marker path")
	}
	assertFileBytes(t, victim, []byte("keep"))
}

func testRejectsSymlinkMarkerOnUpgradedOpen(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	victim := filepath.Join(filepath.Dir(path), "victim")
	if err := os.WriteFile(victim, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	createTestSymlink(t, victim, migrationMarkerPath(path))
	if _, err := New(path); err == nil {
		t.Fatal("open accepted symlink at migration marker path")
	}
	assertFileBytes(t, victim, []byte("keep"))
}

func testRejectsDirectoryMarker(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	if err := os.Mkdir(migrationMarkerPath(path), 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("upgrade accepted directory at migration marker path")
	}
}

func testRejectsHardLinkMarker(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	alias := filepath.Join(filepath.Dir(path), "hardlink-target")
	if err := os.WriteFile(alias, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(alias, migrationMarkerPath(path)); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("upgrade accepted hard-linked migration marker")
	}
	assertFileBytes(t, alias, []byte("keep"))
}

func TestFeedFenceConcurrentOpenersSerializeAcrossSyncFailure(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	originalSync := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = originalSync })

	inPostSync := make(chan struct{})
	releasePostSync := make(chan struct{})
	var calls atomic.Int32
	syncDatabaseParent = func(target string) error {
		n := calls.Add(1)
		if n == 1 {
			return originalSync(target)
		}
		if n == 2 {
			close(inPostSync)
			<-releasePostSync
		}
		return errors.New("injected persistent directory sync failure")
	}

	firstErr := make(chan error, 1)
	go func() {
		_, err := New(path)
		firstErr <- err
	}()
	<-inPostSync

	secondErr := make(chan error, 1)
	go func() {
		_, err := New(path)
		secondErr <- err
	}()
	close(releasePostSync)

	if err := <-firstErr; err == nil {
		t.Fatal("first opener succeeded despite failed post-rename directory sync")
	}
	if err := <-secondErr; err == nil {
		t.Fatal("concurrent second opener acknowledged open before directory sync succeeded")
	}
	if got := calls.Load(); got != 3 {
		t.Fatalf("got %d syncDatabaseParent calls across upgrade+concurrent reopen, want 3", got)
	}
	syncDatabaseParent = originalSync
	e := coordinationEngine(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after concurrent recovery, want 2", got)
	}
}

func TestFeedFenceCursorSurvivesUpgradeCheckpointAndCompact(t *testing.T) {
	path, cursor := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	feedWrite(t, e, 1)
	e.mu.Lock()
	err := e.checkpointLocked()
	e.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}

	originalSync := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = originalSync })
	var syncCalls int
	syncDatabaseParent = func(target string) error {
		syncCalls++
		return originalSync(target)
	}
	reopened := coordinationEngine(t, path)
	if syncCalls != 0 {
		t.Fatalf("ordinary reopen after compact called syncDatabaseParent %d times, want 0", syncCalls)
	}
	got := feedRead(t, reopened, cursor, 10)
	if len(got.Rows.Operations) != 3 {
		t.Fatalf("got %d changes across upgrade+checkpoint+compact+reopen, want 3", len(got.Rows.Operations))
	}
}

func TestFeedFenceCooperativeLegacyHandleRevalidatesInodeAndMagic(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	legacyFile, err := openDatabaseFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = legacyFile.Close() })
	legacyInfo, err := legacyFile.Stat()
	if err != nil {
		t.Fatal(err)
	}

	_ = coordinationEngine(t, path)

	currentInfo, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if os.SameFile(legacyInfo, currentInfo) {
		t.Fatal("upgrade reused legacy inode instead of publishing a separate inode")
	}
	var legacyMagic [8]byte
	if _, err := legacyFile.ReadAt(legacyMagic[:], 0); err != nil {
		t.Fatal(err)
	}
	if string(legacyMagic[:]) != legacyFileMagic {
		t.Fatalf("legacy inode magic = %q, want %q", string(legacyMagic[:]), legacyFileMagic)
	}
	assertFileMagic(t, path, fileMagic)
}

func assertMarkerExists(t *testing.T, dbPath string) {
	t.Helper()
	if _, err := os.Lstat(migrationMarkerPath(dbPath)); err != nil {
		t.Fatalf("expected migration marker to exist: %v", err)
	}
}

func assertMarkerAbsent(t *testing.T, dbPath string) {
	t.Helper()
	if _, err := os.Lstat(migrationMarkerPath(dbPath)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected migration marker to be removed, got err=%v", err)
	}
}

func assertFileMagic(t *testing.T, path, want string) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) < 8 || string(data[:8]) != want {
		t.Fatalf("got header magic %q, want %q", data[:min(8, len(data))], want)
	}
}

func assertFileBytes(t *testing.T, path string, want []byte) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("file %s modified: got %q, want %q", path, got, want)
	}
}

func assertFeedFileUnlocked(t *testing.T, path string) {
	t.Helper()
	file, err := openDatabaseFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := tryLockFileExclusive(file); err != nil {
		file.Close()
		t.Fatalf("failed open left replacement locked: %v", err)
	}
	if err := unlockFileHandle(file); err != nil {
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
	createTestSymlink(t, path, alias)
	if _, err := New(alias); err == nil {
		t.Fatal("opened database through symlink")
	}
}

func createTestSymlink(t *testing.T, target, linkPath string) {
	t.Helper()
	if err := os.Symlink(target, linkPath); err != nil {
		if runtime.GOOS == "windows" {
			t.Skipf("symlink creation unavailable on Windows without elevation: %v", err)
		}
		t.Fatal(err)
	}
}

func TestFeedCompactPreservesPrivateMode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX 0600 mode bits do not apply on Windows")
	}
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
	createTestSymlink(t, victim, path+".compact")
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

func TestFeedFencePreservesPreexistingMarkerFiles(t *testing.T) {
	cases := []struct {
		name      string
		upgraded  bool
		makeBytes func(fileID uint64) []byte
	}{
		{
			name:      "unrelated_file_on_upgrade",
			upgraded:  false,
			makeBytes: func(uint64) []byte { return []byte("user data") },
		},
		{
			name:      "unrelated_file_on_upgraded_open",
			upgraded:  true,
			makeBytes: func(uint64) []byte { return []byte("user data") },
		},
		{
			name:      "empty_partial_marker_on_upgrade",
			upgraded:  false,
			makeBytes: func(uint64) []byte { return nil },
		},
		{
			name:      "truncated_marker_on_upgraded_open",
			upgraded:  true,
			makeBytes: func(id uint64) []byte { b := encodeMigrationMarker(id); return b[:10] },
		},
		{
			name:      "foreign_fileid_marker_on_upgrade",
			upgraded:  false,
			makeBytes: func(id uint64) []byte { b := encodeMigrationMarker(id ^ 1); return b[:] },
		},
		{
			name:      "foreign_fileid_marker_on_upgraded_open",
			upgraded:  true,
			makeBytes: func(id uint64) []byte { b := encodeMigrationMarker(id ^ 1); return b[:] },
		},
		{
			name:     "corrupt_checksum_marker_on_upgraded_open",
			upgraded: true,
			makeBytes: func(id uint64) []byte {
				b := encodeMigrationMarker(id)
				b[migrationMarkerSize-1] ^= 0xff
				return b[:]
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assertPreexistingMarkerFailClosed(t, tc.upgraded, tc.makeBytes)
		})
	}
}

func assertPreexistingMarkerFailClosed(t *testing.T, upgraded bool, makeBytes func(uint64) []byte) {
	t.Helper()
	path, cursor := makeLegacyFeed(t)
	if upgraded {
		e := coordinationEngine(t, path)
		if err := e.Close(); err != nil {
			t.Fatal(err)
		}
	}
	want := makeBytes(readTestFileID(t, path))
	marker := migrationMarkerPath(path)
	if err := os.WriteFile(marker, want, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatalf("open succeeded despite invalid preexisting marker %s", marker)
	}
	assertFileBytes(t, marker, want)
	if !upgraded {
		assertFileMagic(t, path, legacyFileMagic)
	}
	if err := os.Remove(marker); err != nil {
		t.Fatal(err)
	}
	e := coordinationEngine(t, path)
	if got := len(feedRead(t, e, cursor, 10).Rows.Operations); got != 2 {
		t.Fatalf("got %d changes after moving unrelated file aside, want 2", got)
	}
}

func setupReplacementFixture(t *testing.T) (*Engine, *Engine, *persistedCollection) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "db")
	writer := coordinationEngine(t, path)
	if err := writer.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		t.Fatal(err)
	}
	col, err := writer.GetCollection("rows")
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Insert(context.Background(), &index.VectorEntry{ID: "a", Vector: []float32{1}}); err != nil {
		t.Fatal(err)
	}
	other := coordinationEngine(t, path)
	old := other.state.Collections["rows"]
	if len(old.vectorSFLs) == 0 {
		t.Fatal("fixture has no vector slab")
	}
	return writer, other, old
}

func TestFeedReplacementSyncFailureKeepsOldStateAndStopsRepeatedReload(t *testing.T) {
	writer, other, old := setupReplacementFixture(t)
	original := syncDatabaseParent
	t.Cleanup(func() { syncDatabaseParent = original })
	syncDatabaseParent = func(string) error { return errors.New("injected") }
	if err := writer.Compact(); err == nil {
		t.Fatal("expected compaction failure")
	}
	if err := other.createCollection("first", storage.CollectionConfig{Dimension: 1}); err == nil {
		t.Fatal("expected replacement reload failure")
	}
	if other.state.Collections["rows"] != old {
		t.Fatal("failed directory sync replaced engine state before durability")
	}
	if err := other.createCollection("second", storage.CollectionConfig{Dimension: 1}); err == nil {
		t.Fatal("expected second write on write-disabled engine to fail")
	}
	if err := other.refreshIfBehind(); err == nil {
		t.Fatal("expected refreshIfBehind on write-disabled replaced handle to fail")
	}
	if other.state.Collections["rows"] != old {
		t.Fatal("write-disabled engine reloaded and replaced its state again")
	}
	syncDatabaseParent = original
	if err := other.Close(); err != nil {
		t.Fatal(err)
	}
	if len(old.vectorSFLs) != 0 {
		t.Fatalf("Close did not release vector slabs: %d remaining", len(old.vectorSFLs))
	}
}

type failingDeltaIndexProvider struct{}

func (failingDeltaIndexProvider) SerializeIndex(string) ([]byte, error) { return nil, nil }
func (failingDeltaIndexProvider) DeserializeIndex(string, []byte, *storage.CollectionConfig) error {
	return nil
}
func (failingDeltaIndexProvider) RebuildIndex(string, *storage.CollectionConfig) error { return nil }
func (failingDeltaIndexProvider) IndexTypeVersion(string) (uint8, uint16)              { return 0, 0 }
func (failingDeltaIndexProvider) SnapshotVectors(context.Context) error                { return nil }

func TestFeedReplacementIndexRefreshFailureFreesDetachedOldSlabs(t *testing.T) {
	writer, other, old := setupReplacementFixture(t)
	other.mu.Lock()
	other.indexProvider = failingDeltaIndexProvider{}
	other.mu.Unlock()
	col, err := writer.GetCollection("rows")
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Insert(context.Background(), &index.VectorEntry{ID: "b", Vector: []float32{2}}); err != nil {
		t.Fatal(err)
	}
	if err := writer.Compact(); err != nil {
		t.Fatalf("compact: %v", err)
	}
	if err := other.createCollection("next", storage.CollectionConfig{Dimension: 1}); err == nil {
		t.Fatal("expected index refresh failure after replacement")
	}
	if other.state.Collections["rows"] == old || len(old.vectorSFLs) != 0 {
		t.Fatalf("expected new state and freed old slabs, same=%v slabs=%d", other.state.Collections["rows"] == old, len(old.vectorSFLs))
	}
	installed := other.state.Collections["rows"]
	if err := other.createCollection("again", storage.CollectionConfig{Dimension: 1}); err == nil {
		t.Fatal("expected write-disabled engine to reject subsequent write")
	}
	if other.state.Collections["rows"] != installed {
		t.Fatal("write-disabled engine reloaded and replaced state again")
	}
}

// Capture identity from the open handle. On Windows os.Stat can defer
// looking up the file ID until SameFile, after the path was replaced.
func feedFileIdentity(t *testing.T, path string) os.FileInfo {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	info, err := f.Stat()
	if closeErr := f.Close(); closeErr != nil {
		t.Fatal(closeErr)
	}
	if err != nil {
		t.Fatal(err)
	}
	return info
}

func TestFeedFenceUpgradesScalarGraphFileOnce(t *testing.T) {
	path, cursor := makeFeedWithMagic(t, feedFileMagic)
	before := feedFileIdentity(t, path)
	id := readTestFileID(t, path)
	e := coordinationEngine(t, path)
	assertFileMagic(t, path, fileMagic)
	if id != readTestFileID(t, path) || len(feedRead(t, e, cursor, 10).Rows.Operations) != 2 {
		t.Fatal("lost identity or changes")
	}
	after := feedFileIdentity(t, path)
	if os.SameFile(before, after) {
		t.Fatal("expected atomic replacement")
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	coordinationEngine(t, path)
	again := feedFileIdentity(t, path)
	if !os.SameFile(after, again) {
		t.Fatal("repeated migration")
	}
}

func TestFeedFenceRejectsFutureLayout(t *testing.T) {
	path, _ := makeFeedWithMagic(t, feedFileMagic)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	binary.LittleEndian.PutUint16(data[8:10], formatVersion+1)
	binary.LittleEndian.PutUint32(data[96:100], crc32.Checksum(data[:96], castagnoli))
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if e, err := New(path); err == nil {
		e.Close()
		t.Fatal("downgraded newer format")
	}
	if after, err := os.ReadFile(path); err != nil || !bytes.Equal(data, after) {
		t.Fatalf("future file modified: %v", err)
	}
}
