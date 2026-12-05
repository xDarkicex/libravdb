package singlefile

import (
	"bytes"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestCompactPreservesPrivateMode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX permission bits are not supported on Windows")
	}
	path := filepath.Join(t.TempDir(), "private.db")
	e := coordinationEngine(t, path)
	if err := os.Chmod(path, 0600); err != nil {
		t.Fatal(err)
	}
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

func TestCompactDoesNotFollowSidecarSymlink(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store.db")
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
}

func TestReplacementRejectsSwappedCandidatePath(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store.db")
	e := coordinationEngine(t, path)
	candidate, err := createCompactionFile(e.file, path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = candidate.Close() })
	if err := os.Remove(candidate.Name()); err != nil {
		t.Fatal(err)
	}
	createTestSymlink(t, path, candidate.Name())
	if err := verifyReplacementCandidatePath(candidate); err == nil {
		t.Fatal("accepted replacement candidate whose path was swapped")
	}
}
