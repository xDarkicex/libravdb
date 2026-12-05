//go:build darwin

package singlefile

import (
	"os/exec"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestCompactRejectsUnsupportedExtendedAttribute(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store.db")
	e := coordinationEngine(t, path)
	if err := unix.Setxattr(path, "user.libravdb-test", []byte("metadata"), 0); err != nil {
		t.Fatal(err)
	}
	if err := e.Compact(); err == nil {
		t.Fatal("compaction silently discarded an extended attribute")
	}
	buf := make([]byte, 32)
	n, err := unix.Getxattr(path, "user.libravdb-test", buf)
	if err != nil {
		t.Fatal(err)
	}
	if string(buf[:n]) != "metadata" {
		t.Fatalf("attribute after rejected compaction: %q", buf[:n])
	}
}

func TestCompactRejectsUnsupportedACL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store.db")
	e := coordinationEngine(t, path)
	if out, err := exec.Command("chmod", "+a", "everyone deny delete", path).CombinedOutput(); err != nil {
		t.Fatalf("set ACL: %v: %s", err, out)
	}
	t.Cleanup(func() {
		if out, err := exec.Command("chmod", "-N", path).CombinedOutput(); err != nil {
			t.Errorf("remove ACL: %v: %s", err, out)
		}
	})
	if err := e.Compact(); err == nil {
		t.Fatal("compaction silently discarded an ACL")
	}
}
