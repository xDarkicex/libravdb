//go:build darwin

package singlefile

import (
	"os/exec"
	"testing"

	"golang.org/x/sys/unix"
)

func TestFeedFenceRejectsAdditionalXattr(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	if err := unix.Setxattr(path, "user.libravdb-test", []byte("metadata"), 0); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("upgrade silently discarded an extended attribute")
	}
}

func TestFeedFenceRejectsACL(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	if out, err := exec.Command("chmod", "+a", "everyone deny delete", path).CombinedOutput(); err != nil {
		t.Fatalf("set ACL: %v: %s", err, out)
	}
	t.Cleanup(func() {
		if out, err := exec.Command("chmod", "-N", path).CombinedOutput(); err != nil {
			t.Errorf("remove ACL: %v: %s", err, out)
		}
	})
	if _, err := New(path); err == nil {
		t.Fatal("upgrade silently discarded an ACL")
	}
}
