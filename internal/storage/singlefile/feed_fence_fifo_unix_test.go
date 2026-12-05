//go:build !windows

package singlefile

import (
	"os"
	"syscall"
	"testing"
)

func TestFeedFenceFIFOMarkers(t *testing.T) {
	t.Run("upgrade", testRejectsFIFOMarkerOnUpgrade)
	t.Run("upgraded_open", testRejectsFIFOMarkerOnUpgradedOpen)
}

func testRejectsFIFOMarkerOnUpgrade(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	marker := migrationMarkerPath(path)
	if err := syscall.Mkfifo(marker, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("upgrade accepted FIFO at migration marker path")
	}
	info, err := os.Lstat(marker)
	if err != nil || info.Mode()&os.ModeNamedPipe == 0 {
		t.Fatalf("FIFO marker missing or altered: info=%v err=%v", info, err)
	}
}

func testRejectsFIFOMarkerOnUpgradedOpen(t *testing.T) {
	path, _ := makeLegacyFeed(t)
	e := coordinationEngine(t, path)
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	marker := migrationMarkerPath(path)
	if err := syscall.Mkfifo(marker, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := New(path); err == nil {
		t.Fatal("open accepted FIFO at migration marker path")
	}
	info, err := os.Lstat(marker)
	if err != nil || info.Mode()&os.ModeNamedPipe == 0 {
		t.Fatalf("FIFO marker missing or altered: info=%v err=%v", info, err)
	}
}
