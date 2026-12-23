//go:build darwin || linux

package singlefile

import (
	"encoding/binary"
	"errors"
	"os"
	"testing"
)

func TestDemandDirectoryFrontier(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "db")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e := Engine{file: f}
	fresh := func() *demandView {
		return &demandView{meta: metaPage{IndexOffset: 4096}, demandRoot: demandRoot{LSN: 3}}
	}
	d := fresh()
	// The bytes covered by the directory are deliberately not valid framing.
	// An open which rescans them would fail.
	if err = f.Truncate(d.end() + 256); err != nil {
		t.Fatal(err)
	}
	r := pagedRun{Start: d.end(), End: d.end() + 256, Base: 3, LSN: 6, Collections: map[string]runCollection{"c": {Rows: map[string]runRow{"a": {Node: 1, Data: make([]byte, 33000)}, "z": {Node: 2, Ordinal: 1}}}}}
	raw, err := encodeRunDirectory(&r)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = e.appendChunkLocked(directoryChunk, raw); err != nil {
		t.Fatal(err)
	}
	if err = d.publishHint(f, r.End); err != nil {
		t.Fatal(err)
	}
	size := r.End + 16 + int64(len(raw))
	if _, err = f.WriteAt([]byte{255}, size-1); err != nil {
		t.Fatal(err)
	}
	if !d.acceptTail(f, size) || d.replayStart != size {
		t.Fatal("missed direct frontier")
	}
	if v, ok, err := d.runLookup("c", "a"); err != nil || !ok || v.Node != 1 {
		t.Fatalf("unrelated page %v", err)
	}
	if _, _, err = d.runLookup("c", "z"); !errors.Is(err, ErrPageCorrupt) || !d.corrupt.Load() {
		t.Fatalf("missing checksum error %v", err)
	}
	if _, err = f.WriteAt(binary.LittleEndian.AppendUint64(nil, 0), hintOffset); err != nil {
		t.Fatal(err)
	}
	if fresh().acceptTail(f, size) {
		t.Fatal("ignored invalid framing after losing hint")
	}
}
