//go:build darwin || linux

package singlefile

import (
	"encoding/binary"
	"errors"
	"os"
	"slices"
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

func TestDemandConsolidationSharesImmutableExtents(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "db")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e := Engine{file: f}
	fresh := func() *demandView {
		return &demandView{meta: metaPage{IndexOffset: 4096}, demandRoot: demandRoot{LSN: 3}}
	}
	publish := func(d *demandView, lsn uint64, rows map[string]runRow) *demandView {
		t.Helper()
		off := d.replayStart + 256
		if err := f.Truncate(off); err != nil {
			t.Fatal(err)
		}
		r := pagedRun{Start: d.replayStart, Base: lsn - 1, End: off, LSN: lsn, Collections: map[string]runCollection{"c": {Rows: rows}}, Graph: []runGraph{{Commit: lsn}}}
		if err := d.consolidate(&r); err != nil {
			t.Fatal(err)
		}
		raw, err := encodeRunDirectory(&r)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = e.appendChunkLocked(directoryChunk, raw); err != nil {
			t.Fatal(err)
		}
		size := off + 16 + int64(len(raw))
		// A fully appended replacement is invisible until publication.
		before := fresh()
		before.readDirectories(f, size)
		if lsn > 4 && (len(before.directories) != 1 || before.directories[0].LSN != lsn-1) {
			t.Fatal("unpublished replacement visible")
		}
		if err := d.publishHint(f, off); err != nil {
			t.Fatal(err)
		}
		next := fresh()
		if !next.acceptTail(f, size) || len(next.directories) != 1 || next.directories[0].Previous != 0 || next.replayStart != size {
			t.Fatal("expected a single consolidated root")
		}
		return next
	}
	base := fresh()
	base.replayStart = base.end()
	first := publish(base, 4, map[string]runRow{"a": {Version: 1, Data: make([]byte, 33000)}, "m": {Version: 1, Data: make([]byte, 33000)}, "z": {Version: 1}})
	middle := first.directories[0].Collections["c"].Pages[1]
	second := publish(first, 5, map[string]runRow{"a": {Version: 2}, "b": {Version: 1}, "y": {Version: 1}, "z": {Deleted: true}})
	if second.directories[0].Collections["c"].Pages[1] != middle {
		t.Fatal("unchanged middle page rewritten")
	}
	third := publish(second, 6, map[string]runRow{"z": {Version: 3}})
	fourth := publish(third, 7, map[string]runRow{})
	if !slices.Equal(third.directories[0].Collections["c"].Pages, fourth.directories[0].Collections["c"].Pages) {
		t.Fatal("graph-only commit rewrote row pages")
	}
	if second.directories[0].GraphPages[0] != third.directories[0].GraphPages[0] {
		t.Fatal("unchanged graph block rewritten")
	}
	for i, d := range []*demandView{first, second, third, fourth} {
		root := d.directories[0]
		if len(root.Graph) != i+1 || len(root.GraphPages) != []int{1, 1, 2, 1}[i] {
			t.Fatal("graph carry did not consolidate")
		}
		for j, g := range root.Graph {
			if g.Commit != uint64(4+j) {
				t.Fatal("graph order changed")
			}
		}
		v, ok, err := d.runLookup("c", "a")
		if !ok || err != nil || v.Version != uint64(min(i+1, 2)) {
			t.Fatalf("generation %d: %v", i, err)
		}
		v, ok, err = d.runLookup("c", "z")
		if !ok || err != nil || v.Deleted != (i == 1) {
			t.Fatalf("tombstone in generation %d: %v", i, err)
		}
		if _, ok, err = d.runLookup("c", "m"); !ok || err != nil {
			t.Fatalf("shared page %d: %v", i, err)
		}
	}
}
