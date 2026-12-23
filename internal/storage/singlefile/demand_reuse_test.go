//go:build darwin || linux

package singlefile

import (
	"bytes"
	"hash/crc32"
	"os"
	"testing"
)

func TestDemandPinnedGenerationRetirement(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "db")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err = lockFileExclusive(f); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := unlockFileHandle(f); err != nil {
			t.Error(err)
		}
	}()
	old := pinGeneration(f, 4096)
	current := pinGeneration(f, 8192)
	if old == nil || current == nil {
		t.Fatal("generation pins unavailable")
	}
	defer current.Close()
	if olderGenerationsIdle(f, 8192) {
		t.Fatal("old mapping unprotected")
	}
	if err = old.Close(); err != nil {
		t.Fatal(err)
	}
	if !olderGenerationsIdle(f, 8192) {
		t.Fatal("current generation blocked reuse")
	}
	other, err := os.OpenFile(f.Name(), os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	if tryLockFileExclusive(other) == nil {
		t.Fatal("writer lock lost after pin probe")
	}
}

func TestDemandReuseAfterPublication(t *testing.T) {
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
	d.replayStart = d.end()
	var pinned *runDirectory
	for gen := range 5 {
		off := d.replayStart + 128
		if err = f.Truncate(off); err != nil {
			t.Fatal(err)
		}
		r := pagedRun{Start: d.replayStart, End: off, Base: uint64(3 + gen), LSN: uint64(4 + gen), Collections: map[string]runCollection{"c": {Rows: map[string]runRow{"x": {Version: uint64(gen + 1), Data: bytes.Repeat([]byte{byte(gen)}, 32768)}}}}}
		if gen > 0 && olderGenerationsIdle(f, d.directories[0].End) {
			r.alloc.f = f
		}
		if err = d.consolidate(&r); err != nil {
			t.Fatal(err)
		}
		raw, err := encodeRunDirectory(&r)
		if err != nil {
			t.Fatal(err)
		}
		if gen <= 2 && len(r.alloc.writes) != 0 {
			t.Fatal("reused pinned bytes")
		}
		if gen >= 3 && len(r.alloc.writes) != 1 {
			t.Fatalf("no reuse after unpin, generation %d", gen)
		}
		for _, w := range r.alloc.writes {
			if _, err = f.WriteAt(w.data, w.off); err != nil {
				t.Fatal(err)
			}
		}
		if gen > 0 {
			// Simulate a crash between reuse and the new root publication.
			check := fresh()
			check.readDirectories(f, off)
			if len(check.directories) != 1 {
				t.Fatal("lost prior generation")
			}
			v, ok, err := check.runLookup("c", "x")
			if err != nil || !ok || v.Version != uint64(gen) {
				t.Fatal("previous generation corrupted")
			}
			check.directories[0].pin.Close()
			if gen > 1 {
				d.directories[0].pin.Close()
			}
		}
		if _, err = e.appendChunkLocked(directoryChunk, raw); err != nil {
			t.Fatal(err)
		}
		if err = d.publishHint(f, off); err != nil {
			t.Fatal(err)
		}
		size := off + 16 + int64(len(raw))
		d = fresh()
		if !d.acceptTail(f, size) || d.replayStart != size {
			t.Fatal("failed to restore root")
		}
		if gen == 0 {
			pinned = d.directories[0]
		}
		if gen == 2 {
			v, err := pinned.page(d, pinned.Collections["c"].Pages[0])
			if err != nil || v["x"].Version != 1 {
				t.Fatal("pinned read lost")
			}
			pinned.pin.Close()
		}
	}
	defer d.directories[0].pin.Close()
	v, ok, err := d.runLookup("c", "x")
	if err != nil || !ok || v.Version != 5 {
		t.Fatal("recycled page lost")
	}
}

func TestDemandGraphPackedHistory(t *testing.T) {
	prev := new(runDirectory)
	for i := range 32 {
		r := pagedRun{LSN: uint64(i + 1), GraphPages: prev.GraphPages, Graph: []runGraph{{Commit: uint64(i + 1), Header: walFrameHeader{RecordType: recordTypeGraphEdgeAdd}, Payload: bytes.Repeat([]byte{byte(i)}, 800)}}}
		if err := r.mergeGraph(prev); err != nil {
			t.Fatal(err)
		}
		buf := []byte{}
		if prev.mapping != nil {
			buf = prev.mapping.data
		}
		r.GraphPages[len(r.GraphPages)-1].Base = int64(len(buf))
		prev = &runDirectory{pagedRun: r, mapping: &pageRegion{data: append(buf, r.graphData...)}}
	}
	if len(prev.GraphPages) != 1 || prev.GraphPages[0].Decoded == 0 {
		t.Fatal("expected a consolidated compressed block")
	}
	p := prev.GraphPages[0]
	b := prev.region(p)
	data, err := graphBlock(p, b)
	if err != nil || !prev.unpackGraph(data) || len(prev.Graph) != 32 {
		t.Fatal("history incomplete")
	}
	for i, g := range prev.Graph {
		if g.Commit != uint64(i+1) || g.Payload[0] != byte(i) {
			t.Fatal("reordered history")
		}
	}
	b[0] ^= 1
	if _, err = graphBlock(p, b); err == nil {
		t.Fatal("bad checksum accepted")
	}
	p.Span.CRC = crc32.Checksum(b, castagnoli)
	p.Decoded = graphMergeLimit + 1
	if _, err = graphBlock(p, b); err == nil {
		t.Fatal("unbounded decode")
	}
}
