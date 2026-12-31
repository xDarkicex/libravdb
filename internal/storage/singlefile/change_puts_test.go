package singlefile

import (
	"bytes"
	"runtime"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestChangePutArena(t *testing.T) {
	e := feedEngine(t)
	feedWrite(t, e, 5)
	cursor := feedCheckpoint(t, e)
	feedWrite(t, e, 1025)
	snap := captureSnapshot(e, true)
	if len(snap.ChangeRows.blocks) == 0 || snap.ChangeRows.blocks[0].run == nil {
		t.Fatal("missing arena")
	}
	feedWrite(t, e, 1300)
	runtime.GC()
	whole := feedRead(t, e, cursor, 2500)
	if len(whole.Rows.RecordIDs) != 2325 {
		t.Fatalf("read %d", len(whole.Rows.RecordIDs))
	}
	for i, id := range whole.Rows.RecordIDs {
		j := i
		if j >= 1025 {
			j -= 1025
		}
		if id != string(rune('a'+j)) {
			t.Fatalf("ID at %d: %q", i, id)
		}
	}
	checkFeedPages(t, e, cursor, whole, 257)
	for _, state := range []*persistedState{snap, captureSnapshot(e, true)} {
		wire, err := encodeStateBinary(state)
		if err != nil {
			t.Fatal(err)
		}
		restored, err := decodeStateBinary(wire)
		if err != nil {
			t.Fatal(err)
		}
		plain := allocateChangeColumns(state.ChangeRows.count())
		for i := range state.ChangeRows.count() {
			m := state.ChangeRows.at(uint64(i))
			if m != restored.ChangeRows.at(uint64(i)) {
				t.Fatalf("changed row %d", i)
			}
			plain.append(m)
		}
		state.ChangeRows = plain
		other, err := encodeStateBinary(state)
		if err != nil || !bytes.Equal(wire, other) {
			t.Fatalf("different snapshot bytes: %v", err)
		}
	}
}

func TestChangePutArenaRejectsMixed(t *testing.T) {
	ops := make([]storage.TxOperation, 1024)
	frames := make([]walRecord, len(ops)+2)
	frames[0].Header.RecordType = recordTypeTxBegin
	frames[len(frames)-1].Header.RecordType = recordTypeTxCommit
	for i := range ops {
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "docs", ID: "文\x00"}
		frames[i+1].Header = walFrameHeader{RecordType: recordTypeRecordPut, LSN: uint64(i + 1)}
	}
	p := packLivePuts(frames, ops)
	if p == nil {
		t.Fatal("expected put run")
	}
	ops[12].Collection = "other"
	if packLivePuts(frames, ops) != nil {
		t.Fatal("mixed collections")
	}
	ops[12].Collection = "docs"
	frames[33].Header.LSN++
	if packLivePuts(frames, ops) != nil {
		t.Fatal("sparse LSN")
	}
	clear(ops)
	runtime.GC()
	if m := p.at(12); m.ID != "文\x00" || m.LSN != 13 || m.Collection != "docs" {
		t.Fatalf("borrowed row: %#v", m)
	}
}
