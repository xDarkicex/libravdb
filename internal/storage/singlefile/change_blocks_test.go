package singlefile

import (
	"bytes"
	"reflect"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func TestChangeBlocksAcrossSnapshots(t *testing.T) {
	e := feedEngine(t)
	start, err := e.LatestCommitLSN()
	if err != nil {
		t.Fatal(err)
	}
	makeRows := func(first, n int, kind uint8) []changeMutation {
		rows := make([]changeMutation, n)
		for i := range rows {
			num := uint64(first + i + 1)
			rows[i] = changeMutation{LSN: start + num, Operation: "edge_add", Collection: "rows", Source: num, Target: num + 1, Kind: kind}
		}
		return rows
	}
	prefix := makeRows(0, changeFlatLimit, 1)
	tail := makeRows(len(prefix), changeBlockRows+1, 2)
	a := start + uint64(len(prefix)) + 1
	b := a + uint64(len(tail)) + 1
	e.mu.Lock()
	e.state.ChangeRows = allocateChangeColumns(len(prefix))
	e.state.ChangeCommits = nil
	e.state.ChangeStartLSN = start
	e.publishChanges(stagedChangeCommit{LSN: a, Nonce: testNonce(1), Rows: prefix})
	base := &e.state.ChangeRows.Operations[0]
	e.publishChanges(stagedChangeCommit{LSN: b, Nonce: testNonce(2), Rows: tail})
	snap := captureState(e)
	e.mu.Unlock()
	if &snap.ChangeRows.Operations[0] != base || len(snap.ChangeRows.blocks) != 2 {
		t.Fatal("retained prefix moved or missing block")
	}
	lsns, _, err := e.GraphCommitLSNs(t.Context(), start, b, 2)
	if err != nil || !reflect.DeepEqual(lsns, []uint64{b}) {
		t.Fatal(lsns, err)
	}
	var page storage.ChangeRows
	end := appendChangeWindow(&page, snap.ChangeRows, snap.ChangeCommits[1], changeBlockRows-1, 2)
	if end != changeBlockRows+1 || !reflect.DeepEqual(page.Targets, []uint64{tail[len(tail)-2].Target, tail[len(tail)-1].Target}) {
		t.Fatal("page across boundary", page)
	}
	original, err := encodeStateBinary(snap)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		e.mu.Lock()
		defer e.mu.Unlock()
		for i := range changeBlockRows * 3 {
			e.publishChanges(stagedChangeCommit{LSN: b + uint64(i) + 1, Nonce: testNonce(3), Rows: tail[:1]})
		}
	}()
	for range 3 {
		got, err := encodeStateBinary(snap)
		if err != nil || !bytes.Equal(original, got) {
			t.Errorf("frozen state changed: %v", err)
		}
	}
	<-done
	decoded, err := decodeStateBinary(original)
	if err != nil {
		t.Fatal(err)
	}
	if decoded.ChangeRows.count() != len(prefix)+len(tail) {
		t.Fatal("row count")
	}
	for i, want := range append(prefix, tail...) {
		if got := decoded.ChangeRows.at(uint64(i)); got != want {
			t.Fatalf("row %d: %+v want %+v", i, got, want)
		}
	}
	bad := snap.ChangeCommits[1]
	bad.RowCount++
	if err := encodeChangeCommit(bad, snap.ChangeRows, &util.BinaryEncoder{}); err == nil {
		t.Fatal("accepted unpublished row")
	}
}
