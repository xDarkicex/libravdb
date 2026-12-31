package singlefile

import (
	"runtime"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestEpochEdgeRunChanges(t *testing.T) {
	e := feedEngine(t)
	feedWrite(t, e, 10)
	cursor := feedCheckpoint(t, e)
	rows := make([]storage.GraphEdgeOp, 2*maxBlockRows+1)
	for i := range rows {
		rows[i] = storage.GraphEdgeOp{Collection: "rows", Src: uint64(i + 1), Tgt: uint64(i + 2), Weight: 1, Kind: 2, Properties: []byte{1, '{', '}'}}
	}
	ops := []storage.TxOperation{
		{Type: storage.TxOperationPut, Collection: "rows", ID: "start", Vector: []float32{1}},
		{Type: storage.TxOperationGraphEdgeBatch, Collection: "rows", EdgeBatch: &rows},
		{Type: storage.TxOperationPut, Collection: "rows", ID: "end", Vector: []float32{1}},
	}
	receipt, err := e.CommitTxDurable(t.Context(), ops)
	if err != nil {
		t.Fatal(err)
	}
	clear(rows)
	runtime.GC()
	page := feedRead(t, e, cursor, len(rows)+2)
	if len(page.Rows.Operations) != len(rows)+2 || page.Rows.RecordIDs[0] != "start" || page.Rows.RecordIDs[len(rows)+1] != "end" {
		t.Fatal("wrong mixed transaction boundaries")
	}
	for i, lsn := range page.Rows.MutationLSNs {
		if lsn != page.Rows.MutationLSNs[0]+uint64(i) || page.Rows.CommitLSNs[i] != receipt.CommitLSN {
			t.Fatalf("nonconsecutive LSN at %d", i)
		}
		if i > 0 && i <= len(rows) && (page.Rows.Sources[i] != uint64(i) || page.Rows.Targets[i] != uint64(i+1) || page.Rows.EdgeKinds[i] != 2) {
			t.Fatalf("wrong edge at %d", i)
		}
	}
	frozen := captureSnapshot(e, true)
	if len(frozen.ChangeRows.blocks) == 0 || frozen.ChangeRows.blocks[0].edges == nil {
		t.Fatal("missing packed edges")
	}
	wire, err := encodeStateBinary(frozen)
	if err != nil {
		t.Fatal(err)
	}
	restored, err := decodeStateBinary(wire)
	if err != nil {
		t.Fatal(err)
	}
	for i := range frozen.ChangeRows.count() {
		if frozen.ChangeRows.at(uint64(i)) != restored.ChangeRows.at(uint64(i)) {
			t.Fatalf("changed row %d", i)
		}
	}
}
