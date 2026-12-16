package singlefile

import (
	"context"
	"strconv"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestParallelPutFailureDoesNotPublish(t *testing.T) {
	e := feedEngine(t)
	ctx := context.Background()
	ops := make([]storage.TxOperation, 4097)
	for i := range ops {
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "rows", ID: strconv.Itoa(i), Ordinal: uint32(i), Vector: []float32{1}}
	}
	ops[3020].Metadata = map[string]interface{}{"": 1}
	before := feedCheckpoint(t, e)
	if _, err := e.CommitTxDurable(ctx, ops); err == nil {
		t.Fatal("invalid metadata accepted")
	}
	if feedCheckpoint(t, e) != before {
		t.Fatal("failed batch published a change")
	}
	ops[3020].Metadata = nil
	r, err := e.CommitTxDurable(ctx, ops)
	if err != nil {
		t.Fatal(err)
	}
	for i := range ops {
		row, err := e.GetRecordAtLSN("rows", ops[i].ID, r.CommitLSN)
		if err != nil || row == nil || row.Ordinal != uint32(i) {
			t.Fatalf("row %d: %#v %v", i, row, err)
		}
	}
}
