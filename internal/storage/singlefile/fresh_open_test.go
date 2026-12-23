package singlefile

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func TestFreshDatabaseRecoveryBeforeFirstCheckpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "new.db")
	e := coordinationEngine(t, path)
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	e = coordinationEngine(t, path)
	if e.walAppliedOffset != 3*pageSize || e.state.NextGraphNodeID != 1 {
		t.Fatalf("unexpected empty database offset %d, next graph node %d", e.walAppliedOffset, e.state.NextGraphNodeID)
	}
	if err := e.createCollection("docs", storage.CollectionConfig{Dimension: 16}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{lazyRow("first")}); err != nil {
		t.Fatal(err)
	}
	// Copy the durable file before Close can cover the WAL with a checkpoint.
	recovered := coordinationEngine(t, copyChangeFile(t, path))
	row := recovered.state.Collections["docs"].Records["a"]
	if row == nil || row.GraphNodeID != 1 || row.readMetadata()["name"] != "first" {
		t.Fatalf("first row did not survive replay: %+v", row)
	}
	if err := recovered.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, recovered.path)
	if got := reopened.state.Collections["docs"].Records["a"].GraphNodeID; got != row.GraphNodeID {
		t.Fatalf("graph node changed after checkpoint to %d", got)
	}
}

func TestBulkSnapshotPayloadSize(t *testing.T) {
	for _, n := range []int{128, 4096} {
		e := coordinationEngine(t, filepath.Join(t.TempDir(), "bulk.db"))
		if err := e.createCollection("docs", storage.CollectionConfig{Dimension: 16}); err != nil {
			t.Fatal(err)
		}
		ops := make([]storage.TxOperation, n)
		for i := range ops {
			ops[i] = lazyRow("bulk")
			ops[i].ID = fmt.Sprint(i)
			ops[i].Ordinal = uint32(i)
		}
		if _, err := e.CommitOwnedTxDurable(t.Context(), ops); err != nil {
			t.Fatal(err)
		}
		r := e.state.Collections["docs"].Records["0"]
		var enc util.BinaryEncoder
		if err := r.writePayload(&enc); err != nil || int(r.payloadSize) != len(enc.Buf) {
			t.Fatalf("batch %d payload size %d want %d (%v)", n, r.payloadSize, len(enc.Buf), err)
		}
		replacement := lazyRow("different size")
		replacement.ID = "0"
		if _, err := e.CommitTxDurable(t.Context(), []storage.TxOperation{replacement}); err != nil {
			t.Fatal(err)
		}
		if r.payloadSize != 0 {
			t.Fatal("size survived replacement")
		}
		if err := e.Close(); err != nil {
			t.Fatal(err)
		}
		recovered := coordinationEngine(t, e.path)
		if got := recovered.state.Collections["docs"].Records["0"].readMetadata()["name"]; got != "different size" {
			t.Fatal(got)
		}
	}
}
