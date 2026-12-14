package graph

import (
	"github.com/xDarkicex/libravdb/internal/storage"
	"testing"
)

func TestOrderedAddsTransition(t *testing.T) {
	tx := &Txn{collection: "a"}
	rows := []storage.GraphEdgeOp{{Collection: "a", Src: 1, Tgt: 2, Kind: 3, Properties: []byte{EdgePropertyEncodingVersion, 1}}}
	if err := tx.AppendPreparedEdges(rows); err != nil {
		t.Fatal(err)
	}
	view := tx.ForCollection("b")
	before := view.OrderedStagedOps()
	before[0].Properties[1] = 2
	if tx.StagedLen() != 1 || tx.orderedOps != nil {
		t.Fatal("duplicated add-only log")
	}
	if err := view.RemoveEdge(1, 2, 3); err != nil {
		t.Fatal(err)
	}
	if err := view.DropNodeEdges(4); err != nil {
		t.Fatal(err)
	}
	if err := tx.AppendPreparedEdges(rows); err != nil {
		t.Fatal(err)
	}
	ops := view.OrderedStagedOps()
	if len(ops) != 4 || ops[0].Properties[1] != 1 || ops[1].Kind != StagedGraphEdgeRemove || ops[2].NodeID != 4 || ops[3].Collection != "a" {
		t.Fatalf("mixed history %+v", ops)
	}
	adds, _, _ := tx.StagedOps()
	if len(adds) != 1 {
		t.Fatalf("remaining adds %+v", adds)
	}
}
