package singlefile

import (
	"fmt"
	"math"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestGraphNumbersLifecycle(t *testing.T) {
	c := &persistedCollection{Records: map[string]*recordValue{}}
	e := Engine{state: &persistedState{Collections: map[string]*persistedCollection{"t": c}}, commitCatalog: []commitEntry{{LSN: 1}}}
	defer c.freeGraphColumns()
	put := func(node uint64, meta map[string]any) {
		t.Helper()
		if err := e.applyRecordPutFields("t", fmt.Sprint(node), uint32(node%1024), node, nil, meta, e.commitCatalog[0].LSN, true); err != nil {
			t.Fatal(err)
		}
	}
	for i := uint64(1); i <= 600; i++ {
		put(i, map[string]any{"n": int64(i) + 1<<53})
	}
	var b storage.GraphNumbers
	b.Nodes = [8]uint64{0, 1, 63, 64, 255, 256, 512, 600}
	e.ReadGraphNumbers("t", "n", 1, &b, 8)
	if b.Valid != 254 || b.Floats != 0 {
		t.Fatal(b)
	}
	for i := 1; i < 8; i++ {
		if b.Values[i] != int64(b.Nodes[i])+1<<53 || b.IDs[i] != fmt.Sprint(b.Nodes[i]) {
			t.Fatal(b)
		}
	}
	e.commitCatalog[0].LSN = 2
	put(1, map[string]any{"n": float64(-3.5)})
	put(63, map[string]any{"other": int64(8)})
	put(64, map[string]any{"n": uint64(math.MaxUint64)})
	e.applyRecordDelete("t", "255", 2)
	e.ReadGraphNumbers("t", "n", 1, &b, 8)
	if b.Valid != 0 || b.IDs != [8]string{} {
		t.Fatal("stale snapshot", b)
	}
	e.ReadGraphNumbers("t", "n", 2, &b, 6)
	if b.IDs != [8]string{"", "1", "63", "64", "", "256"} {
		t.Fatal("stale or missing ID", b.IDs)
	}
	if b.Valid != 34 || b.Floats != 2 || math.Float64frombits(uint64(b.Values[1])) != -3.5 {
		t.Fatal(b)
	}
	put(1, map[string]any{"n": int64(math.MinInt64)})
	put(1<<45, map[string]any{"n": int64(1)})
	b.Nodes[0] = 1 << 45
	e.ReadGraphNumbers("t", "n", 2, &b, 2)
	if b.Valid != 2 || b.Floats != 0 || b.Values[1] != math.MinInt64 {
		t.Fatal(b)
	}
	put(1, map[string]any{"n": "unknown"})
	e.ReadGraphNumbers("t", "n", 2, &b, 8)
	if b.Valid != 0 || len(c.graphColumns) != 0 || c.graphIDs.arena != nil || b.IDs != [8]string{} {
		t.Fatal("complex row fallback", b)
	}
}
