package graph

import (
	"sync"
	"testing"
)

func TestInlineBatchMatchesOverlay(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tx := g.BeginTxn()
	for i := uint64(1); i <= 9; i++ {
		for j := uint64(1); j <= i; j++ {
			if err := tx.AddEdge(i, 100+j, float32(j), 1); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := tx.Commit(t.Context()); err != nil {
		t.Fatal(err)
	}
	read := g.BeginTxn()
	read.SetEpochLSN(^uint64(0))
	var b InlineBatch
	var sources []EdgeView
	for i := uint64(1); i <= 8; i++ {
		sources = append(sources, EdgeView{Edge: Edge{Target: i}})
	}
	if ok, err := read.TryInlineBatch(sources, &b); !ok || err != nil {
		t.Fatal(ok, err)
	}
	for i, v := range sources {
		want, err := read.NeighborsOverlayWithProperties(v.Edge.Target)
		if err != nil || len(want) != int(b.Counts[i]) {
			t.Fatal(i, err)
		}
		for j, w := range want {
			if w.Edge != b.Rows[i][j] {
				t.Fatal(i, j)
			}
		}
	}
	if ok, err := read.TryInlineBatch([]EdgeView{{Edge: Edge{Target: 9}}}, &b); ok || err != nil {
		t.Fatal("oversized page", ok, err)
	}
	store := g.(*graphStore)
	// Read the same snapshot again, with both repeated and reordered sources.
	reordered := []EdgeView{sources[7], sources[1], sources[7]}
	if mask := store.cachedRows(reordered, &b, read.epochLSN, &packedRevisions{}); mask != 7 || b.Counts[0] != 8 || b.Counts[1] != 2 || b.Rows[0] != b.Rows[2] {
		t.Fatal("packed order", mask, b.Counts)
	}
	if mask := store.cachedRows(reordered, &b, 15, &packedRevisions{}); mask != 0 {
		t.Fatal("wrong snapshot", mask)
	}
	// A replacement landing in the same slot must only evict the old row.
	other := sources[7].Edge.Target + uint64(packedRows*len(store.packed.blocks))
	if mask := store.cachedRows([]EdgeView{{Edge: Edge{Target: other}}}, &b, read.epochLSN, &packedRevisions{}); mask != 0 {
		t.Fatal("tag collision", mask)
	}
	store.RecordEdgeAddLSN(1, 101, 9, 1, nil, 10)
	store.RecordEdgeAddLSN(1, 101, 1, 1, nil, 20)
	read.SetEpochLSN(15)
	if ok, err := read.TryInlineBatch(sources[:1], &b); err != nil || !ok || b.Rows[0][0].Weight != 9 {
		t.Fatal("historical weight", ok, err, b.Rows[0][0])
	}
	store.RecordEdgeAddLSN(1, 333, 1, 1, nil, 11)
	store.RecordEdgeRemoveLSN(1, 333, 1, 19)
	if ok, err := read.TryInlineBatch(sources[:1], &b); err != nil || ok {
		t.Fatal("historical-only edge", ok, err)
	}
	read.SetEpochLSN(25)
	rows, f := read.LeaseDecisions(512)
	if f == nil {
		t.Fatal("no scratch")
	}
	rows[511] = EndpointDecision{Member: 3, Node: 4, Work: 5, Rejected: true}
	read.ReleaseDecisions(f)
	rows, f = read.LeaseDecisions(512)
	if f == nil || rows[511] != (EndpointDecision{}) {
		t.Fatal("stale decision")
	}
	read.ReleaseDecisions(f)
	if err := read.AddEdge(1, 88, 1, 1); err != nil {
		t.Fatal(err)
	}
	if ok, err := read.TryInlineBatch(sources, &b); ok || err != nil {
		t.Fatal("staged edge", ok, err)
	}
}

func TestPackedMutationAtSameSnapshot(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	read := g.BeginTxn()
	read.SetEpochLSN(^uint64(0))
	var b InlineBatch
	frontier := []EdgeView{{Edge: Edge{Target: 1}}}
	for _, target := range []uint64{11, 12, 13} {
		tx := g.BeginTxn()
		if err := tx.AddEdge(1, target, 1, 1); err != nil {
			t.Fatal(err)
		}
		if err := tx.Commit(t.Context()); err != nil {
			t.Fatal(err)
		}
		for range 2 {
			ok, err := read.TryInlineBatch(frontier, &b)
			if err != nil || !ok || b.Counts[0] != uint8(target-10) || b.Rows[0][target-11].Target != target {
				t.Fatal(target, ok, err, b.Counts)
			}
		}
	}
	tx := g.BeginTxn()
	if err := tx.RemoveEdge(1, 11, 1); err != nil {
		t.Fatal(err)
	}
	if err := tx.Commit(t.Context()); err != nil {
		t.Fatal(err)
	}
	if ok, err := read.TryInlineBatch(frontier, &b); err != nil || !ok || b.Counts[0] != 2 || b.Rows[0][0].Target == 11 {
		t.Fatal("removal", ok, err, b.Counts)
	}
}

func TestPackedIncrementalCommit(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	store := g.(*graphStore)
	add := func(src, dst, lsn uint64) {
		t.Helper()
		if err := store.ReplayEdgeAdd(src, dst, float32(lsn), 1, nil, lsn); err != nil {
			t.Fatal(err)
		}
	}
	add(1, 10, 1)
	add(1, 11, 2)
	add(2, 20, 3)
	read := g.BeginTxn()
	read.SetEpochLSN(3)
	srcs := []EdgeView{{Edge: Edge{Target: 1}}, {Edge: Edge{Target: 2}}}
	var b InlineBatch
	if ok, err := read.TryInlineBatch(srcs, &b); !ok || err != nil {
		t.Fatal(ok, err)
	}
	check := func(lsn uint64, mask uint8) {
		t.Helper()
		b = InlineBatch{}
		if got := store.cachedRows(srcs, &b, lsn, &packedRevisions{}); got != mask {
			t.Fatalf("LSN %d: hits %b want %b", lsn, got, mask)
		}
		for i, src := range srcs {
			if mask&(1<<i) == 0 {
				continue
			}
			want, err := store.NeighborsAtLSNWithProperties(src.Edge.Target, lsn)
			if err != nil || len(want) != int(b.Counts[i]) {
				t.Fatal(lsn, i, err, want, b.Counts)
			}
			for j, v := range want {
				if v.Edge != b.Rows[i][j] {
					t.Fatal(lsn, i, j, v.Edge, b.Rows[i][j])
				}
			}
		}
	}
	add(3, 30, 4)
	check(4, 3)
	if err := store.addEdgeInternal(nil, 1, 12, 5, 1, nil); err != nil {
		t.Fatal(err)
	}
	check(4, 2) // unconfirmed physical append
	store.RecordEdgeAddLSN(1, 12, 5, 1, nil, 5)
	check(5, 3)
	check(4, 2)
	if err := store.ReplayEdgeRemove(1, 10, 1, 6); err != nil {
		t.Fatal(err)
	}
	check(6, 3) // swap-delete moves the former tail to the first slot
	store.RecordEdgeAddLSN(1, 12, 99, 1, nil, 7)
	check(7, 2)
	read.SetEpochLSN(6)
	if ok, err := read.TryInlineBatch(srcs, &b); !ok || err != nil {
		t.Fatal(ok, err)
	}
	check(6, 3)
	check(7, 2) // the cached historical weight expires
	read.SetEpochLSN(7)
	if ok, err := read.TryInlineBatch(srcs, &b); !ok || err != nil {
		t.Fatal(ok, err)
	}
	tx := g.BeginTxn()
	for _, dst := range []uint64{13, 14} {
		if err := tx.AddEdge(1, dst, 1, 1); err != nil {
			t.Fatal(err)
		}
	}
	if err := tx.ApplyInMemoryAtLSN(8); err != nil {
		t.Fatal(err)
	}
	check(8, 2) // multi-edit fallback
	read.SetEpochLSN(8)
	if ok, err := read.TryInlineBatch(srcs, &b); !ok || err != nil {
		t.Fatal(ok, err)
	}
	check(8, 3)
	if err := store.ReplayNodeEdgeDrop(1, 9); err != nil {
		t.Fatal(err)
	}
	check(9, 2)
}

func TestPackedGenerationHistoryAndOverflow(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	store := g.(*graphStore)
	for i := uint64(1); i <= EdgePageInlineCapacity; i++ {
		if err := store.ReplayEdgeAdd(1, i+10, 1, 1, nil, i); err != nil {
			t.Fatal(err)
		}
	}
	tx := g.BeginTxn()
	tx.SetEpochLSN(10)
	frontier := []EdgeView{{Edge: Edge{Target: 1}}}
	var b InlineBatch
	if ok, err := tx.TryInlineBatch(frontier, &b); err != nil || !ok {
		t.Fatal(ok, err)
	}
	// A future end boundary must block promotion even when the last
	// visible version began before the historical read.
	store.RecordEdgeRemoveLSN(1, 11, 1, 20)
	if ok, err := tx.TryInlineBatch(frontier, &b); err != nil || !ok {
		t.Fatal(ok, err)
	}
	if store.cachedRows(frontier, &b, 20, &packedRevisions{}) != 0 {
		t.Fatal("expired row reused")
	}
	store.RecordEdgeAddLSN(1, 11, 1, 1, nil, 21)
	tx.SetEpochLSN(21)
	if ok, err := tx.TryInlineBatch(frontier, &b); err != nil || !ok {
		t.Fatal(ok, err)
	}
	if err := store.ReplayEdgeAdd(1, 30, 1, 1, nil, 22); err != nil {
		t.Fatal(err)
	}
	tx.SetEpochLSN(22)
	if ok, err := tx.TryInlineBatch(frontier, &b); err != nil || ok {
		t.Fatal("overflow must fall back", ok, err)
	}
	edges, err := tx.NeighborsOverlayWithProperties(1)
	if err != nil || len(edges) != EdgePageInlineCapacity+1 {
		t.Fatal(len(edges), err)
	}
}

func TestPackedConcurrentSnapshots(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tx := g.BeginTxn()
	if err := tx.AddEdge(1, 2, 1, 1); err != nil {
		t.Fatal(err)
	}
	if err := tx.Commit(t.Context()); err != nil {
		t.Fatal(err)
	}
	store := g.(*graphStore)
	store.RecordEdgeAddLSN(1, 2, 3, 1, nil, 10)
	store.RecordEdgeAddLSN(1, 2, 7, 1, nil, 20)
	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			read := g.BeginTxn()
			read.SetEpochLSN([]uint64{15, 25}[i%2])
			want := []float32{3, 7}[i%2]
			sources := []EdgeView{{Edge: Edge{Target: 1}}}
			var b InlineBatch
			<-start
			for range 500 {
				ok, err := read.TryInlineBatch(sources, &b)
				if !ok && err == nil {
					// Contention may request the regular overlay reader.
					rows, fallbackErr := read.NeighborsOverlayWithProperties(1)
					if fallbackErr != nil || len(rows) != 1 || rows[0].Edge.Weight != want {
						t.Errorf("snapshot %d fallback: %v %v", read.epochLSN, rows, fallbackErr)
						return
					}
					continue
				}
				if err != nil || !ok || b.Counts[0] != 1 || b.Rows[0][0].Weight != want {
					t.Errorf("snapshot %d: %v %v, got %v want %v", read.epochLSN, ok, err, b.Rows[0][0], want)
					return
				}
			}
		}()
	}
	close(start)
	wg.Wait()
}
