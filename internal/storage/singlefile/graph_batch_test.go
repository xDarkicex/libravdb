package singlefile

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"sync/atomic"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestEdgeBlockColumnsAndChangeOrder(t *testing.T) {
	rows := []storage.GraphEdgeOp{
		{Collection: "a", Src: 1, Tgt: 2, Weight: 0.5, Kind: 2, Properties: []byte{1, 2}},
		{Collection: "a", Src: 3, Tgt: 4, Weight: 1, Kind: 3},
		{Collection: "a", Src: 1, Tgt: 5, Weight: 1, Kind: 4, Properties: []byte{1, 3}},
		{Collection: "b", Src: 1, Tgt: 2, Weight: 1, Kind: 2},
	}
	e := new(Engine)
	f, n := e.edgeFrame(edgeRun{adds: rows}, e.nextLSN(), 1, 0)
	defer releaseWALFramePayloads([]walRecord{f})
	if n != 3 || e.nextLSN() != 4 || !isEdgeBlock(f) {
		t.Fatal("logical range or collection boundary")
	}
	c, err := decodeEdgeBlock(f.Payload)
	if err != nil {
		t.Fatal(err)
	}
	changes, err := prepareChanges([]walRecord{f})
	if err != nil {
		t.Fatal(err)
	}
	if len(changes.Rows) != n {
		t.Fatal("lost changes")
	}
	for i, row := range rows[:n] {
		if !reflect.DeepEqual(row, c.row(i)) || changes.Rows[i].LSN != uint64(i+1) || changes.Rows[i].Target != row.Tgt {
			t.Fatalf("row %d: %+v", i, c.row(i))
		}
	}
	for i := 0; i < len(f.Payload); i++ {
		if _, err := decodeEdgeBlock(f.Payload[:i]); err == nil {
			t.Fatalf("accepted truncation at %d", i)
		}
	}
	c.ends[0] = 255
	if _, err := decodeEdgeBlock(f.Payload); err == nil {
		t.Fatal("accepted invalid property offset")
	}
}

func TestGraphGroupDelay(t *testing.T) {
	e := new(Engine)
	graph := batchEntry{graphWork: 1}
	for _, tc := range []struct {
		name      string
		queue     []batchEntry
		immediate bool
		solo      uint8
	}{
		{"isolated graph", []batchEntry{graph}, true, 0},
		{"record", []batchEntry{{}}, false, 0},
		{"serial records", []batchEntry{{}}, true, 2},
		{"new peer", []batchEntry{{}, {}}, false, 2},
		{"graph writers", []batchEntry{graph, graph}, false, 0},
		{"mixed writers", []batchEntry{graph, {}}, false, 0},
	} {
		e.batchBuffer.soloFlushes = tc.solo
		e.batchBuffer.entries = tc.queue
		e.batchBuffer.pendingWaiters = int32(len(tc.queue))
		want := adaptiveGroupCommitWindow(e.batchBuffer.pendingWaiters)
		if tc.immediate {
			want = 0
		}
		if got := e.defaultGroupCommitDelay(); got != want {
			t.Errorf("%s: got %v want %v", tc.name, got, want)
		}
	}
}

func TestIsolatedGraphSyncBoundary(t *testing.T) {
	for _, fail := range []bool{false, true} {
		t.Run(map[bool]string{false: "success", true: "error"}[fail], func(t *testing.T) {
			db, err := New(filepath.Join(t.TempDir(), "single-edge.db"), WithWALSync(true))
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			e := db.(*Engine)
			var synced atomic.Bool
			var published atomic.Uint64
			fault := errors.New("single-edge sync failure")
			e.walSyncFn = func(f *os.File) error {
				if fail {
					return fault
				}
				if err := f.Sync(); err != nil {
					return err
				}
				synced.Store(true)
				return nil
			}
			defer func() { e.walSyncFn = nil }()
			lsn, err := e.AppendGraphEdges(t.Context(), []storage.GraphEdgeOp{{Collection: "g", Src: 1, Tgt: 2}}, nil, nil, func(n uint64) {
				if !synced.Load() {
					t.Error("graph visible before successful sync")
				}
				published.Store(n)
			})
			if fail {
				if !errors.Is(err, fault) || lsn != 0 || published.Load() != 0 {
					t.Fatalf("lsn %d published %d err %v", lsn, published.Load(), err)
				}
			} else if err != nil || lsn == 0 || published.Load() != lsn {
				t.Fatalf("lsn %d published %d err %v", lsn, published.Load(), err)
			}
		})
	}
}

func TestGraphGroupSyncFailure(t *testing.T) {
	db, err := New(filepath.Join(t.TempDir(), "graph.db"), WithWALSync(true))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	e := db.(*Engine)
	fault := errors.New("graph sync")
	e.walSyncFn = func(*os.File) error { return fault }
	defer func() { e.walSyncFn = nil }()
	rows := make([]storage.GraphEdgeOp, batchSize/2)
	for i := range rows {
		rows[i] = storage.GraphEdgeOp{Collection: "g", Src: 1, Tgt: uint64(i + 2)}
	}
	if graphFlushWork(rows, nil, nil) != batchSize/2 || graphFlushWork([]storage.GraphEdgeOp{{Properties: make([]byte, 1<<20)}}, nil, nil) < batchSize/2 {
		t.Fatal("flush threshold")
	}
	published := false
	_, err = e.AppendGraphEdges(context.Background(), rows, nil, nil, func(uint64) { published = true })
	if !errors.Is(err, fault) || published {
		t.Fatalf("published=%t err=%v", published, err)
	}
}

func TestGraphBlocksAcrossCommits(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	rows := make([]storage.GraphEdgeOp, 128)
	for i := range rows {
		rows[i] = storage.GraphEdgeOp{Collection: "rows", Src: 1, Tgt: uint64(i + 2), Kind: 1, Weight: 1}
	}
	var published uint64
	commit, err := e.AppendGraphEdges(context.Background(), rows, nil, nil, func(lsn uint64) { published = lsn })
	if err != nil || commit == 0 || published != commit {
		t.Fatalf("commit %d publication %d: %v", commit, published, err)
	}
	page := feedRead(t, e, cursor, 256)
	if len(page.Rows.Targets) != len(rows) {
		t.Fatalf("direct changes %d", len(page.Rows.Targets))
	}
	for i, row := range rows {
		if page.Rows.Targets[i] != row.Tgt || page.Rows.MutationLSNs[i] != commit-uint64(len(rows)-i) {
			t.Fatalf("direct mutation %d", i)
		}
	}
	ops := []storage.TxOperation{
		{Type: storage.TxOperationGraphEdgeAdd, Collection: "rows", EdgeSrc: 1, EdgeTgt: 2},
		{Type: storage.TxOperationGraphEdgeAdd, Collection: "rows", EdgeSrc: 1, EdgeTgt: 3},
		{Type: storage.TxOperationGraphEdgeRemove, Collection: "rows", EdgeSrc: 1, EdgeTgt: 2},
		{Type: storage.TxOperationPut, Collection: "rows", ID: "record", Vector: []float32{1}},
		{Type: storage.TxOperationGraphEdgeAdd, Collection: "rows", EdgeSrc: 2, EdgeTgt: 3},
		{Type: storage.TxOperationGraphEdgeAdd, Collection: "rows", EdgeSrc: 3, EdgeTgt: 4},
	}
	receipt, err := e.CommitTxDurable(context.Background(), ops)
	if err != nil {
		t.Fatal(err)
	}
	next := page.Next
	for i, op := range []string{"edge_add", "edge_add", "edge_remove", "record_put", "edge_add", "edge_add"} {
		page = feedRead(t, e, next, 1)
		if len(page.Rows.Operations) != 1 || page.Rows.Operations[0] != op || page.Rows.MutationLSNs[0] != receipt.CommitLSN-uint64(len(ops)-i) {
			t.Fatalf("change %d: %+v", i, page.Rows)
		}
		next = page.Next
	}
}

type edgeReplayLog struct {
	storage.GraphRecoveryTarget
	rows    []storage.GraphEdgeOp
	commits []uint64
}

func (l *edgeReplayLog) ReplayEdgeAdd(src, tgt uint64, weight float32, kind uint8, props []byte, commit uint64) error {
	l.rows = append(l.rows, storage.GraphEdgeOp{Collection: "rows", Src: src, Tgt: tgt, Weight: weight, Kind: kind, Properties: append([]byte(nil), props...)})
	l.commits = append(l.commits, commit)
	return nil
}

func TestEdgeBlockRefreshAndDeferredReplay(t *testing.T) {
	path := filepath.Join(t.TempDir(), "shared.db")
	writer := coordinationEngine(t, path)
	if err := writer.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		t.Fatal(err)
	}
	reader := coordinationEngine(t, path)
	live := new(edgeReplayLog)
	reader.SetGraphRecoveryTarget("rows", live)
	rows := []storage.GraphEdgeOp{
		{Collection: "rows", Src: 1, Tgt: 2, Weight: 1, Kind: 2},
		{Collection: "rows", Src: 2, Tgt: 3, Weight: 0.5, Kind: 1, Properties: []byte{1, '{', '}'}},
		{Collection: "rows", Src: 4, Tgt: 5, Weight: 1, Kind: 3},
	}
	single, err := writer.AppendGraphEdges(context.Background(), rows[:1], nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	batch, err := writer.AppendGraphEdges(context.Background(), rows[1:], nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	check := func(log *edgeReplayLog) {
		t.Helper()
		if !reflect.DeepEqual(log.rows, rows) || !reflect.DeepEqual(log.commits, []uint64{single, batch, batch}) {
			t.Fatalf("unexpected replay %+v", log)
		}
	}
	if err := reader.refreshIfBehind(); err != nil {
		t.Fatal(err)
	}
	check(live)
	if err := reader.Close(); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, path)
	deferred := new(edgeReplayLog)
	reopened.SetGraphRecoveryTarget("rows", deferred)
	check(deferred)
}
