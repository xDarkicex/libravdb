package singlefile

import (
	"context"
	"github.com/xDarkicex/libravdb/internal/storage"
	"path/filepath"
	"testing"
)

// Isolate the direct graph writer, which queues requests for group commit.
// SQL epochs use CommitTxDurable and are measured by BenchmarkDurableFanout.
func BenchmarkGraphGroupCommit(b *testing.B) {
	db, err := New(filepath.Join(b.TempDir(), "group.db"), WithWALSync(true))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	e := db.(*Engine)
	rows := make([]storage.GraphEdgeOp, 128)
	for i := range rows {
		rows[i] = storage.GraphEdgeOp{Collection: "bench_graph", Src: 1, Tgt: uint64(i + 2), Kind: 1, Weight: 1}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := e.AppendGraphEdges(context.Background(), rows, nil, nil, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	b.ReportMetric(float64(e.WriteStats().WALBytes)/float64(b.N*len(rows)), "wal-B/edge")
}
