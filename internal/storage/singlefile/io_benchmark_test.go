package singlefile

import (
	"path/filepath"
	"strconv"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func BenchmarkStoreIO(b *testing.B) {
	db, err := New(filepath.Join(b.TempDir(), "io.libravdb"), WithWALSync(false))
	if err != nil {
		b.Fatal(err)
	}
	e := db.(*Engine)
	defer e.Close()
	c, err := e.CreateCollection("vectors", &storage.CollectionConfig{Dimension: 128, Metric: 2, RawVectorStore: "memory", RawStoreCap: 512})
	if err != nil {
		b.Fatal(err)
	}
	v := make([]float32, 128)
	for i := range 256 {
		if err := c.Insert(b.Context(), &index.VectorEntry{ID: strconv.Itoa(i), Vector: v}); err != nil {
			b.Fatal(err)
		}
	}
	b.Run("CommitLock", func(b *testing.B) {
		for b.Loop() {
			if err := e.lockFile(); err != nil {
				b.Fatal(err)
			}
			e.unlockFile()
		}
	})
	b.Run("CompactScan", func(b *testing.B) {
		for b.Loop() {
			data, err := e.collectCommittedGraphWALLocked()
			if err != nil || len(data) != 0 {
				b.Fatalf("unexpected graph WAL: %d bytes, %v", len(data), err)
			}
		}
	})
	b.Run("Refresh", func(b *testing.B) {
		for b.Loop() {
			if err := e.refreshIfBehind(); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("ReplayCheckpointed", func(b *testing.B) {
		for b.Loop() {
			before := e.replayedTxs
			if err := e.replayWALFrom(^uint64(0), 3*int64(pageSize)); err != nil {
				b.Fatal(err)
			}
			if e.replayedTxs == before {
				b.Fatal("empty replay")
			}
		}
	})
}
