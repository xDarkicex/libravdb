package libravdb

import (
	"bytes"
	"context"
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

type snapshotProbe struct {
	*indexPersistenceBridge
	corrupt            bool
	attempted, rebuilt int
}

func (p *snapshotProbe) DeserializeIndex(name string, data []byte, c *storage.CollectionConfig) error {
	p.attempted++
	if p.corrupt {
		// Damage the graph after the storage layer verified the enclosing chunk.
		data = bytes.Clone(data)
		data[len(data)-1] ^= 1
	}
	return p.indexPersistenceBridge.DeserializeIndex(name, data, c)
}

func (p *snapshotProbe) RebuildIndex(name string, c *storage.CollectionConfig) error {
	p.rebuilt++
	return p.indexPersistenceBridge.RebuildIndex(name, c)
}

func TestHNSWSnapshotFallback(t *testing.T) {
	for _, tc := range []struct {
		name     string
		rebuilds int
	}{{"valid", 0}, {"corrupt", 1}} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "test.db")
			createAndCompact(t, context.Background(), path, restartBenchConfig{count: 100, dim: 16, indexType: HNSW})
			p := &snapshotProbe{indexPersistenceBridge: &indexPersistenceBridge{cache: make(map[string]index.Index)}, corrupt: tc.rebuilds != 0}
			defer p.closeCachedIndexes()
			engine, err := singlefile.New(path, singlefile.WithIndexSnapshotProvider(p))
			if err != nil {
				t.Fatal(err)
			}
			defer engine.Close()
			if p.attempted != 1 || p.rebuilt != tc.rebuilds {
				t.Fatalf("attempts %d, rebuilds %d", p.attempted, p.rebuilt)
			}
			if idx := p.cache["restart_bench"]; idx == nil || idx.Size() != 100 {
				t.Fatal("incomplete recovered index")
			}
		})
	}
}
