package libravdb

import (
	"bytes"
	"context"
	"encoding/binary"
	"hash/crc32"
	"path/filepath"
	"slices"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

type snapshotProbe struct {
	*indexPersistenceBridge
	corrupt, stale, wrongVector bool
	attempted, rebuilt          int
}

func (p *snapshotProbe) DeserializeIndex(name string, data []byte, c *storage.CollectionConfig) error {
	p.attempted++
	if p.corrupt {
		// Damage the graph after the storage layer verified the enclosing chunk.
		data = bytes.Clone(data)
		data[len(data)-1] ^= 1
	}
	if p.stale || p.wrongVector {
		// Change an ID or a float without changing graph size or invalidating the checksum.
		data = bytes.Clone(data)
		i := bytes.Index(data, []byte("vec_0"))
		if i < 0 {
			panic("fixture missing vec_0")
		}
		if p.stale {
			data[i] = 'x'
		} else {
			// The dimension follows the ID, then the first little-endian float.
			data[i+len("vec_0")+4] ^= 1
		}
		binary.LittleEndian.PutUint32(data[20:], crc32.ChecksumIEEE(data[24:]))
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
	}{{"valid", 0}, {"corrupt", 1}, {"stale", 1}, {"wrong-vector", 1}} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "test.db")
			createAndCompact(t, context.Background(), path, restartBenchConfig{count: 100, dim: 16, indexType: HNSW})
			p := &snapshotProbe{indexPersistenceBridge: &indexPersistenceBridge{cache: make(map[string]index.Index)}, corrupt: tc.name == "corrupt", stale: tc.name == "stale", wrongVector: tc.name == "wrong-vector"}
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

func TestHNSWSharedCheckpointVectors(t *testing.T) {
	ctx := context.Background()
	for _, unit := range []bool{true, false} {
		path := filepath.Join(t.TempDir(), "shared.db")
		createAndCompact(t, ctx, path, restartBenchConfig{count: 513, dim: 16, indexType: HNSW, unitVectors: unit})
		open := func() (*Database, *Collection) {
			db, err := Open(WithStoragePath(path))
			if err != nil {
				t.Fatal(err)
			}
			col, err := db.GetCollection("restart_bench")
			if err != nil {
				db.Close()
				t.Fatal(err)
			}
			return db, col
		}
		db, col := open()
		profile := col.DebugRawVectorStoreProfile()
		want := 0
		if unit {
			want = 513
		}
		if profile["shared_vector_count"] != want || profile["local_vector_count"] != 513-want {
			db.Close()
			t.Fatalf("unit=%v profile=%v", unit, profile)
		}
		rec, err := col.Get(ctx, "vec_0")
		if err != nil {
			t.Fatal(err)
		}
		results, err := col.Search(ctx, rec.Vector, 1)
		if err != nil || len(results.Results) != 1 || results.Results[0].ID != "vec_0" {
			t.Fatalf("search %v %v", results, err)
		}
		if !slices.Equal(results.Results[0].Vector, rec.Vector) {
			t.Fatal("search returned index-normalized data instead of the stored vector")
		}
		results.Results[0].Vector[0] += 1
		again, err := col.Search(ctx, rec.Vector, 1)
		if err != nil || len(again.Results) != 1 || !slices.Equal(again.Results[0].Vector, rec.Vector) || again.Results[0].Score != results.Results[0].Score {
			t.Fatalf("mutating search result changed subsequent search: %v", err)
		}
		if err := col.Update(ctx, "vec_0", rec.Vector, nil); err != nil {
			t.Fatal(err)
		}
		if err := col.Delete(ctx, "vec_1"); err != nil {
			t.Fatal(err)
		}
		if err := db.storage.(interface{ Compact() error }).Compact(); err != nil {
			t.Fatal(err)
		}
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		db, col = open()
		count, err := col.Count(ctx)
		if err != nil || count != 512 {
			t.Fatalf("count %d %v", count, err)
		}
		results, err = col.Search(ctx, rec.Vector, 1)
		if err != nil || len(results.Results) != 1 || results.Results[0].ID != "vec_0" {
			t.Fatalf("second search %v %v", results, err)
		}
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
