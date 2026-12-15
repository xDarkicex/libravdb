package hnsw

import (
	"bytes"
	"context"
	"encoding/binary"
	"hash/crc32"
	"os"
	"runtime"
	"slices"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func TestHNSWSnapshotRecovery(t *testing.T) {
	ctx := context.Background()
	fresh := func() *Index {
		h, err := NewHNSW(&Config{Dimension: 2, M: 8, EfConstruction: 32, EfSearch: 16, ML: 1, Metric: util.L2Distance})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := h.Close(); err != nil {
				t.Error(err)
			}
		})
		return h
	}
	source := fresh()
	for i, id := range []string{"a", "b", "c"} {
		if err := source.Insert(ctx, &VectorEntry{ID: id, Vector: []float32{float32(i), 1}}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := source.SerializeToBytes()
	if err != nil {
		t.Fatal(err)
	}
	target := fresh()
	le := binary.LittleEndian
	legacy := bytes.Clone(data)
	le.PutUint32(legacy[8:], FormatVersion)
	le.PutUint32(legacy[20:], source.calculateCRC32())
	if err := fresh().DeserializeFromBytes(ctx, legacy); err != nil {
		t.Fatalf("legacy checkpoint: %v", err)
	}
	flipped := bytes.Clone(data)
	flipped[66] ^= 1 // A finite vector change detectable only by the full checksum.
	if err := target.DeserializeFromBytes(ctx, flipped); err == nil {
		t.Fatal("accepted damaged vector")
	}

	// Each fixture node has a one-byte ID, two floats and 17 bytes of framing.
	const links = 52 + 3*26
	for name, offset := range map[string]int{
		"magic": 0, "version": 8, "checksum": 20, "slots": 48, "marker": 52,
		"ordinal": 53, "ID length": 57, "dimension": 62, "level": 74,
		"link tables": links, "degree": links + 16, "target": links + 20,
		"entry": len(data) - 4,
	} {
		t.Run(name, func(t *testing.T) {
			bad := bytes.Clone(data)
			bad[offset] ^= 255
			if offset >= 24 {
				le.PutUint32(bad[20:], crc32.ChecksumIEEE(bad[24:]))
			}
			if err := target.DeserializeFromBytes(ctx, bad); err == nil || target.nodes.Len() != 0 {
				t.Fatal("accepted or published malformed snapshot")
			}
		})
	}
	for i := 24; i < len(data); i++ {
		bad := bytes.Clone(data[:i])
		le.PutUint32(bad[20:], crc32.ChecksumIEEE(bad[24:]))
		if err := target.DeserializeFromBytes(ctx, bad); err == nil {
			t.Fatalf("accepted truncation at %d", i)
		}
	}
	if err := target.DeserializeFromBytes(ctx, data); err != nil {
		t.Fatal(err)
	}
	clear(data)
	// Reconstruct expected incoming edges independently in source order.
	for dst := 0; dst < target.nodes.Len(); dst++ {
		node := target.nodes.Get(uint32(dst))
		for level := 0; level <= node.Level; level++ {
			var want []uint32
			for src := 0; src < target.nodes.Len(); src++ {
				if slices.Contains(target.getNodeLinks(target.nodes.Get(uint32(src)), level), uint32(dst)) {
					want = append(want, uint32(src))
				}
			}
			if got := target.getNodeBacklinks(node, level); !slices.Equal(got, want) {
				t.Fatalf("node %d level %d backlinks %v, want %v", dst, level, got, want)
			}
		}
	}
	runtime.GC()
	results, err := target.Search(ctx, []float32{1, 1}, 3, nil)
	if err != nil || len(results) != 3 || results[0].ID != "b" {
		t.Fatalf("search after GC: %v %v", results, err)
	}
	if err := target.Delete(ctx, "b"); err != nil {
		t.Fatal(err)
	}
	if err := target.Insert(ctx, &VectorEntry{ID: "d", Vector: []float32{4, 1}}); err != nil {
		t.Fatal(err)
	}
}

func TestHNSWSharedVectorLifetime(t *testing.T) {
	ctx := context.Background()
	fresh := func() *Index {
		h, err := NewHNSW(&Config{Dimension: 2, M: 8, EfConstruction: 32, EfSearch: 16, ML: 1, Metric: util.L2Distance})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := h.Close(); err != nil {
				t.Error(err)
			}
		})
		return h
	}
	dir := t.TempDir()
	t.Cleanup(func() {
		files, err := os.ReadDir(dir)
		if err != nil || len(files) != 0 {
			t.Errorf("mapping files after close: %v, err=%v", files, err)
		}
	})
	src, dst := fresh(), fresh()
	for i, id := range []string{"same", "different", "missing"} {
		if err := src.Insert(ctx, &VectorEntry{ID: id, Vector: []float32{float32(i + 1), 2}}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := src.SerializeToBytes()
	if err != nil {
		t.Fatal(err)
	}
	records := map[string][]float32{"same": {1, 2}, "different": {4, 4}}
	if err := dst.RestoreWithVectors(ctx, data, func(id string, _ []float32) ([]float32, error) { return records[id], nil }); err != nil {
		t.Fatal(err)
	}
	if &dst.nodes.Get(0).Vector[0] != &records["same"][0] || dst.sharedCount != 1 || dst.rawVectorStore.Profile().VectorCount != 2 {
		t.Fatal("unexpected shared or local vector ownership")
	}
	mapped := fresh()
	if err := mapped.RestoreWithVectors(ctx, data, func(id string, _ []float32) ([]float32, error) { return records[id], nil }); err != nil {
		t.Fatal(err)
	}
	if err := mapped.EnableMemoryMapping(dir); err != nil {
		t.Fatal(err)
	}
	clear(data)
	clear(records)
	runtime.GC()
	if mapped.sharedCount != 0 {
		t.Fatal("mapped nodes still retain checkpoint arrays")
	}
	for i := range 3 {
		if !slices.Equal(mapped.nodes.Get(uint32(i)).Vector, []float32{float32(i + 1), 2}) {
			t.Fatalf("wrong mapped vector at ordinal %d", i)
		}
	}
	results, err := dst.Search(ctx, []float32{1, 2}, 3, nil)
	if err != nil || len(results) != 3 || results[0].ID != "same" {
		t.Fatalf("search %v %v", results, err)
	}
	results[0].Vector[0] = 99
	if dst.nodes.Get(0).Vector[0] != 1 {
		t.Fatal("search result aliases checkpoint data")
	}
	if err := dst.Delete(ctx, "same"); err != nil {
		t.Fatal(err)
	}
	dst.reclamation.tryReclaim(dst)
	if dst.RawVectorStoreProfile()["shared_vector_count"] != 0 {
		t.Fatal("retired node kept checkpoint data")
	}
}
