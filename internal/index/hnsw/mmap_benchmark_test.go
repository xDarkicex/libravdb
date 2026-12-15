package hnsw

import (
	"path/filepath"
	"strconv"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func mappingBenchmarkIndex(b *testing.B, dim int) *Index {
	b.Helper()
	h, err := NewHNSW(&Config{Dimension: dim, M: 16, EfConstruction: 64, EfSearch: 50, ML: 0.5, Metric: util.L2Distance, RandomSeed: 42})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { h.Close() })
	for i := range 512 {
		v := make([]float32, dim)
		v[i%dim] = float32(i + 1)
		if err := h.Insert(b.Context(), &VectorEntry{ID: strconv.Itoa(i), Vector: v}); err != nil {
			b.Fatal(err)
		}
	}
	return h
}

func BenchmarkBuildCompressedMapping(b *testing.B) {
	h := mappingBenchmarkIndex(b, 128)
	path := filepath.Join(b.TempDir(), "compressed.mmap")
	// The default layout has one byte per ordinal. Restore heap slices
	// before unmapping because the builder redirects them into the view.
	codes := make([]byte, h.nodes.Len())
	for i := range codes {
		codes[i] = byte(i)
	}
	for b.Loop() {
		for i := range codes {
			if n := h.nodes.Get(uint32(i)); n != nil {
				n.CompressedVector = codes[i : i+1]
			}
		}
		m, err := h.createMmapCompressedVectorStore(path)
		if err != nil {
			b.Fatal(err)
		}
		for i := range codes {
			if n := h.nodes.Get(uint32(i)); n != nil {
				n.CompressedVector = nil
			}
		}
		if err := m.Close(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkBuildRawMapping(b *testing.B) {
	const dim = 128
	h := mappingBenchmarkIndex(b, dim)
	path := filepath.Join(b.TempDir(), "raw.mmap")
	b.SetBytes(512 * dim * 4)
	for b.Loop() {
		s, err := h.createMmapRawVectorStore(path)
		if err != nil {
			b.Fatal(err)
		}
		if err := s.Close(); err != nil {
			b.Fatal(err)
		}
		if err := s.mmap.Close(); err != nil {
			b.Fatal(err)
		}
	}
}
