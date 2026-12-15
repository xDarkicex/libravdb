package hnsw

import (
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/util"
	"golang.org/x/sys/unix"
)

func mappedBuildFixture(t testing.TB) (*Index, [][]float32) {
	const n = 128
	h, err := NewHNSW(&Config{Dimension: 768, M: 8, EfConstruction: 32, EfSearch: 16, ML: 1, Metric: util.L2Distance, RandomSeed: 42, RawStoreCap: n})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { h.Close() })
	vectors := generateTestVectors(n, 768)
	for i, v := range vectors {
		if err := h.Insert(t.Context(), &VectorEntry{ID: strconv.Itoa(i), Vector: v}); err != nil {
			t.Fatal(err)
		}
	}
	return h, vectors
}

func TestMappedRawRoundTrip(t *testing.T) {
	h, vectors := mappedBuildFixture(t)
	s, err := h.createMmapRawVectorStore(filepath.Join(t.TempDir(), "vectors"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.mmap.Close()
	defer s.Close()
	for i, v := range vectors {
		got, err := s.Get(VectorRef{Slot: uint32(i), Kind: VectorEncodingRaw, Valid: true})
		if err != nil || !slices.Equal(got, v) {
			t.Fatalf("slot %d: mismatch, err=%v", i, err)
		}
	}
}

func BenchmarkMappedRawBuild(b *testing.B) {
	h, _ := mappedBuildFixture(b)
	path := filepath.Join(b.TempDir(), "vectors")
	b.ReportAllocs()
	for b.Loop() {
		s, err := h.createMmapRawVectorStore(path)
		if err != nil {
			b.Fatal(err)
		}
		s.Close()
		s.mmap.Close()
	}
}

func TestMappedCompressedOrdinals(t *testing.T) {
	h, vectors := mappedBuildFixture(t)
	for i := range vectors {
		if i%2 == 1 {
			h.nodes.Get(uint32(i)).CompressedVector = []byte{byte(i)}
		}
	}
	m, err := h.createMmapCompressedVectorStore(filepath.Join(t.TempDir(), "codes"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	data := m.Data()
	if len(data) != len(vectors) {
		t.Fatal("wrong mapped length")
	}
	for i, v := range data {
		node := h.nodes.Get(uint32(i))
		if i%2 == 0 {
			if v != 0 || node.CompressedVector != nil {
				t.Fatalf("missing slot %d", i)
			}
		} else if v != byte(i) || &node.CompressedVector[0] != &data[i] {
			t.Fatalf("wrong slot %d", i)
		}
		node.CompressedVector = nil
	}
}

// BenchmarkColdMappedSearch keeps the graph resident and wires nodes directly
// to read-only pages for this benchmark only. EnableMemoryMapping normally
// caches raw copies, which would hide page faults from Search.
func BenchmarkColdMappedSearch(b *testing.B) {
	h, vectors := mappedBuildFixture(b)
	path := filepath.Join(b.TempDir(), "vectors")
	store, err := h.createMmapRawVectorStore(path)
	if err != nil {
		b.Fatal(err)
	}
	defer store.Close()
	defer store.mmap.Close()
	f, err := os.Open(path)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	if err := f.Sync(); err != nil {
		b.Fatal(err)
	}
	data := store.mmap.Data()
	dim := len(vectors[0])
	for i := range vectors {
		node := h.nodes.Get(uint32(i))
		defer node.setVector(node.Vector)
		node.setVector(unsafe.Slice((*float32)(unsafe.Pointer(&data[i*dim*4])), dim))
	}
	pages := make([]byte, (len(data)+os.Getpagesize()-1)/os.Getpagesize())
	for _, tc := range []struct {
		name   string
		advice int
	}{{"Default", unix.MADV_NORMAL}, {"Random", unix.MADV_RANDOM}} {
		b.Run(tc.name, func(b *testing.B) {
			if err := unix.Madvise(data, tc.advice); err != nil {
				b.Fatal(err)
			}
			for i := 0; b.Loop(); i++ {
				b.StopTimer()
				if err := unix.Madvise(data, unix.MADV_DONTNEED); err != nil {
					b.Fatal(err)
				}
				if err := unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED); err != nil {
					b.Fatal(err)
				}
				_, _, errno := unix.Syscall(unix.SYS_MINCORE, uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)), uintptr(unsafe.Pointer(&pages[0])))
				if errno != 0 {
					b.Fatal(errno)
				}
				for _, p := range pages {
					if p&1 != 0 {
						b.Skip("pages still resident; use disk-backed TMPDIR")
					}
				}
				b.StartTimer()
				results, err := h.Search(b.Context(), vectors[i%len(vectors)], 10, nil)
				if err != nil || len(results) != 10 {
					b.Fatalf("search returned %d results: %v", len(results), err)
				}
			}
		})
	}
}
