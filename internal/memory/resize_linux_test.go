package memory

import (
	"os"
	"path/filepath"
	"testing"
)

func BenchmarkMemoryMapGrow(b *testing.B) {
	const size = 8 << 20
	page := os.Getpagesize()
	m, err := NewMemoryMap(filepath.Join(b.TempDir(), "grow"), size, false)
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		if err := m.Resize(size); err != nil {
			b.Fatal(err)
		}
		data := m.Data()
		for j := 0; j < size; j += page {
			data[j] = 1
		}
		b.StartTimer()
		if err := m.Resize(size * 2); err != nil {
			b.Fatal(err)
		}
		data = m.Data()
		for j := 0; j < size; j += page {
			if data[j] != 1 {
				b.Fatal("lost data")
			}
		}
	}
}

func TestMemoryMapResizeAcrossPages(t *testing.T) {
	page := int64(os.Getpagesize())
	m, err := NewMemoryMap(filepath.Join(t.TempDir(), "map"), page+1, false)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.Data()[page] = 42
	for _, size := range []int64{page * 4, page + 1, page + 2, page * 3} {
		if err := m.Resize(size); err != nil {
			t.Fatal(err)
		}
		if err := m.Resize(0); err == nil {
			t.Fatal("accepted zero size")
		}
		data := m.Data()
		if int64(len(data)) != size || m.Size() != size || data[page] != 42 {
			t.Fatalf("invalid mapping after resize to %d", size)
		}
		if size > page+1 {
			data[size-1] = 99
		}
		info, err := os.Stat(m.Path())
		if err != nil || info.Size() != size {
			t.Fatalf("unexpected file after resize to %d: %v, %v", size, info, err)
		}
	}
}
