package memory

import (
	"os"
	"path/filepath"
	"testing"
)

func BenchmarkMappedFirstTouch(b *testing.B) {
	const size = 32 << 20
	path := filepath.Join(b.TempDir(), "vectors.bin")
	buf := make([]byte, size)
	for i := 0; i < size; i += 4096 {
		buf[i] = 1
	}
	if err := os.WriteFile(path, buf, 0600); err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		m, err := NewMemoryMap(path, 0, true)
		if err != nil {
			b.Fatal(err)
		}
		data := m.Data()
		sum := 0
		for i := 0; i < len(data); i += 4096 {
			sum += int(data[i])
		}
		if err := m.Close(); err != nil {
			b.Fatal(err)
		}
		if sum != size/4096 {
			b.Fatal(sum)
		}
	}
}
