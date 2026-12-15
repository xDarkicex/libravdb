package singlefile

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func BenchmarkReadBatch(b *testing.B) {
	const block = 16 << 10
	const batch = 8 * block
	path := filepath.Join(b.TempDir(), "batch.db")
	data := make([]byte, 16<<20)
	for i := 0; i < len(data); i += block {
		data[i] = byte(i / block)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		b.Fatal(err)
	}
	buf := make([]byte, batch)
	f, err := os.Open(path)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	for _, width := range []int{block, batch} {
		b.Run(strconv.Itoa(width), func(b *testing.B) {
			pos := 0
			b.SetBytes(batch)
			for b.Loop() {
				for i := 0; i < batch; i += width {
					if _, err := f.ReadAt(buf[i:i+width], int64(pos+i)); err != nil {
						b.Fatal(err)
					}
				}
				for i := 0; i < batch; i += block {
					if buf[i] != data[pos+i] {
						b.Fatal("wrong offset")
					}
				}
				pos = (pos + batch) % len(data)
			}
		})
	}
}
