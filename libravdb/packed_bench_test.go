package libravdb

import (
	"bytes"
	"context"
	"fmt"
	"testing"
)

// BenchmarkPackedEpoch measures only fresh JSON ingestion through commit.
// Generate inputs once and use a fresh database each iteration.
func BenchmarkPackedEpoch(b *testing.B) {
	benchmarkPackedRows(b, 65536)
}

func BenchmarkPackedSymbolVolume(b *testing.B) {
	benchmarkPackedRows(b, 1066981)
}

func benchmarkPackedRows(b *testing.B, total int) {
	b.StopTimer()
	const rows = 4096
	batches := make([][]byte, (total+rows-1)/rows)
	for j := range batches {
		var buf bytes.Buffer
		buf.WriteByte('[')
		for i := range min(rows, total-j*rows) {
			if i != 0 {
				buf.WriteByte(',')
			}
			fmt.Fprintf(&buf, `{"id":"node%08d","title":"symbol%d","val":%d}`, j*rows+i, i, i)
		}
		buf.WriteByte(']')
		batches[j] = buf.Bytes()
	}
	b.ReportAllocs()
	for range b.N {
		db, err := Open(WithStoragePath(b.TempDir()+"/packed.db"), WithMetrics(false))
		if err != nil {
			b.Fatal(err)
		}
		s, err := db.NewSQLSession(context.Background())
		if err != nil {
			b.Fatal(err)
		}
		if err = s.Exec("CREATE GRAPH TABLE nodes (id TEXT PRIMARY KEY, title TEXT NOT NULL, val INTEGER)"); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		for _, buf := range batches {
			if err = s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
				b.Fatal(err)
			}
			if err = s.UpsertRowsJSON("nodes", buf); err != nil {
				b.Fatal(err)
			}
			if err = s.Exec("COMMIT"); err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()
		if err = s.Close(); err != nil {
			b.Fatal(err)
		}
		if err = db.Close(); err != nil {
			b.Fatal(err)
		}
	}
}
