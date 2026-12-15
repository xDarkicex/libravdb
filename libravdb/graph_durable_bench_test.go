package libravdb

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// One iteration is a complete fanout to distinct targets. Setup and close
// are outside the timer. Each group waits for synchronous epoch commit.
func BenchmarkDurableFanout(b *testing.B) {
	for _, name := range []string{"plain", "properties"} {
		b.Run(name, func(b *testing.B) {
			const n = 32768
			const width = 256
			batch, _ := benchEdgeRows(n)
			props := make([][]byte, width)
			if name == "plain" {
				props = nil
			} else {
				for i := range props {
					props[i] = []byte(`{"note":"durable graph property","page":321}`)
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for k := 0; k < b.N; k++ {
				b.StopTimer()
				path := filepath.Join(b.TempDir(), "graph.db")
				db, err := Open(WithStoragePath(path), WithMetrics(false), WithDurability(DurabilitySynchronous))
				if err != nil {
					b.Fatal(err)
				}
				s, err := db.NewSQLSession(context.Background())
				if err != nil {
					b.Fatal(err)
				}
				conflictSQL(b, db, "CREATE GRAPH TABLE bench_graph (id TEXT PRIMARY KEY)")
				conflictSQL(b, db, "CREATE EDGE TYPE IF NOT EXISTS BENCH_EDGE")
				conflictSQL(b, db, "INSERT INTO bench_graph (id) VALUES ('root')")
				for i := 0; i < n; i += width {
					conflictSQL(b, db, "INSERT INTO bench_graph (id) VALUES ('"+strings.Join(batch.Targets[i:i+width], "'),('")+"')")
				}
				provider := db.storage.(storage.WriteStatsProvider)
				stats := provider.WriteStats()
				before, err := os.Stat(path)
				if err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
				for i := 0; i < n; i += width {
					if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
						b.Fatal(err)
					}
					if err := s.AddGraphEdges(GraphEdgeBatch{SourceTables: batch.SourceTables[:width], Sources: batch.Sources[:width], Kinds: batch.Kinds[:width], TargetTables: batch.TargetTables[:width], Targets: batch.Targets[i : i+width], Properties: props}); err != nil {
						b.Fatal(err)
					}
					if err := s.Exec("COMMIT"); err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				end := provider.WriteStats()
				b.ReportMetric(float64(end.WALBytes-stats.WALBytes)/n, "wal-B/edge")
				b.ReportMetric(float64(end.Checkpoints-stats.Checkpoints), "checkpoints/op")
				after, err := os.Stat(path)
				if err != nil {
					b.Fatal(err)
				}
				b.ReportMetric(float64(after.Size()-before.Size())/n, "file-B/edge")
				s.Close()
				if err := db.Close(); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "edges/s")
		})
	}
}
