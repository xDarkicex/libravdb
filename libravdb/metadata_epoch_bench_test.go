package libravdb

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"
)

var metadataClock = func() int64 { return time.Now().UnixNano() }

func metadataTiming(b *testing.B, run func(int)) {
	b.Helper()
	samples := make([]int64, b.N)
	for i := range 16 {
		run(i)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		start := metadataClock()
		run(i)
		samples[i] = metadataClock() - start
	}
	b.StopTimer()
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	for _, p := range []int{500, 950, 990, 999} {
		b.ReportMetric(float64(samples[(b.N*p-1)/1000])/1000, fmt.Sprintf("p%.1f-us", float64(p)/10))
	}
}
func BenchmarkMetadataEpoch(b *testing.B) {
	db, err := Open(WithStoragePath(filepath.Join(b.TempDir(), "bench.lvdb")), WithDurability(DurabilitySynchronous), WithMetrics(false))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	defer s.Close()
	query := func(sql string) {
		if _, err := s.Query(sql); err != nil {
			b.Fatal(err)
		}
	}
	query("CREATE GRAPH TABLE items (id TEXT PRIMARY KEY, title TEXT, keep TEXT, other TEXT)")
	const n = 1024
	rows := make([]string, n)
	ops := make([]txMutation, n)
	for i := range rows {
		id := fmt.Sprintf("r%04d", (i*73)%n)
		rows[i] = fmt.Sprintf(`{"id":"%s","title":"same","keep":"retained","other":"value"}`, id)
		ops[i] = txMutation{collection: "items", id: id, kind: txMutationUpdate, metadata: map[string]any{"title": "same"}}
	}
	put := func(data []byte) {
		query("BEGIN EPOCH TRANSACTION")
		if err := s.UpsertRowsJSON("items", data); err != nil {
			b.Fatal(err)
		}
		query("COMMIT")
	}
	put([]byte("[" + strings.Join(rows, ",") + "]"))
	col, err := db.GetCollection("items")
	if err != nil {
		b.Fatal(err)
	}
	for _, v := range []string{"same", "changed"} {
		b.Run(v, func(b *testing.B) {
			for i := range ops {
				ops[i].metadata["title"] = v
			}
			metadataTiming(b, func(i int) {
				f := bulkMetadataUpdates(col, "items", ops)
				if f == nil {
					b.Fatal("bulk fallback")
					return
				}
				if f.entries[0].current.Metadata["title"] != v || f.entries[0].current.Metadata["keep"] != "retained" {
					b.Fatal("merge mismatch")
				}
				f.close()
			})
		})
	}
	for _, mode := range []string{"durable", "alternating"} {
		b.Run(mode, func(b *testing.B) {
			for i, op := range ops {
				rows[i] = fmt.Sprintf(`{"id":"%s","title":"same"}`, op.id)
			}
			data := []byte("[" + strings.Join(rows, ",") + "]")
			batches := [2][]byte{data, data}
			if mode == "alternating" {
				batches[0] = []byte(strings.ReplaceAll(string(data), "same", "diff"))
			}
			metadataTiming(b, func(i int) { put(batches[i%2]) })
			row, err := col.Get(context.Background(), "r0000")
			want := "same"
			if mode == "alternating" && b.N%2 == 1 {
				want = "diff"
			}
			if err != nil || row.Metadata["keep"] != "retained" || row.Metadata["title"] != want {
				b.Fatal("durable mismatch", err)
			}
		})
	}
}
