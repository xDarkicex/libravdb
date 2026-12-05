package libravdb

import (
	"context"
	"testing"
)

func BenchmarkScanPort(b *testing.B) {
	db := newSQLAggregateBenchmarkDB(b)
	defer db.Close()
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result, err := db.Query(ctx, "SELECT id, category FROM aggregate_bench WHERE category = 'category-01' ORDER BY id LIMIT 10")
		if err != nil || len(result.Results) != 10 {
			b.Fatalf("query: %v", err)
		}
	}
}
