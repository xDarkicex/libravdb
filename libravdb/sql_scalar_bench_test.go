package libravdb

import (
	"context"
	"testing"
)

// Each subbenchmark includes SQL parsing/binding and result materialization.
// Reuse the indexed-search corpus without creating its optional BM25 index.
func BenchmarkRelationalScalar(b *testing.B) {
	db := bmFixture(b, 1000, "plain")
	ctx := context.Background()
	params := QueryParams{"id": "500", "name": "AUTHSERVICE500"}
	for _, tc := range []struct {
		name, sql string
		count     int
	}{
		{"Point", "SELECT id,name FROM nodes WHERE id=$id", 1},
		{"PointExpression", "SELECT id,upper(name) AS label FROM nodes WHERE id=$id AND lower(name)=lower($name)", 1},
		{"Filter", "SELECT id FROM nodes WHERE lower(name)=lower($name)", 1},
		{"Projection", "SELECT id,coalesce(lower(name),'') AS label FROM nodes", 1000},
		{"Sort", "SELECT id FROM nodes ORDER BY length(name),id LIMIT 10", 10},
		{"UpdateNoMatch", "UPDATE nodes SET name=upper(name) WHERE id=$id AND lower(name)='missing'", 0},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				r, err := db.QueryWithParams(ctx, tc.sql, params)
				if err != nil || r.Total != tc.count {
					b.Fatalf("%s: %v %v", tc.sql, r, err)
				}
			}
		})
	}
}
