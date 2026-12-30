package libravdb

import (
	"context"
	"fmt"
	"testing"
)

func BenchmarkNativeStatement(b *testing.B) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:preparedbench"), WithMetrics(false))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	for _, sql := range []string{"CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT, kind TEXT, qualified_name TEXT, file_path TEXT)", "INSERT INTO nodes (id,name,kind,qualified_name,file_path) VALUES ('a','foo','function','pkg.foo','a.go'),('b','bar','function','pkg.bar','b.go')"} {
		if _, err := db.Query(ctx, sql); err != nil {
			b.Fatal(err)
		}
	}
	for _, tc := range []struct{ name, sql string }{
		{"Point", "SELECT id FROM nodes WHERE id = $id"},
		{"ByFile", "SELECT id, name, kind, qualified_name FROM nodes WHERE file_path = $path"},
		{"Filtered", "SELECT id, name, kind, qualified_name, file_path FROM nodes WHERE id = $id AND kind = $kind AND file_path = $path ORDER BY name LIMIT 1"},
	} {
		for _, mode := range []string{"Query", "Prepared"} {
			b.Run(tc.name+"/"+mode, func(b *testing.B) {
				params := []QueryParams{{"id": "a", "path": "a.go", "kind": "function"}, {"id": "b", "path": "b.go", "kind": "function"}}
				run := func(p QueryParams) (*SearchResults, error) { return db.QueryWithParams(ctx, tc.sql, p) }
				if mode == "Prepared" {
					stmt, err := db.Prepare(tc.sql)
					if err != nil {
						b.Fatal(err)
					}
					defer stmt.Close()
					run = func(p QueryParams) (*SearchResults, error) { return stmt.Execute(ctx, p) }
				}
				if _, err := run(params[0]); err != nil {
					b.Fatal(err)
				}
				db.ResetSQLStats()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					p := params[i%2]
					r, err := run(p)
					if err != nil || len(r.Results) != 1 || r.Results[0].ID != p["id"] {
						b.Fatalf("%v %v", r, err)
					}
				}
				b.StopTimer()
				b.ReportMetric(float64(db.SQLStats().PlanCacheHits)/float64(b.N), "hits/op")
			})
		}
	}
}

// Compare a working set that fits the shared cache with one that exceeds it.
func BenchmarkStatementWorkingSet(b *testing.B) {
	ctx := context.Background()
	for _, size := range []int{193, 512} {
		for _, prepared := range []bool{false, true} {
			b.Run(fmt.Sprintf("%d/prepared=%t", size, prepared), func(b *testing.B) {
				db, err := Open(WithStoragePath(":memory:stmtset"), WithMetrics(false))
				if err != nil {
					b.Fatal(err)
				}
				defer db.Close()
				for _, sql := range []string{"CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT)", "INSERT INTO nodes (id,name) VALUES ('a','foo'),('b','bar')"} {
					if _, err := db.Query(ctx, sql); err != nil {
						b.Fatal(err)
					}
				}
				params := []QueryParams{{"id": "a"}, {"id": "b"}}
				queries := make([]string, size)
				handles := make([]*PreparedStatement, size)
				run := func(i int, p QueryParams) (*SearchResults, error) {
					if prepared {
						return handles[i].Execute(ctx, p)
					}
					return db.QueryWithParams(ctx, queries[i], p)
				}
				for i := range queries {
					queries[i] = fmt.Sprintf("SELECT id, name AS field%d FROM nodes WHERE id = $id", i)
					if prepared {
						handles[i], err = db.Prepare(queries[i])
						if err != nil {
							b.Fatal(err)
						}
						defer handles[i].Close()
					}
					if _, err = run(i, params[0]); err != nil {
						b.Fatal(err)
					}
				}
				db.ResetSQLStats()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					p := params[(i/size)%2]
					r, err := run(i%size, p)
					if err != nil || len(r.Results) != 1 || r.Results[0].ID != p["id"] {
						b.Fatalf("%v %v", r, err)
					}
				}
				b.StopTimer()
				b.ReportMetric(float64(db.SQLStats().PlanCacheHits)/float64(b.N), "hits/op")
			})
		}
	}
}
