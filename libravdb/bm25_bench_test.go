package libravdb

import (
	"context"
	"fmt"
	"testing"
)

func bmFixture(b *testing.B, n int, mode string) *Database {
	b.Helper()
	db := bmOpen(b, b.TempDir()+"/bench.db")
	bmQuery(b, db, bmSchema, "")
	if mode == "maintain" {
		bmQuery(b, db, bmCreate, "")
	}
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	defer s.Close()
	for start := 0; start < n; start += 500 {
		if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			b.Fatal(err)
		}
		for i := start; i < min(n, start+500); i++ {
			name := fmt.Sprintf("HandleRequest%d", i)
			if i%500 == 0 {
				name = fmt.Sprintf("AuthService%d", i)
			}
			_, err := s.QueryWithParams("INSERT INTO nodes (id,name,qualified_name,docstring,signature,kind,language) VALUES ($id,$name,$qualified,'Processes the incoming request and returns a response','func Handle()','func','go')", QueryParams{"id": fmt.Sprint(i), "name": name, "qualified": "server." + name})
			if err != nil {
				b.Fatal(err)
			}
		}
		if err := s.Exec("COMMIT"); err != nil {
			b.Fatal(err)
		}
	}
	if mode == "build" {
		bmQuery(b, db, bmCreate, "")
	}
	return db
}

func BenchmarkBM25Search(b *testing.B) {
	db := bmFixture(b, 10000, "build")
	for _, tc := range []struct{ name, query, sql string }{
		{"Scan", "auth:*", "SELECT id FROM nodes WHERE to_tsvector(name) @@ to_tsquery('auth:*') LIMIT 10"},
		{"Indexed", "auth:*", bmSearch + bmOrder + " LIMIT 10"},
		{"Phrase", `"incoming request"`, bmSearch + bmOrder + " LIMIT 10"},
		{"Proximity", "response NEAR/4 incoming", bmSearch + bmOrder + " LIMIT 10"},
		{"Broad", "response", bmSearch + bmOrder + " LIMIT 10"},
		{"Filtered", "auth:*", bmSearch + " WHERE kind IN ('func') AND language IN ('go')" + bmOrder + " LIMIT 10"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			params := QueryParams{"q": tc.query}
			lookup := func() {
				r, err := db.QueryWithParams(context.Background(), tc.sql, params)
				if err != nil || r.Total != 10 {
					b.Fatalf("results %v err %v", r, err)
				}
			}
			lookup()
			b.ReportAllocs()
			for b.Loop() {
				lookup()
			}
		})
	}
}

func BenchmarkBM25Bulk(b *testing.B) {
	for _, mode := range []string{"plain", "maintain", "build"} {
		b.Run(mode, func(b *testing.B) {
			for b.Loop() {
				db := bmFixture(b, 1000, mode)
				if err := db.Close(); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(1000, "rows/op")
		})
	}
}
