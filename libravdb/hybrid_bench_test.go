package libravdb

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

const hybridSelect = "SELECT id,title,RRF(VECTOR_DISTANCE(embedding,$v),BM25('words',$q)) AS score FROM articles"
const hybridOrder = " ORDER BY score DESC"

func hybridCorpus(t testing.TB, n, dim int) (*Database, []float32) {
	t.Helper()
	db := bmOpen(t, t.TempDir()+"/hybrid.db")
	ctx := t.Context()
	if _, err := db.Query(ctx, fmt.Sprintf("CREATE TABLE articles (id TEXT PRIMARY KEY,title TEXT,body TEXT,kind TEXT,embedding VECTOR(%d))", dim)); err != nil {
		t.Fatal(err)
	}
	col, err := db.GetCollection("articles")
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(17, 29))
	vector := func() []float32 {
		v := make([]float32, dim)
		for i := range v {
			v[i] = rng.Float32() - .5
		}
		return v
	}
	entries := make([]VectorEntry, n)
	for i := range entries {
		title := "HandleRequest"
		if i%100 == 0 {
			title = "HTTPAuthHandler"
		} else if i%3 == 0 {
			title = "LoginHandler"
		}
		body := "common request handler"
		if i%7 == 0 {
			body += " login login"
		}
		kind := "code"
		if i%4 == 0 {
			kind = "doc"
		}
		v := vector()
		if i > 0 && i%11 == 0 {
			v = entries[1].Vector
		}
		entries[i] = VectorEntry{ID: fmt.Sprintf("row%05d", n-i), Vector: v, Metadata: map[string]any{"title": title, "body": body, "kind": kind}}
	}
	if err := col.InsertBatch(ctx, entries); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Query(ctx, "CREATE INDEX words ON articles USING BM25 (title,body) WITH (weights='[5,1]',tokenizer='identifier')"); err != nil {
		t.Fatal(err)
	}
	return db, vector()
}
func BenchmarkHybridRRF(b *testing.B) {
	db, v := hybridCorpus(b, 10000, 128)
	for _, tc := range []struct{ name, q, filter string }{
		{"Miss", "absent", ""}, {"Sparse", "auth*", ""}, {"Mixed", "login", ""}, {"Dense", "common", ""}, {"Filtered", "login", " WHERE kind='doc'"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			params := QueryParams{"v": v, "q": tc.q}
			sql := hybridSelect + tc.filter + hybridOrder + " LIMIT 10"
			b.ReportAllocs()
			for b.Loop() {
				r, err := db.QueryWithParams(b.Context(), sql, params)
				if err != nil || r.Total != 10 {
					b.Fatalf("results %v error %v", r, err)
				}
			}
		})
	}
}
