package libravdb

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

const indexedSelect = "SELECT id,title,RRF(INDEXED(VECTOR_DISTANCE(embedding,$v),$n),BM25('words',$q)) AS score FROM articles"

func TestIndexedHybrid(t *testing.T) {
	db, v := hybridCorpus(t, 256, 8)
	params := QueryParams{"v": v, "q": "common", "n": 8}
	plan := analyzeSQL(t, db, indexedSelect+hybridOrder+" LIMIT 5", params)
	r := plan.Ranking
	if r == nil || r.Mode != "indexed" || r.IndexHits != 8 || r.UnionSize < 8 || r.UnionSize > 16 || int(r.VectorDistances) != r.UnionSize {
		t.Fatalf("%+v", r)
	}
	params["n"] = 256
	for _, filter := range []string{"", " WHERE kind='doc'"} {
		sql := filter + hybridOrder + " LIMIT 12 OFFSET 3"
		exact, err := db.QueryWithParams(t.Context(), hybridSelect+sql, params)
		if err != nil {
			t.Fatal(err)
		}
		got, err := db.QueryWithParams(t.Context(), indexedSelect+sql, params)
		if err != nil || !reflect.DeepEqual(exact.Results, got.Results) {
			t.Fatalf("mismatch %v %v", filter, err)
		}
	}
	for _, n := range []any{0, -1, 1.5, 65537, "2"} {
		params["n"] = n
		if _, err := db.QueryWithParams(t.Context(), indexedSelect+hybridOrder, params); err == nil {
			t.Fatalf("accepted %v", n)
		}
	}
}

func TestIndexedHybridUnion(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/indexed.db")
	exec(t, db, "CREATE TABLE articles (id TEXT PRIMARY KEY,title TEXT,embedding VECTOR(2))")
	exec(t, db, "CREATE INDEX words ON articles USING BM25 (title)")
	exec(t, db, "INSERT INTO articles (id,title,embedding) VALUES ('a','other','[1,0]'),('b','find','[0,1]'),('c','other','[0.8,0.2]')")
	p := QueryParams{"v": []float32{1, 0}, "q": "find"}
	sql := strings.ReplaceAll(indexedSelect, "$n", "1")
	query := func(s string) *SearchResults {
		r, err := db.QueryWithParams(t.Context(), s+hybridOrder, p)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	if r := query(sql); r.Total != 2 || r.Results[0].ID != "b" || r.Results[1].ID != "a" {
		t.Fatal(r)
	}
	if r := query(sql + " WHERE id='a'"); r.Total != 1 || r.Results[0].ID != "a" {
		t.Fatal(r)
	}
	weighted := strings.Replace(indexedSelect, "INDEXED(VECTOR_DISTANCE(embedding,$v),$n)", "WEIGHT(INDEXED(VECTOR_DISTANCE(embedding,$v),$n),100)", 1)
	stmt := prepareForTest(t, db, weighted+hybridOrder+" LIMIT 2 OFFSET 1")
	for _, n := range []int{1, 3, 1} {
		p["n"] = n
		got, err := stmt.Execute(t.Context(), p)
		if err != nil || got.Total != min(n, 2) || got.Results[0].ID == "a" {
			t.Fatalf("budget %d: %v %v", n, got, err)
		}
	}
	if zero := analyzeSQL(t, db, sql+hybridOrder+" LIMIT 0", p); zero.Ranking.IndexHits != 0 || zero.Ranking.VectorDistances != 0 {
		t.Fatal(zero)
	}
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "DELETE FROM articles WHERE id='b'")
	if r := query(sql); r.Total != 1 || r.Results[0].ID != "a" {
		t.Fatal(r)
	}
	if r := query(sql + fmt.Sprintf(" AS OF LSN %d", lsn)); r.Total != 3 || r.Results[0].ID != "b" {
		t.Fatal(r)
	}
}

func TestIndexedHybridFlatFallback(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/flat.db")
	col, err := db.CreateCollection(t.Context(), "articles", WithDimension(2), WithFlat())
	if err != nil {
		t.Fatal(err)
	}
	if _, used, err := col.hybridNeighbors(t.Context(), []float32{1, 0}, 1); used || err != nil {
		t.Fatalf("flat used %t: %v", used, err)
	}
}
