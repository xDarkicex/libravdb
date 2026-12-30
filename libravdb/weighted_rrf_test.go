package libravdb

import (
	"math"
	"reflect"
	"testing"
)

func TestWeightedRRF(t *testing.T) {
	db, v := hybridCorpus(t, 100, 16)
	ctx := t.Context()
	q := "SELECT id,title,RRF(WEIGHT(BM25('words',$q),$w),WEIGHT(VECTOR_DISTANCE(embedding,$v),0.5)) AS score FROM articles" + hybridOrder + " LIMIT 10 OFFSET 2"
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
		t.Fatal(err)
	}
	stmt := prepareForTest(t, db, q)
	params := QueryParams{"q": "login AND common", "v": v}
	var prev *SearchResults
	for _, w := range []float64{0.001, 3, 1} {
		params["w"] = w
		got, err := stmt.Execute(ctx, params)
		if err != nil {
			t.Fatal(err)
		}
		want, err := s.QueryWithParams(q, params)
		if err != nil {
			t.Fatal(err)
		}
		if got.Total != 10 || !reflect.DeepEqual(got.Results, want.Results) {
			t.Fatalf("weight %g differs from exhaustive ranking", w)
		}
		if prev != nil && reflect.DeepEqual(prev.Results, got.Results) {
			t.Fatal("stale weight")
		}
		prev = got
	}
	if err := s.Exec("ROLLBACK"); err != nil {
		t.Fatal(err)
	}
	for _, v := range []any{0, -1, "bad", math.NaN(), math.Inf(1), nil} {
		params["w"] = v
		if _, err := stmt.Execute(ctx, params); err == nil {
			t.Fatalf("accepted %v", v)
		}
	}
	params["w"] = 1
	base, err := db.QueryWithParams(ctx, hybridSelect+hybridOrder+" LIMIT 1", params)
	if err != nil {
		t.Fatal(err)
	}
	twice, err := db.QueryWithParams(ctx, "SELECT id,title,RRF(WEIGHT(VECTOR_DISTANCE(embedding,$v),2),WEIGHT(BM25('words',$q),2)) AS score FROM articles"+hybridOrder+" LIMIT 1", params)
	if err != nil || twice.Results[0].ID != base.Results[0].ID || twice.Results[0].Score != 2*base.Results[0].Score {
		t.Fatalf("scale: %+v %v", twice, err)
	}
}
