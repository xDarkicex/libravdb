package libravdb

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
)

// A read-only epoch uses the existing exhaustive ranker on the same rows.
// Compare the complete output, including float64 rank, float32 score and
// projected payloads, rather than just the overlap of two top-k sets.
func checkHybridParity(t *testing.T, db *Database, v []float32) {
	t.Helper()
	s, err := db.NewSQLSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err = s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
		t.Fatal(err)
	}
	for _, signals := range []string{hybridSelect, "SELECT id,title,RRF(BM25('words',$q),SIMILARITY(embedding,$v)) AS score FROM articles"} {
		for _, q := range []string{"absent", "auth*", "login", "common", "auth:* | login:*", `"common request"`, `login NEAR/1 handler`} {
			for _, filter := range []string{"", " WHERE kind='doc'", " WHERE kind IN ('code')", " WHERE kind='absent'", " WHERE kind='doc' OR id='row00256'", " WHERE to_tsvector(body) @@ to_tsquery('login')"} {
				params := QueryParams{"v": v, "q": q}
				sql := signals + filter + hybridOrder
				reference, err := s.QueryWithParams(sql, params)
				if err != nil {
					t.Fatalf("%s: %v", sql, err)
				}
				for _, page := range []struct{ limit, offset int }{{-1, 0}, {0, 0}, {1, 0}, {10, 0}, {11, 25}, {4, 255}, {12, 300}} {
					stmt := sql
					end := reference.Total
					if page.limit >= 0 {
						stmt += fmt.Sprintf(" LIMIT %d OFFSET %d", page.limit, page.offset)
						end = min(end, page.offset+page.limit)
					}
					want := reference.Results[min(page.offset, end):end]
					got, err := db.QueryWithParams(t.Context(), stmt, params)
					if err != nil {
						t.Fatalf("%s: %v", stmt, err)
					}
					if got.Total != len(want) || len(got.Results) != len(want) || !reflect.DeepEqual(got.Columns, reference.Columns) {
						t.Fatalf("%s / %s got %d want %d", stmt, q, got.Total, len(want))
					}
					for i, row := range want {
						if !reflect.DeepEqual(got.Results[i], row) {
							t.Fatalf("%s / %s at %d: got %+v want %+v", stmt, q, i, got.Results[i], row)
						}
					}
				}
			}
		}
	}
	if err := s.Exec("ROLLBACK"); err != nil {
		t.Fatal(err)
	}
}

func TestHybridRRFExact(t *testing.T) {
	db, v := hybridCorpus(t, 257, 16)
	checkHybridParity(t, db, v)
	exec(t, db, "DELETE FROM articles WHERE id='row00257'")
	exec(t, db, "UPDATE articles SET title='AuthLogin' WHERE id='row00255'")
	checkHybridParity(t, db, v)
}

// Row 11 is twelfth on both lists. A union of the two top tens would
// omit the actual winner. Every vector ties, so IDs determine vector rank.
func TestHybridRRFDeepWinner(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/deep.db")
	exec(t, db, "CREATE TABLE articles (id TEXT PRIMARY KEY,title TEXT,embedding VECTOR(2))")
	col, err := db.GetCollection("articles")
	if err != nil {
		t.Fatal(err)
	}
	entries := make([]VectorEntry, 61)
	for i := range entries {
		title := "other"
		if i == 11 {
			title = "find"
		}
		if i >= 50 {
			title = "find find find"
		}
		entries[i] = VectorEntry{ID: fmt.Sprintf("%02d", i), Vector: []float32{1, 0}, Metadata: map[string]any{"title": title}}
	}
	if err := col.InsertBatch(t.Context(), entries); err != nil {
		t.Fatal(err)
	}
	exec(t, db, "CREATE INDEX words ON articles USING BM25 (title)")
	params := QueryParams{"v": []float32{1, 0}, "q": "find"}
	r, err := db.QueryWithParams(t.Context(), hybridSelect+hybridOrder+" LIMIT 1", params)
	if err != nil || r.Total != 1 {
		t.Fatal(r, err)
	}
	if got := r.Results[0]; got.ID != "11" || got.Metadata["score"] != float64(2.0/72) {
		t.Fatalf("lost deep winner %+v", got)
	}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := db.QueryWithParams(canceled, hybridSelect+hybridOrder, params); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation: %v", err)
	}
	if _, err := db.QueryWithParams(t.Context(), strings.Replace(hybridSelect, "'words'", "'missing'", 1), params); err == nil {
		t.Fatal("missing index accepted")
	}
}

func TestHybridRRFSnapshotAndConcurrency(t *testing.T) {
	ctx := t.Context()
	path := t.TempDir() + "/persist.db"
	db := bmOpen(t, path)
	exec(t, db, "CREATE TABLE articles (id TEXT PRIMARY KEY,title TEXT,embedding VECTOR(2))")
	exec(t, db, "CREATE INDEX words ON articles USING BM25 (title)")
	exec(t, db, "INSERT INTO articles (id,title,embedding) VALUES ('a','other','[1,0]'),('b','find','[0,1]'),('c','other','[0,1]')")
	params := QueryParams{"v": []float32{1, 0}, "q": "find"}
	query := func(sql string) *SearchResults {
		r, err := db.QueryWithParams(ctx, hybridSelect+sql+hybridOrder, params)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	before := query("")
	if before.Total != 3 || before.Results[0].ID != "b" {
		t.Fatal(before)
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	if after := query(""); !reflect.DeepEqual(before.Results, after.Results) {
		t.Fatalf("reopen %v", after)
	}
	if r := query(" WHERE id='a' OR id='b'"); r.Total != 2 || r.Results[0].ID != "b" {
		t.Fatal(r)
	}
	if r := query(" WHERE to_tsvector(title) @@ to_tsquery('find')"); r.Total != 1 || r.Results[0].ID != "b" || r.Results[0].Metadata["score"] != float64(2.0/61) {
		t.Fatal(r)
	}
	col, err := db.GetCollection("articles")
	if err != nil {
		t.Fatal(err)
	}
	update := func(title string) {
		if err := col.Upsert(ctx, "b", []float32{0, 1}, map[string]any{"title": title}); err != nil {
			t.Fatal(err)
		}
	}
	update("other")
	if r := query(""); r.Results[0].ID != "a" {
		t.Fatal(r)
	}
	if r := query(fmt.Sprintf(" AS OF LSN %d", lsn)); !reflect.DeepEqual(before.Results, r.Results) {
		t.Fatal("snapshot rank changed")
	}
	var wg sync.WaitGroup
	for range 3 {
		wg.Go(func() {
			for range 50 {
				r, err := db.QueryWithParams(ctx, hybridSelect+hybridOrder, params)
				if err != nil || r.Total != 3 {
					t.Errorf("query: %v %v", r, err)
					return
				}
				winner := "a"
				for _, row := range r.Results {
					if row.ID == "b" && row.Metadata["title"] == "find" {
						winner = "b"
					}
				}
				if r.Results[0].ID != winner {
					t.Errorf("inconsistent winner %+v, want %s", r.Results[0], winner)
					return
				}
			}
		})
	}
	for range 5 {
		update("find")
		update("other")
	}
	wg.Wait()
}
