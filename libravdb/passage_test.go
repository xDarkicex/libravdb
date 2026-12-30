package libravdb

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/bm25"
)

func TestPassageSQL(t *testing.T) {
	path := t.TempDir() + "/text.db"
	db := bmOpen(t, path)
	exec(t, db, "CREATE TABLE docs (id TEXT PRIMARY KEY,title TEXT,body TEXT,n INT)")
	exec(t, db, "INSERT INTO docs (id,title,body,n) VALUES ('a','HTTPAuthHandler','π login token today',1),('b','other','none',2),('c','empty',NULL,3)")
	exec(t, db, "CREATE INDEX words ON docs USING BM25 (title,body) WITH (tokenizer='identifier')")
	sql := "SELECT id,HIGHLIGHT(body,$q,'[',']') AS marked,SNIPPET(body,$q,$n,'[',']') AS excerpt,MATCH_OFFSETS(body,$q) AS spans,BM25('words',$q) AS score FROM docs ORDER BY score DESC LIMIT 1"
	params := QueryParams{"q": "auth AND \"login token\"", "n": 11}
	check := func() {
		r, err := db.QueryWithParams(t.Context(), sql, params)
		if err != nil || r.Total != 1 {
			t.Fatalf("query %v %v", r, err)
		}
		m := r.Results[0].Metadata
		if m["marked"] != "π [login] [token] today" || m["excerpt"] != "…[login] [token]…" || !reflect.DeepEqual(m["spans"], []bm25.Span{{2, 7}, {8, 13}}) {
			t.Fatalf("%+v", m)
		}
	}
	check()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	check()
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "UPDATE docs SET body='new' WHERE id='a'")
	hist, err := db.Query(t.Context(), fmt.Sprintf("SELECT HIGHLIGHT(body,'login') AS hit FROM docs AS OF LSN %d WHERE id='a'", lsn))
	if err != nil || hist.Total != 1 || hist.Results[0].Metadata["hit"] != "π <mark>login</mark> token today" {
		t.Fatalf("historical: %v %v", hist, err)
	}
	stmt := prepareForTest(t, db, "SELECT id,HIGHLIGHT(title,$q) AS hit FROM docs ORDER BY id LIMIT 3")
	for _, q := range []string{"auth", "other"} {
		r, err := stmt.Execute(t.Context(), QueryParams{"q": q})
		if err != nil || r.Total != 3 {
			t.Fatalf("%v %v", r, err)
		}
		if strings.Contains(r.Results[0].Metadata["hit"].(string), "<mark>") != (q == "auth") {
			t.Fatal(r.Results[0])
		}
	}
	r, err := db.Query(t.Context(), "SELECT HIGHLIGHT(body,'login') AS hit FROM docs WHERE id='c'")
	if err != nil || r.Total != 1 {
		t.Fatal(err)
	}
	if value, ok := r.Results[0].Metadata["hit"]; !ok || value != nil {
		t.Fatal(r.Results[0])
	}
	for _, expr := range []string{"HIGHLIGHT(n,'x')", "HIGHLIGHT(body,'a AND')", "SNIPPET(body,'x',0)", "SNIPPET(body,'x',1.5)", "MATCH_OFFSETS(body)", "HIGHLIGHT(body,'x','[')"} {
		if _, err := db.Query(t.Context(), fmt.Sprintf("SELECT %s AS hit FROM docs", expr)); err == nil {
			t.Fatalf("accepted %s", expr)
		}
	}
}

func TestPassageHybrid(t *testing.T) {
	db, v := hybridCorpus(t, 40, 8)
	for _, sql := range []string{hybridSelect, indexedSelect} {
		sql = strings.Replace(sql, "id,title,", "id,HIGHLIGHT(title,$q) AS marked,", 1)
		r, err := db.QueryWithParams(t.Context(), sql+hybridOrder+" LIMIT 1", QueryParams{"v": v, "q": "auth", "n": 4})
		if err != nil || r.Total != 1 || r.Results[0].Metadata["marked"] != "<mark>HTTPAuthHandler</mark>" {
			t.Fatalf("%v %v", r, err)
		}
	}
}
