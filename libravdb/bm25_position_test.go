package libravdb

import (
	"fmt"
	"testing"
)

func TestBM25PositionalSQL(t *testing.T) {
	ctx := t.Context()
	path := t.TempDir() + "/position.db"
	db := bmOpen(t, path)
	exec(t, db, bmSchema)
	exec(t, db, bmCreate)
	exec(t, db, `INSERT INTO nodes (id,name,docstring) VALUES
('a','token cache',NULL),('b','token local cache',NULL),('c','cache token',NULL),
('d','token','cache'),('e',NULL,'Token, cache')`)
	stmt := prepareForTest(t, db, bmSearch+bmOrder)
	for _, tc := range []struct {
		q   string
		ids []string
	}{
		{`"token cache"`, []string{"a", "e"}},
		{`"token cache"~1`, []string{"a", "b", "e"}},
		{`token NEAR/0 cache`, []string{"a", "c", "e"}},
		{`token AND NOT "token cache"~1`, []string{"c", "d"}},
	} {
		r, err := stmt.Execute(ctx, QueryParams{"q": tc.q})
		if err != nil {
			t.Fatal(err)
		}
		bmCheck(t, r, tc.ids...)
	}
	const phrase = `"token cache"`
	plan := analyzeSQL(t, db, bmSearch+bmOrder+" LIMIT 1", QueryParams{"q": phrase})
	if plan.Index != "symbols" || plan.Ranking == nil || plan.Ranking.BM25Candidates != 2 || plan.Ranking.PostingsExamined == 0 {
		t.Fatal(plan)
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "UPDATE nodes SET name='token slow cache' WHERE id='a'")
	exec(t, db, "DELETE FROM nodes WHERE id='e'")
	bmCheck(t, bmQuery(t, db, bmSearch, phrase))
	bmCheck(t, bmQuery(t, db, bmSearch+fmt.Sprintf(" AS OF LSN %d", lsn)+bmOrder, phrase), "a", "e")
	exec(t, db, "UPDATE nodes SET name='token cache' WHERE id='c'")
	if err := db.Vacuum(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	bmCheck(t, bmQuery(t, db, bmSearch, phrase), "c")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder+" LIMIT 1 OFFSET 1", `token NEAR/1 cache`), "a")
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
		t.Fatal(err)
	}
	if err := s.UpsertRowsJSON("nodes", []byte(`[{"id":"z","name":"token cache"}]`)); err != nil {
		t.Fatal(err)
	}
	r, err := s.QueryWithParams(bmSearch+bmOrder, QueryParams{"q": phrase})
	if err != nil {
		t.Fatal(err)
	}
	bmCheck(t, r, "c", "z")
	if err := s.Exec("ROLLBACK"); err != nil {
		t.Fatal(err)
	}
	bmCheck(t, bmQuery(t, db, bmSearch, phrase), "c")
}
