package libravdb

import "testing"

func TestBM25BooleanSQL(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/bool.db")
	for _, q := range []string{bmSchema, bmRows, bmCreate} {
		exec(t, db, q)
	}
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "auth AND (http OR other)"), "a", "b")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "auth NOT (http OR other)"), "d", "e")
	if _, err := db.QueryWithParams(t.Context(), bmSearch, QueryParams{"q": "auth AND ("}); err == nil {
		t.Fatal("accepted malformed query")
	}
}
