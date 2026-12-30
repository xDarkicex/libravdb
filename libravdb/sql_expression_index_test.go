package libravdb

import "testing"

func TestExpressionIndex(t *testing.T) {
	path := t.TempDir() + "/expr.db"
	openDB := func() *Database {
		db, err := Open(WithStoragePath(path), WithMetrics(false))
		if err != nil {
			t.Fatal(err)
		}
		return db
	}
	db := openDB()
	defer func() { db.Close() }()
	exec(t, db, "CREATE TABLE sym (id TEXT PRIMARY KEY,name TEXT,n INT)")
	exec(t, db, "INSERT INTO sym (id,name,n) VALUES ('a','Äbc',1),('b','äBC',2),('c','Other',3),('d',NULL,4)")
	q := "SELECT id FROM sym WHERE LOWER(name)=LOWER($v) ORDER BY id"
	check := func(value, want, index string) {
		params := QueryParams{"v": value}
		r, err := db.QueryWithParams(t.Context(), q, params)
		if got := pageIDs(t, r, err); got != want {
			t.Fatalf("%s got %s want %s", value, got, want)
		}
		p := analyzeSQL(t, db, q, params)
		if p.Index != index || index != "" && p.RowsExamined != uint64(len(want)) {
			t.Fatalf("%+v", p)
		}
	}
	check("ÄBC", "ab", "")
	exec(t, db, "CREATE INDEX folded ON sym (LOWER(name))")
	check("ÄBC", "ab", "folded")
	check("other", "c", "folded")
	exec(t, db, "UPDATE sym SET name='Other' WHERE id='a'")
	check("äbc", "b", "folded")
	exec(t, db, "DELETE FROM sym WHERE id='b'")
	check("ÄBC", "", "folded")
	db.Close()
	db = openDB()
	check("other", "ac", "folded")
	exec(t, db, "CREATE INDEX caps ON sym(UPPER(name))")
	exec(t, db, "CREATE INDEX trimmed ON sym(TRIM(name))")
	for pred, index := range map[string]string{"'OTHER'=UPPER(name) AND n=1": "caps", "TRIM(name)='Other'": "trimmed", "name='Other'": "", "LOWER(name)='other' OR n=4": ""} {
		if p := analyzeSQL(t, db, "SELECT id FROM sym WHERE "+pred, nil); p.Index != index {
			t.Fatalf("%s: %+v", pred, p)
		}
	}
	for _, ddl := range []string{"CREATE INDEX bad ON sym(LOWER(n))", "CREATE INDEX bad ON sym(LOWER(name), n)", "CREATE UNIQUE INDEX bad ON sym(LOWER(name))", "ALTER TABLE sym DROP COLUMN name"} {
		if _, err := db.Query(t.Context(), ddl); err == nil {
			t.Fatalf("accepted %s", ddl)
		}
	}
	exec(t, db, "DROP INDEX folded")
	check("other", "ac", "")
}
