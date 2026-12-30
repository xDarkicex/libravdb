package libravdb

import (
	"reflect"
	"sync"
	"testing"
)

func TestSQLCompoundDifferential(t *testing.T) {
	db := pageFixture(t)
	ctx := t.Context()
	cases := []struct {
		q     string
		keys  int
		cover bool
	}{
		{"SELECT id FROM sym WHERE kind='y' ORDER BY id", 1, true},
		{"SELECT id,name FROM sym WHERE kind='x' AND line BETWEEN 2 AND 3 ORDER BY line DESC,id LIMIT 1", 2, true},
		{"SELECT id,name AS label FROM sym WHERE kind IN ('x','y','x') AND line IN (2,12) ORDER BY label,id", 2, true},
		{"SELECT id FROM sym WHERE kind='x' AND line>2 AND line<=12 ORDER BY id", 2, true},
		{"SELECT id FROM sym WHERE line=2 AND kind='y' AND name='B'", 2, true},
		{"SELECT id FROM sym WHERE line=2", 0, false},
		{"SELECT id FROM sym WHERE kind='y' OR name='Z' ORDER BY id", 0, false},
		{"SELECT id FROM sym WHERE kind='y' AND line<1 AND line>3", 2, true},
		{"SELECT * FROM sym WHERE kind='x' AND line=2", 2, false},
		{"SELECT COUNT(*) AS n FROM sym WHERE kind='x' AND line=2", 2, false},
	}
	var scans []*SearchResults
	for _, tc := range cases {
		r, err := db.Query(ctx, tc.q)
		if err != nil {
			t.Fatal(tc.q, err)
		}
		scans = append(scans, r)
	}
	exec(t, db, "CREATE INDEX by_kind_line ON sym (kind,line) INCLUDE (name)")
	for i, tc := range cases {
		p := analyzeSQL(t, db, tc.q, nil)
		if p.IndexKeyColumns != tc.keys || p.CoveringIndex != tc.cover || tc.keys > 0 && p.Index != "by_kind_line" {
			t.Errorf("%s: %+v", tc.q, p)
		}
		r, err := db.Query(ctx, tc.q)
		if err != nil || !reflect.DeepEqual(r.Results, scans[i].Results) {
			t.Errorf("%s: %v got %+v want %+v", tc.q, err, r, scans[i])
		}
	}
	exec(t, db, "DROP INDEX by_kind_line")
	exec(t, db, "CREATE INDEX pair ON sym(kind,line)")
	for q, cover := range map[string]bool{"SELECT id FROM sym WHERE kind='x' AND line=2": true, "SELECT name FROM sym WHERE kind='x'": false, "SELECT id FROM sym WHERE kind='x' ORDER BY name": false} {
		if p := analyzeSQL(t, db, q, nil); p.Index != "pair" || p.CoveringIndex != cover {
			t.Error(q, p)
		}
	}
}

func TestSQLCompoundPartial(t *testing.T) {
	path := t.TempDir() + "/partial.db"
	db := bmOpen(t, path)
	exec(t, db, pageSchema)
	exec(t, db, pageData)
	exec(t, db, "CREATE INDEX active ON sym(line) INCLUDE(name) WHERE kind='x'")
	const q = "SELECT id,name FROM sym WHERE line=$n AND kind=$k ORDER BY id"
	check := func(k, want, index string) {
		t.Helper()
		params := QueryParams{"k": k, "n": 2}
		p := analyzeSQL(t, db, q, params)
		if p.Index != index || p.PartialIndex != (index != "") || p.CoveringIndex != (index != "") {
			t.Errorf("%s: %+v", k, p)
		}
		r, err := db.QueryWithParams(t.Context(), q, params)
		if got := pageIDs(t, r, err); got != want {
			t.Fatalf("%s: %s want %s", k, got, want)
		}
	}
	check("x", "e", "active")
	check("y", "cd", "")
	if p := analyzeSQL(t, db, "SELECT id FROM sym WHERE line=2", nil); p.Index != "" || p.RowsReturned != 3 {
		t.Fatal(p)
	}
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "UPDATE sym SET kind='x' WHERE id='d'")
	exec(t, db, "UPDATE sym SET name='changed' WHERE id='e'")
	check("x", "de", "active")
	if p := analyzeSQL(t, db, "SELECT id FROM sym AS OF LSN $lsn WHERE line=2 AND kind='x'", QueryParams{"lsn": int64(lsn)}); p.Index != "" || p.RowsReturned != 1 {
		t.Fatal(p)
	}
	exec(t, db, "DELETE FROM sym WHERE id='e'")
	check("x", "d", "active")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	check("x", "d", "active")
	for _, q := range []string{"ALTER TABLE sym DROP COLUMN name", "ALTER TABLE sym DROP COLUMN kind", "CREATE INDEX active ON sym(line) WHERE kind='y'", "CREATE INDEX bad ON sym(line) INCLUDE(line)", "CREATE INDEX bad ON sym(line) INCLUDE(missing)", "CREATE INDEX bad ON sym(line) WHERE kind=$q", "CREATE INDEX bad ON sym(line) WHERE kind='x' OR kind='y'", "CREATE UNIQUE INDEX bad ON sym(line) WHERE kind='x'"} {
		if _, err := db.Query(t.Context(), q); err == nil {
			t.Errorf("accepted %s", q)
		}
	}
	exec(t, db, "DROP INDEX active")
	check("x", "d", "")
	exec(t, db, "CREATE INDEX unnamed ON sym(kind) WHERE name IS NULL")
	if p := analyzeSQL(t, db, "SELECT id FROM sym WHERE kind='y' AND name IS NULL", nil); p.Index != "unnamed" || p.RowsReturned != 1 {
		t.Fatal(p)
	}
}

func TestSQLCompoundPrepared(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "CREATE INDEX ix ON sym (kind,line) INCLUDE (name) WHERE name IS NOT NULL")
	const q = "SELECT id,name FROM sym WHERE kind=$k AND line>=$lo AND name IS NOT NULL ORDER BY id"
	params := QueryParams{"k": "x", "lo": 2}
	for i := 0; i < 2; i++ {
		p := analyzeSQL(t, db, q, params)
		if p.RowsReturned != 3 || !p.CoveringIndex || !p.PartialIndex || p.IndexKeyColumns != 2 || i == 0 && p.IndexBuildRows != 6 || i == 1 && p.IndexBuildRows != 0 {
			t.Fatal(p)
		}
	}
	stmt := prepareForTest(t, db, q)
	var wg sync.WaitGroup
	for _, tc := range []struct {
		k    string
		lo   int
		want string
	}{{"x", 2, "abe"}, {"y", 1, "cd"}, {"x", 4, "b"}, {"y", 3, ""}} {
		wg.Go(func() {
			for range 20 {
				r, err := stmt.Execute(t.Context(), QueryParams{"k": tc.k, "lo": tc.lo})
				if err != nil || r.Total != len(tc.want) {
					t.Errorf("%+v: %v %+v", tc, err, r)
					return
				}
				for j, row := range r.Results {
					if row.ID != tc.want[j:j+1] || row.Metadata["name"] == "mutated" {
						t.Errorf("unexpected row %+v", row)
						return
					}
					row.Metadata["name"] = "mutated"
				}
			}
		})
	}
	wg.Wait()
	exec(t, db, "UPDATE sym SET name=NULL WHERE id='a'")
	r, err := stmt.Execute(t.Context(), params)
	if got := pageIDs(t, r, err); got != "be" {
		t.Fatal(got)
	}
	exec(t, db, "DROP INDEX ix")
	if p := analyzeSQL(t, db, q, params); p.Index != "" || p.RowsReturned != 2 {
		t.Fatal(p)
	}
}

func BenchmarkSQLCompound(b *testing.B) {
	db := bmFixture(b, 10000, "plain")
	q := "SELECT id,qualified_name FROM nodes WHERE kind='func' AND name='HandleRequest21' AND language='go'"
	for _, tc := range []struct{ name, ddl string }{
		{"Scan", ""},
		{"Composite", "CREATE INDEX pair ON nodes(kind,name)"},
		{"CoveredPartial", "CREATE INDEX pair ON nodes(kind,name) INCLUDE (qualified_name) WHERE language='go'"},
	} {
		if tc.ddl != "" {
			bmQuery(b, db, tc.ddl, "")
		}
		b.Run(tc.name, func(b *testing.B) {
			run := func() {
				r, err := db.Query(b.Context(), q)
				if err != nil || r.Total != 1 || r.Results[0].ID != "21" {
					b.Fatal(r, err)
				}
			}
			run()
			b.ReportAllocs()
			for b.Loop() {
				run()
			}
		})
		if tc.ddl != "" {
			bmQuery(b, db, "DROP INDEX pair", "")
		}
	}
}
