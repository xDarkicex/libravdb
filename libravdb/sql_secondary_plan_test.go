package libravdb

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestSQLSecondaryPlans(t *testing.T) {
	db := pageFixture(t)
	for _, ddl := range []string{"CREATE INDEX by_kind ON sym(kind)", "CREATE INDEX by_name ON sym(name)", "CREATE INDEX by_line ON sym(line)"} {
		exec(t, db, ddl)
	}
	for _, tc := range []struct {
		where, strategy, index, want string
		examined                     uint64
	}{
		{"name='A'", "secondary_index_lookup", "by_name", "be", 2},
		{"name='missing'", "secondary_index_lookup", "by_name", "", 0},
		{"name IN ('A','Z','A')", "secondary_index_lookup", "by_name", "abe", 3},
		{"name='A' AND line=2", "secondary_index_intersection", "by_name", "e", 1},
		{"kind='x' AND name LIKE 'A%'", "secondary_index_lookup", "by_kind", "be", 3},
		{"kind='x' OR name='B'", "secondary_index_union", "by_kind", "abde", 4},
		{"kind='x' OR name='A'", "secondary_index_union", "by_kind", "abe", 3},
		{"kind='x' OR name IS NULL", "table_scan", "", "abef", 6},
		{"name IS NULL", "table_scan", "", "f", 6},
		{"name NOT IN ('Z','B','C')", "table_scan", "", "be", 6},
		{"line>=2 AND line<12", "secondary_index_range", "by_line", "acde", 4},
		{"line BETWEEN 2 AND 3", "secondary_index_range", "by_line", "acde", 4},
		{"name>='B' AND name<'Z'", "secondary_index_range", "by_name", "cd", 2},
		{"line<1 AND line>=2", "secondary_index_range", "by_line", "", 0},
		{"id='a' AND kind='x'", "primary_key_lookup", "PRIMARY", "a", 1},
	} {
		t.Run(tc.where, func(t *testing.T) {
			q := "SELECT id FROM sym WHERE " + tc.where + " ORDER BY id"
			p := analyzeSQL(t, db, q, nil)
			if p.Strategy != tc.strategy || p.Index != tc.index || p.RowsExamined != tc.examined || p.RowsReturned != uint64(len(tc.want)) || (tc.index != "" && p.IndexHits == 0) {
				t.Errorf("%s: %+v", q, p)
			}
			r, err := db.Query(t.Context(), q)
			if got := pageIDs(t, r, err); got != tc.want {
				t.Errorf("%s: %q want %q", q, got, tc.want)
			}
		})
	}
	for _, q := range []string{"SELECT COUNT(*) AS n FROM sym WHERE name='A'", "SELECT kind,COUNT(*) AS n FROM sym WHERE name='A' GROUP BY kind"} {
		p := analyzeSQL(t, db, q, nil)
		if p.Index != "by_name" || p.RowsExamined != 2 || p.RowsReturned != 1 {
			t.Errorf("aggregate %+v", p)
		}
	}
	q := "SELECT id FROM sym WHERE kind='x' ORDER BY name,line LIMIT 1 OFFSET 1"
	r, err := db.Query(t.Context(), q)
	if got := pageIDs(t, r, err); got != "b" {
		t.Fatal(got)
	}
	assertMetadataLacksKey(t, r, "name")
}

func TestSQLSecondaryDifferential(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "INSERT INTO sym (id,kind,name,line) VALUES ('g','z','02',-2),('h','z','2',0),('i','x','10',-12)")
	type sample struct {
		q    string
		p    QueryParams
		want *SearchResults
	}
	var cases []sample
	for _, op := range []string{"=", "<", "<=", ">", ">="} {
		for _, col := range []string{"line", "name"} {
			for _, v := range []any{"2", int64(2), float64(2.5), int64(-2), "A", nil} {
				cases = append(cases, sample{"SELECT id,name FROM sym WHERE " + col + op + "$v ORDER BY kind DESC,line,id LIMIT 5 OFFSET 1", QueryParams{"v": v}, nil})
			}
		}
	}
	for _, q := range []string{"SELECT DISTINCT name FROM sym WHERE kind='x' ORDER BY name", "SELECT id FROM sym WHERE name IN ('02',NULL,'A') ORDER BY id", "SELECT id FROM sym WHERE kind='x' AND line>=2 OR name='B' ORDER BY id", "SELECT id FROM sym WHERE name IN ('2','02','10') ORDER BY name,id", "SELECT id FROM sym WHERE name='02' OR line IS NULL ORDER BY id", "SELECT id FROM sym WHERE name ILIKE 'a%' ORDER BY id"} {
		cases = append(cases, sample{q, nil, nil})
	}
	for i, c := range cases {
		r, err := db.QueryWithParams(t.Context(), c.q, c.p)
		if err != nil {
			t.Fatalf("%s %v: %v", c.q, c.p, err)
		}
		cases[i].want = r
	}
	for _, field := range []string{"kind", "name", "line"} {
		exec(t, db, "CREATE INDEX ix_"+field+" ON sym("+field+")")
	}
	for _, c := range cases {
		got, err := db.QueryWithParams(t.Context(), c.q, c.p)
		if err != nil || !reflect.DeepEqual(got.Results, c.want.Results) || !reflect.DeepEqual(got.Columns, c.want.Columns) || got.Total != c.want.Total {
			t.Errorf("%s %+v got %+v err=%v want %+v", c.q, c.p, got, err, c.want)
		}
	}
}

func TestSQLSecondaryRebindAndVisibility(t *testing.T) {
	db := pageFixture(t)
	const q = "SELECT id FROM sym WHERE name=$v ORDER BY id"
	stmt := prepareForTest(t, db, q)
	check := func(name, want, index string) {
		t.Helper()
		params := QueryParams{"v": name}
		r, err := stmt.Execute(t.Context(), params)
		if ids := pageIDs(t, r, err); ids != want {
			t.Fatalf("%s: got %s want %s", name, ids, want)
		}
		if p := analyzeSQL(t, db, q, params); p.Index != index || p.RowsReturned != uint64(len(want)) {
			t.Fatalf("%s: %+v", name, p)
		}
	}
	check("A", "be", "")
	exec(t, db, "CREATE INDEX ix ON sym(name)")
	check("A", "be", "ix")
	check("Z", "a", "ix")
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "UPDATE sym SET name='A' WHERE id='a'")
	exec(t, db, "DELETE FROM sym WHERE id='b'")
	exec(t, db, "INSERT INTO sym (id,name,kind,line) VALUES ('g','A','y',1)")
	check("A", "aeg", "ix")
	check("Z", "", "ix")
	if p := analyzeSQL(t, db, "SELECT id FROM sym AS OF LSN $lsn WHERE name='A'", QueryParams{"lsn": int64(lsn)}); p.Index != "" || p.RowsReturned != 2 || p.SnapshotLSN != lsn {
		t.Fatal(p)
	}
	s, err := db.NewSQLSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for _, sql := range []string{"BEGIN EPOCH TRANSACTION", "INSERT INTO sym (id,name,kind,line) VALUES ('h','A','z',1)"} {
		if err := s.Exec(sql); err != nil {
			t.Fatal(err)
		}
	}
	r, err := s.Query("EXPLAIN ANALYZE SELECT id FROM sym WHERE name='A'")
	if err != nil {
		t.Fatal(err)
	}
	if p := r.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan); p.Index != "" || p.RowsReturned != 4 {
		t.Fatal(p)
	}
	if err := s.Exec("ROLLBACK"); err != nil {
		t.Fatal(err)
	}
	check("A", "aeg", "ix")
	exec(t, db, "DROP INDEX ix")
	check("A", "aeg", "")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := stmt.Execute(ctx, QueryParams{"v": "A"}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestSQLSecondarySelectivity(t *testing.T) {
	db := pageFixture(t)
	var values []string
	for i := 0; i < 1000; i++ {
		values = append(values, fmt.Sprintf("('id%d','func','AuthService%d',%d)", i, i, i))
	}
	exec(t, db, "INSERT INTO sym (id,kind,name,line) VALUES "+strings.Join(values, ","))
	const q = "SELECT id FROM sym WHERE name='AuthService21'"
	if p := analyzeSQL(t, db, q, nil); p.RowsExamined != 1006 || p.IndexHits != 0 {
		t.Fatal(p)
	}
	exec(t, db, "CREATE INDEX names ON sym(name)")
	exec(t, db, "CREATE INDEX kinds ON sym(kind)")
	for i := 0; i < 2; i++ {
		p := analyzeSQL(t, db, q, nil)
		if p.Index != "names" || p.IndexHits != 1 || p.RowsExamined != 1 || p.RowsReturned != 1 || i == 1 && p.IndexBuildRows != 0 {
			t.Fatal(p)
		}
	}
	if p := analyzeSQL(t, db, "SELECT id FROM sym WHERE kind='func' ORDER BY name LIMIT 10", nil); p.Strategy != "table_scan" || p.IndexHits != 0 || p.RowsExamined != 1006 || p.Sort != "bounded_top_k" {
		t.Fatal(p)
	}
	if p := analyzeSQL(t, db, "SELECT id FROM sym WHERE kind='func' AND name='AuthService21'", nil); p.Index != "names" || p.RowsExamined != 1 {
		t.Fatal(p)
	}
}

func TestSQLSecondaryCheckpoint(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, _ := openIndexedDocuments(t, path)
	const q = "SELECT id FROM entities WHERE document_id IN ('page1','page3') ORDER BY id"
	p := analyzeSQL(t, reopened, q, nil)
	if p.Index != "entities_doc" || p.IndexBuildRows != 0 || p.RowsExamined != 3 || p.IndexHits != 2 {
		t.Fatalf("checkpoint: %+v", p)
	}
	r, err := reopened.Query(t.Context(), q)
	if got := pageIDs(t, r, err); got != "acd" {
		t.Fatal(got)
	}
	exec(t, reopened, "UPDATE entities SET document_id='page2' WHERE id='a'")
	r, err = reopened.Query(t.Context(), q)
	if got := pageIDs(t, r, err); got != "cd" {
		t.Fatal(got)
	}
}

func TestSQLSecondaryMaintenance(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "CREATE INDEX names ON sym(name)")
	exec(t, db, "CREATE INDEX lines ON sym(line)")
	const q = "SELECT id FROM sym WHERE name='A' AND line BETWEEN 1 AND 12 ORDER BY id"
	analyzeSQL(t, db, q, nil)
	for _, tc := range []struct{ sql, want string }{
		{"UPDATE sym SET name='A' WHERE id='c'", "bce"},
		{"UPDATE sym SET line=23 WHERE id='e'", "bc"},
		{"UPDATE sym SET name=NULL WHERE id='c'", "b"},
		{"INSERT INTO sym (id,name,line) VALUES ('g','A',10)", "bg"},
		{"DELETE FROM sym WHERE id='b'", "g"},
	} {
		exec(t, db, tc.sql)
		p := analyzeSQL(t, db, q, nil)
		if p.IndexBuildRows != 0 || p.RowsReturned != uint64(len(tc.want)) {
			t.Fatalf("%s: %+v", tc.sql, p)
		}
		r, err := db.Query(t.Context(), q)
		if got := pageIDs(t, r, err); got != tc.want {
			t.Fatal(tc.sql, got)
		}
	}
	// A commit larger than the bounded journal must invalidate derived keys.
	var values []string
	for i := 0; i < 300; i++ {
		values = append(values, fmt.Sprintf("('new%d','N%d',99)", i, i))
	}
	exec(t, db, "INSERT INTO sym (id,name,line) VALUES "+strings.Join(values, ","))
	p := analyzeSQL(t, db, "SELECT id FROM sym WHERE name='N1'", nil)
	if p.RowsReturned != 1 || p.IndexBuildRows == 0 {
		t.Fatal(p)
	}
}

func TestSQLSecondaryConcurrent(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "CREATE INDEX names ON sym(name)")
	q := "SELECT id,name FROM sym WHERE name=$name ORDER BY id"
	stmt := prepareForTest(t, db, q)
	errs := make(chan error, 8)
	for i := 0; i < cap(errs); i++ {
		go func() {
			name := []string{"A", "B"}[i%2]
			for range 60 {
				r, err := stmt.Execute(t.Context(), QueryParams{"name": name})
				if err != nil {
					errs <- err
					return
				}
				if r.Total == 0 {
					errs <- fmt.Errorf("lost stable row %s", name)
					return
				}
				for _, row := range r.Results {
					if row.Metadata["name"] != name {
						errs <- fmt.Errorf("stale result %v", row)
						return
					}
				}
			}
			errs <- nil
		}()
	}
	for i := 0; i < 12; i++ {
		exec(t, db, "UPDATE sym SET name='"+[]string{"A", "B"}[i%2]+"' WHERE id='a'")
	}
	for range cap(errs) {
		if err := <-errs; err != nil {
			t.Error(err)
		}
	}
}
