package libravdb

import (
	"fmt"
	"os"
	osexec "os/exec"
	"slices"
	"strings"
	"testing"
)

const pageSchema = "CREATE TABLE sym (id TEXT PRIMARY KEY, kind TEXT, name TEXT, line INT)"
const pageData = "INSERT INTO sym (id,kind,name,line) VALUES ('a','x','Z',3),('b','x','A',12),('c','y','C',2),('d','y','B',2),('e','x','A',2),('f','y',NULL,1)"

func pageFixture(t *testing.T) *Database {
	db := openTempDB(t, "ordering")
	t.Cleanup(func() { db.Close() })
	exec(t, db, pageSchema)
	exec(t, db, pageData)
	return db
}

func pageIDs(t *testing.T, r *SearchResults, err error) string {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
	if r.Total != len(r.Results) {
		t.Fatalf("total %d, rows %d", r.Total, len(r.Results))
	}
	var ids strings.Builder
	for _, row := range r.Results {
		ids.WriteString(row.ID)
	}
	return ids.String()
}

func TestOrderAndLimitRegression(t *testing.T) {
	db := pageFixture(t)
	ctx := t.Context()
	for _, tc := range []struct{ q, want string }{
		{"SELECT id FROM sym ORDER BY kind, name, line", "ebadcf"},
		{"SELECT id FROM sym ORDER BY kind DESC, name DESC, line ASC", "fcdaeb"},
		{"SELECT id, name AS label FROM sym ORDER BY kind, label, line DESC LIMIT 3 OFFSET 1", "ead"},
		{"SELECT id FROM sym ORDER BY kind, line DESC, id DESC", "baedcf"},
		{"SELECT id FROM sym WHERE kind='x' ORDER BY name, line LIMIT 1", "e"},
		{"SELECT id AS pk FROM sym ORDER BY kind,pk DESC LIMIT 2", "eb"},
		{"SELECT id FROM sym WHERE kind='x' UNION ALL SELECT id FROM sym WHERE kind='y' LIMIT 0", ""},
		{"SELECT id FROM sym EXCEPT SELECT id FROM sym WHERE kind='x' LIMIT 0", ""},
		{"SELECT id FROM sym EXCEPT SELECT id FROM sym WHERE kind='x' ORDER BY id LIMIT 1 OFFSET 1", "d"},
		{"SELECT id FROM sym INTERSECT SELECT id FROM sym WHERE kind='x' ORDER BY id DESC LIMIT 1", "e"},
		{"SELECT id FROM sym LIMIT 0", ""},
		{"SELECT id FROM sym WHERE id='b' LIMIT 0", ""},
		{"SELECT id FROM sym WHERE id IN ('a','b') LIMIT 0", ""},
		{"SELECT id FROM sym WHERE kind='x' ORDER BY id LIMIT 0", ""},
		{"SELECT id FROM sym ORDER BY kind,name LIMIT 0 OFFSET 2", ""},
		{"SELECT COUNT(*) AS n FROM sym LIMIT 0", ""},
		{"SELECT kind,COUNT(*) AS n FROM sym GROUP BY kind LIMIT 0", ""},
		{"SELECT s.id FROM sym s JOIN sym t ON s.id=t.id LIMIT 0", ""},
		{"SELECT relname FROM pg_class LIMIT 0", ""},
	} {
		t.Run(tc.q, func(t *testing.T) {
			r, err := db.Query(ctx, tc.q)
			if got := pageIDs(t, r, err); got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
			if len(r.Columns) == 0 {
				t.Error("missing schema")
			}
			if len(r.Columns) == 1 && r.Columns[0] == "id" {
				for _, key := range []string{"kind", "name", "line"} {
					assertMetadataLacksKey(t, r, key)
				}
			}
		})
	}
}

func TestOrderAndLimitRebinding(t *testing.T) {
	db := pageFixture(t)
	ctx := t.Context()
	const q = "SELECT id FROM sym WHERE kind=$kind ORDER BY name ASC,line DESC LIMIT $n OFFSET $skip"
	stmt := prepareForTest(t, db, q)
	for _, tc := range []struct {
		n, skip int
		want    string
	}{{1, 0, "b"}, {0, 0, ""}, {2, 1, "ea"}, {0, 1, ""}, {4, 0, "bea"}} {
		p := QueryParams{"kind": "x", "n": tc.n, "skip": tc.skip}
		for _, run := range []func() (*SearchResults, error){func() (*SearchResults, error) { return db.QueryWithParams(ctx, q, p) }, func() (*SearchResults, error) { return stmt.Execute(ctx, p) }} {
			r, err := run()
			if got := pageIDs(t, r, err); got != tc.want {
				t.Fatalf("%v: got %q want %q", p, got, tc.want)
			}
		}
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "UPDATE sym SET name='AAA' WHERE id='a'")
	for _, n := range []int{0, 2} {
		r, err := db.QueryWithParams(ctx, "SELECT id FROM sym AS OF LSN $lsn ORDER BY kind,name,line LIMIT $n", QueryParams{"lsn": int64(lsn), "n": n})
		if got := pageIDs(t, r, err); got != "eb"[:n] {
			t.Fatalf("snapshot limit %d: %s", n, got)
		}
	}
}

// The portable checks above always run. Use a real SQLite process as an
// independent oracle when installed, keeping the Go module dependency-free.
func TestSQLiteOrderLimitDifferential(t *testing.T) {
	path, err := osexec.LookPath("sqlite3")
	if err != nil {
		t.Skip("SQLite CLI unavailable")
	}
	db := pageFixture(t)
	var queries, reference []string
	for _, order := range []string{"kind, name, line", "kind DESC, name DESC, line DESC", "line, kind DESC, id DESC", "kind, line DESC, name ASC", "kind, lower(name), id", "s.kind DESC, s.line, s.id DESC"} {
		for _, page := range []string{"", " LIMIT 0", " LIMIT 1", " LIMIT 2 OFFSET 1", " LIMIT 10 OFFSET 4", " LIMIT 3 OFFSET 10"} {
			// Explicit NULL placement matches the engine's PostgreSQL defaults.
			q := "SELECT id FROM sym AS s ORDER BY " + order + page
			queries = append(queries, q)
			terms := strings.Split(order, ", ")
			for i, key := range terms {
				if strings.HasSuffix(key, " DESC") {
					terms[i] += " NULLS FIRST"
				} else {
					terms[i] += " NULLS LAST"
				}
			}
			reference = append(reference, "SELECT id FROM sym AS s ORDER BY "+strings.Join(terms, ", ")+page)
		}
	}
	var script strings.Builder
	fmt.Fprintf(&script, "%s;\n%s;\n", pageSchema, pageData)
	for _, q := range reference {
		fmt.Fprintf(&script, "%s;\n.print END\n", q)
	}
	cmd := osexec.Command(path, "-batch", "-bail", "-init", os.DevNull, ":memory:")
	cmd.Stdin = strings.NewReader(script.String())
	raw, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("sqlite3: %v %s", err, raw)
	}
	groups := strings.Split(strings.ReplaceAll(string(raw), "\r", ""), "END\n")
	if len(groups) != len(queries)+1 {
		t.Fatalf("bad SQLite output %q", raw)
	}
	for i, q := range queries {
		r, err := db.Query(t.Context(), q)
		got := pageIDs(t, r, err)
		want := strings.Join(strings.Fields(groups[i]), "")
		if got != want {
			t.Errorf("%s: LibraVDB=%q SQLite=%q", q, got, want)
		}
	}
}

func BenchmarkSQLOrderLimit(b *testing.B) {
	db := bmFixture(b, 10000, "plain")
	for _, tc := range []struct {
		name, q string
		n       int
	}{
		{"Order", "SELECT id,name FROM nodes WHERE kind='func' ORDER BY name LIMIT 10", 10},
		{"Multiple", "SELECT id,name FROM nodes WHERE kind='func' ORDER BY language, name DESC, id LIMIT 10", 10},
		{"Hidden", "SELECT id FROM nodes WHERE kind='func' ORDER BY language, name DESC, id LIMIT 10", 10},
		{"Zero", "SELECT id FROM nodes WHERE kind='func' ORDER BY name LIMIT 0", 0},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				r, err := db.Query(b.Context(), tc.q)
				if err != nil || r.Total != tc.n || !slices.Contains(r.Columns, "id") {
					b.Fatalf("%v %v", err, r)
				}
			}
		})
	}
}

func TestOrderLimitVirtualAndJoin(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "CREATE TABLE lookup (id TEXT PRIMARY KEY, name TEXT)")
	exec(t, db, "INSERT INTO lookup (id,name) VALUES ('a','Z'),('b','Z'),('e','A')")
	for _, tc := range []struct{ q, want string }{
		{"WITH s AS (SELECT id FROM sym ORDER BY kind,name,line LIMIT 1) SELECT id FROM s", "e"},
		{"SELECT id FROM (SELECT id FROM sym ORDER BY kind,name,line LIMIT 1) s", "e"},
		{"SELECT name AS kind FROM sym ORDER BY sym.kind,name,line", "ebadcf"},
		{"WITH s AS (SELECT id,kind,name,line FROM sym) SELECT id FROM s ORDER BY kind,name,line LIMIT 2", "eb"},
		{"SELECT id FROM (SELECT id,kind,name,line FROM sym) s ORDER BY kind,name,line LIMIT 2", "eb"},
		{"SELECT s.id FROM sym s JOIN lookup t ON s.id=t.id ORDER BY t.name,s.line DESC LIMIT 2", "eb"},
		{"SELECT id FROM sym ORDER BY kind,lower(name),line LIMIT 2", "eb"},
		{"SELECT id FROM sym WHERE kind='x' ORDER BY name, line LIMIT 2 OFFSET 1", "ba"},
	} {
		t.Run(tc.q, func(t *testing.T) {
			r, err := db.Query(t.Context(), tc.q)
			if got := pageIDs(t, r, err); got != tc.want {
				t.Fatalf("got %s want %s", got, tc.want)
			}
		})
	}
}

func TestSQLZeroLimitNoScan(t *testing.T) {
	db := pageFixture(t)
	db.ResetSQLStats()
	for _, q := range []string{"SELECT * FROM sym LIMIT 0", "SELECT id FROM sym WHERE id='a' LIMIT 0", "SELECT id FROM sym WHERE kind='x' ORDER BY name,line LIMIT 0"} {
		r, err := db.Query(t.Context(), q)
		if got := pageIDs(t, r, err); got != "" || len(r.Columns) == 0 || len(r.Columns) != len(r.ColumnTypes) {
			t.Fatalf("%s: %+v", q, r)
		}
	}
	if stats := db.SQLStats(); stats.RowsExamined != 0 || stats.IndexHits != 0 {
		t.Fatalf("unnecessary work: %+v", stats)
	}
}

func TestCompoundOrderNumericTypes(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "CREATE TABLE nums (id TEXT PRIMARY KEY, label TEXT, n BIGINT)")
	exec(t, db, "INSERT INTO nums (id,label,n) VALUES ('a','2',9007199254740993),('b','10',9007199254740992),('c','2',9007199254740992)")
	for _, suffix := range []string{"", " LIMIT 3"} {
		r, err := db.Query(t.Context(), "SELECT id FROM nums ORDER BY label,n"+suffix)
		if got := pageIDs(t, r, err); got != "bca" {
			t.Fatal(got)
		}
	}
}

func TestCompoundVectorDistancePage(t *testing.T) {
	db := pageFixture(t)
	exec(t, db, "CREATE TABLE t (id TEXT PRIMARY KEY, name TEXT, vec VECTOR(2))")
	exec(t, db, "INSERT INTO t (id,name,vec) VALUES ('a','Z','[1,0]'),('b','B','[1,0]'),('c','A','[0,1]')")
	for _, q := range []string{
		"SELECT id FROM t ORDER BY vec <-> $v, name",
		"SELECT id FROM t ORDER BY VECTOR_DISTANCE(vec,$v), name",
		"SELECT id,VECTOR_DISTANCE(vec,$v) AS dist FROM t ORDER BY dist, name",
	} {
		for _, n := range []int{1, 0, 2} {
			r, err := db.QueryWithParams(t.Context(), q+" LIMIT $n", QueryParams{"v": []float32{1, 0}, "n": n})
			if got := pageIDs(t, r, err); got != "ba"[:n] {
				t.Errorf("%s limit %d: got %q", q, n, got)
			}
		}
	}
}

func TestSingleTextPageMatchesFullSort(t *testing.T) {
	db := pageFixture(t)
	for _, filter := range []string{"kind='x'", "line>0"} {
		for _, direction := range []string{"ASC", "DESC"} {
			q := "SELECT id FROM sym WHERE " + filter + " ORDER BY name " + direction
			r, err := db.Query(t.Context(), q)
			want := pageIDs(t, r, err)
			r, err = db.Query(t.Context(), q+" LIMIT 1 OFFSET 1")
			if got := pageIDs(t, r, err); got != want[1:2] {
				t.Errorf("%s got %q, full order %q", q, got, want)
			}
		}
	}
}
