package libravdb

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

const cellPattern = "MATCH (rh:pcf_entities)-[:ROW_HEADER_OF]->(row:pcf_entities)-[:CONTAINS]->(cell:pcf_entities)<-[:COLUMN_HEADER_OF]-(ch:pcf_entities) "
const cellOrder = " ORDER BY rh.id, row.id, cell.id, ch.id"
const cellFilter = "WHERE rh.document_id = $doc_id "
const cellReturn = "RETURN rh.document_id AS doc_id, rh.text AS row_header, ch.text AS col_header, cell.text AS value"

func TestIndexedCellChain(t *testing.T) {
	db, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "cells.db")))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	// The runtime kind registry is process-wide. Keep the synthetic names
	// separate from the numeric kind assignments in the NEC fixture.
	pattern := strings.ReplaceAll(cellPattern, "[:", "[:TEST_CELL_")
	for _, sql := range []string{
		"CREATE GRAPH TABLE pcf_entities (id TEXT PRIMARY KEY, document_id TEXT, text TEXT)",
		"CREATE EDGE TYPE TEST_CELL_ROW_HEADER_OF", "CREATE EDGE TYPE TEST_CELL_CONTAINS", "CREATE EDGE TYPE TEST_CELL_COLUMN_HEADER_OF",
		"INSERT INTO pcf_entities (id,document_id,text) VALUES ('a','NEC/page-0740','A'),('b','NEC/page-0164','B'),('r','row','row'),('c','cell','42'),('x','tier','X'),('y','tier','Y'),('z','tier',NULL),('n',NULL,'N')",
		"CREATE INDEX IF NOT EXISTS idx_doc ON pcf_entities (document_id)",
	} {
		documentQuery(t, db, sql)
	}
	for _, edge := range []string{"'a','TEST_CELL_ROW_HEADER_OF','r'", "'b','TEST_CELL_ROW_HEADER_OF','r'", "'n','TEST_CELL_ROW_HEADER_OF','r'", "'r','TEST_CELL_CONTAINS','c'", "'x','TEST_CELL_COLUMN_HEADER_OF','c'", "'y','TEST_CELL_COLUMN_HEADER_OF','c'", "'z','TEST_CELL_COLUMN_HEADER_OF','c'"} {
		documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ("+edge+")")
	}
	ctx := t.Context()
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		filter string
		value  any
		count  int
	}{
		{cellFilter, "NEC/page-0740", 3}, {cellFilter, "NEC/page-0164", 3}, {cellFilter, "absent", 0}, {cellFilter, nil, 0},
		{"WHERE cell.document_id = $doc_id ", "cell", 9}, {"WHERE ch.document_id = $doc_id ", "tier", 9},
		{"WHERE rh.document_id = $doc_id AND ch.text = 'X' ", "NEC/page-0740", 1},
		{"", nil, 9},
	} {
		sql := pattern + tc.filter + cellReturn
		params := QueryParams{"doc_id": tc.value}
		db.ResetSQLStats()
		got, err := db.QueryWithParams(ctx, sql, params)
		if err != nil {
			t.Fatal(err)
		}
		if tc.value != nil && db.SQLStats().IndexHits == 0 {
			t.Fatalf("missed index for %s", sql)
		}
		want, err := db.QueryAtLSN(ctx, lsn, sql, params, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(got.Results) != tc.count || !reflect.DeepEqual(cellValues(got), cellValues(want)) {
			t.Fatalf("%v: %v vs %v", tc, cellValues(got), cellValues(want))
		}
	}
	params := QueryParams{"doc_id": "NEC/page-0740"}
	for _, suffix := range []string{" LIMIT 1", " ORDER BY col_header LIMIT 1"} {
		db.ResetSQLStats()
		result, err := db.QueryWithParams(ctx, pattern+cellFilter+cellReturn+suffix, params)
		if err != nil || len(result.Results) != 1 {
			t.Fatalf("%s: %v %v", suffix, result, err)
		}
		if suffix == " LIMIT 1" && db.SQLStats().GraphExpansions >= 5 {
			t.Fatalf("expanded beyond limit: %+v", db.SQLStats())
		}
	}
	// Two starts and two first-hop targets, each with a tied group of headers.
	for _, sql := range []string{
		"INSERT INTO pcf_entities (id,document_id,text) VALUES ('d','NEC/page-0740','D'),('s','row','row2'),('e','cell','88')",
		"INSERT INTO GRAPH_EDGES VALUES ('d','TEST_CELL_ROW_HEADER_OF','s')",
		"INSERT INTO GRAPH_EDGES VALUES ('a','TEST_CELL_ROW_HEADER_OF','s')",
		"INSERT INTO GRAPH_EDGES VALUES ('s','TEST_CELL_CONTAINS','e')",
		"INSERT INTO GRAPH_EDGES VALUES ('y','TEST_CELL_COLUMN_HEADER_OF','e')",
		"INSERT INTO GRAPH_EDGES VALUES ('x','TEST_CELL_COLUMN_HEADER_OF','e')",
	} {
		documentQuery(t, db, sql)
	}
	full := pattern + cellFilter + cellReturn
	for _, tc := range []struct {
		order, window string
		start, n      int
	}{
		{cellOrder, " LIMIT 2", 0, 2},
		{" ORDER BY rh.id DESC, row.id DESC, cell.id, ch.id DESC", " SKIP 1 LIMIT 3", 1, 3},
		{" ORDER BY rh.id, row.id DESC, col_header DESC", " LIMIT 1", 0, 1},
		{" ORDER BY ch.text DESC, rh.id, row.id", " LIMIT 2", 0, 2},
	} {
		reference, err := db.QueryWithParams(ctx, full+tc.order, params)
		if err != nil {
			t.Fatal(err)
		}
		got, err := db.QueryWithParams(ctx, full+tc.order+tc.window, params)
		if err != nil {
			t.Fatal(err)
		}
		if len(got.Results) != tc.n || len(got.Columns) != 4 {
			t.Fatalf("unexpected result shape: %+v", got)
		}
		for i, row := range got.Results {
			if len(row.Metadata) != 4 || !reflect.DeepEqual(row.Metadata, reference.Results[i+tc.start].Metadata) {
				t.Fatalf("%s row %d: %v vs %v", tc.order, i, row.Metadata, reference.Results[i+tc.start].Metadata)
			}
		}
	}
	db.ResetSQLStats()
	first, err := db.QueryWithParams(ctx, full+cellOrder+" LIMIT 1", params)
	if err != nil || len(first.Results) != 1 || first.Results[0].Metadata["col_header"] != "X" || first.Results[0].Metadata["value"] != "42" {
		t.Fatalf("hidden ID order: %v %v", first, err)
	}
	if n := db.SQLStats().GraphExpansions; n > 6 {
		t.Fatalf("expected only the first complete group, expanded %d edges", n)
	}
	for _, tc := range []struct{ direction, want string }{{"ASC", "x"}, {"DESC", "z"}} {
		// Only the ID is returned. The hidden text key has a NULL on z.
		got, err := db.QueryWithParams(ctx, pattern+cellFilter+"RETURN ch.id AS header ORDER BY ch.text "+tc.direction+" LIMIT 1", params)
		if err != nil || len(got.Results) != 1 || got.Results[0].Metadata["header"] != tc.want {
			t.Fatalf("hidden text %s: %v %v", tc.direction, got, err)
		}
	}
	for _, sql := range []string{pattern + "RETURN DISTINCT rh.text AS t ORDER BY ch.id", pattern + "RETURN count(*) AS n ORDER BY ch.id", full + " ORDER BY unknown.id"} {
		if _, err := db.QueryWithParams(ctx, sql, params); err == nil {
			t.Fatalf("accepted invalid order: %s", sql)
		}
	}
}

func cellValues(r *SearchResults) []string {
	values := make([]string, len(r.Results))
	for i, row := range r.Results {
		values[i] = fmt.Sprint(row.Metadata)
	}
	slices.Sort(values)
	return values
}

// LIBRAVDB_NEC_STORE points to a closed fixture. Only the copy is opened.
func BenchmarkNECCellLookup(b *testing.B) {
	src := os.Getenv("LIBRAVDB_NEC_STORE")
	if src == "" {
		b.Skip("set LIBRAVDB_NEC_STORE")
	}
	f, err := os.Open(src)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	path := filepath.Join(b.TempDir(), "nec.db")
	dst, err := os.Create(path)
	if err != nil {
		b.Fatal(err)
	}
	_, err = io.Copy(dst, f)
	closeErr := dst.Close()
	if err != nil || closeErr != nil {
		b.Fatal(err, closeErr)
	}
	db, err := Open(WithStoragePath(path))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	for _, tc := range []struct {
		page  string
		limit int
	}{{"0740", 15}, {"0164", 10}} {
		b.Run(tc.page, func(b *testing.B) {
			params := QueryParams{"doc_id": "NEC/page-" + tc.page}
			window := fmt.Sprintf(" LIMIT %d", tc.limit)
			// A pinned epoch forces the reference scan. MATCH without ORDER BY
			// may yield different prefixes, so compare all rows with multiplicity.
			lsn, err := db.LatestCommitLSN(b.Context())
			if err != nil {
				b.Fatal(err)
			}
			full := cellPattern + cellFilter + cellReturn
			want, err := db.QueryAtLSN(b.Context(), lsn, full, params, nil)
			if err != nil {
				b.Fatal(err)
			}
			got, err := db.QueryWithParams(b.Context(), full, params)
			if err != nil || !slices.Equal(cellValues(got), cellValues(want)) {
				b.Fatalf("snapshot mismatch: %v", err)
			}
			// Compare the exact prefix to a full sort with all IDs exposed.
			ref, err := db.QueryWithParams(b.Context(), full+", rh.id AS rid, row.id AS rwid, cell.id AS cid, ch.id AS hid"+cellOrder, params)
			if err != nil {
				b.Fatal(err)
			}
			ordered, err := db.QueryWithParams(b.Context(), full+cellOrder+window, params)
			if err != nil || len(ordered.Results) != tc.limit {
				b.Fatal(err)
			}
			for i, row := range ordered.Results {
				for _, k := range []string{"rid", "rwid", "cid", "hid"} {
					delete(ref.Results[i].Metadata, k)
				}
				if !reflect.DeepEqual(row.Metadata, ref.Results[i].Metadata) {
					b.Fatalf("ordered result differs at %d", i)
				}
			}
			for _, mode := range []struct{ name, order string }{{"unordered", ""}, {"ordered", cellOrder}} {
				b.Run(mode.name, func(b *testing.B) {
					sql := full + mode.order + window
					for b.Loop() {
						r, err := db.QueryWithParams(b.Context(), sql, params)
						if err != nil || len(r.Results) != tc.limit {
							b.Fatal(err, r)
						}
					}
				})
			}
		})
	}
}
