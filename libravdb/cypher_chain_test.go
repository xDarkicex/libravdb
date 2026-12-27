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
			sql := cellPattern + cellFilter + cellReturn + fmt.Sprintf(" LIMIT %d", tc.limit)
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
			for b.Loop() {
				r, err := db.QueryWithParams(b.Context(), sql, params)
				if err != nil || len(r.Results) != tc.limit {
					b.Fatal(err, r)
				}
			}
		})
	}
}
