package libravdb

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
)

func seedTemporalChain(t testing.TB, n int) *Database {
	db, _ := seedGraphParityFixture(t, 1000000)
	mustExecSQL(t, db, "CREATE TABLE signals (id TEXT PRIMARY KEY, event_id TEXT, cause_id TEXT, event_time BIGINT, provenance TEXT)")
	var rows []string
	for i := 1; i <= n; i++ {
		rows = append(rows, fmt.Sprintf("('%d','e%d','e%d',%d,'trace')", i, i, i-1, i))
	}
	mustExecSQL(t, db, "INSERT INTO signals (id,event_id,cause_id,event_time,provenance) VALUES "+strings.Join(rows, ","))
	return db
}

const chainCTE = "WITH events AS (SELECT event_id,cause_id,event_time,provenance,cause_id AS src,event_id AS dst FROM signals) "

func BenchmarkTemporalChain(b *testing.B) {
	db := seedTemporalChain(b, 256)
	for _, tc := range []struct{ name, q string }{
		{"lineage", "SELECT target,hops FROM causal_lineage('events','e0') l"},
		{"history", "SELECT target,path_ids,path_provenance FROM causal_lineage('events','e0') l"},
		{"paths", "SELECT target,hops FROM temporal_paths('events','e0') p"},
		{"page", "SELECT target FROM temporal_paths('events','e0') p LIMIT 5"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			want := 256
			if tc.name == "page" {
				want = 5
			}
			for b.Loop() {
				r, err := db.Query(b.Context(), chainCTE+tc.q)
				if err != nil || r.Total != want {
					b.Fatalf("%v %v", err, r)
				}
			}
		})
	}
}
func BenchmarkTemporalVersions(b *testing.B) {
	db, snap := seedGraphParityFixture(b, 100000)
	c, err := db.CreateCollection(b.Context(), "archives", WithDimension(384))
	if err != nil {
		b.Fatal(err)
	}
	v := make([]float32, 384)
	v[0] = 1
	for i := range 128 {
		if err := c.Insert(b.Context(), fmt.Sprint(i), v, map[string]any{"tag": "x"}); err != nil {
			b.Fatal(err)
		}
	}
	source := fmt.Sprintf(" FROM VERSIONS OF archives BETWEEN TIMESTAMP '%s' AND TIMESTAMP '%s'", snap.Timestamp.Format(time.RFC3339Nano), time.Now().Add(time.Second).UTC().Format(time.RFC3339Nano))
	for _, tc := range []struct {
		name, q string
		want    int
	}{{"ids", "SELECT id,begin_lsn" + source, 128}, {"filtered", "SELECT id" + source + " WHERE id = '79'", 1}, {"all", "SELECT *" + source, 128}, {"page", "SELECT id" + source + " LIMIT 5", 5}} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				r, err := db.Query(b.Context(), tc.q)
				if err != nil || r.Total != tc.want {
					b.Fatalf("%v %v", err, r)
				}
			}
		})
	}
}

func TestTemporalProjectionParity(t *testing.T) {
	db := seedTemporalChain(t, 12)
	for _, tc := range []struct{ cols, from string }{
		{"target,hops", "causal_lineage('events','e0') l"},
		{"l.target,path_ids", "causal_lineage('events','e0') l"},
		{"target,path_provenance", "causal_lineage('events','e0') l"},
		{"target,path_times", "temporal_paths('events','e0') p"},
		{"target,path_ids,path_times", "temporal_paths('events','e0') p"},
	} {
		sql := chainCTE + "SELECT " + tc.cols + " FROM " + tc.from
		full, err := db.Query(t.Context(), sql+" WHERE hops > 0")
		if err != nil || full.Total != 12 {
			t.Fatalf("%s: %v", sql, err)
		}
		page, err := db.Query(t.Context(), sql+" LIMIT 4 OFFSET 2")
		if err != nil || !reflect.DeepEqual(page.Results, full.Results[2:6]) {
			t.Fatalf("page mismatch %s: %v", sql, err)
		}
	}
}
func TestTemporalPageStillValidates(t *testing.T) {
	rows := []virtualSQLRow{
		{Values: map[string]any{"src": "a", "dst": "b", "event_time": 1, "embedding": []float32{1}}},
		{Values: map[string]any{"src": "b", "dst": "c", "event_time": 2, "embedding": []float32{1, 2}}},
	}
	p := temporalReadProjection{prefix: 1, fields: map[string]bool{"target": true}}
	if _, err := walkProjectedEvents(t.Context(), rows, "a", 2, false, &mixedGraphRead{work: 100}, p); err == nil || !strings.Contains(err.Error(), "dimension mismatch") {
		t.Fatalf("later error %v", err)
	}
	delete(rows[1].Values, "embedding")
	a, b := &mixedGraphRead{work: 100}, &mixedGraphRead{work: 100}
	full, err := walkTemporalEvents(t.Context(), rows, "a", 2, false, a)
	if err != nil || len(full) != 2 {
		t.Fatal(err)
	}
	page, err := walkProjectedEvents(t.Context(), rows, "a", 2, false, b, p)
	if err != nil || len(page) != 1 || a.work != b.work {
		t.Fatalf("page budget %d vs %d: %v", a.work, b.work, err)
	}
}
func TestHistoryRowKeyParity(t *testing.T) {
	for _, s := range []string{"", "a", "b", "α", "<>", "\n", "\x00", "\xff", "a\"b", "\\", "&"} {
		for _, m := range []map[string]any{{s: s}, {"src": s, "dst": "x"}, {"a": s, "b": nil}, {"v": []any{s}}, {"a": s, "b": 1, "c": false}} {
			want, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			got, err := historyRowKey(m)
			if err != nil || got != string(want) {
				t.Fatalf("%q vs %q, %v", got, want, err)
			}
		}
	}
}

func TestTemporalVersionLookupParity(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	c, err := db.CreateCollection(t.Context(), "archives", WithDimension(2))
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"01", "1", "x"} {
		if err := c.Insert(t.Context(), id, []float32{1, 2}, map[string]any{"tag": "old"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Update(t.Context(), "1", []float32{2, 1}, map[string]any{"tag": "new"}); err != nil {
		t.Fatal(err)
	}
	source := fmt.Sprintf(" FROM VERSIONS OF archives BETWEEN TIMESTAMP '%s' AND TIMESTAMP '%s'", snap.Timestamp.Format(time.RFC3339Nano), time.Now().Add(time.Second).UTC().Format(time.RFC3339Nano))
	read := func(query string, n int) *SearchResults {
		t.Helper()
		r, err := db.Query(t.Context(), query)
		if err != nil || r.Total != n {
			t.Fatalf("%s: %v, %v", query, r, err)
		}
		return r
	}
	q := "SELECT id,tag,version" + source
	for id, n := range map[string]int{"01": 1, "1": 2, "missing": 0} {
		got := read(q+" WHERE id = '"+id+"'", n)
		want := read(q+" WHERE '"+id+"' = id", n)
		if !reflect.DeepEqual(got.Results, want.Results) {
			t.Fatalf("lookup mismatch %s", id)
		}
	}
	full := read(q, 4)
	page := read(q+" LIMIT 2 OFFSET 1", 2)
	if !reflect.DeepEqual(page.Results, full.Results[1:3]) {
		t.Fatal("version page mismatch")
	}
	read("SELECT DISTINCT id"+source+" LIMIT 3", 3)
	read("SELECT id"+source+" WHERE tag='new' LIMIT 1", 1)
	full.Results[1].Metadata["tag"] = "changed"
	if read(q, 4).Results[1].Metadata["tag"] != "old" {
		t.Fatal("result mutated stored history")
	}
}
