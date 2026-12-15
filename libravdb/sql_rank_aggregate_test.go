package libravdb

import (
	"slices"
	"strings"
	"testing"
)

func TestDistinctCountComposition(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "CREATE TABLE steps (id TEXT PRIMARY KEY, src TEXT, dst TEXT, event_time BIGINT)")
	// [a, "b c"] and [a, b, c] have identical default Go formatting.
	mustExecSQL(t, db, "INSERT INTO steps (id,src,dst,event_time) VALUES ('1','a','b c',1),('2','a','b',1),('3','b','c',2)")
	const count = "SELECT COUNT(DISTINCT tenant) AS n FROM docs"
	for _, tc := range []struct {
		name, sql string
		want      []int64
	}{
		{"paths", "WITH events AS (SELECT src,dst,event_time FROM steps) SELECT COUNT(DISTINCT path_ids) AS n FROM temporal_paths('events','a') p", []int64{3}},
		{"pathGroups", "WITH events AS (SELECT src,dst,event_time FROM steps) SELECT COUNT(*) AS n FROM temporal_paths('events','a') p GROUP BY path_ids", []int64{1, 1, 1}},
		{"having", count + " HAVING COUNT(DISTINCT tenant)>3", nil},
		{"havingPass", count + " HAVING COUNT(DISTINCT tenant)=2", []int64{2}},
		{"empty", count + " WHERE pk='missing' HAVING COUNT(*)=0", []int64{0}},
		{"unionAll", count + " WHERE pk='a' UNION ALL " + count, []int64{1, 2}},
		{"nested", "WITH counts AS (" + count + " WHERE pk='a' UNION ALL " + count + ") SELECT n FROM counts ORDER BY n", []int64{1, 2}},
		{"paged", count + " WHERE pk='a' UNION ALL " + count + " ORDER BY n DESC LIMIT 1", []int64{2}},
		{"union", count + " UNION " + count, []int64{2}},
		{"cte", "WITH x AS (SELECT tenant FROM docs) SELECT COUNT(DISTINCT tenant) AS n FROM x UNION ALL SELECT COUNT(*) AS total FROM x", []int64{2, 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := db.Query(t.Context(), tc.sql)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(r.Columns, []string{"n"}) || r.Total != len(tc.want) {
				t.Fatalf("got %v, %d rows, want n %v", r.Columns, r.Total, tc.want)
			}
			for i, n := range tc.want {
				if r.Results[i].Metadata["n"] != n {
					t.Fatalf("row %d got %v want %d", i, r.Results[i].Metadata, n)
				}
			}
		})
	}
}

func TestOrderedSinglePathIDs(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	for _, tc := range []struct{ order, want string }{
		{"second DESC LIMIT 1", "d"}, {"SECOND DESC LIMIT 1", "d"}, {"first, second DESC LIMIT 1", "c"}, {"second DESC OFFSET 1 LIMIT 1", "c"},
	} {
		r, err := db.Query(t.Context(), "MATCH (a)-[:STAGE5_LINK]->(b) RETURN a.id AS first,b.id AS second ORDER BY "+tc.order)
		if err != nil {
			t.Fatal(err)
		}
		if r.Total != 1 || r.Results[0].Metadata["second"] != tc.want {
			t.Errorf("%s got %v want %v", tc.order, r.Results, tc.want)
		}
	}
}

func TestRRFZeroLimit(t *testing.T) {
	db := seedSQLLiveRank(t, 10)
	for _, limit := range []string{"0", "$n"} {
		r, err := db.QueryWithParams(t.Context(), strings.Replace(liveRankSQL, "LIMIT 10", "LIMIT "+limit, 1), QueryParams{"q": []float32{1, 0, 0}, "n": 0})
		if err != nil {
			t.Fatal(err)
		}
		if r.Total != 0 || len(r.Results) != 0 || !slices.Equal(r.Columns, []string{"id", "score"}) {
			t.Errorf("LIMIT %s got %d rows %v", limit, r.Total, r.Columns)
		}
	}
}

func BenchmarkDistinctContent(b *testing.B) {
	db := seedSQLLiveRank(b, 1024)
	for b.Loop() {
		r, err := db.Query(b.Context(), "SELECT COUNT(DISTINCT content) AS n FROM documents")
		if err != nil || r.Results[0].Metadata["n"] != int64(2) {
			b.Fatalf("got %v %v", r, err)
		}
	}
}
