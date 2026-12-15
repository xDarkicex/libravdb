package libravdb

import (
	"math"
	"slices"
	"testing"
	"time"
)

func TestMixedWindowOrder(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	r, err := db.QueryWithParams(t.Context(), "SELECT d.pk, ROW_NUMBER() OVER (ORDER BY d.pk) AS rn FROM docs d JOIN docs e ON d.pk=e.pk ORDER BY rn DESC, vector_distance(d.vec,$1)", QueryParams{"1": []float32{1, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if r.Total != 4 || r.Results[0].Metadata["pk"] != "d" {
		t.Fatalf("unexpected ranking: %v", r.Results[0].Metadata)
	}
}

func TestHistoryEmptySchema(t *testing.T) {
	db, s := seedGraphParityFixture(t, 100000)
	r, err := db.QueryWithParams(t.Context(), "WITH h AS ("+historyLinks+") SELECT * FROM h", QueryParams{"lo": s.LSN, "hi": s.LSN})
	if err != nil {
		t.Fatal(err)
	}
	if r.Total != 0 || !slices.Equal(r.Columns, []string{"change_kind", "dst", "snapshot_lsn", "src"}) {
		t.Fatalf("got %d %v", r.Total, r.Columns)
	}
	future, err := db.SnapshotAt(t.Context(), time.Date(2500, 1, 1, 0, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatal(err)
	}
	defer future.Close()
	if future.LSN != s.LSN {
		t.Fatal(future.LSN)
	}
}

func TestTemporalImpactPrecision(t *testing.T) {
	measure := func(a, b any) ([]virtualSQLRow, error) {
		return summarizeObservations(t.Context(), []virtualSQLRow{
			{Values: map[string]any{"entity": "e", "event_time": 1, "metric": a}},
			{Values: map[string]any{"entity": "e", "event_time": 2, "metric": b}},
		}, 2, true)
	}
	const v = int64(1 << 53)
	rows, err := measure(v, v+1)
	if err != nil || rows[0].Values["delta"] != int64(1) || rows[0].Values["after_value"] != v+1 {
		t.Fatalf("%v %v", rows, err)
	}
	if _, err := measure(-1e308, 1e308); err == nil {
		t.Fatal("expected floating point overflow")
	}
	if _, err := measure(int64(math.MinInt64), int64(0)); err == nil {
		t.Fatal("expected integer overflow")
	}
}

func TestTemporalPathBoundaries(t *testing.T) {
	budget := &mixedGraphRead{work: 1000}
	rows := []virtualSQLRow{
		{Values: map[string]any{"src": "a", "dst": "b", "event_time": 1, "vector_drift": 99}},
		{Values: map[string]any{"src": "b", "dst": "c", "event_time": 2, "embedding": []float32{1e20}}},
	}
	out, err := walkTemporalEvents(t.Context(), rows, "a", 2, false, budget)
	if err != nil || len(out) != 2 || out[0].Values["vector_drift"] != nil || out[1].Values["vector_drift"] != nil {
		t.Fatalf("%v %v", out, err)
	}
	rows[0].Values["embedding"] = []float32{0}
	out, err = walkTemporalEvents(t.Context(), rows, "a", 2, false, budget)
	x := float64(float32(1e20))
	if err != nil || out[1].Values["vector_drift"] != x*x {
		t.Fatalf("%v %v", out, err)
	}
	cycle := []virtualSQLRow{{Values: map[string]any{"event_id": "a", "cause_id": "b"}}, {Values: map[string]any{"event_id": "b", "cause_id": "a"}}}
	if _, err := walkTemporalEvents(t.Context(), cycle, "a", 1, true, budget); err == nil {
		t.Fatal("cycle beyond depth")
	}
}

func TestMixedNullVectorFusion(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	r, err := db.Query(t.Context(), `WITH paths AS (MATCH (a) OPTIONAL MATCH (a)-[:STAGE5_LINK]->(b) RETURN a.id AS seed,a.vec AS vec,b.vec AS other,a.kind AS kind)
 SELECT seed,RRF(VECTOR_DISTANCE(vec,other),FTS_RANK(kind,'invoice')) AS score FROM paths ORDER BY score DESC,seed`)
	if err != nil {
		t.Fatal(err)
	}
	if r.Total == 0 {
		t.Fatal("no rows")
	}
}
