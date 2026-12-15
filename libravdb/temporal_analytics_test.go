package libravdb

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestTemporalAnalytics(t *testing.T) {
	db, base := seedGraphParityFixture(t, 1000000)
	mustExecSQL(t, db, "CREATE TABLE readings (id TEXT PRIMARY KEY, entity TEXT, metric BIGINT, event_time BIGINT, src TEXT, dst TEXT, event_kind TEXT, vec VECTOR(2))")
	mustExecSQL(t, db, `INSERT INTO readings (id,entity,metric,event_time,src,dst,event_kind,vec) VALUES
 ('r1','e2',3,10,'a','b','receive','[1,0]'),
 ('r2','e2',8,20,'b','c','send','[0,1]'),
 ('r3','e2',9,25,'b','d','close','[0,1]'),
 ('r4','e2',2,30,'a','c','later','[1,0]')`)
	const rows = "WITH samples AS (SELECT src,dst,event_kind,event_time,entity,metric,vec AS embedding FROM readings) "
	const links = "WITH links AS (MATCH (a)-[:STAGE5_LINK]->(b) RETURN a.id AS src,b.id AS dst) "
	params := QueryParams{"base": base.LSN, "q": []float32{0, 1}}
	for _, tc := range []struct {
		name, query string
		want        []string
	}{
		{"stats", `WITH samples AS (SELECT entity,event_time,vec <=> $q < 0.2 AS matched FROM readings)
 SELECT entity,first_matched_at,last_matched_at,time_in_state,change_count,stability_score FROM temporal_stats('samples',40) s`, []string{"e2:20:25:10:2:0.33333333333333337"}},
		{"delta", rows + "SELECT entity,before_value,after_value,delta FROM impact_at('samples',20) s", []string{"e2:3:8:5"}},
		{"pattern", rows + "SELECT a,b,c,d,duration FROM event_pattern('samples','a:receive:b,b:send:c,b:close:d',15) p", []string{"a:b:c:d:15"}},
		{"outside", rows + "SELECT a FROM event_pattern('samples','a:receive:b,b:send:c,b:close:d',14) p", nil},
		{"earliest", rows + "SELECT target,ended_at,duration FROM temporal_routes('samples','a','earliest') p WHERE target='c'", []string{"c:20:10"}},
		{"fastest", rows + "SELECT target,ended_at,duration FROM temporal_routes('samples','a','fastest') p WHERE target='c'", []string{"c:30:0"}},
		{"drift", rows + "SELECT target,vector_drift FROM temporal_paths('samples','a') p WHERE hops=2 ORDER BY target", []string{"c:2", "d:2"}},
		{"reach", links + "SELECT target,hops FROM graph_reach('links','a') g ORDER BY target", []string{"b:1", "c:1", "d:2"}},
		{"overlay", links + "SELECT target,hops FROM graph_reach('links','a','a','b') g ORDER BY target", []string{"c:1"}},
		{"metrics", links + "SELECT vertex_id,component,in_degree,out_degree FROM graph_metrics('links') g ORDER BY vertex_id", []string{"a:a:0:2", "b:a:1:1", "c:a:1:0", "d:a:1:0"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := db.QueryWithParams(t.Context(), tc.query, params)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, r := range res.Results {
				var parts []string
				for _, c := range res.Columns {
					parts = append(parts, fmt.Sprint(r.Metadata[c]))
				}
				got = append(got, strings.Join(parts, ":"))
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
	scores, err := db.Query(t.Context(), links+"SELECT pagerank FROM graph_metrics('links') g")
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, r := range scores.Results {
		v, _ := scalarNumber(r.Metadata["pagerank"])
		sum += v
	}
	if math.IsNaN(sum) || math.Abs(sum-1) > 1e-10 {
		t.Fatal(sum)
	}
}

func TestWatchGraph(t *testing.T) {
	db, s := seedGraphParityFixture(t, 100000)
	const query = "MATCH (a {id:'d'})-[:STAGE5_LINK]->(b) WHERE b.vec <=> $q < 0.2 RETURN b.id AS target"
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','c')")
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	var kinds []string
	err := db.WatchGraph(ctx, s.LSN, query, QueryParams{"q": []float32{0, 1}}, nil, time.Millisecond, func(lsn uint64, rows *SearchResults) error {
		if rows.Total != 1 || rows.Results[0].Metadata["target"] != "c" {
			return fmt.Errorf("unexpected %v", rows)
		}
		kinds = append(kinds, fmt.Sprint(rows.Results[0].Metadata["change_kind"]))
		if len(kinds) == 1 {
			mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='d' AND type='STAGE5_LINK' AND target='c'")
		} else {
			cancel()
		}
		return nil
	})
	if !errors.Is(err, context.Canceled) || !slices.Equal(kinds, []string{"added", "removed"}) {
		t.Fatalf("%v %v", kinds, err)
	}
}

func TestTemporalAnalyticsBoundaries(t *testing.T) {
	ctx := t.Context()
	budget := func() *mixedGraphRead { return &mixedGraphRead{work: 10000} }
	event := func(src, dst string, at int64) virtualSQLRow {
		return virtualSQLRow{Values: map[string]any{"event_kind": "step", "src": src, "dst": dst, "event_time": at}}
	}
	rows := []virtualSQLRow{event("a", "b", 1), event("b", "c", 1), event("b", "c", 3)}
	for _, mode := range []string{"earliest", "fastest"} {
		routes, err := temporalRoutes(ctx, rows, "a", mode, budget())
		if err != nil || len(routes) != 2 || routes[1].Values["ended_at"] != int64(3) {
			t.Fatalf("equal-time extension in %s: %v %v", mode, routes, err)
		}
	}
	matches, err := matchEventPattern(ctx, rows, "x:step:y,y:step:z", int64(2), budget())
	if err != nil || len(matches) != 1 || matches[0].Values["duration"] != int64(2) {
		t.Fatalf("window boundary: %v %v", matches, err)
	}
	if _, err := matchEventPattern(ctx, rows, "x:step:y,z:step:w", int64(2), budget()); err == nil {
		t.Fatal("accepted disconnected pattern")
	}
	if _, err := matchEventPattern(ctx, rows, "x:step:y", int64(2), &mixedGraphRead{work: 1}); !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatal(err)
	}
	sample := virtualSQLRow{Values: map[string]any{"entity": "id", "event_time": int64(10), "matched": false, "metric": int64(4)}}
	summary, err := summarizeObservations(ctx, []virtualSQLRow{sample}, int64(20), false)
	if err != nil || len(summary) != 1 || summary[0].Values["first_matched_at"] != nil || summary[0].Values["stability_score"] != float64(1) {
		t.Fatalf("never matched: %v %v", summary, err)
	}
	if _, err := summarizeObservations(ctx, []virtualSQLRow{sample, sample}, int64(20), false); err == nil {
		t.Fatal("accepted ambiguous observations")
	}
	delta, err := summarizeObservations(ctx, []virtualSQLRow{sample}, int64(20), true)
	if err != nil || len(delta) != 1 || delta[0].Values["delta"] != nil {
		t.Fatalf("missing side: %v %v", delta, err)
	}
}

func TestWatchGraphCallbackAndReplay(t *testing.T) {
	db, base := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','c')")
	mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='d' AND type='STAGE5_LINK' AND target='c'")
	last, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	stop := errors.New("unacknowledged")
	for i := 0; i < 2; i++ {
		err := db.WatchGraph(ctx, base.LSN, "MATCH (a {id:'d'})-[:STAGE5_LINK]->(b) RETURN b.id AS target", nil, nil, time.Second, func(through uint64, batch *SearchResults) error {
			if through != last || batch.Total != 2 || batch.Results[0].Metadata["change_kind"] != "added" || batch.Results[1].Metadata["change_kind"] != "removed" {
				t.Fatalf("missing transitions %v %v", through, batch)
			}
			return stop
		})
		if !errors.Is(err, stop) {
			t.Fatal(err)
		}
	}
}
