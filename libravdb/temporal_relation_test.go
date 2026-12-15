package libravdb

import (
	"errors"
	"fmt"
	"slices"
	"testing"
)

func TestTemporalRelations(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "CREATE TABLE signals (id TEXT PRIMARY KEY, event_id TEXT, cause_id TEXT, src TEXT, dst TEXT, event_time BIGINT, provenance TEXT, valid_from BIGINT, valid_until BIGINT)")
	mustExecSQL(t, db, `INSERT INTO signals (id,event_id,cause_id,src,dst,event_time,provenance,valid_from,valid_until) VALUES
 ('3','e3','e2','c','d',30,'report',10,40),
 ('2','e2','e1','b','c',20,'sensor',10,40),
 ('4','e4','e1','b','x',10,'other',10,40),
 ('5','e5','e4','x','z',5,'late',10,40),
 ('1','e1','root','a','b',10,'origin',10,40)`)
	before, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	mustExecSQL(t, db, "UPDATE signals SET valid_until=20 WHERE event_id='e3'")
	after, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	params := QueryParams{"before": before, "after": after, "at": 20, "origin": "a"}
	const events = `WITH events AS (SELECT src,dst,event_id,cause_id,event_time,provenance,valid_from,valid_until FROM signals AS OF LSN $before) `
	for _, tc := range []struct {
		name, q string
		want    []string
	}{
		{"paths", events + "SELECT target,hops,path_ids,path_times FROM temporal_paths('events',$origin) p ORDER BY hops", []string{"b:1:[a b]:[10]", "c:2:[a b c]:[10 20]", "d:3:[a b c d]:[10 20 30]"}},
		{"depth", events + "SELECT target FROM temporal_paths('events',$origin,2) p ORDER BY target", []string{"b", "c"}},
		{"lineage", events + "SELECT target,provenance,path_provenance FROM causal_lineage('events','e1') l ORDER BY target", []string{"e2:sensor:[sensor]", "e3:report:[sensor report]", "e4:other:[other]", "e5:late:[other late]"}},
		{"before", events + "SELECT event_id FROM valid_at('events',$at) f WHERE event_id='e3'", []string{"e3"}},
		{"after", "WITH events AS (SELECT event_id,valid_from,valid_until FROM signals AS OF LSN $after) SELECT event_id FROM valid_at('events',$at) f WHERE event_id='e3'", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := db.QueryWithParams(t.Context(), tc.q, params)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, r := range res.Results {
				var line string
				for i, c := range res.Columns {
					if i != 0 {
						line += ":"
					}
					line += fmt.Sprint(r.Metadata[c])
				}
				got = append(got, line)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
}

func TestTemporalGraphRetrieval(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='a' AND type='STAGE5_LINK' AND target='c'")
	docs, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if err := docs.Update(t.Context(), "c", []float32{1, 0}, map[string]any{"pk": "c", "kind": "updated", "tenant": "foreign"}); err != nil {
		t.Fatal(err)
	}
	const q = `WITH seeds AS (
 SELECT pk,vec FROM docs AS OF LSN $known WHERE kind='anchor' ORDER BY vec <=> $q LIMIT 1
 ), evidence AS (
 MATCH (a {id:seeds.pk})-[:STAGE5_LINK]->(b)
 RETURN a.id AS seed,b.id AS target,b.kind AS provenance,b.vec AS embedding
 ) SELECT seed,target,provenance,embedding <=> $q AS distance FROM evidence ORDER BY distance,target LIMIT 1`
	res, err := db.QueryWithParams(t.Context(), q, QueryParams{"known": snap.LSN, "q": []float32{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	if res.Total != 1 {
		t.Fatal(res.Total)
	}
	m := res.Results[0].Metadata
	if m["target"] != "c" || m["provenance"] != "invoice" || fmt.Sprint(m["distance"]) != "0" {
		t.Fatal(m)
	}
}

func TestTemporalEventPaths(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','c')")
	mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='d' AND type='STAGE5_LINK' AND target='c'")
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('c','STAGE5_LINK','b')")
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','a')")
	last, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	const q = "WITH events AS (" + historyLinks + ") SELECT target,hops,path_ids FROM temporal_paths('events','d') p ORDER BY hops"
	res, err := db.QueryWithParams(t.Context(), q, QueryParams{"lo": snap.LSN, "hi": last})
	if err != nil {
		t.Fatal(err)
	}
	if res.Total != 3 || fmt.Sprint(res.Results[2].Metadata["path_ids"]) != "[d c b a]" {
		t.Fatalf("bad event paths %+v", res)
	}
}

func TestTemporalRelationLimits(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	const cycle = `WITH events AS (SELECT id AS event_id,pk AS cause_id FROM docs) SELECT target FROM causal_lineage('events','a') p`
	if _, err := db.Query(t.Context(), cycle); err == nil {
		t.Fatal("accepted cycle")
	}
	const duplicate = `WITH events AS (SELECT tenant AS event_id,pk AS cause_id FROM docs) SELECT target FROM causal_lineage('events','a') p`
	if _, err := db.Query(t.Context(), duplicate); err == nil {
		t.Fatal("accepted duplicate IDs")
	}
	var rows []virtualSQLRow
	for i := 0; i < 100; i++ {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"src": fmt.Sprint(i), "dst": fmt.Sprint(i + 1), "event_time": int64(1<<54) + int64(i)}})
	}
	paths, err := walkTemporalEvents(t.Context(), rows, "0", 100, false, &mixedGraphRead{work: 10000})
	if err != nil || len(paths) != 100 || paths[99].Values["target"] != "100" {
		t.Fatalf("100 event times: %v %d", err, len(paths))
	}
	if _, err := walkTemporalEvents(t.Context(), rows, "0", 100, false, &mixedGraphRead{work: 105}); !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatal(err)
	}
	rows[1].Values["event_time"] = "2026-01-01T00:00:00Z"
	if _, err := walkTemporalEvents(t.Context(), rows, "0", 100, false, &mixedGraphRead{work: 10000}); err == nil {
		t.Fatal("mixed time axes")
	}
}

func TestValidAtTimestamp(t *testing.T) {
	rows := []virtualSQLRow{
		{Values: map[string]any{"valid_from": "2026-01-01T00:00:00Z", "valid_until": "2026-03-01T00:00:00Z"}},
		{ID: "open", Values: map[string]any{"valid_from": "2026-03-01T01:00:00+01:00", "valid_until": nil}},
	}
	got, err := validAtRows(t.Context(), rows, "2026-03-01T00:00:00Z")
	if err != nil || len(got) != 1 || got[0].ID != "open" {
		t.Fatalf("%v %v", got, err)
	}
}

func TestBitemporalGraphRetrieval(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "CREATE TABLE policies (id TEXT PRIMARY KEY, doc_id TEXT, valid_from BIGINT, valid_until BIGINT)")
	mustExecSQL(t, db, "INSERT INTO policies (id,doc_id,valid_from,valid_until) VALUES ('rule','a',10,40)")
	known, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	mustExecSQL(t, db, "UPDATE policies SET valid_until=20 WHERE doc_id='a'")
	corrected, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	const q = `WITH facts AS (
 SELECT doc_id,valid_from,valid_until FROM policies AS OF LSN $known
 ), seeds AS (
 SELECT doc_id FROM valid_at('facts',$at) f
 ), evidence AS (
 MATCH (a {id:seeds.doc_id})-[:STAGE5_LINK]->(b)
 RETURN a.id AS seed,b.id AS target,b.kind AS provenance,b.vec AS embedding
 ) SELECT seed,target,provenance,embedding <=> $q AS distance FROM evidence ORDER BY distance,target LIMIT 1`
	for _, tc := range []struct {
		known    uint64
		at, want int
	}{{known, 20, 1}, {corrected, 20, 0}, {corrected, 19, 1}} {
		rows, err := db.QueryWithParams(t.Context(), q, QueryParams{"known": tc.known, "at": tc.at, "q": []float32{0, 1}})
		if err != nil {
			t.Fatal(err)
		}
		if rows.Total != tc.want || tc.want == 1 && rows.Results[0].Metadata["target"] != "c" {
			t.Fatalf("known=%d at=%d got %+v", tc.known, tc.at, rows)
		}
	}
}
