package libravdb

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

const graphPathsCTE = `WITH paths AS (
 MATCH (a)-[:STAGE5_LINK]->(b)
 RETURN a.id AS seed, b.id AS target, b.vec AS vec, b.kind AS kind
) `
const topNeighborsCTE = `WITH seeds AS (
 SELECT pk, vec FROM docs WHERE tenant='local'
), nearest AS (
 MATCH (a {id:seeds.pk})-[:STAGE5_LINK]->(b)
 RETURN seeds.pk AS seed, b.id AS target, b.vec <=> seeds.vec AS dist
 ORDER BY dist, target LIMIT 1
) SELECT seed, target FROM nearest ORDER BY seed`
const graphFusion = graphPathsCTE + `SELECT target, RRF(VECTOR_DISTANCE(vec,$q),FTS_RANK(kind,'invoice')) AS score
FROM paths ORDER BY score DESC, target`

func TestGraphPipeline(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	for _, tc := range []struct {
		name, query string
		want        []string
	}{
		{"window", graphPathsCTE + "SELECT seed,target,ROW_NUMBER() OVER (PARTITION BY seed ORDER BY target) AS rn FROM paths ORDER BY seed,target", []string{"a:b:1", "a:c:2", "b:d:1"}},
		{"aggregate", graphPathsCTE + "SELECT seed,COUNT(*) AS cnt FROM paths GROUP BY seed ORDER BY seed", []string{"a:2", "b:1"}},
		{"topk", topNeighborsCTE, []string{"a:b", "b:d"}},
		{"implicit_column", "WITH paths AS (MATCH (a {id:'a'})-[:STAGE5_LINK]->(b) RETURN b.id) SELECT id FROM paths ORDER BY id", []string{"b", "c"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := db.Query(t.Context(), tc.query)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, row := range res.Results {
				var s string
				for i, col := range res.Columns {
					if i > 0 {
						s += ":"
					}
					s += fmt.Sprint(row.Metadata[col])
				}
				got = append(got, s)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
	res, err := db.QueryWithParams(t.Context(), graphFusion, QueryParams{"q": []float32{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Results) != 3 {
		t.Fatal(res.Total)
	}
	for i, target := range []string{"b", "c", "d"} {
		want := 1.0/61 + 1.0/62
		if i == 2 {
			want = 2.0 / 63
		}
		m := res.Results[i].Metadata
		score, ok := m["score"].(float64)
		if !ok || math.Abs(score-want) > 1e-12 || m["target"] != target {
			t.Fatalf("unexpected fusion row %v", m)
		}
	}
	for _, bad := range []string{graphPathsCTE + "SELECT RRF(kind) AS score FROM paths", "WITH paths AS (MATCH (a) DELETE a RETURN a.id AS target) SELECT target FROM paths"} {
		if _, err := db.Query(t.Context(), bad); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
}

const graphVersionsSQL = "MATCH (a {id:'b'})-[:STAGE5_LINK]->(b) VERSIONS BETWEEN LSN $lo AND $hi RETURN b.id AS target ORDER BY target"

func TestGraphVersions(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	latest := func() uint64 {
		lsn, err := db.LatestCommitLSN(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		return lsn
	}
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','c')")
	mid := latest()
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','a')")
	last := latest()
	params := QueryParams{"lo": snap.LSN, "hi": last}
	res, err := db.QueryWithParams(t.Context(), graphVersionsSQL, params)
	if err != nil {
		t.Fatal(err)
	}
	if res.Total != 6 {
		t.Fatal(res.Total)
	}
	for i, lsn := range []uint64{snap.LSN, mid, mid, last, last, last} {
		m := res.Results[i].Metadata
		if m["snapshot_lsn"] != lsn || m["target"] != string("dcdacd"[i]) {
			t.Fatal(m)
		}
	}
	if _, err := db.QueryWithParams(t.Context(), graphVersionsSQL, QueryParams{"lo": last, "hi": snap.LSN}); err == nil {
		t.Fatal("accepted reversed range")
	}
	if _, err := db.QueryAtLSN(t.Context(), snap.LSN, graphVersionsSQL, params, nil); !errors.Is(err, ErrEpochSnapshotMismatch) {
		t.Fatal(err)
	}
	// Find the budget required by the last (largest) snapshot. The
	// entire range cannot fit within the same allowance.
	point := QueryParams{"lo": last, "hi": last}
	low, high := 1, db.config.cypherMultiPathWork
	for low < high {
		mid := low + (high-low)/2
		db.config.cypherMultiPathWork = mid
		_, err := db.QueryWithParams(t.Context(), graphVersionsSQL, point)
		if errors.Is(err, ErrCypherMultiPathWorkBudget) {
			low = mid + 1
		} else if err != nil {
			t.Fatal(err)
		} else {
			high = mid
		}
	}
	db.config.cypherMultiPathWork = high
	if _, err := db.QueryWithParams(t.Context(), graphVersionsSQL, point); err != nil {
		t.Fatal(err)
	}
	if _, err := db.QueryWithParams(t.Context(), graphVersionsSQL, params); !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatal(err)
	}
}

func BenchmarkGraphPipeline(b *testing.B) {
	db, _ := seedGraphParityFixture(b, 100000)
	params := QueryParams{"q": []float32{0, 1}}
	for _, tc := range []struct {
		name, sql string
		want      int
	}{{"TopK", topNeighborsCTE, 2}, {"Fusion", graphFusion, 3}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				rows, err := db.QueryWithParams(b.Context(), tc.sql, params)
				if err != nil || rows.Total != tc.want {
					b.Fatalf("%v %v", rows, err)
				}
			}
		})
	}
}

func TestRankedGraphCTE(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	const query = `WITH candidates AS (
 SELECT pk, vec FROM docs AS OF LSN $before WHERE tenant='local'
 ORDER BY vec <=> $query, pk LIMIT 1
 ), neighbors AS (
 MATCH (d {id:candidates.pk})-[:STAGE5_LINK*1..2]->(n)
 RETURN n.id AS target, n.vec AS embedding
 )
 SELECT target, embedding <=> $query AS distance
 FROM neighbors ORDER BY distance,target LIMIT 2`
	params := QueryParams{"query": []float32{0, 1}, "before": snap.LSN}
	rows, err := db.QueryWithParams(t.Context(), query, params)
	if err != nil {
		t.Fatal(err)
	}
	if rows.Total != 2 || rows.Results[0].Metadata["target"] != "c" || rows.Results[1].Metadata["target"] != "b" {
		t.Fatalf("unexpected results %+v", rows.Results)
	}
}

func TestGraphFusionNumericSignal(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','c')")
	const query = graphPathsCTE + `, counts AS (
 SELECT target, COUNT(*) AS links FROM paths GROUP BY target
 ) SELECT p.target AS target, RRF(p.vec <=> $q, FTS_RANK(p.kind,'missing'), c.links) AS score
 FROM paths p JOIN counts c ON p.target=c.target ORDER BY score DESC, target`
	rows, err := db.QueryWithParams(t.Context(), query, QueryParams{"q": []float32{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	if rows.Total != 4 {
		t.Fatal(rows.Total)
	}
	first := rows.Results[0].Metadata
	if first["target"] != "c" || first["score"] != 2.0/61 {
		t.Fatal(first)
	}
}

func BenchmarkSQLMixedRankHot(b *testing.B) {
	db, _ := seedGraphParityFixture(b, 100000)
	params := QueryParams{"q": []float32{0, 1}}
	for _, tc := range []struct {
		name, query string
		count       int
	}{{"fusion", graphFusion, 3}, {"correlated_topk", topNeighborsCTE, 2}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				result, err := db.QueryWithParams(b.Context(), tc.query, params)
				if err != nil || result.Total != tc.count {
					b.Fatalf("result %v error %v", result, err)
				}
			}
		})
	}
}
