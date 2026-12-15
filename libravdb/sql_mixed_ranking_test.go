package libravdb

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"strconv"
	"testing"
)

func TestMixedRankedCTEClauses(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	const paths = "WITH paths AS (MATCH (a)-[:STAGE5_LINK]->(b) RETURN a.id AS seed,b.id AS target,b.vec AS embedding), ranked AS ("
	for _, tc := range []struct {
		name, body string
		want       []string
	}{
		{"tie", "SELECT target AS item, embedding <-> $q AS dist FROM paths ORDER BY dist, item DESC LIMIT 1", []string{"d"}},
		{"distinct", "SELECT DISTINCT seed AS item FROM paths ORDER BY item LIMIT 2", []string{"a", "b"}},
		{"nulls", "SELECT m.id AS item, m.vec <-> $q AS dist FROM docs d OPTIONAL MATCH (d)-[:STAGE5_LINK]->(m) ORDER BY dist, item LIMIT 1", []string{"b"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows, err := db.QueryWithParams(t.Context(), paths+tc.body+") SELECT item FROM ranked ORDER BY item", QueryParams{"q": []float32{1, 0}})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, r := range rows.Results {
				got = append(got, fmt.Sprint(r.Metadata["item"]))
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
}

func BenchmarkTemporalTopKTies(b *testing.B) {
	for _, dim := range []int{2, 64} {
		points := make([]versionPoint, 4096)
		for i := range points {
			v := make([]float32, dim)
			v[0] = float32(i % 4)
			points[i] = versionPoint{id: strconv.Itoa(i), from: 1, vector: v}
		}
		idx := TemporalVectorIndex{dimensions: dim, root: buildVersionTree(b.Context(), points, 0)}
		q := make([]float32, dim)
		b.Run(strconv.Itoa(dim), func(b *testing.B) {
			for b.Loop() {
				hits, err := idx.search(b.Context(), 1, q, 10, math.Inf(1))
				if err != nil || len(hits) != 10 || hits[0].ID != "0" {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestMixedDistinctProjectedID(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	r, err := db.QueryWithParams(t.Context(), "SELECT DISTINCT m.id AS id, m.vec <-> $q AS dist FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m) ORDER BY id", QueryParams{"q": []float32{1, 1}})
	if err != nil {
		t.Fatal(err)
	}
	if r.Total != 3 {
		t.Fatalf("expected three projected IDs, got %d", r.Total)
	}
	for i, want := range []string{"b", "c", "d"} {
		if got := r.Results[i].Metadata["id"]; got != want {
			t.Fatalf("row %d got %v want %s", i, got, want)
		}
	}
}

const scoredSelfJoin = "SELECT l.pk AS item, r.vec <-> $q AS dist FROM docs l JOIN docs r ON r.pk=l.pk ORDER BY dist, item"

func seedMixedJoin(b testing.TB, work int) *Database {
	b.Helper()
	db, _ := seedGraphParityFixture(b, work)
	col, err := db.GetCollection("docs")
	if err != nil {
		b.Fatal(err)
	}
	entries := make([]VectorEntry, 252)
	for i := range entries {
		id := strconv.Itoa(i)
		entries[i] = VectorEntry{ID: id, Vector: []float32{1, 0}, Metadata: map[string]any{"pk": id}}
	}
	if err := col.InsertBatch(b.Context(), entries); err != nil {
		b.Fatal(err)
	}
	return db
}
func BenchmarkMixedEqualityJoin(b *testing.B) {
	db := seedMixedJoin(b, 1000000)
	params := QueryParams{"q": []float32{1, 0}}
	for b.Loop() {
		rows, err := db.QueryWithParams(b.Context(), scoredSelfJoin, params)
		if err != nil || rows.Total != 256 {
			b.Fatalf("rows=%v err=%v", rows, err)
		}
	}
}

func TestMixedSelectiveJoinBudget(t *testing.T) {
	db := seedMixedJoin(t, 2048)
	rows, err := db.QueryWithParams(t.Context(), scoredSelfJoin, QueryParams{"q": []float32{1, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if rows.Total != 256 {
		t.Fatal(rows.Total)
	}
}

func TestMixedJoinParity(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	if _, err := db.Query(t.Context(), "INSERT INTO docs (id,pk,vec) VALUES ('e','e','[1,0]')"); err != nil {
		t.Fatal(err)
	}
	for kind, count := range map[string]int{"INNER": 10, "LEFT": 11, "RIGHT": 11, "FULL": 12} {
		t.Run(kind, func(t *testing.T) {
			query := "SELECT l.pk AS lhs,r.pk AS rhs,l.vec <-> $q AS dist FROM docs l " + kind + " JOIN docs r ON "
			var want any
			for i, on := range []string{"l.tenant=r.tenant AND l.pk=l.pk", "l.tenant=r.tenant", "r.tenant=l.tenant"} {
				rows, err := db.QueryWithParams(t.Context(), query+on+" ORDER BY lhs,rhs", QueryParams{"q": []float32{1, 0}})
				if err != nil {
					t.Fatal(err)
				}
				if rows.Total != count {
					t.Fatalf("%s: got %d want %d", on, rows.Total, count)
				}
				if i == 0 {
					want = rows.Results
				} else if !reflect.DeepEqual(want, rows.Results) {
					t.Fatalf("%s differs from nested loop", on)
				}
			}
		})
	}
}

func TestMixedDerivedRanking(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	rows, err := db.QueryWithParams(t.Context(), "SELECT x.item AS item FROM (SELECT pk AS item, vec <-> $q AS dist FROM docs ORDER BY dist, item DESC LIMIT 1) x", QueryParams{"q": []float32{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	if rows.Total != 1 || rows.Results[0].Metadata["item"] != "c" {
		t.Fatalf("got %v", rows.Results)
	}
}

func TestTemporalTopKTies(t *testing.T) {
	points := make([]versionPoint, 80)
	for i := range points {
		points[i] = versionPoint{id: fmt.Sprintf("%02d", 79-i), from: 1, vector: []float32{1, 0}}
	}
	idx := TemporalVectorIndex{dimensions: 2, root: buildVersionTree(t.Context(), points, 0)}
	for _, k := range []int{1, 7, 100} {
		hits, err := idx.search(t.Context(), 1, []float32{0, 0}, k, math.Inf(1))
		if err != nil {
			t.Fatal(err)
		}
		if len(hits) != min(k, len(points)) {
			t.Fatal(len(hits))
		}
		for i, h := range hits {
			if h.ID != fmt.Sprintf("%02d", i) {
				t.Fatalf("k=%d rank=%d got %s", k, i, h.ID)
			}
		}
	}
}

func TestMixedDistinctJSON(t *testing.T) {
	var rows []virtualSQLRow
	for _, raw := range []string{`{"x":1}`, `{"x":2}`, `{ "x": 1 }`} {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"item": sqlLazyJSONValue{raw: []byte(raw)}}})
	}
	got, err := distinctGraphBlockRows(rows, []string{"item"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("got %d unique JSON projections, want 2", len(got))
	}
}
