package libravdb

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"slices"
	"sort"
	"strings"
	"testing"
)

func BenchmarkCausalRead(b *testing.B) {
	db := seedTemporalChain(b, 256)
	for _, tc := range []struct {
		name, sql string
		n         int
	}{
		{"target", "SELECT target,path_ids,path_provenance FROM causal_lineage('events','e0') l WHERE target='e256'", 1},
		{"compact", "SELECT origin,node_index,parent_index,target,hops,provenance FROM causal_compact('events','e0') l", 256},
		{"unique", "SELECT COUNT(DISTINCT target) AS n FROM causal_lineage('events','e0') l", 1},
		{"count", "SELECT COUNT(*) AS n FROM causal_lineage('events','e0') l", 1},
		{"group", "SELECT hops,COUNT(*) AS n FROM causal_lineage('events','e0') l GROUP BY hops", 256},
		{"distinct", "SELECT DISTINCT target FROM causal_lineage('events','e0') l", 256},
		{"expanded", "SELECT target,path_ids,path_provenance FROM causal_lineage('events','e0') l", 256},
	} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				res, err := db.Query(b.Context(), chainCTE+tc.sql)
				if err != nil || res.Total != tc.n {
					b.Fatalf("%v %v", res, err)
				}
			}
		})
	}
}

func BenchmarkWalkRead(b *testing.B) {
	db, _ := seedGraphParityFixture(b, 1000000)
	mustExecSQL(b, db, "CREATE TABLE steps (id TEXT PRIMARY KEY, src TEXT, dst TEXT, event_time BIGINT)")
	var values []string
	for i := 1; i <= 11; i++ {
		for j := range 2 {
			for k := range 2 {
				if i == 1 && j == 1 {
					continue
				}
				values = append(values, fmt.Sprintf("('%d','v%d','v%d',%d)", len(values), 2*(i-1)+j, 2*i+k, i))
			}
		}
	}
	mustExecSQL(b, db, "INSERT INTO steps (id,src,dst,event_time) VALUES "+strings.Join(values, ","))
	const prefix = "WITH events AS (SELECT src,dst,event_time,src AS cause_id,dst AS event_id FROM steps) "
	for _, tc := range []struct {
		name, sql string
		n         int
	}{
		{"count", "SELECT COUNT(*) AS total FROM temporal_paths('events','v0') p", 1},
		{"unique", "SELECT COUNT(DISTINCT target) AS n FROM temporal_paths('events','v0') p", 1},
		{"unique_hops", "SELECT hops,COUNT(DISTINCT p.target) AS n FROM temporal_paths('events','v0') p GROUP BY hops", 11},
		{"mixed_counts", "SELECT COUNT(*) AS total,COUNT(DISTINCT target) AS n,COUNT(DISTINCT hops) AS depths FROM temporal_paths('events','v0') p", 1},
		{"fallback_count", "SELECT COUNT(*) AS total FROM temporal_paths('events','v0') p WHERE hops>0", 1},
		{"column_count", "SELECT COUNT(target) AS total FROM temporal_paths('events','v0') p", 1},
		{"counts", "SELECT target,walk_count FROM temporal_counts('events','v0') p", 22},
		{"distinct", "SELECT DISTINCT target FROM temporal_paths('events','v0') p", 22},
		{"group_hops", "SELECT target,hops,COUNT(*) AS total FROM temporal_paths('events','v0',11) p GROUP BY target,hops", 22},
		{"reach", "SELECT target FROM temporal_reach('events','v0') p", 22},
		{"hops", "SELECT target,hops,walk_count FROM temporal_hop_counts('events','v0',11) p", 22},
		{"dag", "SELECT target,min_hops,max_hops,path_count FROM causal_dag('events','v0') p", 22},
		{"enumerate", "SELECT target,hops FROM temporal_paths('events','v0') p", 4094},
		{"group", "SELECT target,COUNT(*) AS total FROM temporal_paths('events','v0') p GROUP BY target", 22},
	} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				r, err := db.Query(b.Context(), prefix+tc.sql)
				if err != nil {
					b.Fatal(err)
				}
				if r.Total != tc.n {
					b.Fatal(r.Total)
				}
			}
		})
	}
}
func clusterPoints() []versionPoint {
	points := make([]versionPoint, 4096)
	for i := range points {
		v := make([]float32, 64)
		for j := range v {
			v[j] = float32(i%16)*10 + float32((i+j)%7)/100
		}
		points[i] = versionPoint{id: fmt.Sprint(i), from: 1, vector: v}
	}
	return points
}
func BenchmarkVersionBuild(b *testing.B) {
	p := clusterPoints()
	for b.Loop() {
		if buildVersionTree(b.Context(), slices.Clone(p), 0) == nil {
			b.Fatal("build")
		}
	}
}

func BenchmarkVersionClusters(b *testing.B) {
	points := clusterPoints()
	q := make([]float32, 64)
	for j := range q {
		q[j] = 150
	}
	idx := TemporalVectorIndex{dimensions: 64, root: buildVersionTree(b.Context(), points, 0)}
	for b.Loop() {
		hits, err := idx.search(b.Context(), 1, q, 10, math.Inf(1))
		if err != nil || len(hits) != 10 {
			b.Fatal(err)
		}
	}
}

func ampleWork() *mixedGraphRead { return &mixedGraphRead{work: 10000000} }
func TestWalkAlgebraEnumeration(t *testing.T) {
	rng := rand.New(rand.NewSource(61))
	for trial := range 1000 {
		var rows []virtualSQLRow
		for range 16 {
			m := map[string]any{"src": fmt.Sprint(rng.Intn(4)), "dst": fmt.Sprint(rng.Intn(4)), "event_time": int64(1<<54) + int64(rng.Intn(5))}
			if rng.Intn(8) == 0 {
				m["change_kind"] = "removed"
			}
			rows = append(rows, virtualSQLRow{Values: m})
		}
		depth := int64(1 + rng.Intn(5))
		full, err := walkTemporalEvents(t.Context(), rows, "0", 16, false, ampleWork())
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]int64{}
		byHop := map[walkTerm]int64{}
		for _, r := range full {
			want[r.ID]++
			h := r.Values["hops"].(int64)
			if h <= depth {
				byHop[walkTerm{r.ID, h}]++
			}
		}
		for _, reach := range []bool{false, true} {
			got, err := aggregateWalks(t.Context(), rows, "0", ampleWork(), reach)
			if err != nil || len(got) != len(want) {
				t.Fatalf("trial %d: %v %v %v", trial, got, want, err)
			}
			seen := map[string]bool{}
			for _, r := range got {
				if seen[r.ID] || want[r.ID] == 0 || !reach && r.Values["walk_count"] != want[r.ID] {
					t.Fatalf("trial %d: %v %v", trial, r, want)
				}
				seen[r.ID] = true
			}
		}
		got, err := hopCounts(t.Context(), rows, "0", depth, ampleWork())
		if err != nil || len(got) != len(byHop) {
			t.Fatalf("trial %d: %v %v %v", trial, got, byHop, err)
		}
		for _, r := range got {
			k := walkTerm{r.ID, r.Values["hops"].(int64)}
			if r.Values["walk_count"] != byHop[k] {
				t.Fatalf("trial %d: %v %v", trial, r, byHop)
			}
			delete(byHop, k)
		}
	}
}
func TestWalkOverflowAndBudget(t *testing.T) {
	var rows []virtualSQLRow
	for i := range 64 {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"src": "a", "dst": "a", "event_time": i}})
	}
	full, err := aggregateWalks(t.Context(), rows[:63], "a", ampleWork(), false)
	if err != nil || len(full) != 1 || full[0].Values["walk_count"] != int64(math.MaxInt64) {
		t.Fatal(full, err)
	}
	if _, err = aggregateWalks(t.Context(), rows, "a", ampleWork(), false); err == nil {
		t.Fatal("wrapped counter")
	}
	if got, err := aggregateWalks(t.Context(), rows, "a", ampleWork(), true); err != nil || len(got) != 1 {
		t.Fatal(got, err)
	}
	if _, err = hopCounts(t.Context(), rows, "a", 3, &mixedGraphRead{work: 65}); !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err = aggregateWalks(ctx, rows, "a", ampleWork(), true); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
func TestCausalCompactRoundTrip(t *testing.T) {
	db := seedTemporalChain(t, 30)
	read := func(sql string) *SearchResults {
		t.Helper()
		r, err := db.Query(t.Context(), chainCTE+sql)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	const query = "SELECT target,path_ids,path_provenance FROM causal_lineage('events','e0') l"
	full := read(query)
	compact := read("SELECT target,node_index,parent_index,hops,provenance FROM causal_compact('events','e0') c ORDER BY node_index")
	if full.Total != 30 || compact.Total != 30 {
		t.Fatal(full.Total, compact.Total)
	}
	for i, r := range compact.Results {
		m := r.Metadata
		if m["node_index"] != int64(i+1) || m["parent_index"] != int64(i) || m["hops"] != int64(i+1) {
			t.Fatal(m)
		}
		ids, trace := []string{"e0"}, []any{}
		for _, prev := range compact.Results[:i+1] {
			ids = append(ids, prev.Metadata["target"].(string))
			trace = append(trace, prev.Metadata["provenance"])
		}
		f := full.Results[i].Metadata
		if !reflect.DeepEqual(f["path_ids"], ids) || !reflect.DeepEqual(f["path_provenance"], trace) {
			t.Fatal(m, f)
		}
	}
	selected := read(query + " WHERE target='e17'")
	if selected.Total != 1 || !reflect.DeepEqual(selected.Results[0], full.Results[16]) {
		t.Fatal(selected)
	}
	if read(query+" WHERE target='missing'").Total != 0 {
		t.Fatal("missing event")
	}
}
func TestCausalDAGParity(t *testing.T) {
	edge := func(a, b string) virtualSQLRow {
		return virtualSQLRow{Values: map[string]any{"cause_id": a, "event_id": b}}
	}
	rows := []virtualSQLRow{edge("a", "b"), edge("a", "c"), edge("b", "d"), edge("c", "d"), edge("a", "d"), edge("x", "d"), edge("x", "x")}
	got, err := causalDAG(t.Context(), rows, "a", ampleWork())
	if err != nil || len(got) != 3 {
		t.Fatal(got, err)
	}
	d := got[2].Values
	if d["min_hops"] != int64(1) || d["max_hops"] != int64(2) || d["path_count"] != int64(3) {
		t.Fatal(d)
	}
	for _, extra := range []virtualSQLRow{edge("d", "a"), edge("d", "b"), edge("a", "b")} {
		if _, err := causalDAG(t.Context(), append(rows, extra), "a", ampleWork()); err == nil {
			t.Fatal(extra)
		}
	}
}
func TestVersionPruningAgainstScan(t *testing.T) {
	rng := rand.New(rand.NewSource(82))
	for _, dim := range []int{1, 2, 32, 33, 64} {
		for _, mixed := range []bool{true, false} {
			vec := func() []float32 {
				v := make([]float32, dim)
				for i := range v {
					v[i] = float32(rng.Intn(9) - 4)
				}
				return v
			}
			points := make([]versionPoint, 1024)
			for i := range points {
				p := versionPoint{id: fmt.Sprint(i), from: 1, vector: vec()}
				if mixed {
					p.from += uint64(i % 5)
					p.until = p.from + 3
				}
				points[i] = p
			}
			idx := TemporalVectorIndex{dimensions: dim, root: buildVersionTree(t.Context(), slices.Clone(points), 0)}
			for trial := range 20 {
				q := vec()
				at := uint64(trial % 8)
				k := 1 + rng.Intn(50)
				limit := math.Inf(1)
				if trial%2 == 0 {
					limit = float64(dim * 10)
				}
				var want []TemporalNeighbor
				for _, p := range points {
					if at != 0 && (at < p.from || p.until != 0 && at >= p.until) {
						continue
					}
					var dist float64
					for i, x := range q {
						d := float64(x) - float64(p.vector[i])
						dist += d * d
					}
					if dist <= limit {
						want = append(want, TemporalNeighbor{p.id, p.from, p.until, dist})
					}
				}
				sort.Slice(want, func(i, j int) bool {
					if want[i].Distance == want[j].Distance {
						return want[i].ID < want[j].ID
					}
					return want[i].Distance < want[j].Distance
				})
				want = want[:min(k, len(want))]
				got, err := idx.search(t.Context(), at, q, k, limit)
				if err != nil || !slices.Equal(got, want) {
					t.Fatalf("dim=%d mixed=%v at=%d got=%v want=%v err=%v", dim, mixed, at, got, want, err)
				}
			}
		}
	}
}

func TestTemporalAlgebraSQL(t *testing.T) {
	db := seedTemporalChain(t, 8)
	for _, tc := range []struct {
		sql string
		n   int
	}{
		{"SELECT target,walk_count FROM temporal_counts('events','e0') t", 8},
		{"SELECT target FROM temporal_reach('events','e0') t", 8},
		{"SELECT target,hops,walk_count FROM temporal_hop_counts('events','e0',3) t", 3},
		{"SELECT target,path_count,min_hops,max_hops FROM causal_dag('events','e0') t", 8},
		{"SELECT target,node_index FROM causal_compact('events','e0',3) t", 3},
	} {
		r, err := db.Query(t.Context(), chainCTE+tc.sql)
		if err != nil || r.Total != tc.n {
			t.Fatalf("%s %v %v", tc.sql, r, err)
		}
		for _, row := range r.Results {
			for _, key := range []string{"walk_count", "path_count"} {
				if n, ok := row.Metadata[key]; ok && n != int64(1) {
					t.Fatalf("%s %v", tc.sql, row)
				}
			}
		}
	}
	for _, expr := range []string{"temporal_counts('events','e0',3)", "temporal_hop_counts('events','e0',0)", "causal_compact('events','e0',-1)", "causal_dag('events','')"} {
		if _, err := db.Query(t.Context(), chainCTE+"SELECT target FROM "+expr+" t"); err == nil {
			t.Fatal(expr)
		}
	}
}
func TestLineageArenaBranching(t *testing.T) {
	rows := []virtualSQLRow{}
	for _, pair := range [][2]string{{"s", "a"}, {"s", "b"}, {"a", "c"}, {"b", "d"}, {"c", "e"}} {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"event_id": pair[1], "cause_id": pair[0], "provenance": pair[1]}})
	}
	a, b := ampleWork(), ampleWork()
	target := "e"
	full, err := walkTemporalEvents(t.Context(), rows, "s", 5, true, a)
	if err != nil {
		t.Fatal(err)
	}
	got, err := walkProjectedEvents(t.Context(), rows, "s", 5, true, b, temporalReadProjection{target: &target})
	if err != nil || a.work != b.work || !reflect.DeepEqual(got, full[4:]) {
		t.Fatal(got, err)
	}
	compact, err := walkProjectedEvents(t.Context(), rows, "s", 5, true, ampleWork(), temporalReadProjection{compact: true})
	if err != nil || len(compact) != 5 {
		t.Fatal(err)
	}
	for i, p := range []int64{0, 0, 1, 2, 3} {
		if compact[i].Values["parent_index"] != p {
			t.Fatal(compact[i])
		}
	}
}
func TestDAGRandomPaths(t *testing.T) {
	rng := rand.New(rand.NewSource(901))
	for range 300 {
		var rows []virtualSQLRow
		edges := map[string][]string{}
		for i := range 10 {
			for j := i + 1; j < 10; j++ {
				if rng.Intn(3) != 0 {
					continue
				}
				a, b := fmt.Sprint(i), fmt.Sprint(j)
				edges[a] = append(edges[a], b)
				rows = append(rows, virtualSQLRow{Values: map[string]any{"cause_id": a, "event_id": b}})
			}
		}
		lengths := map[string][]int64{}
		var visit func(string, int64)
		visit = func(id string, d int64) {
			for _, dst := range edges[id] {
				lengths[dst] = append(lengths[dst], d+1)
				visit(dst, d+1)
			}
		}
		visit("0", 0)
		got, err := causalDAG(t.Context(), rows, "0", ampleWork())
		if err != nil || len(got) != len(lengths) {
			t.Fatal(err, got, lengths)
		}
		for _, r := range got {
			l := lengths[r.ID]
			if r.Values["path_count"] != int64(len(l)) || r.Values["min_hops"] != slices.Min(l) || r.Values["max_hops"] != slices.Max(l) {
				t.Fatal(r, l)
			}
		}
	}
}
