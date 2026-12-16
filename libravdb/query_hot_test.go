package libravdb

import (
	"slices"
	"strconv"
	"testing"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func BenchmarkHotEqualityJoin(b *testing.B) {
	const n = 512
	left := make([]sqlJoinRow, n)
	right := make([]Record, n)
	for i := range right {
		right[i] = Record{ID: strconv.Itoa(i)}
		left[i] = sqlJoinRow{Sources: map[string]*Record{"l": &right[i]}}
	}
	join := optimizer.JoinPlan{LeftAlias: "l", RightAlias: "r", LeftColumn: "id", RightColumn: "id", JoinType: uint8(parser.JoinInner)}
	for b.Loop() {
		if len(applyRelationalJoin(left, right, nil, join)) != n {
			b.Fatal("missing rows")
		}
	}
}

func BenchmarkHotGraphPaths(b *testing.B) {
	const n = 32
	adj := map[uint64][]graph.EdgeView{}
	for i := uint64(1); i <= n; i++ {
		adj[0] = append(adj[0], graph.EdgeView{Edge: graph.Edge{Target: i}})
		for j := uint64(n + 1); j <= 2*n; j++ {
			adj[i] = append(adj[i], graph.EdgeView{Edge: graph.Edge{Target: j}})
		}
	}
	neighbors := func(id uint64, _ int8) ([]graph.EdgeView, error) { return adj[id], nil }
	for b.Loop() {
		paths, err := collectGraphJoinPaths(0, []EdgePlan{{Min: 2, Max: 2}}, 2, neighbors)
		if err != nil || len(paths) != n {
			b.Fatal(err)
		}
	}
}

func TestHotJoinParity(t *testing.T) {
	left := []sqlJoinRow{}
	for _, id := range []string{"a", "b", "a", "absent"} {
		left = append(left, sqlJoinRow{Sources: map[string]*Record{"l": {ID: id}}})
	}
	left = append(left, sqlJoinRow{Sources: map[string]*Record{"l": nil}})
	right := []Record{
		{ID: "1", Metadata: map[string]any{"Key": "a", "active": "yes"}},
		{ID: "2", Metadata: map[string]any{"key": "b", "active": "no"}},
		{ID: "3", Metadata: map[string]any{"key": "a", "active": "yes"}},
		{ID: "4", Metadata: map[string]any{"key": nil}},
		{ID: "5", Metadata: map[string]any{"key": "extra"}},
	}
	id := func(r *Record) string {
		if r == nil {
			return "-"
		}
		return r.ID
	}
	for _, kind := range []uint8{uint8(parser.JoinInner), uint8(parser.JoinLeft), uint8(parser.JoinRight), uint8(parser.JoinFull), uint8(parser.JoinCross)} {
		for _, filtered := range []bool{false, true} {
			j := optimizer.JoinPlan{LeftAlias: "l", RightAlias: "r", LeftColumn: "id", RightColumn: "key", JoinType: kind}
			if filtered {
				j.RightPredicates = []optimizer.RelationalPredicate{{Column: "active", Operator: uint8(lexer.KindEquals), Value: []byte("yes")}}
			}
			var want, got []string
			matched := make([]bool, len(right))
			for _, l := range left {
				found := false
				for i, r := range right {
					if joinRowsMatch(l, r, j) {
						want = append(want, id(l.Sources["l"])+":"+r.ID)
						matched[i] = true
						found = true
					}
				}
				if !found && (kind == uint8(parser.JoinLeft) || kind == uint8(parser.JoinFull)) {
					want = append(want, id(l.Sources["l"])+":-")
				}
			}
			if kind == uint8(parser.JoinRight) || kind == uint8(parser.JoinFull) {
				for i, r := range right {
					if !matched[i] {
						want = append(want, "-:"+r.ID)
					}
				}
			}
			for _, row := range applyRelationalJoin(left, right, nil, j) {
				got = append(got, id(row.Sources["l"])+":"+id(row.Sources["r"]))
			}
			if !slices.Equal(got, want) {
				t.Fatalf("join=%d filtered=%t: got %v want %v", kind, filtered, got, want)
			}
		}
	}
}

func TestHotGraphConvergence(t *testing.T) {
	neighbors := func(id uint64, _ int8) ([]graph.EdgeView, error) {
		switch id {
		case 1:
			return []graph.EdgeView{{Edge: graph.Edge{Target: 3}}, {Edge: graph.Edge{Target: 2}}}, nil
		case 2, 3:
			return []graph.EdgeView{{Edge: graph.Edge{Target: 4}}}, nil
		case 4:
			return []graph.EdgeView{{Edge: graph.Edge{Target: 1}}}, nil
		}
		return nil, nil
	}
	paths, err := collectGraphJoinPaths(1, []EdgePlan{{Min: 1, Max: 2}, {Min: 1, Max: 1}}, 3, neighbors)
	if err != nil || len(paths) != 2 || !slices.Equal(paths[4].unpack().nodes, []uint64{1, 3, 4}) || !slices.Equal(paths[1].unpack().nodes, []uint64{1, 3, 4, 1}) {
		t.Fatalf("paths=%v err=%v", paths, err)
	}
}

func TestHotPushdownBoundaries(t *testing.T) {
	pred := optimizer.RelationalPredicate{Alias: "l", Column: "id", Operator: uint8(lexer.KindEquals), Value: []byte("a")}
	plan := &optimizer.PhysicalPlan{Predicates: []optimizer.RelationalPredicate{pred, {Column: "other"}, {Alias: "r", Column: "other"}}, Joins: []optimizer.JoinPlan{{JoinType: uint8(parser.JoinLeft), RightAlias: "r"}}}
	early := leftJoinFilters(plan, "l")
	if len(early) != 1 || !matchesLeftFilters(&Record{ID: "a"}, early) || matchesLeftFilters(&Record{ID: "b"}, early) {
		t.Fatal("wrong left filter")
	}
	plan.PredicateAlternatives = optimizer.PredicateAlternatives{{pred}}
	if len(leftJoinFilters(plan, "l")) != 0 {
		t.Fatal("pushed through disjunction")
	}
	plan.PredicateAlternatives = nil
	for _, join := range []optimizer.JoinPlan{{JoinType: uint8(parser.JoinRight)}, {JoinType: uint8(parser.JoinFull)}, {JoinType: uint8(parser.JoinInner), RightAlias: "l"}} {
		plan.Joins[0] = join
		if len(leftJoinFilters(plan, "l")) != 0 {
			t.Fatalf("unsafe pushdown for %+v", join)
		}
	}
}

// Compare identical rows with the selective predicate evaluated before or
// after the join. An OR clause with the same term exercises the late path.
func BenchmarkHotJoinPredicate(b *testing.B) {
	db := newSQLAggregateBenchmarkDB(b)
	defer db.Close()
	e := newExecutor(db)
	p := optimizer.RelationalPredicate{Alias: "l", Column: "category", Operator: uint8(lexer.KindEquals), Value: []byte("category-01")}
	plan := &optimizer.PhysicalPlan{CollectionName: "aggregate_bench", Joins: []optimizer.JoinPlan{{CollectionName: "aggregate_bench", LeftAlias: "l", RightAlias: "r", LeftColumn: "id", RightColumn: "id", JoinType: uint8(parser.JoinInner)}}, Predicates: []optimizer.RelationalPredicate{p}}
	for _, name := range []string{"Late", "Early"} {
		b.Run(name, func(b *testing.B) {
			plan.PredicateAlternatives = nil
			if name == "Late" {
				plan.PredicateAlternatives = optimizer.PredicateAlternatives{{p}}
			}
			for b.Loop() {
				rows, err := e.executeJoin(b.Context(), plan)
				if err != nil {
					b.Fatal(err)
				}
				if rows.Total != 32 {
					b.Fatalf("got %d rows", rows.Total)
				}
			}
		})
	}
}
