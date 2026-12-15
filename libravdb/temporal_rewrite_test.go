package libravdb

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func TestWalkRewriteSQL(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 1000000)
	mustExecSQL(t, db, "CREATE TABLE steps (id TEXT PRIMARY KEY, src TEXT, dst TEXT, event_time BIGINT)")
	mustExecSQL(t, db, `INSERT INTO steps (id,src,dst,event_time) VALUES
 ('1','a','b',3),('2','a','b',1),('3','a','b',1),('4','a','c',2),
 ('5','b','a',2),('6','b','c',3),('7','c','c',4),('8','b','z',1),('9','a','z',5)`)
	const prefix = "WITH events AS (SELECT src,dst,event_time FROM steps) SELECT "
	for _, tc := range []struct {
		cols, tail string
		mode       walkReduction
	}{
		{"COUNT(*) AS n", "", countWalks},
		{"COUNT(p.target),COUNT(hops) AS n", "", countWalks},
		{"DISTINCT target", " LIMIT 2 OFFSET 1", distinctTargets},
		{"DISTINCT p.target AS dst,hops", " ORDER BY dst LIMIT 5", distinctDepths},
		{"DISTINCT hops", "", distinctDepths},
		{"target,COUNT(*) AS n", " GROUP BY target", groupedTargets},
		{"target AS dst,COUNT(target) AS n", " GROUP BY target ORDER BY n DESC LIMIT 2", groupedTargets},
		{"p.target,p.hops,COUNT(*) AS n", " GROUP BY p.target,p.hops", groupedDepths},
		{"hops,COUNT(*) AS n", " GROUP BY hops", groupedDepths},
		{"target", " GROUP BY target", groupedTargets},
		{"COUNT(path_ids)", "", enumerateWalks},
		{"target,COUNT(*) AS n", " GROUP BY target HAVING COUNT(*)>0", enumerateWalks},
		{"DISTINCT path_times", "", enumerateWalks},
	} {
		for _, args := range []string{"'a'", "'a',2", "'none'"} {
			q := prefix + tc.cols + " FROM temporal_paths('events'," + args + ") p"
			src := []byte(q + tc.tail)
			doc := new(parser.QueryDoc)
			if err := parser.Parse(src, doc); err != nil {
				t.Fatalf("%s: %v", src, err)
			}
			stmt := &doc.SelectStmts[rootSelectIndex(doc)]
			mode := planWalkReduction(src, doc, stmt, &doc.TableExprs[stmt.FromTable.ID])
			if mode != tc.mode {
				t.Fatalf("%s plan=%d want=%d", src, mode, tc.mode)
			}
			got, err := db.Query(t.Context(), string(src))
			if err != nil {
				t.Fatalf("%s: %v", src, err)
			}
			// Every temporal path is nonempty. This predicate forces enumeration.
			want, err := db.Query(t.Context(), q+" WHERE hops > 0"+tc.tail)
			if err != nil {
				t.Fatalf("%s reference: %v", src, err)
			}
			if got.Total != want.Total || !reflect.DeepEqual(got.Columns, want.Columns) || !reflect.DeepEqual(got.ColumnTypes, want.ColumnTypes) || !reflect.DeepEqual(got.Results, want.Results) {
				t.Fatalf("%s got %+v want %+v", src, got, want)
			}
		}
	}
}

func TestWalkReductionRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(238))
	for trial := range 1000 {
		var rows []virtualSQLRow
		for range 20 {
			m := map[string]any{"src": fmt.Sprint(rng.Intn(4)), "dst": fmt.Sprint(rng.Intn(4)), "event_time": int64(1<<54) + int64(rng.Intn(6))}
			if rng.Intn(9) == 0 {
				m["change_kind"] = "removed"
			}
			rows = append(rows, virtualSQLRow{Values: m})
		}
		cap := int64(1 + rng.Intn(6))
		ref := ampleWork()
		full, err := walkTemporalEvents(t.Context(), rows, "0", cap, false, ref)
		if err != nil {
			t.Fatal(err)
		}
		for _, mode := range []walkReduction{countWalks, distinctTargets, distinctDepths, groupedTargets, groupedDepths} {
			b := ampleWork()
			out, err := walkProjectedEvents(t.Context(), rows, "0", cap, false, b, temporalReadProjection{reduction: mode})
			if err != nil || b.work != ref.work {
				t.Fatalf("%d mode %d budget %d vs %d: %v", trial, mode, b.work, ref.work, err)
			}
			var order []walkTerm
			weights := map[walkTerm]walkWeight{}
			key := func(r virtualSQLRow) walkTerm {
				if mode == countWalks {
					return walkTerm{}
				}
				k := walkTerm{target: r.ID}
				if mode == distinctDepths || mode == groupedDepths {
					k.hops = r.Values["hops"].(int64)
				}
				return k
			}
			for _, r := range full {
				k := key(r)
				if weights[k] == 0 {
					order = append(order, k)
				}
				weights[k]++
			}
			if len(out) != len(order) {
				t.Fatal(trial, mode, len(out), order)
			}
			for i, row := range out {
				k := key(row)
				if k != order[i] {
					t.Fatal(trial, mode, k, order)
				}
				if mode != distinctTargets && mode != distinctDepths && row.Values[walkWeightKey] != weights[k] {
					t.Fatal(trial, mode, row, weights)
				}
			}
		}
	}
}
func TestWalkReductionLimits(t *testing.T) {
	var rows []virtualSQLRow
	for i := range 7 {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"src": "a", "dst": "a", "event_time": i}})
	}
	b := ampleWork()
	_, err := walkTemporalEvents(t.Context(), rows, "a", 7, false, b)
	if err != nil {
		t.Fatal(err)
	}
	cost := ampleWork().work - b.work
	for _, mode := range []walkReduction{countWalks, distinctTargets, groupedDepths} {
		for _, n := range []int{cost - 1, cost} {
			_, err := walkProjectedEvents(t.Context(), rows, "a", 7, false, &mixedGraphRead{work: n}, temporalReadProjection{reduction: mode})
			if n == cost && err != nil || n < cost && !errors.Is(err, ErrCypherMultiPathWorkBudget) {
				t.Fatal(mode, n, err)
			}
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := walkProjectedEvents(ctx, rows, "a", 7, false, ampleWork(), temporalReadProjection{reduction: countWalks}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	rows[0].Values["embedding"] = []float32{1}
	rows[1].Values["embedding"] = []float32{1, 2}
	for _, mode := range []walkReduction{countWalks, distinctTargets, groupedDepths} {
		if _, err := walkProjectedEvents(t.Context(), rows, "a", 7, false, ampleWork(), temporalReadProjection{reduction: mode}); err == nil || err.Error() != "event vector dimension mismatch" {
			t.Fatal(mode, err)
		}
	}
}

func TestLineageRewriteSQL(t *testing.T) {
	db := seedTemporalChain(t, 32)
	for _, selectClause := range []string{"COUNT(*) AS n", "COUNT(l.target) AS n", "DISTINCT l.hops", "DISTINCT target", "target,COUNT(hops) AS n", "hops,COUNT(*) AS n"} {
		tail := ""
		if selectClause == "target,COUNT(hops) AS n" {
			tail = " GROUP BY target"
		}
		if selectClause == "hops,COUNT(*) AS n" {
			tail = " GROUP BY hops"
		}
		for _, args := range []string{"'e0'", "'e1',4", "'missing'"} {
			query := chainCTE + "SELECT " + selectClause + " FROM causal_lineage('events'," + args + ") l"
			got, err := db.Query(t.Context(), query+tail)
			if err != nil {
				t.Fatal(query, err)
			}
			want, err := db.Query(t.Context(), query+" WHERE hops > 0"+tail)
			if err != nil || got.Total != want.Total || !reflect.DeepEqual(got.Results, want.Results) || !reflect.DeepEqual(got.Columns, want.Columns) || !reflect.DeepEqual(got.ColumnTypes, want.ColumnTypes) {
				t.Fatal(query, err, got, want)
			}
		}
	}
	cycle := []virtualSQLRow{{Values: map[string]any{"cause_id": "a", "event_id": "b"}}, {Values: map[string]any{"cause_id": "b", "event_id": "a"}}}
	for _, mode := range []walkReduction{countWalks, distinctTargets, groupedDepths} {
		if _, err := walkProjectedEvents(t.Context(), cycle, "a", 1, true, ampleWork(), temporalReadProjection{reduction: mode}); err == nil {
			t.Fatal("cycle beyond cap was missed")
		}
	}
}

func TestWalkRewriteBudgetOverflow(t *testing.T) {
	var rows []virtualSQLRow
	// Strictly ordered self-loops generate 2^100-1 nonempty histories.
	// The original work limit must win before the multiplicities overflow.
	for i := range 100 {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"src": "a", "dst": "a", "event_time": i}})
	}
	for _, mode := range []walkReduction{countWalks, distinctTargets, groupedTargets, groupedDepths} {
		b := &mixedGraphRead{work: int(^uint(0) >> 1)}
		if _, err := walkProjectedEvents(t.Context(), rows, "a", 100, false, b, temporalReadProjection{reduction: mode}); !errors.Is(err, ErrCypherMultiPathWorkBudget) {
			t.Fatalf("mode %d: %v", mode, err)
		}
	}
}
