package libravdb

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"sort"
	"testing"
)

func TestRRFWindowAgainstStableSort(t *testing.T) {
	for _, n := range []int{0, 1, 7, 16, 257, 1024} {
		candidates := make([]rrfCandidate, n)
		order := make([]int, n)
		for i := range candidates {
			// Equal scores and repeated identities exercise the stability tie-breaker.
			candidates[i] = rrfCandidate{record: &Record{ID: fmt.Sprintf("r%02d", (i*137)%13)}, score: float64(i * 17 % 7)}
			order[i] = i
		}
		sort.SliceStable(order, func(i, j int) bool {
			a, b := candidates[order[i]], candidates[order[j]]
			if a.score != b.score {
				return a.score > b.score
			}
			return a.record.ID < b.record.ID
		})
		for _, off := range []int{0, 1, 4, n / 2, n, n + 1, math.MaxInt} {
			for _, limit := range []int{-1, 0, 1, 2, 9, 63, n, math.MaxInt} {
				want := order[min(n, off):]
				if limit > 0 && limit < len(want) {
					want = want[:limit]
				}
				if got := rrfWindow(candidates, off, limit); !slices.Equal(got, want) {
					t.Fatalf("n=%d offset=%d limit=%d got %v, want %v", n, off, limit, got, want)
				}
			}
		}
	}
}

func TestGraphWindowParity(t *testing.T) {
	db := seedMultiPathMatch(t, 100000)
	for _, base := range []string{
		// Unordered traversal may vary between executions. Keep the
		// projected ID fixed while checking the unordered page cardinality.
		"MATCH (a {id:'a'}),(b),(c),(d) RETURN a.id AS first",
		graphProduct + " ORDER BY last DESC, first",
		"MATCH (z),(a),(b) RETURN z.id AS z, b.id AS b ORDER BY z,b",
		"MATCH (z),(y),(b) RETURN DISTINCT z.id AS z, b.id AS b ORDER BY b DESC,z",
		"MATCH (a) OPTIONAL MATCH (a)-->(b {id:'c'}) RETURN a.id AS a,b.id AS b ORDER BY b, a",
		"MATCH p=(a {id:'a'})-[:MULTIPATH_LINK*1..2]->(b) WITH nodes(p) AS ns UNWIND ns AS n RETURN n.id AS id ORDER BY id",
	} {
		full, err := db.Query(t.Context(), base)
		if err != nil {
			t.Fatalf("%s: %v", base, err)
		}
		for _, window := range [][2]int{{0, 0}, {0, 1}, {2, 3}, {7, 10}, {30, 1}, {999, 2}, {0, 10000}} {
			off, limit := window[0], window[1]
			query := fmt.Sprintf("%s OFFSET %d LIMIT %d", base, off, limit)
			got, err := db.Query(t.Context(), query)
			if err != nil {
				t.Fatalf("%s: %v", query, err)
			}
			want := full.Results[min(off, len(full.Results)):]
			want = want[:min(limit, len(want))]
			if !slices.Equal(got.Columns, full.Columns) || !slices.Equal(got.ColumnTypes, full.ColumnTypes) || got.Total != len(want) || len(got.Results) != len(want) {
				t.Fatalf("%s: got %d, want %d rows or schema mismatch", query, got.Total, len(want))
			}
			for i, r := range want {
				if !reflect.DeepEqual(got.Results[i], r) {
					t.Fatalf("%s row %d: got %+v want %+v", query, i, got.Results[i], r)
				}
			}
		}
	}
}

func TestGraphLimitPreservesBudget(t *testing.T) {
	db := seedMultiPathMatch(t, 100)
	for _, suffix := range []string{" LIMIT 0", " LIMIT 1", " ORDER BY last LIMIT 1"} {
		result, err := db.Query(t.Context(), graphProduct+suffix)
		if result != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
			t.Fatalf("%s got %v %v", suffix, result, err)
		}
	}
}
