package libravdb

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"sort"
	"testing"
)

func TestTemporalVectorHistory(t *testing.T) {
	db, first := seedGraphParityFixture(t, 100000)
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Update(t.Context(), "c", []float32{1, 0}, map[string]any{"pk": "c", "kind": "invoice", "tenant": "foreign"}); err != nil {
		t.Fatal(err)
	}
	last, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	index, err := db.BuildTemporalVectorIndex(t.Context(), "docs", first.LSN, last)
	if err != nil {
		t.Fatal(err)
	}
	q := []float32{0, 1}
	for _, tc := range []struct {
		at   uint64
		id   string
		dist float64
	}{{first.LSN, "c", 0}, {last, "a", 2}} {
		hits, err := index.Nearest(t.Context(), tc.at, q, 1)
		if err != nil || len(hits) != 1 || hits[0].ID != tc.id || hits[0].Distance != tc.dist {
			t.Fatalf("%v %v", hits, err)
		}
	}
	for _, tc := range []struct {
		at   uint64
		want string
	}{{first.LSN, "[[a b d] [c]]"}, {last, "[[a b c d]]"}} {
		clusters, err := index.ClustersAt(t.Context(), tc.at, 0)
		if err != nil || fmt.Sprint(clusters) != tc.want {
			t.Fatalf("%v %v", clusters, err)
		}
	}
	spans, err := index.Neighborhood(t.Context(), q, 0.1)
	if err != nil || len(spans) != 1 || spans[0].ID != "c" || spans[0].UntilLSN != last {
		t.Fatalf("%v %v last %d", spans, err, last)
	}
	if _, err := index.Nearest(t.Context(), last+1, q, 1); err == nil {
		t.Fatal("future query")
	}
	if _, err := index.Nearest(t.Context(), last, []float32{0}, 1); err == nil {
		t.Fatal("dimension mismatch")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := index.Neighborhood(ctx, q, 1); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
func TestVersionTreeMatchesScan(t *testing.T) {
	rng := rand.New(rand.NewSource(31))
	for _, dim := range []int{2, 64} {
		var points []versionPoint
		for i := 0; i < 250; i++ {
			v := make([]float32, dim)
			for j := range v {
				v[j] = float32(rng.Intn(10))
			}
			points = append(points, versionPoint{fmt.Sprint(i), uint64(i%5 + 1), uint64(i%9 + 7), v})
		}
		idx := TemporalVectorIndex{dimensions: dim, root: buildVersionTree(t.Context(), points, 0)}
		for at := uint64(1); at < 16; at++ {
			q := make([]float32, dim)
			for j := range q {
				q[j] = rng.Float32() * 10
			}
			var want neighborHeap
			for _, p := range points {
				if p.from > at || p.until <= at {
					continue
				}
				var dist float64
				for j, x := range p.vector {
					d := float64(q[j]) - float64(x)
					dist += d * d
				}
				want = append(want, TemporalNeighbor{p.id, p.from, p.until, dist})
			}
			sort.Sort(sort.Reverse(want))
			want = want[:min(7, len(want))]
			got, err := idx.search(t.Context(), at, q, 7, math.Inf(1))
			if err != nil || !reflect.DeepEqual(got, []TemporalNeighbor(want)) {
				t.Fatalf("at %d got %v want %v err %v", at, got, want, err)
			}
		}
	}
}
