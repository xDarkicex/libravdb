package libravdb_test

import (
	"context"
	"errors"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"

	"github.com/xDarkicex/libravdb/internal/filter"
	"github.com/xDarkicex/libravdb/libravdb"
)

// Wrapping the predicate forces the original post-hydration filter path.
type postFilter struct{ *filter.EqualityFilter }

func TestEqualityReadOwnershipAndRanking(t *testing.T) {
	for _, tc := range []struct {
		name string
		opt  libravdb.CollectionOption
	}{
		{"flat", libravdb.WithFlat()},
		{"hnsw", libravdb.WithHNSW(16, 100, 64)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			db, err := libravdb.Open(libravdb.WithStoragePath(filepath.Join(t.TempDir(), "reads.db")))
			if err != nil {
				t.Fatal(err)
			}
			defer func() {
				if err := db.Close(); err != nil {
					t.Error(err)
				}
			}()
			c, err := db.CreateCollection(ctx, "docs", tc.opt, libravdb.WithDimension(2),
				libravdb.WithMetric(libravdb.L2Distance), libravdb.WithIndexedFields("indexed"))
			if err != nil {
				t.Fatal(err)
			}
			rows := make([]libravdb.VectorEntry, 32)
			for i := range rows {
				// Text and numeric postings can overlap. Only numeric values match.
				var value any = "1"
				if i == 3 || i == 30 {
					value = 1
				}
				rows[i] = libravdb.VectorEntry{ID: strconv.Itoa(i), Vector: []float32{float32(i), 1},
					Metadata: map[string]any{"indexed": value, "scan": value, "nested": map[string]any{"v": "ok"}}}
			}
			if err := c.InsertBatch(ctx, rows); err != nil {
				t.Fatal(err)
			}
			for _, field := range []string{"indexed", "scan"} {
				got, err := c.ListByMetadata(ctx, field, float64(1))
				if err != nil || len(got) != 2 {
					t.Fatalf("%s: got %d rows, err=%v", field, len(got), err)
				}
				seen := make(map[string]bool)
				for _, row := range got {
					seen[row.ID] = true
					row.Vector[0] = -1
					row.Metadata["nested"].(map[string]any)["v"] = "changed"
				}
				if !seen["3"] || !seen["30"] {
					t.Fatalf("%s matched %v", field, seen)
				}
				cancelled, cancel := context.WithCancel(ctx)
				cancel()
				if _, err := c.ListByMetadata(cancelled, field, 1); !errors.Is(err, context.Canceled) {
					t.Fatalf("%s cancellation: %v", field, err)
				}
			}
			query := []float32{0, 1}
			want, err := c.Query(ctx).WithVector(query).WithFilter(postFilter{filter.NewEqualityFilter("indexed", 1)}).Limit(2).Execute()
			if err != nil {
				t.Fatal(err)
			}
			got, err := c.Query(ctx).WithVector(query).Eq("indexed", 1).Limit(2).Execute()
			if err != nil {
				t.Fatal(err)
			}
			if len(got.Results) == 0 || !reflect.DeepEqual(got.Results, want.Results) {
				t.Fatalf("filtered results differ: got %+v, want %+v", got.Results, want.Results)
			}
			got.Results[0].Vector[0] = -2
			got.Results[0].Metadata["nested"].(map[string]any)["v"] = "changed"
			for _, id := range []string{"3", "30"} {
				row, err := c.Get(ctx, id)
				if err != nil || row.Vector[0] < 0 || row.Metadata["nested"].(map[string]any)["v"] != "ok" {
					t.Fatalf("stored row changed: %+v, err=%v", row, err)
				}
			}
		})
	}
}
