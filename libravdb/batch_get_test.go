package libravdb_test

import (
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func TestBatchGetOwnsPayload(t *testing.T) {
	ctx := t.Context()
	db, err := libravdb.Open(libravdb.WithStoragePath(filepath.Join(t.TempDir(), "batch.db")))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	}()
	c, err := db.CreateCollection(ctx, "docs", libravdb.WithDimension(2), libravdb.WithMetric(libravdb.L2Distance), libravdb.WithFlat())
	if err != nil {
		t.Fatal(err)
	}
	nested := map[string]any{"key": "original"}
	metadata := map[string]any{"nested": nested}
	batch := []libravdb.VectorEntry{
		{ID: "a", Vector: []float32{1, 2}, Metadata: metadata},
		{ID: "b", Vector: []float32{3, 4}, Metadata: metadata},
	}
	if err := c.InsertBatch(ctx, batch); err != nil {
		t.Fatal(err)
	}
	nested["key"] = "caller"
	batch[0].Vector[0] = 99
	for _, id := range []string{"a", "b", "a"} {
		got, err := c.Get(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		want := float32(1)
		if id == "b" {
			want = 3
		}
		if got.ID != id || len(got.Vector) != 2 || got.Vector[0] != want || got.Metadata["nested"].(map[string]any)["key"] != "original" {
			t.Fatalf("unexpected record for %s: %+v", id, got)
		}
		got.Vector[0] = 100
		got.Metadata["nested"].(map[string]any)["key"] = "reader"
	}
}
