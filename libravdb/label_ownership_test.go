package libravdb

import (
	"path/filepath"
	"testing"
)

func TestRepeatedLabelOwnershipAcrossVersionsAndReopen(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), "labels.db")
	db, err := Open(WithStoragePath(path))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if db != nil {
			if err := db.Close(); err != nil {
				t.Error(err)
			}
		}
	}()
	c, err := db.CreateCollection(ctx, "docs", WithDimension(2), WithFlat(), WithIndexedFields("tag"))
	if err != nil {
		t.Fatal(err)
	}
	input := map[string]any{"tag": "common"}
	if err := c.InsertBatch(ctx, []VectorEntry{
		{ID: "a", Vector: []float32{1, 0}, Metadata: input},
		{ID: "b", Vector: []float32{0, 1}, Metadata: input},
		{ID: "c", Vector: []float32{1, 1}, Metadata: input},
	}); err != nil {
		t.Fatal(err)
	}
	input["tag"] = "caller"
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Update(ctx, "a", []float32{2, 1}, map[string]any{"tag": "new"}); err != nil {
		t.Fatal(err)
	}
	check := func() {
		t.Helper()
		rows, err := c.ListByMetadata(ctx, "tag", "common")
		if err != nil || len(rows) != 2 {
			t.Fatalf("got %d matching rows, err=%v", len(rows), err)
		}
		delete(rows[0].Metadata, "tag")
		if rows[1].Metadata["tag"] != "common" {
			t.Fatal("returned rows share a mutable map")
		}
		for range 2 {
			historical, err := c.GetAtLSN(ctx, "a", lsn)
			if err != nil || historical == nil || historical.Metadata["tag"] != "common" {
				t.Fatalf("historical label changed: %+v, err=%v", historical, err)
			}
			historical.Metadata["tag"] = "reader"
			for id, want := range map[string]string{"a": "new", "b": "common", "c": "common"} {
				row, err := c.Get(ctx, id)
				if err != nil || row.Metadata["tag"] != want {
					t.Fatalf("row %s: %+v, err=%v", id, row, err)
				}
				row.Metadata["tag"] = "reader"
			}
		}
	}
	check()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path))
	if err != nil {
		t.Fatal(err)
	}
	c, err = db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	check()
}
