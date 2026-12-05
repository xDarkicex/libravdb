package libravdb

import (
	"context"
	"reflect"
	"testing"
)

func TestUpdateDetachesCallerMetadata(t *testing.T) {
	for _, sharded := range []bool{false, true} {
		name := "single"
		if sharded {
			name = "sharded"
		}
		t.Run(name, func(t *testing.T) { testUpdateDetachesMetadata(t, sharded) })
	}
}

func testUpdateDetachesMetadata(t *testing.T, sharded bool) {
	t.Helper()
	ctx := context.Background()
	path := t.TempDir() + "/update.libravdb"
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if db != nil {
			if err := db.Close(); err != nil {
				t.Error(err)
			}
		}
	})
	col, err := db.CreateCollection(ctx, "docs", WithDimension(2), WithFlat(), WithSharding(sharded))
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Insert(ctx, "one", []float32{1, 2}, map[string]interface{}{"existing": "preserved"}); err != nil {
		t.Fatal(err)
	}
	nested := map[string]interface{}{"value": "original", "list": []interface{}{"original"}, "bytes": []byte{1, 2}, "tags": []string{"original"}}
	update := map[string]interface{}{"nested": nested}
	if err := col.Update(ctx, "one", nil, update); err != nil {
		t.Fatal(err)
	}
	nested["value"] = "changed"
	nested["list"].([]interface{})[0] = "changed"
	nested["bytes"].([]byte)[0] = 9
	nested["tags"].([]string)[0] = "changed"
	update["new"] = "changed"
	assertUpdatedMetadata(t, col)
	closeUpdateTestDB(t, db)
	db = nil
	db, err = Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	col, err = db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	assertUpdatedMetadata(t, col)
}

func closeUpdateTestDB(t *testing.T, db *Database) {
	t.Helper()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
}

func assertUpdatedMetadata(t *testing.T, col *Collection) {
	t.Helper()
	record, err := col.Get(context.Background(), "one")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{"existing": "preserved", "nested": map[string]interface{}{"value": "original", "list": []interface{}{"original"}, "bytes": []byte{1, 2}, "tags": []string{"original"}}}
	if !reflect.DeepEqual(record.Metadata, want) {
		t.Fatalf("metadata = %#v, want %#v", record.Metadata, want)
	}
}
