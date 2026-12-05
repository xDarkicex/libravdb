package libravdb

import (
	"context"
	"reflect"
	"testing"
)

func TestInsertHookMetadataDetachedAfterCallback(t *testing.T) {
	cases := []struct {
		name   string
		opts   []CollectionOption
		dbOpts []Option
	}{
		{"single", nil, nil},
		{"sharded", []CollectionOption{WithSharding(true)}, nil},
		{"async", nil, []Option{WithAsyncIndexing(64, 2)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { testInsertHookMetadataDetached(t, tc.opts, tc.dbOpts) })
	}
}

func testInsertHookMetadataDetached(t *testing.T, options []CollectionOption, dbOptions []Option) {
	t.Helper()
	ctx := context.Background()
	path := t.TempDir() + "/hook.libravdb"
	dbOpts := append([]Option{WithStoragePath(path), WithMetrics(false)}, dbOptions...)
	db, err := Open(dbOpts...)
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
	opts := append([]CollectionOption{WithDimension(2), WithFlat()}, options...)
	col, err := db.CreateCollection(ctx, "docs", opts...)
	if err != nil {
		t.Fatal(err)
	}
	var captured map[string]interface{}
	err = col.RegisterInsertHook(func(_ GraphTx, _ uint64, _ []float32, metadata map[string]interface{}) error {
		metadata["name"] = "hook value"
		metadata["nested"].(map[string]interface{})["value"] = "hook nested"
		captured = metadata
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	metadata := map[string]interface{}{"name": "original", "nested": map[string]interface{}{"value": "original", "list": []interface{}{"original"}, "bytes": []byte{1, 2}, "tags": []string{"original"}}}
	if err := col.Insert(ctx, "one", []float32{1, 2}, metadata); err != nil {
		t.Fatal(err)
	}
	captured["name"] = "changed after commit"
	nested := captured["nested"].(map[string]interface{})
	nested["value"] = "changed after commit"
	nested["list"].([]interface{})[0] = "changed after commit"
	nested["bytes"].([]byte)[0] = 9
	nested["tags"].([]string)[0] = "changed after commit"
	assertHookMetadata(t, col)
	closeHookTestDB(t, db)
	db = nil
	db, err = Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	col, err = db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	assertHookMetadata(t, col)
}

func closeHookTestDB(t *testing.T, db *Database) {
	t.Helper()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
}

func assertHookMetadata(t *testing.T, col *Collection) {
	t.Helper()
	record, err := col.Get(context.Background(), "one")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{"name": "hook value", "nested": map[string]interface{}{"value": "hook nested", "list": []interface{}{"original"}, "bytes": []byte{1, 2}, "tags": []string{"original"}}}
	if !reflect.DeepEqual(record.Metadata, want) {
		t.Fatalf("metadata = %#v, want %#v", record.Metadata, want)
	}
}
