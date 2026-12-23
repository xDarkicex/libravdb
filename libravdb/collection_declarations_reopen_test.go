package libravdb

import (
	"context"
	"errors"
	"reflect"
	"testing"
)

func TestCollectionDeclarationsSurviveReopenAndEnsureDoesNotDiscardOptions(t *testing.T) {
	path := t.TempDir() + "/declarations.libravdb"
	schema := MetadataSchema{
		"from_id": StringField,
		"to_id":   StringField,
	}
	indexed := []string{"from_id", "to_id"}

	seedCollectionDeclarations(t, path, schema, indexed)
	reopened, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatalf("reopen database: %v", err)
	}
	defer reopened.Close()

	reloaded, err := reopened.GetCollection("__causal_edges_v2")
	if err != nil {
		t.Fatalf("load collection after reopen: %v", err)
	}
	checkCollectionDeclarations(t, reloaded, schema, indexed)
	checkRestoredPosting(t, reloaded)
	checkEnsureDeclarations(t, reopened, reloaded, schema, indexed)
}

func seedCollectionDeclarations(t *testing.T, path string, schema MetadataSchema, indexed []string) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatalf("open initial database: %v", err)
	}
	collection, err := db.CreateCollection(ctx, "__causal_edges_v2",
		WithDimension(1),
		WithFlat(),
		WithMetadataSchema(schema),
		WithIndexedFields(indexed...),
	)
	if err != nil {
		db.Close()
		t.Fatalf("create collection: %v", err)
	}
	if err := collection.Insert(ctx, "edge-1", []float32{1}, map[string]interface{}{
		"from_id": "alice",
		"to_id":   "bob",
	}); err != nil {
		db.Close()
		t.Fatalf("insert edge: %v", err)
	}

	if err := db.Close(); err != nil {
		t.Fatalf("close initial database: %v", err)
	}
}

func checkCollectionDeclarations(t *testing.T, reloaded *Collection, schema MetadataSchema, indexed []string) {
	t.Helper()
	config := reloaded.Config()
	if config.Dimension != 1 {
		t.Fatalf("reloaded dimension = %d, want 1", config.Dimension)
	}
	if !reflect.DeepEqual(config.MetadataSchema, schema) {
		t.Fatalf("reloaded metadata schema = %#v, want %#v", config.MetadataSchema, schema)
	}
	if !reflect.DeepEqual(config.IndexedFields, indexed) {
		t.Fatalf("reloaded indexed fields = %#v, want %#v", config.IndexedFields, indexed)
	}
}

func checkRestoredPosting(t *testing.T, reloaded *Collection) {
	t.Helper()
	ctx := context.Background()
	matches, err := reloaded.ListByMetadata(ctx, "from_id", "alice")
	if err != nil {
		t.Fatalf("indexed lookup after reopen: %v", err)
	}
	if len(matches) != 1 || matches[0].ID != "edge-1" {
		t.Fatalf("indexed lookup after reopen = %+v, want edge-1", matches)
	}
	want := MetadataLookupStats{IndexedLookups: 1, CandidateRecordsRead: 1}
	if got := reloaded.MetadataLookupStats(); got != want {
		t.Fatalf("expected a single candidate without rebuilding: got %+v, want %+v", got, want)
	}
}

func checkEnsureDeclarations(t *testing.T, reopened *Database, reloaded *Collection, schema MetadataSchema, indexed []string) {
	t.Helper()
	ctx := context.Background()
	ensured, err := reopened.EnsureCollection(ctx, "__causal_edges_v2", 1,
		WithFlat(),
		WithMetadataSchema(schema),
		WithIndexedFields(indexed...),
	)
	if err != nil {
		t.Fatalf("EnsureCollection with matching declarations: %v", err)
	}
	if ensured != reloaded {
		t.Fatal("EnsureCollection returned a different instance for an existing collection")
	}

	_, err = reopened.EnsureCollection(ctx, "__causal_edges_v2", 1,
		WithFlat(),
		WithMetadataSchema(schema),
		WithIndexedFields("to_id"),
	)
	if !errors.Is(err, ErrCollectionConfigurationMismatch) {
		t.Fatalf("EnsureCollection mismatch error = %v, want ErrCollectionConfigurationMismatch", err)
	}
}
