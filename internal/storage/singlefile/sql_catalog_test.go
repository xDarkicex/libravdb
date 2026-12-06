package singlefile

import (
	"bytes"
	"errors"
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestCommitDropColumnWALFailureKeepsPreviousSchema(t *testing.T) {
	raw, err := New(filepath.Join(t.TempDir(), "catalog.db"))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	e := raw.(*Engine)
	t.Cleanup(func() {
		if err := e.Close(); err != nil {
			t.Errorf("close: %v", err)
		}
	})
	config := storage.CollectionConfig{Version: 2, MetadataSchema: map[string]uint8{"drop_me": 1}}
	if err := e.createCollection("rows", config); err != nil {
		t.Fatalf("create: %v", err)
	}
	previous, updated := []byte("old catalog"), []byte("new catalog")
	e.SetCatalogData(previous)
	writeErr := errors.New("injected WAL failure")
	e.walWriteFn = func([]byte) (int, error) { return 0, writeErr }

	err = e.CommitDropColumn(t.Context(), []string{"rows"}, "drop_me", previous, updated)
	e.walWriteFn = nil
	if !errors.Is(err, writeErr) {
		t.Fatalf("drop error = %v, want injected WAL failure", err)
	}
	assertDropColumnStorage(t, e, previous, true)
	if err := e.CommitDropColumn(t.Context(), []string{"rows"}, "drop_me", previous, updated); err != nil {
		t.Fatalf("retry the unwritten transaction: %v", err)
	}
	assertDropColumnStorage(t, e, updated, false)
}

func assertDropColumnStorage(t *testing.T, e *Engine, expected []byte, hasColumn bool) {
	t.Helper()
	if actual := e.CatalogData(); !bytes.Equal(actual, expected) {
		t.Errorf("catalog = %q, want %q", actual, expected)
	}
	_, config, err := e.GetCollectionWithConfig("rows")
	if err != nil {
		t.Fatalf("load collection: %v", err)
	}
	if _, present := config.MetadataSchema["drop_me"]; present != hasColumn {
		t.Errorf("column present = %v, want %v", present, hasColumn)
	}
}
