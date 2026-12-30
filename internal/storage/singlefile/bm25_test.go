package singlefile

import (
	"testing"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestBM25CheckpointRecovery(t *testing.T) {
	e, col, _ := postingFixture(t)
	col.LiveCount = 3
	col.Config.IndexedFields = nil
	col.Config.SQLIndexes = []storage.SQLIndexDefinition{{Name: "idx", Columns: []string{"doc"}, BM25: &bm25.Options{Tokenizer: "identifier", Weights: []float64{2}}}}
	col.ensureTextIndexes()
	if len(e.appendSecondary(nil, e.state, 10)) != 0 {
		t.Fatal("included future index")
	}
	block, _, err := e.checkpointIndexes(e.state, 12, false)
	if err != nil {
		t.Fatal(err)
	}
	entries, err := decodeIndexBlock(block)
	if err != nil || len(entries) != 1 || entries[0].indexType != bm25Type {
		t.Fatalf("entries=%d err=%v", len(entries), err)
	}
	entry := entries[0]
	for _, mode := range []string{"valid", "stale", "corrupt"} {
		col.textIndexes = nil
		image := entry
		switch mode {
		case "stale":
			image.appliedLSN--
		case "corrupt":
			image.payloadChecksum++
		}
		e.restoreTextIndex(image, 12)
		if (col.textIndexes["idx"] != nil) != (mode == "valid") {
			t.Fatalf("incorrect recovery for %s", mode)
		}
		col.ensureTextIndexes()
		scores, err := col.textIndexes["idx"].Scores(t.Context(), "a*")
		if err != nil || len(scores) != 2 || scores[0] <= 0 || scores[2] != scores[0] {
			t.Fatal(mode, scores, err)
		}
	}
}
