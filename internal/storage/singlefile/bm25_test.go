package singlefile

import (
	"hash/crc32"
	"testing"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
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

func TestBM25LegacyCheckpointRebuild(t *testing.T) {
	e, col, _ := postingFixture(t)
	col.LiveCount = 3
	col.Records["one"].Metadata["doc"] = "a b"
	col.Records["three"].Metadata["doc"] = "b a"
	col.Config.SQLIndexes = []storage.SQLIndexDefinition{{Name: "idx", Columns: []string{"doc"}, BM25: &bm25.Options{Tokenizer: "simple", Weights: []float64{1}}}}
	// A valid pre-1.6.75 checkpoint has identical postings for both words
	// despite the different order. Rebuild before attempting a phrase lookup.
	var enc util.BinaryEncoder
	enc.WriteString("docs")
	enc.WriteUint64(col.ID)
	enc.WriteString("idx")
	enc.WriteUint32(3)
	for _, ord := range []uint32{0, 2, 3} {
		enc.WriteUint32(ord)
		if ord == 3 {
			enc.WriteUint32(0)
		} else {
			enc.WriteUint32(2)
		}
	}
	enc.WriteUint32(2)
	for _, word := range []string{"a", "b"} {
		enc.WriteString(word)
		enc.WriteUint32(2)
		for _, delta := range []byte{0, 2} {
			enc.Buf = append(enc.Buf, delta)
			enc.WriteFloat64(1)
		}
	}
	entry := indexBlockEntry{indexVersion: 1, appliedLSN: col.UpdatedLSN, hasAppliedLSN: true, payload: enc.Buf, payloadChecksum: crc32.Checksum(enc.Buf, castagnoli)}
	e.restoreTextIndex(entry, 12)
	if col.textIndexes["idx"] != nil {
		t.Fatal("loaded frequency-only image")
	}
	col.ensureTextIndexes()
	for range 2 {
		if col.textIndexes["idx"] == nil {
			t.Fatal("missing positional index")
		}
		scores, err := col.textIndexes["idx"].Scores(t.Context(), `"a b"`)
		if err != nil || len(scores) != 1 || scores[0] <= 0 {
			t.Fatal(scores, err)
		}
		entry = col.encodeTextIndex("docs", col.Config.SQLIndexes[0])
		col.textIndexes = nil
		e.restoreTextIndex(entry, 12)
	}
}
