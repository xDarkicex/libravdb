package singlefile

import (
	"bytes"
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestParallelPutFailureDoesNotPublish(t *testing.T) {
	e := feedEngine(t)
	ctx := context.Background()
	ops := make([]storage.TxOperation, 4097)
	for i := range ops {
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "rows", ID: strconv.Itoa(i), Ordinal: uint32(i), Vector: []float32{1}}
	}
	ops[3020].Metadata = map[string]interface{}{"": 1}
	before := feedCheckpoint(t, e)
	if _, err := e.CommitTxDurable(ctx, ops); err == nil {
		t.Fatal("invalid metadata accepted")
	}
	if feedCheckpoint(t, e) != before {
		t.Fatal("failed batch published a change")
	}
	ops[3020].Metadata = nil
	nested := map[string]any{"value": "committed"}
	ops[3019].Metadata = map[string]any{"nested": nested}
	r, err := e.CommitTxDurable(ctx, ops)
	if err != nil {
		t.Fatal(err)
	}
	nested["value"] = "changed"
	for i := range ops {
		row, err := e.GetRecordAtLSN("rows", ops[i].ID, r.CommitLSN)
		if err != nil || row == nil || row.Ordinal != uint32(i) {
			t.Fatalf("row %d: %#v %v", i, row, err)
		}
		if i == 3019 && row.Metadata["nested"].(map[string]any)["value"] != "committed" {
			t.Fatal("published metadata aliases caller input")
		}
	}
}

func TestParallelPutBlocksMatchSerialEncoding(t *testing.T) {
	const count = 4097
	ops := make([]storage.TxOperation, count)
	puts := make([]pendingPut, count)
	frames := make([]walRecord, count)
	for i := range ops {
		size := i % 1024
		if i%101 == 0 {
			size = 70000
		}
		ops[i] = storage.TxOperation{Collection: "rows", ID: strconv.Itoa(i), Ordinal: uint32(i), Metadata: map[string]any{"data": strings.Repeat("x", size), "index": i}}
		puts[i] = pendingPut{frame: i, op: i, node: uint64(i + 1)}
	}
	if err := encodePutFrames(context.Background(), frames, ops, puts); err != nil {
		t.Fatal(err)
	}
	for i, op := range ops {
		want, err := encodeRecordPutPayloadBinary(recordPutPayload{Collection: op.Collection, ID: op.ID, Ordinal: op.Ordinal, Metadata: op.Metadata, GraphNodeID: puts[i].node})
		if err != nil {
			t.Fatal(err)
		}
		got := frames[i].Payload
		if cap(got) != len(got) || !bytes.Equal(got, want.bytes) {
			t.Fatalf("frame %d differs or exposes adjacent bytes", i)
		}
		releaseDetachedPayload(want.bytes, want.encoder)
	}
}

// BenchmarkParallelPutFrames measures the pre-WAL work separately from fsync.
func BenchmarkParallelPutFrames(b *testing.B) {
	const count = 4096
	ops := make([]storage.TxOperation, count)
	puts := make([]pendingPut, count)
	frames := make([]walRecord, count)
	for i := range ops {
		ops[i] = storage.TxOperation{Collection: "rows", ID: strconv.Itoa(i), Ordinal: uint32(i), Metadata: map[string]any{
			"title": strings.Repeat("x", 128), "index": i, "data": map[string]any{"score": 1.25, "tags": []any{"one", "two"}},
		}}
		puts[i] = pendingPut{frame: i, op: i, node: uint64(i + 1)}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := encodePutFrames(context.Background(), frames, ops, puts); err != nil {
			b.Fatal(err)
		}
		releaseWALFramePayloads(frames)
	}
}
