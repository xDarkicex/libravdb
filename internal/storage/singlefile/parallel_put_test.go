package singlefile

import (
	"bytes"
	"context"
	"errors"
	"os"
	"reflect"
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
	e := feedEngine(t)
	e.mu.Lock()
	defer e.mu.Unlock()
	buf, err := e.reservePutSpans(frames, ops, puts)
	if err != nil || buf == nil {
		t.Fatalf("expected arena reservation: %v", err)
	}
	if err := encodePutFrames(context.Background(), frames, ops, puts, false); err != nil {
		t.Fatal(err)
	}
	offset := 0
	for i, op := range ops {
		offset += 56
		if &frames[i].Payload[0] != &buf[:cap(buf)][offset] {
			t.Fatalf("frame %d moved out of its reserved span", i)
		}
		offset += len(frames[i].Payload)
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
		if err := encodePutFrames(context.Background(), frames, ops, puts, false); err != nil {
			b.Fatal(err)
		}
		releaseWALFramePayloads(frames)
	}
}

func TestMetadataOnlySkipsVectorSlots(t *testing.T) {
	var c persistedCollection
	if _, err := c.storeVectorOffHeap(0, []float32{1}); err == nil {
		t.Fatal("accepted nonempty vector")
	}
	for range 2 {
		if v, err := c.storeVectorOffHeap(10000, nil); err != nil || v != nil {
			t.Fatalf("metadata write %v %v", v, err)
		}
	}
	if c.vectorSFLs != nil || c.vectorSlots != nil || c.vectorSlotSegments != nil {
		t.Fatal("metadata-only record allocated vector storage")
	}
}

func TestParallelPutOwnedSyncFailure(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	ctx := context.Background()
	ops := make([]storage.TxOperation, 4097)
	for i := range ops {
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "rows", ID: strconv.Itoa(i), Ordinal: uint32(i), Vector: []float32{float32(i)}, Metadata: map[string]any{"name": strconv.Itoa(i)}}
	}
	fault := errors.New("injected WAL sync failure")
	e.walSyncFn = func(*os.File) error { return fault }
	receipt, err := e.CommitOwnedTxDurable(ctx, ops)
	e.walSyncFn = nil
	if !errors.Is(err, fault) || receipt.CommitLSN != 0 {
		t.Fatalf("unexpected receipt %#v, err %v", receipt, err)
	}
	if e.state.Collections["rows"].LiveCount != 0 || encodeChangePosition(e.changeTail()) != cursor {
		t.Fatal("published before successful WAL sync")
	}
	if err := e.CommitTx(ctx, ops[:1]); err == nil {
		t.Fatal("ambiguous write did not fence engine")
	}
	// The marker was written before the sync error. A separate file image
	// must be able to recover the entire transaction, including its feed.
	recovered := coordinationEngine(t, copyChangeFile(t, e.path))
	if recovered.state.Collections["rows"].LiveCount != uint64(len(ops)) {
		t.Fatal("partial recovery")
	}
	for i, op := range ops {
		r := recovered.state.Collections["rows"].Records[op.ID]
		if r == nil || r.Metadata["name"] != op.ID || len(r.Vector) != 1 || r.Vector[0] != float32(i) {
			t.Fatalf("bad recovered row %d", i)
		}
	}
	page := feedRead(t, recovered, cursor, 10)
	if len(page.Rows.RecordIDs) != 10 || page.Rows.RecordIDs[9] != "9" {
		t.Fatal("change feed lost record order")
	}
}

func TestParallelPutMixedFeedMatchesRecovery(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	ops := make([]storage.TxOperation, 0, 4100)
	for i := 0; i < 4097; i++ {
		if i == 2000 {
			for j := range 3 {
				ops = append(ops, storage.TxOperation{Type: storage.TxOperationGraphEdgeAdd, Collection: "rows", EdgeSrc: 1, EdgeTgt: uint64(j + 2), EdgeKind: 1})
			}
		}
		ops = append(ops, storage.TxOperation{Type: storage.TxOperationPut, Collection: "rows", ID: strconv.Itoa(i), Ordinal: uint32(i), Vector: []float32{float32(i)}})
	}
	if _, err := e.CommitOwnedTxDurable(context.Background(), ops); err != nil {
		t.Fatal(err)
	}
	// Reuse the arena before reading the first transaction. Its change
	// identifiers must remain valid and agree with a WAL-only reopen.
	feedWrite(t, e, 2)
	live := feedRead(t, e, cursor, 5000)
	reopened := coordinationEngine(t, copyChangeFile(t, e.path))
	replay := feedRead(t, reopened, cursor, 5000)
	if len(live.Rows.RecordIDs) != len(ops)+2 || !reflect.DeepEqual(live.Rows, replay.Rows) {
		t.Fatalf("live/replayed feed mismatch (%d vs %d)", len(live.Rows.RecordIDs), len(replay.Rows.RecordIDs))
	}
}
