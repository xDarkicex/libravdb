package singlefile

import (
	"bytes"
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"
	"testing/quick"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func feedEngine(t *testing.T) *Engine {
	t.Helper()
	e := coordinationEngine(t, filepath.Join(t.TempDir(), "feed.db"))
	if err := e.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		t.Fatal(err)
	}
	return e
}
func feedWrite(t *testing.T, e *Engine, n int) {
	t.Helper()
	ops := make([]storage.TxOperation, n)
	for i := range ops {
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "rows", ID: string(rune('a' + i)), Vector: []float32{1}}
	}
	if _, err := e.CommitTxDurable(context.Background(), ops); err != nil {
		t.Fatal(err)
	}
}
func feedCheckpoint(t *testing.T, e *Engine) string {
	t.Helper()
	cursor, err := e.ChangeCheckpoint(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return cursor
}
func feedRead(t *testing.T, e *Engine, cursor string, limit int) storage.ChangePage {
	t.Helper()
	page, err := e.ReadChanges(context.Background(), cursor, limit)
	if err != nil {
		t.Fatal(err)
	}
	return page
}

func TestChangeRecordIdentifiersOwnPayload(t *testing.T) {
	payload, err := encodeRecordDeletePayloadBinary(recordDeletePayload{Collection: "records", ID: "item-42"})
	if err != nil {
		t.Fatal(err)
	}
	frame := newFrame(recordTypeRecordDelete, 1, 1, 0, payload)
	mutation, err := decodeChangeRecord(frame)
	if err != nil {
		t.Fatal(err)
	}
	clear(frame.Payload)
	if mutation.Collection != "records" || mutation.ID != "item-42" {
		t.Fatalf("identifiers changed after WAL payload reuse: %+v", mutation)
	}
}

func TestChangesPaginationAndRecovery(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	feedWrite(t, e, 3)
	first := feedRead(t, e, cursor, 2)
	if len(first.Rows.Operations) != 2 || !first.More || first.TransactionComplete {
		t.Fatalf("first page: %+v", first)
	}
	second := feedRead(t, e, first.Next, 2)
	if len(second.Rows.Operations) != 1 || second.More || !second.TransactionComplete {
		t.Fatalf("second page: %+v", second)
	}
	if first.Rows.CommitLSNs[0] != second.Rows.CommitLSNs[0] || second.Rows.Positions[0] != 2 {
		t.Fatal("lost transaction position")
	}
	checkFeedRecovery(t, e, cursor)
}
func checkFeedRecovery(t *testing.T, e *Engine, cursor string) {
	t.Helper()
	before := feedRead(t, e, cursor, 10)
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	path := e.path
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, path)
	after := feedRead(t, reopened, cursor, 10)
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("feed changed across compaction/reopen:\n%+v\n%+v", before, after)
	}
}
func TestChangesRejectOtherHistoryAndInvalidOffsets(t *testing.T) {
	e := feedEngine(t)
	feedWrite(t, e, 2)
	cursor := feedCheckpoint(t, e)
	other := feedEngine(t)
	_, err := other.ReadChanges(context.Background(), cursor, 1)
	if !errors.Is(err, storage.ErrChangeCursor) {
		t.Fatalf("other store: %v", err)
	}
	p, err := decodeChangePosition(cursor)
	if err != nil {
		t.Fatal(err)
	}
	p.Nonce[0] ^= 1
	_, err = e.ReadChanges(context.Background(), encodeChangePosition(p), 1)
	if !errors.Is(err, storage.ErrChangeCursor) {
		t.Fatalf("divergent history: %v", err)
	}
	p, _ = decodeChangePosition(cursor)
	p.Offset = ^uint32(0)
	_, err = e.ReadChanges(context.Background(), encodeChangePosition(p), 1)
	if !errors.Is(err, storage.ErrChangeCursor) {
		t.Fatalf("offset: %v", err)
	}
}
func TestChangesFailedTransactionsInvisible(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	_, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "missing", ID: "x"}})
	if err == nil {
		t.Fatal("invalid transaction succeeded")
	}
	page := feedRead(t, e, cursor, 10)
	if len(page.Rows.Operations) != 0 || page.Next != cursor {
		t.Fatalf("failed write appeared: %+v", page)
	}
}
func TestChangeCursorRoundTrip(t *testing.T) {
	property := func(file, start, lsn uint64, offset uint32, nonce [16]byte) bool {
		p := changePosition{File: file, Start: start, LSN: lsn, Offset: offset, Nonce: nonce}
		got, err := decodeChangePosition(encodeChangePosition(p))
		return err == nil && got == p
	}
	if err := quick.Check(property, nil); err != nil {
		t.Fatal(err)
	}
}
func TestChangesPaginationMatchesWholeFeed(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	feedWrite(t, e, 7)
	whole := feedRead(t, e, cursor, 100)
	for limit := 1; limit <= 8; limit++ {
		checkFeedPages(t, e, cursor, whole, limit)
	}
}
func checkFeedPages(t *testing.T, e *Engine, cursor string, whole storage.ChangePage, limit int) {
	t.Helper()
	var ids []string
	for steps := 0; steps < 20; steps++ {
		page := feedRead(t, e, cursor, limit)
		ids = append(ids, page.Rows.RecordIDs...)
		cursor = page.Next
		if !page.More {
			if !reflect.DeepEqual(ids, whole.Rows.RecordIDs) {
				t.Fatal("pagination omitted/repeated records")
			}
			return
		}
	}
	t.Fatal("pagination did not terminate")
}
func BenchmarkReadChangesTail(b *testing.B) {
	raw, err := New(filepath.Join(b.TempDir(), "bench.db"))
	if err != nil {
		b.Fatal(err)
	}
	e := raw.(*Engine)
	b.Cleanup(func() {
		if err := e.Close(); err != nil {
			b.Error(err)
		}
	})
	if err := e.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		b.Fatal(err)
	}
	seedChangeBenchmark(b, e)
	cursor, err := e.ChangeCheckpoint(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		page, err := e.ReadChanges(context.Background(), cursor, 20)
		if err != nil {
			b.Fatal(err)
		}
		if page.More {
			b.Fatal("unexpected changes")
		}
	}
}

func seedChangeBenchmark(b *testing.B, e *Engine) {
	b.Helper()
	for i := 0; i < 1000; i++ {
		if _, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "rows", ID: "a", Vector: []float32{1}}}); err != nil {
			b.Fatal(err)
		}
	}
}

func TestChangesRefreshOtherWriter(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	other := coordinationEngine(t, e.path)
	feedWrite(t, other, 2)
	page := feedRead(t, e, cursor, 10)
	if len(page.Rows.RecordIDs) != 2 {
		t.Fatalf("remote commits absent: %+v", page)
	}
	if page.Rows.BeforeLSNs[0] == 0 {
		t.Fatal("missing before-transaction reference")
	}
}
func TestChangesReplayUncheckpointedWAL(t *testing.T) {
	e := feedEngine(t)
	e.mu.Lock()
	err := e.checkpointLocked()
	e.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	cursor := feedCheckpoint(t, e)
	feedWrite(t, e, 3)
	expected := feedRead(t, e, cursor, 10)
	copied := copyChangeFile(t, e.path)
	reopened := coordinationEngine(t, copied)
	actual := feedRead(t, reopened, cursor, 10)
	if !reflect.DeepEqual(expected, actual) {
		t.Fatalf("WAL replay changed feed:\n%+v\n%+v", expected, actual)
	}
}
func copyChangeFile(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	copied := filepath.Join(t.TempDir(), "copy.db")
	if err := os.WriteFile(copied, data, 0600); err != nil {
		t.Fatal(err)
	}
	return copied
}
func TestChangesSyncFailureIsNotPublished(t *testing.T) {
	e := feedEngine(t)
	cursor := feedCheckpoint(t, e)
	e.walSyncFn = func(*os.File) error { return errors.New("sync probe") }
	_, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "rows", ID: "ambiguous", Vector: []float32{1}}})
	if err == nil {
		t.Fatal("sync failure succeeded")
	}
	// This handle must not publish an ambiguous transaction. A reopened handle
	// can legitimately recover its complete commit marker from the copied WAL.
	e.mu.RLock()
	tail := encodeChangePosition(e.changeTail())
	e.mu.RUnlock()
	if tail != cursor {
		t.Fatal("ambiguous write published to live feed")
	}
	copied := copyChangeFile(t, e.path)
	e.walSyncFn = nil
	recovered := coordinationEngine(t, copied)
	page := feedRead(t, recovered, cursor, 10)
	if len(page.Rows.RecordIDs) != 1 || page.Rows.RecordIDs[0] != "ambiguous" {
		t.Fatalf("recovery did not enumerate durable marker: %+v", page)
	}
}

func TestChangesLegacyBoundaryIsExplicit(t *testing.T) {
	e := feedEngine(t)
	e.mu.Lock()
	frame := newFrame(recordTypeTxCommit, e.lastLSN.Load()+1, 1, 0, encodeTxCommitPayload(txCommitPayload{Timestamp: 1}))
	err := e.replayChanges([]walRecord{frame})
	releaseWALFramePayloads([]walRecord{frame})
	e.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	page := feedRead(t, e, "", 1)
	if page.StartLSN != frame.Header.LSN || len(page.Rows.Operations) != 0 {
		t.Fatalf("legacy history falsely enumerated: %+v", page)
	}
}
func TestChangesSnapshotCodecRejectsTruncatedFeed(t *testing.T) {
	e := feedEngine(t)
	feedWrite(t, e, 2)
	e.mu.RLock()
	data, err := encodeStateBinary(e.state)
	e.mu.RUnlock()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := decodeStateBinary(data[:len(data)-1]); err == nil {
		t.Fatal("truncated feed accepted")
	}
}
func BenchmarkReadChangesPage(b *testing.B) {
	raw, err := New(filepath.Join(b.TempDir(), "page.db"))
	if err != nil {
		b.Fatal(err)
	}
	e := raw.(*Engine)
	b.Cleanup(func() {
		if err := e.Close(); err != nil {
			b.Error(err)
		}
	})
	if err := e.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		b.Fatal(err)
	}
	cursor, err := e.ChangeCheckpoint(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	seedChangeBenchmark(b, e)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		page, err := e.ReadChanges(context.Background(), cursor, 20)
		if err != nil {
			b.Fatal(err)
		}
		if len(page.Rows.Operations) != 20 {
			b.Fatal("wrong page size")
		}
	}
}

func testNonce(seed byte) [16]byte {
	var n [16]byte
	for i := range n {
		n[i] = seed + byte(i)
	}
	return n
}

func TestChangesFlatSlabEmptyAndMultiCommitRoundTrip(t *testing.T) {
	rows := allocateChangeColumns(3)
	rows.append(changeMutation{LSN: 11, Collection: "rows", ID: "rec-1", Operation: "record_put"})
	rows.append(changeMutation{LSN: 12, Collection: "deleted_col", ID: "", Operation: "edge_add", Source: 7, Target: 9, Kind: 3})
	rows.append(changeMutation{LSN: 15, Collection: "rows", ID: "rec-2", Operation: "record_delete"})

	state := &persistedState{
		ChangeFeedVersion: 1,
		ChangeStartLSN:    5,
		ChangeCommits: []changeCommit{
			{BeforeLSN: 5, LSN: 10, Nonce: testNonce(1), RowStart: 0, RowCount: 0},
			{BeforeLSN: 10, LSN: 13, Nonce: testNonce(2), RowStart: 0, RowCount: 2},
			{BeforeLSN: 13, LSN: 14, Nonce: testNonce(3), RowStart: 2, RowCount: 0},
			{BeforeLSN: 14, LSN: 16, Nonce: testNonce(4), RowStart: 2, RowCount: 1},
		},
		ChangeRows:       rows,
		NextCollectionID: 2,
		Collections: map[string]*persistedCollection{
			"rows": {ID: 1, Config: storage.CollectionConfig{Dimension: 1}, Records: map[string]*recordValue{}},
		},
	}

	encoded, err := encodeStateBinary(state)
	if err != nil {
		t.Fatalf("encodeStateBinary: %v", err)
	}
	decoded, err := decodeStateBinary(encoded)
	if err != nil {
		t.Fatalf("decodeStateBinary: %v", err)
	}
	if !reflect.DeepEqual(decoded.ChangeCommits, state.ChangeCommits) {
		t.Fatalf("commits mismatch:\ngot:  %+v\nwant: %+v", decoded.ChangeCommits, state.ChangeCommits)
	}
	if !reflect.DeepEqual(decoded.ChangeRows, state.ChangeRows) {
		t.Fatalf("rows mismatch:\ngot:  %+v\nwant: %+v", decoded.ChangeRows, state.ChangeRows)
	}
	reencoded, err := encodeStateBinary(decoded)
	if err != nil {
		t.Fatalf("re-encode: %v", err)
	}
	if !bytes.Equal(encoded, reencoded) {
		t.Fatalf("round-trip snapshot encoding diverged (%d vs %d bytes)", len(encoded), len(reencoded))
	}
}

func TestChangesOutOfOrderPublishPreservesRowSlices(t *testing.T) {
	e := feedEngine(t)
	e.mu.Lock()
	e.state.ChangeStartLSN = 5
	e.state.ChangeCommits = nil
	e.state.ChangeRows = changeColumns{}

	e.publishChanges(stagedChangeCommit{LSN: 5, Nonce: testNonce(0), Rows: []changeMutation{{LSN: 4, Collection: "rows", ID: "ignored", Operation: "record_put"}}})
	e.publishChanges(stagedChangeCommit{LSN: 10, Nonce: testNonce(1), Rows: []changeMutation{
		{LSN: 8, Collection: "rows", ID: "a1", Operation: "record_put"},
		{LSN: 9, Collection: "rows", ID: "a2", Operation: "record_put"},
	}})
	e.publishChanges(stagedChangeCommit{LSN: 30, Nonce: testNonce(3), Rows: []changeMutation{
		{LSN: 29, Collection: "rows", ID: "c1", Operation: "record_delete"},
	}})
	e.publishChanges(stagedChangeCommit{LSN: 20, Nonce: testNonce(2), Rows: []changeMutation{
		{LSN: 18, Collection: "rows", ID: "b1", Operation: "record_put"},
		{LSN: 19, Collection: "rows", ID: "b2", Operation: "record_put"},
	}})
	// Duplicate LSN must be ignored without appending orphan rows.
	rowsBeforeDup := len(e.state.ChangeRows.Operations)
	e.publishChanges(stagedChangeCommit{LSN: 20, Nonce: testNonce(9), Rows: []changeMutation{
		{LSN: 19, Collection: "rows", ID: "dup", Operation: "record_put"},
	}})
	rowsAfterDup := len(e.state.ChangeRows.Operations)
	e.mu.Unlock()

	if rowsAfterDup != rowsBeforeDup {
		t.Fatalf("duplicate publish grew ChangeRows: %d -> %d", rowsBeforeDup, rowsAfterDup)
	}
	page := feedRead(t, e, "", 10)
	wantIDs := []string{"a1", "a2", "b1", "b2", "c1"}
	if !reflect.DeepEqual(page.Rows.RecordIDs, wantIDs) {
		t.Fatalf("ordered IDs = %v, want %v", page.Rows.RecordIDs, wantIDs)
	}
	wantCommitLSNs := []uint64{10, 10, 20, 20, 30}
	if !reflect.DeepEqual(page.Rows.CommitLSNs, wantCommitLSNs) {
		t.Fatalf("commit LSNs = %v, want %v", page.Rows.CommitLSNs, wantCommitLSNs)
	}
}

func TestChangesCaptureStateIsolatesChangeRows(t *testing.T) {
	e := feedEngine(t)
	feedWrite(t, e, 2)

	e.mu.Lock()
	snap := captureState(e)
	snapEncoded, err := encodeStateBinary(snap)
	e.mu.Unlock()
	if err != nil {
		t.Fatalf("encode snapshot: %v", err)
	}

	feedWrite(t, e, 3)
	e.mu.Lock()
	frame := newFrame(recordTypeTxCommit, e.lastLSN.Load()+10, 1, 0, encodeTxCommitPayload(txCommitPayload{Timestamp: 1}))
	err = e.replayChanges([]walRecord{frame})
	releaseWALFramePayloads([]walRecord{frame})
	rowsAfterReset := len(e.state.ChangeRows.Operations)
	commitsAfterReset := len(e.state.ChangeCommits)
	e.mu.Unlock()
	if err != nil {
		t.Fatalf("replay legacy boundary: %v", err)
	}
	if rowsAfterReset != 0 || commitsAfterReset != 0 {
		t.Fatalf("legacy boundary left stale feed state: commits=%d rows=%d", commitsAfterReset, rowsAfterReset)
	}

	afterEncoded, err := encodeStateBinary(snap)
	if err != nil {
		t.Fatalf("re-encode captured snapshot: %v", err)
	}
	if !bytes.Equal(snapEncoded, afterEncoded) {
		t.Fatal("captured snapshot mutated after subsequent publish/reset")
	}
}

func TestChangesSnapshotCodecRejectsCorruptFeedInputs(t *testing.T) {
	cases := []struct {
		name  string
		build func(*util.BinaryEncoder)
	}{
		{
			name: "tx count exceeds remaining",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(0)
				enc.WriteUint32(10)
			},
		},
		{
			name: "unordered commit LSN",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(10)
				enc.WriteUint32(1)
				enc.WriteUint64(10)
				nonce := testNonce(1)
				enc.WriteBytes(nonce[:])
				enc.WriteUint32(0)
			},
		},
		{
			name: "invalid nonce length",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(0)
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				enc.WriteBytes([]byte("short"))
				enc.WriteUint32(0)
				enc.Buf = append(enc.Buf, make([]byte, 32)...)
			},
		},
		{
			name: "mutation count exceeds remaining",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(0)
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				nonce := testNonce(1)
				enc.WriteBytes(nonce[:])
				enc.WriteUint32(5)
			},
		},
		{
			name: "invalid operation code",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(0)
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				nonce := testNonce(1)
				enc.WriteBytes(nonce[:])
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				enc.AppendByte(250)
				enc.WriteString("rows")
				enc.WriteString("a")
				enc.AppendByte(0)
			},
		},
		{
			name: "invalid scalar flags",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(0)
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				nonce := testNonce(1)
				enc.WriteBytes(nonce[:])
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				enc.AppendByte(0)
				enc.WriteString("rows")
				enc.WriteString("a")
				enc.AppendByte(0x08)
			},
		},
		{
			name: "truncated scalar payload",
			build: func(enc *util.BinaryEncoder) {
				enc.WriteUint64(0)
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				nonce := testNonce(1)
				enc.WriteBytes(nonce[:])
				enc.WriteUint32(1)
				enc.WriteUint64(1)
				enc.AppendByte(0)
				enc.WriteString("rows")
				enc.WriteString("a")
				enc.AppendByte(1) // Source flag set, 8 bytes missing
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			enc := &util.BinaryEncoder{}
			tc.build(enc)
			state := &persistedState{Collections: map[string]*persistedCollection{}}
			if err := decodeChanges(state, &util.BinaryDecoder{Data: enc.Buf}); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}

	badState := &persistedState{
		ChangeCommits: []changeCommit{{LSN: 1, Nonce: testNonce(1), RowStart: 1, RowCount: 2}},
		ChangeRows:    allocateChangeColumns(1),
	}
	if err := encodeChanges(badState, &util.BinaryEncoder{}); err == nil {
		t.Fatal("expected error for out-of-bounds change row slice")
	}
	wrapState := &persistedState{
		ChangeCommits: []changeCommit{{LSN: 1, Nonce: testNonce(1), RowStart: math.MaxUint64, RowCount: 1}},
		ChangeRows:    allocateChangeColumns(2),
	}
	wrapState.ChangeRows.append(changeMutation{LSN: 1, Operation: "record_put"})
	if err := encodeChanges(wrapState, &util.BinaryEncoder{}); err == nil {
		t.Fatal("expected error for uint64 RowStart+RowCount wraparound")
	}
	overflowEnc := &util.BinaryEncoder{}
	overflowEnc.WriteUint32(1)
	overflowEnc.Buf = append(overflowEnc.Buf, make([]byte, 32)...)
	if _, err := readChangeRowCount(&util.BinaryDecoder{Data: overflowEnc.Buf}, uint64(math.MaxInt)); err == nil {
		t.Fatal("expected error for totalRows overflow beyond math.MaxInt")
	}
}

func TestChangesCaptureStateZeroCopyConcurrentPublishRace(t *testing.T) {
	e := feedEngine(t)
	feedWrite(t, e, 4)

	e.mu.Lock()
	snap := captureState(e)
	baseline, err := encodeStateBinary(snap)
	e.mu.Unlock()
	if err != nil {
		t.Fatalf("encode baseline snapshot: %v", err)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				got, encErr := encodeStateBinary(snap)
				if encErr != nil {
					errCh <- encErr
					return
				}
				if !bytes.Equal(baseline, got) {
					errCh <- errors.New("concurrent snapshot encoding diverged")
					return
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 40; i++ {
			e.mu.Lock()
			lsn := e.lastLSN.Add(1)
			e.publishChanges(stagedChangeCommit{
				LSN:   lsn,
				Nonce: testNonce(byte(i + 1)),
				Rows:  []changeMutation{{LSN: lsn, Collection: "rows", ID: "concurrent", Operation: "record_put"}},
			})
			e.mu.Unlock()
		}
	}()
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

func TestCheckpointRetainsLiveChangeCapacity(t *testing.T) {
	e := feedEngine(t)
	e.mu.Lock()
	e.state.ChangeRows = allocateChangeColumns(8)
	e.mu.Unlock()
	feedWrite(t, e, 2)
	e.mu.Lock()
	frozen := captureSnapshot(e, true).ChangeRows
	live := e.state.ChangeRows
	e.mu.Unlock()
	if len(frozen.IDs) != 2 || cap(frozen.IDs) != 2 || cap(live.IDs) != 8 {
		t.Fatalf("snapshot len/cap %d/%d, writer cap %d", len(frozen.IDs), cap(frozen.IDs), cap(live.IDs))
	}
	feedWrite(t, e, 2)
	e.mu.Lock()
	defer e.mu.Unlock()
	if &live.IDs[0] != &e.state.ChangeRows.IDs[0] || len(e.state.ChangeRows.IDs) != 4 {
		t.Fatal("writer failed to reuse reserved change rows")
	}
	if !reflect.DeepEqual(frozen.IDs, []string{"a", "b"}) {
		t.Fatalf("snapshot changed after append: %v", frozen.IDs)
	}
}

func TestGraphCommitLSNsPaging(t *testing.T) {
	e := feedEngine(t)
	start, err := e.LatestCommitLSN()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 514; i++ {
		feedWrite(t, e, 1)
	}
	end, err := e.LatestCommitLSN()
	if err != nil {
		t.Fatal(err)
	}
	first, next, err := e.GraphCommitLSNs(t.Context(), start, end, 0)
	if err != nil || len(first) != 512 || next != first[511] {
		t.Fatalf("first page: %d %d %v", len(first), next, err)
	}
	rest, done, err := e.GraphCommitLSNs(t.Context(), next, end, 1)
	if err != nil || len(rest) != 2 || rest[0] <= next || rest[1] != end || done != end {
		t.Fatalf("second page: %v %d %v", rest, done, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := e.GraphCommitLSNs(ctx, start, end, 0); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestHistoryEmptyCommits(t *testing.T) {
	e := &Engine{state: &persistedState{}}
	e.state.ChangeCommits = []changeCommit{{LSN: 2, Nonce: testNonce(2)}, {LSN: 5, Nonce: testNonce(5)}}
	page, err := e.changePage(t.Context(), changePosition{}, 0, 2)
	if err != nil || len(page.EmptyCommitLSNs) != 2 || page.EmptyCommitLSNs[0] != 2 || page.EmptyCommitLSNs[1] != 5 {
		t.Fatalf("%v %v", page.EmptyCommitLSNs, err)
	}
}
