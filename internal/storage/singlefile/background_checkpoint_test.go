package singlefile

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func backgroundPut(value string) []storage.TxOperation {
	return []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "docs", ID: "a", Metadata: map[string]any{"v": value}}}
}

func pausedCheckpoint(t *testing.T, fail bool) (*Engine, string, func(), <-chan struct{}) {
	t.Helper()
	e := coordinationEngine(t, filepath.Join(t.TempDir(), "bg.db"))
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := e.CommitTxDurable(ctx, backgroundPut("one")); err != nil {
		t.Fatal(err)
	}
	cursor := feedCheckpoint(t, e)
	ops, err := e.PrepareOwnedTx(ctx, backgroundPut("one"))
	if err != nil {
		t.Fatal(err)
	}
	captured, resume := make(chan struct{}), make(chan struct{})
	release := sync.OnceFunc(func() { close(resume) })
	t.Cleanup(release)
	e.mu.Lock()
	e.dirtyOps = checkpointThresholdOps
	e.checkpointCapturedFn = sync.OnceFunc(func() { close(captured); <-resume })
	if fail {
		e.checkpointSyncFn = func(*os.File) error { return errors.New("injected sync failure") }
	}
	e.mu.Unlock()
	if _, err := e.StartRepeatCheck(ops).Commit(ctx, ops); err != nil {
		t.Fatal(err)
	}
	select {
	case <-captured:
	case <-time.After(5 * time.Second):
		t.Fatal("checkpoint did not start")
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e, cursor, release, e.checkpointDone
}

func verifyBackgroundRecovery(t *testing.T, e *Engine, cursor string, n int) {
	t.Helper()
	db := coordinationEngine(t, copyChangeFile(t, e.path))
	col := db.state.Collections["docs"]
	if int(col.Records["a"].Version) != n+1 || len(col.HistoricalVersions["a"]) != n {
		t.Fatal("lost versions")
	}
	if n == 2 && col.Records["a"].Metadata["v"] != "two" {
		t.Fatal("stale snapshot")
	}
	for range n {
		page := feedRead(t, db, cursor, 1)
		if len(page.Rows.Operations) != 1 || !page.TransactionComplete {
			t.Fatalf("missing change: %+v", page)
		}
		cursor = page.Next
	}
	if cursor != feedCheckpoint(t, db) {
		t.Fatal("feed cursor mismatch")
	}
}

func TestBackgroundCheckpointCoalescesWrite(t *testing.T) {
	e, cursor, release, done := pausedCheckpoint(t, false)
	verifyBackgroundRecovery(t, e, cursor, 1)
	before := e.checkpoints
	if _, err := e.CommitTxDurable(context.Background(), backgroundPut("two")); err != nil {
		t.Fatal(err)
	}
	if e.checkpoints != before {
		t.Fatal("follow-up write blocked on checkpoint")
	}
	release()
	<-done
	if e.checkpoints != before+1 || e.dirty {
		t.Fatal("did not publish current image")
	}
	verifyBackgroundRecovery(t, e, cursor, 2)
}

func TestBackgroundCheckpointRejectsPeerWrite(t *testing.T) {
	e, cursor, release, done := pausedCheckpoint(t, false)
	peer := coordinationEngine(t, e.path)
	if _, err := peer.CommitTxDurable(context.Background(), backgroundPut("two")); err != nil {
		t.Fatal(err)
	}
	before := e.checkpoints
	release()
	<-done
	if e.checkpoints != before || !e.dirty {
		t.Fatal("published obsolete image")
	}
	verifyBackgroundRecovery(t, e, cursor, 2)
}

func TestBackgroundCheckpointSyncFailure(t *testing.T) {
	e, cursor, release, done := pausedCheckpoint(t, true)
	release()
	<-done
	if !e.writesDisabled.Load() {
		t.Fatal("writes enabled after failed sync")
	}
	if _, err := e.CommitTxDurable(context.Background(), backgroundPut("two")); err == nil {
		t.Fatal("accepted write")
	}
	verifyBackgroundRecovery(t, e, cursor, 1)
}

func TestBackgroundCheckpointClose(t *testing.T) {
	e, cursor, release, done := pausedCheckpoint(t, false)
	closed := make(chan error, 1)
	go func() { closed <- e.Close() }()
	<-e.ctx.Done()
	release()
	if err := <-closed; err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	default:
		t.Fatal("closed before worker stopped")
	}
	verifyBackgroundRecovery(t, e, cursor, 1)
}

func TestBackgroundCheckpointBackpressure(t *testing.T) {
	e, cursor, release, done := pausedCheckpoint(t, false)
	e.mu.Lock()
	e.dirtyOps = 2 * checkpointThresholdOps
	before := e.checkpoints
	e.mu.Unlock()
	if _, err := e.CommitTxDurable(context.Background(), backgroundPut("two")); err != nil {
		t.Fatal(err)
	}
	if e.checkpoints != before+1 || e.dirty {
		t.Fatal("expected synchronous checkpoint at double threshold")
	}
	release()
	<-done
	if e.checkpoints != before+1 {
		t.Fatal("published obsolete image after synchronous checkpoint")
	}
	verifyBackgroundRecovery(t, e, cursor, 2)
}

// Exercise the serial owned path without StartRepeatCheck. Hold the worker
// between capture and publication while a second synced batch commits.
func TestSerialBulkCheckpointSuffix(t *testing.T) {
	t.Run("append", func(t *testing.T) { verifyBulkSuffix(t, false) })
	t.Run("compact", func(t *testing.T) { verifyBulkSuffix(t, true) })
}

func verifyBulkSuffix(t *testing.T, compact bool) {
	e := coordinationEngine(t, filepath.Join(t.TempDir(), "suffix.db"))
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	captured, resume := make(chan struct{}), make(chan struct{})
	release := sync.OnceFunc(func() { close(resume) })
	defer release()
	e.mu.Lock()
	if compact {
		// Simulate obsolete index chunks so publication must replace the file.
		_, err := e.appendChunkLocked(chunkTypeIndex, make([]byte, 1<<20))
		if err != nil {
			e.mu.Unlock()
			t.Fatal(err)
		}
	}
	original := e.file
	e.dirtyOps = checkpointThresholdOps - 1024
	e.checkpointCapturedFn = sync.OnceFunc(func() { close(captured); <-resume })
	e.mu.Unlock()
	put := func(value string) uint64 {
		ctx := context.Background()
		ops := make([]storage.TxOperation, 1024)
		for i := range ops {
			ops[i] = backgroundPut(value)[0]
			ops[i].ID = fmt.Sprintf("id%04d", i)
		}
		target := uint64(2)
		if value == "second" {
			target = 3
		}
		ops = append(ops, storage.TxOperation{Type: storage.TxOperationGraphEdgeAdd, Collection: "docs", EdgeSrc: 1, EdgeTgt: target})
		ops, err := e.PrepareOwnedTx(ctx, ops)
		if err != nil {
			t.Fatal(err)
		}
		receipt, err := e.CommitOwnedTxDurable(ctx, ops)
		if err != nil {
			t.Fatal(err)
		}
		return receipt.CommitLSN
	}
	first := put("first")
	select {
	case <-captured:
	case <-time.After(5 * time.Second):
		t.Fatal("serial batch did not schedule checkpoint")
	}
	e.mu.RLock()
	done := e.checkpointDone
	e.mu.RUnlock()
	second := put("second")
	release()
	<-done
	header, err := e.readHeader()
	if err != nil {
		t.Fatal(err)
	}
	if (original != e.file) != compact {
		t.Fatal("unexpected checkpoint replacement")
	}
	if header.LastCheckpointLSN != first || !e.dirty || e.dirtyOps != 1025 || e.dirtyBytes == 0 {
		t.Fatalf("checkpoint=%d first=%d second=%d pending=%d bytes=%d", header.LastCheckpointLSN, first, second, e.dirtyOps, e.dirtyBytes)
	}
	verify := func() {
		db := coordinationEngine(t, copyChangeFile(t, e.path))
		verifyGraphSuffix(t, db, first, second)
		for i := range 1024 {
			id := fmt.Sprintf("id%04d", i)
			for lsn, want := range map[uint64]string{first: "first", second: "second"} {
				r, err := db.GetRecordAtLSN("docs", id, lsn)
				if err != nil || r == nil || r.Metadata["v"] != want {
					t.Fatalf("%s at %d: %#v %v", id, lsn, r, err)
				}
			}
		}
	}
	verify()
}

func TestHistoryImageAppendAndPrune(t *testing.T) {
	e := coordinationEngine(t, filepath.Join(t.TempDir(), "history.db"))
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	var commits []uint64
	write := func(i int) {
		r, err := e.CommitTxDurable(ctx, backgroundPut(fmt.Sprint(i)))
		if err != nil {
			t.Fatal(err)
		}
		commits = append(commits, r.CommitLSN)
	}
	for i := range 16 {
		write(i)
	}
	e.mu.Lock()
	e.state.checkpointIdentity = new(byte)
	snap := captureSnapshot(e, true)
	snap.checkpointIdentity = e.state.checkpointIdentity
	pt := e.checkpointPointLocked()
	e.mu.Unlock()
	if err := e.encodeAndPublish(pt, snap); err != nil {
		t.Fatal(err)
	}
	if e.historyImage.spans["docs"]["a"].count != 15 {
		t.Fatal("missing encoded history")
	}
	write(16)
	e.mu.Lock()
	// Model the same generation transition as an eligible owned batch.
	e.bulkGeneration++
	e.checkpointDone = make(chan struct{})
	frozen := captureSnapshot(e, true)
	frozen.checkpointIdentity = e.state.checkpointIdentity
	point := e.checkpointPointLocked()
	e.mu.Unlock()
	defer func() { e.mu.Lock(); close(e.checkpointDone); e.checkpointDone = nil; e.mu.Unlock() }()
	e.historyImage.prepare(frozen, point)
	if frozen.Collections["docs"].encodedHistory["a"].count != 15 {
		t.Fatal("did not reuse immutable prefix")
	}
	if _, err := e.CompactTemporalHistory(commits[10]); err != nil {
		t.Fatal(err)
	}
	if frozen.Collections["docs"].HistoricalVersions["a"][0].Metadata["v"] != "0" {
		t.Fatal("pruning mutated frozen prefix")
	}
	data, err := encodeStateBinary(frozen)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := decodeStateBinary(data)
	if err != nil {
		t.Fatal(err)
	}
	versions := decoded.Collections["docs"].HistoricalVersions["a"]
	if len(versions) != 16 {
		t.Fatalf("got %d historical versions", len(versions))
	}
	for i, v := range versions {
		if v.Metadata["v"] != fmt.Sprint(i) || v.BeginLSN != commits[i] || v.EndLSN != commits[i+1] {
			t.Fatalf("history %d: %#v", i, v)
		}
	}
	next := captureSnapshot(e, true)
	next.checkpointIdentity = e.state.checkpointIdentity
	e.historyImage.prepare(next, e.checkpointPointLocked())
	if len(next.Collections["docs"].encodedHistory) != 0 {
		t.Fatal("reused pruned history")
	}
}

func verifyGraphSuffix(t *testing.T, db *Engine, first, second uint64) {
	t.Helper()
	if len(db.graphImage.owners["docs"]) != 1 || len(db.deferredGraphFrames) != 1 {
		t.Fatalf("expected one checkpoint edge and one suffix frame, got %d and %d", len(db.graphImage.owners["docs"]), len(db.deferredGraphFrames))
	}
	log := new(edgeReplayLog)
	db.SetGraphRecoveryTarget("docs", log)
	if len(log.commits) != 2 || log.commits[0] != first || log.commits[1] != second {
		t.Fatalf("expected both commits in order, got %v", log.commits)
	}
	if log.rows[0].Tgt != 2 || log.rows[1].Tgt != 3 {
		t.Fatalf("wrong targets %v", log.rows)
	}
}
