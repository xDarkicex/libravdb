package singlefile

import (
	"context"
	"errors"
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
