package singlefile

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/memory"
)

func TestCommitTxTemporaryWALArenaFreeFailureRequiresRecovery(t *testing.T) {
	path := filepath.Join(t.TempDir(), "wal-arena-free-failure.db")
	raw, err := New(path, WithWALSync(false))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e := raw.(*Engine)
	t.Cleanup(func() {
		if err := e.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
	largeVector := make([]float32, walWriteArenaSize/4+1)
	if err := e.createCollection("rows", storage.CollectionConfig{Dimension: len(largeVector)}); err != nil {
		t.Fatalf("create collection: %v", err)
	}

	cleanupFailure := errors.New("injected arena free failure")
	e.walArenaFreeFn = func(arena *memory.Arena) error {
		if err := arena.Free(); err != nil {
			return fmt.Errorf("free test arena: %w", err)
		}
		return cleanupFailure
	}
	written := 0
	e.walWriteFn = func(buf []byte) (int, error) {
		n, err := e.file.Write(buf)
		written = n
		return n, err
	}

	err = e.CommitTx(context.Background(), []storage.TxOperation{{
		Type:       storage.TxOperationPut,
		Collection: "rows",
		ID:         "large-record",
		Vector:     largeVector,
	}})
	if !errors.Is(err, cleanupFailure) {
		t.Fatalf("CommitTx() error = %v, want injected cleanup error; WAL bytes written=%d", err, written)
	}
	if !isAmbiguousWriteError(err) {
		t.Fatalf("CommitTx() error = %T, want ambiguous write classification", err)
	}
	if written <= walWriteArenaSize {
		t.Fatalf("WAL bytes written = %d, want more than %d", written, walWriteArenaSize)
	}
	if !e.writesDisabled.Load() {
		t.Fatal("Engine writes remained enabled after post-WAL cleanup failure")
	}
	if err := e.writesAvailable(); !errors.Is(err, errRecoveryRequired) {
		t.Fatalf("writesAvailable() = %v, want recovery required", err)
	}
}

func TestWALTempArenaFreeFailureBeforeWriteRemainsRetryable(t *testing.T) {
	raw, err := New(filepath.Join(t.TempDir(), "wal-arena-prewrite-failure.db"), WithWALSync(false))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	e := raw.(*Engine)
	t.Cleanup(func() {
		if err := e.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})

	writeFailure := errors.New("injected WAL write failure")
	cleanupFailure := errors.New("injected arena free failure")
	e.walWriteFn = func([]byte) (int, error) { return 0, writeFailure }
	e.walArenaFreeFn = func(arena *memory.Arena) error {
		if err := arena.Free(); err != nil {
			return fmt.Errorf("free test arena: %w", err)
		}
		return cleanupFailure
	}
	frame := newFrame(recordTypeTxBegin, 1, 1, 0, encodedPayload{bytes: make([]byte, walWriteArenaSize)})
	e.mu.Lock()
	_, err = e.appendTransactionLocked([]walRecord{frame})
	e.mu.Unlock()
	if !errors.Is(err, writeFailure) || !errors.Is(err, cleanupFailure) {
		t.Fatalf("append error = %v, want both injected errors", err)
	}
	if isAmbiguousWriteError(err) {
		t.Fatalf("append error = %T, want retryable pre-write classification", err)
	}
	if err := e.writesAvailable(); err != nil {
		t.Fatalf("writesAvailable() after zero-byte failure: %v", err)
	}

	e.walWriteFn = nil
	if err := e.createCollection("retry", storage.CollectionConfig{Dimension: 1}); err != nil {
		t.Fatalf("retry after zero-byte failure: %v", err)
	}
}
