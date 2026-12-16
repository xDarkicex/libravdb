package singlefile

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func TestRepeatPutRecovery(t *testing.T) {
	for _, n := range []int{3, 4100} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			e := feedEngine(t)
			if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
				t.Fatal(err)
			}
			ctx := context.Background()
			batch := func(changed bool) []storage.TxOperation {
				ops := make([]storage.TxOperation, n)
				for i := range ops {
					val := strings.Repeat("a", 256)
					if changed && i == 1 {
						val = "different"
					}
					ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "docs", ID: fmt.Sprintf("r%05d", i), Ordinal: uint32(i), Metadata: map[string]any{"nested": []any{map[string]any{"v": val}, nil, true}}}
				}
				prepared, err := e.PrepareOwnedTx(ctx, ops)
				if err != nil {
					t.Fatal(err)
				}
				return prepared
			}
			var written int
			e.walWriteFn = func(b []byte) (int, error) { written = len(b); return e.file.Write(b) }
			first, err := e.CommitOwnedTxDurable(ctx, batch(false))
			if err != nil {
				t.Fatal(err)
			}
			full := written
			if n == 3 {
				e.mu.Lock()
				err = e.checkpointLocked()
				e.mu.Unlock()
				if err != nil {
					t.Fatal(err)
				}
			}
			cursor := feedCheckpoint(t, e)
			second, err := e.CommitOwnedTxDurable(ctx, batch(true))
			if err != nil {
				t.Fatal(err)
			}
			if written >= full/2 {
				t.Fatalf("expected compact WAL, got %d vs %d", written, full)
			}
			live := feedRead(t, e, cursor, n)
			recovered := coordinationEngine(t, copyChangeFile(t, e.path))
			replay := feedRead(t, recovered, cursor, n)
			if len(live.Rows.RecordIDs) != n || !reflect.DeepEqual(live.Rows, replay.Rows) {
				t.Fatal("change feed mismatch")
			}
			path := filepath.Join(t.TempDir(), "versions.db")
			if err := e.Backup(ctx, path); err != nil {
				t.Fatal(err)
			}
			backup := coordinationEngine(t, path)
			if !reflect.DeepEqual(live.Rows, feedRead(t, backup, cursor, n).Rows) {
				t.Fatal("backup feed mismatch")
			}
			for _, db := range []*Engine{e, recovered, backup} {
				for _, i := range []int{0, 1, n - 1} {
					id := fmt.Sprintf("r%05d", i)
					col := db.state.Collections["docs"]
					r := col.Records[id]
					history := col.HistoricalVersions[id]
					if r.Version != 2 || r.UpdatedLSN != second.CommitLSN || len(history) != 1 || history[0].BeginLSN != first.CommitLSN || history[0].EndLSN != second.CommitLSN {
						t.Fatalf("bad version history for %s", id)
					}
					old := history[0].Metadata["nested"].([]any)[0].(map[string]any)["v"]
					current := r.Metadata["nested"].([]any)[0].(map[string]any)["v"]
					if old != strings.Repeat("a", 256) || (i == 1 && current != "different") || (i != 1 && current != old) {
						t.Fatalf("bad values for %s", id)
					}
				}
			}
			fault := errors.New("injected sync failure")
			tail := feedCheckpoint(t, e)
			e.walSyncFn = func(*os.File) error { return fault }
			receipt, err := e.CommitOwnedTxDurable(ctx, batch(true))
			e.walSyncFn = nil
			if !errors.Is(err, fault) || receipt.CommitLSN != 0 || e.state.Collections["docs"].Records["r00000"].Version != 2 || encodeChangePosition(e.changeTail()) != tail {
				t.Fatal("failed sync published repeat")
			}
		})
	}
}

func TestRepeatPutGuards(t *testing.T) {
	e := feedEngine(t)
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	op := storage.TxOperation{Type: storage.TxOperationPut, Collection: "docs", ID: "x", Metadata: map[string]any{"v": float64(0)}}
	ops := []storage.TxOperation{op}
	if _, err := e.CommitTxDurable(context.Background(), ops); err != nil {
		t.Fatal(err)
	}
	op.GraphNodeID = e.state.Collections["docs"].Records["x"].GraphNodeID
	base := e.repeatBase(&op)
	if base == nil {
		t.Fatal("no repeat base")
	}
	var enc util.BinaryEncoder
	writeRepeatPut(&enc, &op, base)
	for i := range enc.Buf {
		if _, err := e.replayPut(enc.Buf[:i]); err == nil {
			t.Fatalf("accepted prefix %d", i)
		}
	}
	for _, i := range []int{len(enc.Buf) - 1, len(enc.Buf) - 9, len(enc.Buf) - 17, len(enc.Buf) - 25} {
		enc.Buf[i] ^= 1
		if _, err := e.replayPut(enc.Buf); err == nil {
			t.Fatalf("accepted wrong identity at %d", i)
		}
		enc.Buf[i] ^= 1
	}
	if _, err := e.replayPut(append(enc.Buf, 0)); err == nil {
		t.Fatal("accepted trailing bytes")
	}
	if sortedPutPrefix([]storage.TxOperation{op, op}) != 0 {
		t.Fatal("duplicate was eligible")
	}
	op.Metadata["v"] = math.Copysign(0, -1)
	if e.repeatBase(&op) != nil {
		t.Fatal("lost signed zero")
	}
	op.Metadata["v"] = int64(0)
	if e.repeatBase(&op) != nil {
		t.Fatal("lost value type")
	}
}

// A peer can commit after PrepareOwnedTx. The repeat decision must use
// the refreshed row, even if the incoming value matched the old base.
func TestRepeatPutRefreshBeforeComparison(t *testing.T) {
	ctx := context.Background()
	e := feedEngine(t)
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	ops := func(value string) []storage.TxOperation {
		return []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "docs", ID: "a", Metadata: map[string]any{"v": value}}}
	}
	if _, err := e.CommitTxDurable(ctx, ops("first")); err != nil {
		t.Fatal(err)
	}
	pending, err := e.PrepareOwnedTx(ctx, ops("first"))
	if err != nil {
		t.Fatal(err)
	}
	peer := coordinationEngine(t, e.path)
	if _, err := peer.CommitTxDurable(ctx, ops("second")); err != nil {
		t.Fatal(err)
	}
	if _, err := e.CommitOwnedTxDurable(ctx, pending); err != nil {
		t.Fatal(err)
	}
	recovered := coordinationEngine(t, copyChangeFile(t, e.path))
	for _, db := range []*Engine{e, recovered} {
		c := db.state.Collections["docs"]
		row := c.Records["a"]
		history := c.HistoricalVersions["a"]
		if row.Version != 3 || row.Metadata["v"] != "first" || len(history) != 2 || history[1].Metadata["v"] != "second" {
			t.Fatalf("stale repeat base: %#v %#v", row, history)
		}
	}
}

func TestRepeatPrefixGuards(t *testing.T) {
	var anchor util.BinaryEncoder
	writeRepeatPut(&anchor, &storage.TxOperation{Collection: "docs", ID: "prefix-a"}, &recordValue{Version: 1, UpdatedLSN: 10})
	frame := func(data []byte) walRecord {
		return walRecord{Header: walFrameHeader{RecordType: recordTypeRecordPut}, Payload: data}
	}
	var delta util.BinaryEncoder
	delta.AppendByte(prefixPutVersion)
	delta.WriteUint32(7)
	delta.AppendByte('b')
	writeRepeatTrailer(&delta, &recordValue{Version: 1, UpdatedLSN: 10})
	pair := []walRecord{frame(anchor.Buf), frame(delta.Buf)}
	if err := expandRepeatPrefixes(pair); err != nil {
		t.Fatal(err)
	}
	row, err := decodeChangeRecord(pair[1])
	if err != nil || row.Collection != "docs" || row.ID != "prefix-b" {
		t.Fatal(row, err)
	}
	for _, frames := range [][]walRecord{
		{frame(delta.Buf)},
		{frame(anchor.Buf), frame(delta.Buf[:5])},
		{frame(anchor.Buf), {}, frame(delta.Buf)},
		{frame(anchor.Buf[:4]), frame(delta.Buf)},
	} {
		if expandRepeatPrefixes(frames) == nil {
			t.Fatal("accepted invalid ID prefix")
		}
	}
	delta.Buf[1] = 100
	if expandRepeatPrefixes([]walRecord{frame(anchor.Buf), frame(delta.Buf)}) == nil {
		t.Fatal("read beyond prior ID")
	}
}

func TestRepeatCheckInvalidatedByPeer(t *testing.T) {
	e := feedEngine(t)
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	ops := make([]storage.TxOperation, 4100)
	for i := range ops {
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "docs", ID: fmt.Sprintf("shared-%05d", i), Ordinal: uint32(i), Metadata: map[string]any{"v": "initial"}}
	}
	if _, err := e.CommitTxDurable(ctx, ops); err != nil {
		t.Fatal(err)
	}
	pending, err := e.PrepareOwnedTx(ctx, ops)
	if err != nil {
		t.Fatal(err)
	}
	check := e.StartRepeatCheck(pending)
	check.Wait()
	if len(check.refs) != len(ops) || check.refs[200] == nil {
		t.Fatal("no repeat candidate")
	}
	peer := coordinationEngine(t, e.path)
	change := pending[200]
	change.Metadata = map[string]any{"v": "peer"}
	if _, err := peer.CommitTxDurable(ctx, []storage.TxOperation{change}); err != nil {
		t.Fatal(err)
	}
	if _, err := check.Commit(ctx, pending); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, copyChangeFile(t, e.path))
	for _, db := range []*Engine{e, reopened} {
		col := db.state.Collections["docs"]
		if r := col.Records[change.ID]; r.Version != 3 || r.Metadata["v"] != "initial" {
			t.Fatalf("stale comparison %#v", r)
		}
		if h := col.HistoricalVersions[change.ID]; len(h) != 2 || h[1].Metadata["v"] != "peer" {
			t.Fatalf("lost intervening version %#v", h)
		}
	}
}

func TestRepeatHistoryGrowthAndPruning(t *testing.T) {
	c := new(persistedCollection)
	const rows = 600
	for pass := range 12 {
		for i := range rows {
			id := fmt.Sprint(i)
			c.archive(id, recordVersion{BeginLSN: uint64(pass + 1), EndLSN: uint64(pass + 2), Ordinal: uint32(i)})
		}
	}
	e := &Engine{state: &persistedState{Collections: map[string]*persistedCollection{"rows": c}}}
	for i := range rows {
		h := c.HistoricalVersions[fmt.Sprint(i)]
		if len(h) != 12 {
			t.Fatal("lost version")
		}
		for j, v := range h {
			if v.Ordinal != uint32(i) || v.BeginLSN != uint64(j+1) {
				t.Fatalf("row %d version %d corrupt", i, j)
			}
		}
	}
	if _, err := e.CompactTemporalHistory(8); err != nil {
		t.Fatal(err)
	}
	for i := range rows {
		h := c.HistoricalVersions[fmt.Sprint(i)]
		if len(h) != 5 || h[0].BeginLSN != 8 || h[4].EndLSN != 13 {
			t.Fatalf("bad retained history %d", i)
		}
	}
}
