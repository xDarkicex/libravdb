package libravdb

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"testing"
)

func openBTreeTestDB(t *testing.T) (*Database, *Collection) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(testDBPath(t)))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	if _, err := db.Query(ctx, "CREATE TABLE btree_tx_items (id TEXT PRIMARY KEY, seq INTEGER)"); err != nil {
		t.Fatalf("create btree table: %v", err)
	}
	col, err := db.GetCollection("btree_tx_items")
	if err != nil {
		t.Fatalf("get btree collection: %v", err)
	}
	return db, col
}

func queryBTreeIDs(t *testing.T, db *Database, order string) []string {
	t.Helper()
	res, err := db.Query(context.Background(), fmt.Sprintf("SELECT id FROM btree_tx_items ORDER BY id %s", order))
	if err != nil {
		t.Fatalf("SELECT ORDER BY id %s: %v", order, err)
	}
	ids := make([]string, len(res.Results))
	for i, r := range res.Results {
		ids[i] = r.ID
	}
	return ids
}

func assertPointLookup(t *testing.T, db *Database, id string, wantPresent bool) *SearchResult {
	t.Helper()
	res, err := db.Query(context.Background(), fmt.Sprintf("SELECT id, seq FROM btree_tx_items WHERE id = '%s'", id))
	if err != nil {
		t.Fatalf("point lookup %s: %v", id, err)
	}
	if !wantPresent {
		if len(res.Results) != 0 {
			t.Fatalf("point lookup %s returned %d rows, want 0", id, len(res.Results))
		}
		return nil
	}
	if len(res.Results) != 1 {
		t.Fatalf("point lookup %s returned %d rows, want 1", id, len(res.Results))
	}
	return res.Results[0]
}

func TestBTreeTransactionPublishesDeltaWithoutRebuild(t *testing.T) {
	ctx := context.Background()
	db, col := openBTreeTestDB(t)

	for i := 0; i < 60; i++ {
		id := fmt.Sprintf("item-%03d", i)
		if err := col.Insert(ctx, id, nil, map[string]interface{}{"seq": i}); err != nil {
			t.Fatalf("seed %s: %v", id, err)
		}
	}

	beforeIdx := col.index
	err := db.WithTx(ctx, func(tx Tx) error {
		if err := tx.Delete(ctx, "btree_tx_items", "item-005"); err != nil {
			return err
		}
		if err := tx.Update(ctx, "btree_tx_items", "item-030", nil, map[string]interface{}{"seq": 300}); err != nil {
			return err
		}
		return tx.Insert(ctx, "btree_tx_items", "item-999", nil, map[string]interface{}{"seq": 999})
	})
	if err != nil {
		t.Fatalf("WithTx: %v", err)
	}
	if col.index != beforeIdx {
		t.Fatal("BTree transaction rebuilt the index instead of publishing a delta")
	}

	assertSortedBTreeBounds(t, db, 60, "item-000", "item-999")
	got := assertPointLookup(t, db, "item-030", true)
	if fmt.Sprint(got.Metadata["seq"]) != "300" {
		t.Fatalf("item-030 seq = %#v, want 300", got.Metadata["seq"])
	}
	assertPointLookup(t, db, "item-005", false)
}

func TestBTreeTransactionRebuildPreservesWidePrimaryKey(t *testing.T) {
	ctx := context.Background()
	db, col := openBTreeTestDB(t)
	for _, id := range []string{"a-keep", "b-update", "c-delete"} {
		if err := col.Insert(ctx, id, nil, map[string]any{"seq": 1}); err != nil {
			t.Fatalf("seed %s: %v", id, err)
		}
	}
	wide := strings.Repeat("y", 2048)
	widest := strings.Repeat("z", 2048)
	if err := db.WithTx(ctx, func(tx Tx) error {
		if err := tx.Update(ctx, "btree_tx_items", "b-update", nil, map[string]any{"seq": 2}); err != nil {
			return err
		}
		if err := tx.Delete(ctx, "btree_tx_items", "c-delete"); err != nil {
			return err
		}
		if err := tx.Insert(ctx, "btree_tx_items", wide, nil, map[string]any{"seq": 3}); err != nil {
			return err
		}
		return tx.Insert(ctx, "btree_tx_items", widest, nil, map[string]any{"seq": 4})
	}); err != nil {
		t.Fatalf("commit mixed transaction with supported wide primary key: %v", err)
	}
	assertSortedBTreeBounds(t, db, 4, "a-keep", widest)
	assertPointLookup(t, db, widest, true)
	assertPointLookup(t, db, "c-delete", false)
	row := assertPointLookup(t, db, "b-update", true)
	if fmt.Sprint(row.Metadata["seq"]) != "2" {
		t.Fatalf("b-update seq = %v, want 2", row.Metadata["seq"])
	}
	row = assertPointLookup(t, db, wide, true)
	if fmt.Sprint(row.Metadata["seq"]) != "3" {
		t.Fatalf("wide primary key seq = %v, want 3", row.Metadata["seq"])
	}
}

func assertSortedBTreeBounds(t *testing.T, db *Database, wantCount int, wantFirst, wantLast string) {
	t.Helper()
	asc := queryBTreeIDs(t, db, "ASC")
	desc := queryBTreeIDs(t, db, "DESC")
	if len(asc) != wantCount || len(desc) != wantCount {
		t.Fatalf("row counts asc=%d desc=%d, want %d", len(asc), len(desc), wantCount)
	}
	if !sort.StringsAreSorted(asc) {
		t.Fatal("ASC results are not sorted")
	}
	if asc[0] != wantFirst || asc[len(asc)-1] != wantLast {
		t.Fatalf("unexpected ASC bounds (%s..%s), want (%s..%s)", asc[0], asc[len(asc)-1], wantFirst, wantLast)
	}
	if desc[0] != wantLast || desc[len(desc)-1] != wantFirst {
		t.Fatalf("unexpected DESC bounds (%s..%s), want (%s..%s)", desc[0], desc[len(desc)-1], wantLast, wantFirst)
	}
}

func TestBTreeTransactionStateLoadsOnlyTouchedRecordsAndLargeBatch(t *testing.T) {
	ctx := context.Background()
	db, col := openBTreeTestDB(t)
	seedLargeBTreeBatch(t, db, 550)

	probe := &txStorageProbe{Collection: col.storage}
	col.storage = probe
	defer func() { col.storage = probe.Collection }()

	ops := []txMutation{
		{kind: txMutationUpdate, collection: "btree_tx_items", id: "ws_test|tok:seed_002|042", metadata: map[string]interface{}{"seq": 9999}},
		{kind: txMutationDelete, collection: "btree_tx_items", id: "ws_test|tok:seed_000|001"},
		{kind: txMutationInsert, collection: "btree_tx_items", id: "ws_test|tok:new_000|999", metadata: map[string]interface{}{"seq": 999}},
	}
	collections, names, err := db.txCollections(ops)
	if err != nil {
		t.Fatalf("txCollections: %v", err)
	}
	state, err := buildTransactionState(ctx, collections, names, ops)
	if err != nil {
		t.Fatalf("buildTransactionState: %v", err)
	}
	defer state.close()

	if state.collections["btree_tx_items"].flat == nil {
		t.Fatal("BTree collection fell back to full-collection transaction staging")
	}
	if err := state.apply(ctx, ops); err != nil {
		t.Fatalf("state.apply: %v", err)
	}
	if probe.iterates != 0 || probe.gets != 3 {
		t.Fatalf("BTree tx storage calls: iterates=%d gets=%d, want 0 iterates and 3 gets", probe.iterates, probe.gets)
	}
}

func seedLargeBTreeBatch(t *testing.T, db *Database, count int) {
	t.Helper()
	err := db.WithTx(context.Background(), func(tx Tx) error {
		for i := 0; i < count; i++ {
			id := fmt.Sprintf("ws_test|tok:seed_%03d|%03d", i/19, i)
			if err := tx.Insert(context.Background(), "btree_tx_items", id, nil, map[string]interface{}{"seq": i}); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("commit %d-row batch: %v", count, err)
	}
}

func TestBTreeTransactionRollbackAndConflictAtomicity(t *testing.T) {
	ctx := context.Background()
	db, col := openBTreeTestDB(t)

	for i := 0; i < 40; i++ {
		if err := col.Insert(ctx, fmt.Sprintf("k-%03d", i), nil, map[string]interface{}{"seq": i}); err != nil {
			t.Fatalf("seed k-%03d: %v", i, err)
		}
	}
	beforeIDs := queryBTreeIDs(t, db, "ASC")
	beforeIdx := col.index

	runRollbackCheck(t, db, col, beforeIdx, len(beforeIDs))
	runConflictCheck(t, db, len(beforeIDs))
}

func runRollbackCheck(t *testing.T, db *Database, col *Collection, beforeIdx interface{}, wantCount int) {
	t.Helper()
	ctx := context.Background()
	tx, err := db.BeginTx(ctx)
	if err != nil {
		t.Fatalf("begin rollback tx: %v", err)
	}
	if err := tx.Insert(ctx, "btree_tx_items", "k-999", nil, map[string]interface{}{"seq": 999}); err != nil {
		t.Fatalf("stage insert: %v", err)
	}
	if err := tx.Delete(ctx, "btree_tx_items", "k-010"); err != nil {
		t.Fatalf("stage delete: %v", err)
	}
	if err := tx.Rollback(ctx); err != nil {
		t.Fatalf("rollback: %v", err)
	}
	if col.index != beforeIdx || len(queryBTreeIDs(t, db, "ASC")) != wantCount {
		t.Fatal("rollback mutated B-tree state")
	}
}

func runConflictCheck(t *testing.T, db *Database, wantCount int) {
	t.Helper()
	ctx := context.Background()
	tx, err := db.BeginTx(ctx)
	if err != nil {
		t.Fatalf("begin conflict tx: %v", err)
	}
	if err := tx.Insert(ctx, "btree_tx_items", "k-888", nil, map[string]interface{}{"seq": 888}); err != nil {
		t.Fatalf("stage insert: %v", err)
	}
	if err := tx.UpdateIfVersion(ctx, "btree_tx_items", "k-005", nil, map[string]interface{}{"seq": 555}, 9999); err != nil {
		t.Fatalf("stage cas update: %v", err)
	}
	if err := tx.Commit(ctx); err == nil {
		t.Fatal("expected CAS conflict error, got nil")
	}
	if got := len(queryBTreeIDs(t, db, "ASC")); got != wantCount {
		t.Fatalf("BTree row count after failed commit = %d, want %d", got, wantCount)
	}
	assertPointLookup(t, db, "k-888", false)
}

func TestBTreeEpochMVCCCheckpointReopenAndMetadataIsolation(t *testing.T) {
	ctx := context.Background()
	dbPath := testDBPath(t)
	writeAndCheckpointBTreeEpochs(t, dbPath)

	reopened, err := Open(WithStoragePath(dbPath))
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer reopened.Close()

	assertReopenedDocs(t, reopened)
	if _, err := reopened.Query(ctx, "DELETE FROM docs WHERE id = 'doc-001'"); err != nil {
		t.Fatalf("delete after reopen: %v", err)
	}
	afterDel, err := reopened.Query(ctx, "SELECT id FROM docs ORDER BY id ASC")
	if err != nil {
		t.Fatalf("select after delete: %v", err)
	}
	if len(afterDel.Results) != 1 || afterDel.Results[0].ID != "doc-002" {
		t.Fatalf("unexpected rows after post-reopen delete: %+v", afterDel.Results)
	}
}

func assertReopenedDocs(t *testing.T, reopened *Database) {
	t.Helper()
	res, err := reopened.Query(context.Background(), "SELECT id, body FROM docs ORDER BY id ASC")
	if err != nil {
		t.Fatalf("select after reopen: %v", err)
	}
	if len(res.Results) != 2 || res.Results[0].Metadata["body"] != "v2" || res.Results[1].ID != "doc-002" {
		t.Fatalf("unexpected reopened rows: %+v", res.Results)
	}
}

func writeAndCheckpointBTreeEpochs(t *testing.T, dbPath string) uint64 {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(dbPath))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	if _, err := db.Query(ctx, "CREATE TABLE docs (id TEXT PRIMARY KEY, body TEXT)"); err != nil {
		t.Fatalf("create table: %v", err)
	}

	callerMeta := map[string]interface{}{"body": "v1"}
	receipt1, err := db.WithTxReceipt(ctx, func(tx ReceiptTx) error {
		return tx.Insert(ctx, "docs", "doc-001", nil, callerMeta)
	})
	if err != nil {
		t.Fatalf("commit tx 1: %v", err)
	}
	callerMeta["body"] = "mutated-by-caller"

	commitSecondEpoch(t, db)
	assertHistoricalDocV1(t, db, receipt1.CommitLSN)

	if compactor, ok := db.storage.(interface{ Compact() error }); ok {
		if err := compactor.Compact(); err != nil {
			t.Fatalf("Compact: %v", err)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	return receipt1.CommitLSN
}

func commitSecondEpoch(t *testing.T, db *Database) {
	t.Helper()
	ctx := context.Background()
	epoch2, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatalf("begin epoch 2: %v", err)
	}
	if err := epoch2.Update(ctx, "docs", "doc-001", nil, map[string]interface{}{"body": "v2"}); err != nil {
		t.Fatalf("update epoch 2: %v", err)
	}
	if err := epoch2.Insert(ctx, "docs", "doc-002", nil, map[string]interface{}{"body": "second"}); err != nil {
		t.Fatalf("insert doc-002: %v", err)
	}
	if err := epoch2.Commit(ctx); err != nil {
		t.Fatalf("commit epoch 2: %v", err)
	}
}

func assertHistoricalDocV1(t *testing.T, db *Database, lsn uint64) {
	t.Helper()
	asOf, err := db.Query(context.Background(), fmt.Sprintf("SELECT id, body FROM docs AS OF LSN %d ORDER BY id ASC", lsn))
	if err != nil {
		t.Fatalf("AS OF LSN %d: %v", lsn, err)
	}
	if len(asOf.Results) != 1 || asOf.Results[0].ID != "doc-001" || asOf.Results[0].Metadata["body"] != "v1" {
		t.Fatalf("AS OF LSN %d got %+v, want single doc-001 with body=v1", lsn, asOf.Results)
	}
}
