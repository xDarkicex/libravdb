//go:build darwin || linux

package libravdb

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math/rand"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/index/btree"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func pagedDocuments(t *testing.T, vacuum bool) (*Database, *Collection) {
	t.Helper()
	db, c := indexedDocuments(t)
	path := db.config.StoragePath
	rows := make([]VectorEntry, 4096)
	for i := range rows {
		rows[i] = VectorEntry{ID: fmt.Sprintf("row-%05d", i), Metadata: map[string]any{"document_id": "extra", "kind": "data", "n": i, "x": 1, "y": 2}}
	}
	if err := c.InsertBatch(context.Background(), rows); err != nil {
		t.Fatal(err)
	}
	if vacuum {
		if err := db.Vacuum(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, c = openIndexedDocuments(t, path)
	if _, ok := c.currentIndex().(*pagedPrimary); !ok {
		t.Fatalf("expected paged primary, got %T", c.currentIndex())
	}
	return db, c
}

func TestPagedWritableRecovery(t *testing.T) {
	for _, vacuum := range []bool{false, true} {
		t.Run(fmt.Sprint(vacuum), func(t *testing.T) {
			db, c := pagedDocuments(t, vacuum)
			checkWarmDocumentIndex(t, db, c)
			ctx := context.Background()
			if r, err := c.Get(ctx, "row-01000"); err != nil || r.Metadata["kind"] != "data" {
				t.Fatalf("%v %v", r, err)
			}
			if c.currentIndex().(*pagedPrimary).ready.Load() {
				t.Fatal("point lookup loaded entire tree")
			}
			documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
			checkMovedDocument(t, db)
			documentQuery(t, db, "INSERT INTO entities (id,document_id,kind) VALUES ('z','new','note')")
			documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ('z','DOC_LINK','c')")
			if err := db.Close(); err != nil {
				t.Fatal(err)
			}
			final, live := openIndexedDocuments(t, db.config.StoragePath)
			checkMovedDocument(t, final)
			if r := documentQuery(t, final, documentJoin+"a.document_id = 'new'"); r.Total != 1 || r.Results[0].ID != "z|c" {
				t.Fatalf("wrong new edge: %v", r)
			}
			if _, err := live.Get(ctx, "row-01000"); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestPagedConcurrentReads(t *testing.T) {
	db, c := pagedDocuments(t, true)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			ctx := context.Background()
			for i := range 50 {
				id := fmt.Sprintf("row-%05d", i)
				if _, err := c.Get(ctx, id); err != nil {
					t.Error(err)
					return
				}
				node, err := db.GetNodeID(ctx, "entities", id)
				if err != nil {
					t.Error(err)
					return
				}
				if _, got, err := db.ResolveNodeID(ctx, node); err != nil || got != id {
					t.Errorf("resolve %d: %q %v", node, got, err)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestPagedWALSuffix(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	path := t.TempDir() + "/wal.libravdb"
	copyFile(t, db.config.StoragePath, path)
	restored, c := openIndexedDocuments(t, path)
	checkMovedDocument(t, restored)
	if p, ok := c.currentIndex().(*pagedPrimary); !ok || p.ready.Load() || c.MetadataLookupStats().IndexRebuilds != 0 {
		t.Fatal("small WAL suffix forced full recovery")
	}
}

func TestPagedPayloadChecksumOnFirstAccess(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	// Compaction puts the snapshot after the four fixed pages. The first
	// four records are inline, so the first payload belongs to row-00000.
	file, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	var b [1]byte
	const off = 4*4096 + 16 + 9 + 12
	if _, err = file.ReadAt(b[:], off); err != nil {
		t.Fatal(err)
	}
	b[0] ^= 1
	if _, err = file.WriteAt(b[:], off); err != nil {
		t.Fatal(err)
	}
	if err = file.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, c := openIndexedDocuments(t, path)
	ctx := context.Background()
	// A point traversal must not touch the unrelated damaged payload. A seed
	// scan covering it must verify the page even when the predicate rejects it.
	if r := documentQuery(t, reopened, "MATCH (x:entities)-[:DOC_LINK]->(y:entities) WHERE x.id = 'a' AND y.kind = 'note' RETURN y.id AS id"); r.Total != 1 {
		t.Fatalf("anchor result %+v", r)
	}
	if _, err := reopened.Query(ctx, "MATCH (x:entities)-[:DOC_LINK]->(y:entities) WHERE x.kind = 'missing' RETURN y.id AS id"); !errors.Is(err, singlefile.ErrPageCorrupt) {
		t.Fatalf("seed scan skipped corrupt page: %v", err)
	}
	if _, err := c.Get(ctx, "row-04000"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Get(ctx, "row-00000"); !errors.Is(err, singlefile.ErrPageCorrupt) {
		t.Fatalf("corrupt page reported as %v", err)
	}
	if err := c.Insert(ctx, "bad", nil, nil); err == nil {
		t.Fatal("write admitted on corrupt snapshot")
	}
}

func TestPagedOneShotChanges(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	base, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	original, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, sql := range []string{
		"INSERT INTO entities (id,document_id,kind) VALUES ('new','page1','note')",
		"INSERT INTO GRAPH_EDGES VALUES ('new','DOC_LINK','a')",
		"UPDATE entities SET document_id = 'other' WHERE id = 'a'",
		"DELETE FROM entities WHERE id='c'",
	} {
		documentQuery(t, db, sql)
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		file, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if file.Size() <= base.Size() || file.Size()-base.Size() > 65536 {
			t.Fatalf("unexpected WAL growth %d", file.Size()-base.Size())
		}
		var col *Collection
		db, col = openIndexedDocuments(t, path)
		if p, ok := col.currentIndex().(*pagedPrimary); !ok || p.ready.Load() {
			t.Fatal("expected sparse recovery")
		}
	}
	verify := func() {
		t.Helper()
		for page, want := range map[string]string{"page1": "new|a", "other": "a|b"} {
			rows := documentQuery(t, db, documentJoin+"a.document_id='"+page+"'")
			if rows.Total != 1 || rows.Results[0].ID != want {
				t.Fatalf("%s wanted %s got %v", page, want, rows.Results)
			}
		}
		if got := documentQuery(t, db, "SELECT id FROM entities WHERE id='c'"); got.Total != 0 {
			t.Fatal("deleted key visible")
		}
	}
	verify()
	if old, err := db.storage.(*singlefile.Engine).GetRecordAtLSN("entities", "a", original); err != nil || old == nil || old.Metadata["document_id"] != "page1" {
		t.Fatalf("historical row %v %v", old, err)
	}
	verify()
	if err := db.Vacuum(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, _ = openIndexedDocuments(t, path)
	verify()
}

func TestPagedPartialTail(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	path := t.TempDir() + "/partial.libravdb"
	copyFile(t, db.config.StoragePath, path)
	file, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, file.Size()-1); err != nil {
		t.Fatal(err)
	}
	restored, c := openIndexedDocuments(t, path)
	if _, ok := c.currentIndex().(*pagedPrimary); ok {
		t.Fatal("truncated transaction used sparse recovery")
	}
	checkWarmDocumentIndex(t, restored, c)
}

func TestPagedPeerVacuum(t *testing.T) {
	first, _ := pagedDocuments(t, true)
	second, _ := openIndexedDocuments(t, first.config.StoragePath)
	documentQuery(t, first, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	if err := first.Vacuum(context.Background()); err != nil {
		t.Fatal(err)
	}
	documentQuery(t, second, "INSERT INTO entities (id,document_id,kind) VALUES ('fresh','page5','note')")
	checkMovedDocument(t, second)
	if err := second.Close(); err != nil {
		t.Fatal(err)
	}
	restored, col := openIndexedDocuments(t, first.config.StoragePath)
	checkMovedDocument(t, restored)
	if _, err := col.Get(context.Background(), "fresh"); err != nil {
		t.Fatal(err)
	}
}

func TestPagedRetainLargeWrite(t *testing.T) {
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	text := strings.Repeat("a", 220<<10)
	if err := c.Insert(ctx, "large", nil, map[string]any{"kind": text, "a": text, "b": text, "c": text, "d": text, "document_id": "large-page"}); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	_, restored := openIndexedDocuments(t, path)
	row, err := restored.Get(ctx, "large")
	if err != nil || row.Metadata["kind"] != text {
		t.Fatalf("missing large put, err=%v type=%T length=%d", err, row.Metadata["kind"], len(fmt.Sprint(row.Metadata["kind"])))
	}
	p, ok := restored.currentIndex().(*pagedPrimary)
	if !ok || p.ready.Load() || p.delta == nil {
		t.Fatal("expected sparse replay of large WAL")
	}
	if err := p.ensure(); err != nil {
		t.Fatal(err)
	}
	if p.Size() != 4101 {
		t.Fatalf("checkpoint tree contains %d entries", p.Size())
	}
}

func TestPagedIncrementalRuns(t *testing.T) {
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	old, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	reopen := func() {
		t.Helper()
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		db, c = openIndexedDocuments(t, path)
		if p, ok := c.currentIndex().(*pagedPrimary); !ok || p.ready.Load() {
			t.Fatal("full primary restore")
		}
	}
	documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ('row-00001','DOC_LINK','a')")
	documentQuery(t, db, "DELETE FROM entities WHERE id='c'")
	var offset int64
	for round := range 3 {
		rows := make([]VectorEntry, 1100)
		for i := range rows {
			rows[i] = VectorEntry{ID: fmt.Sprintf("run-%d-%d", round, i), Metadata: map[string]any{"document_id": "run", "kind": strings.Repeat("x", 1024)}}
		}
		if err := c.InsertBatch(ctx, rows); err != nil {
			t.Fatal(err)
		}
		reopen()
		st, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		offset = st.Size()
		documentQuery(t, db, fmt.Sprintf("UPDATE entities SET document_id='page%d' WHERE id='a'", round))
		reopen()
		if n := db.storage.(*singlefile.Engine).RecoveryStats().ReplayedTransactions; n != 1 {
			t.Fatalf("replayed %d transactions", n)
		}
		if got := c.currentIndex().Size(); got != 4099+1100*(round+1) {
			t.Fatalf("size %d", got)
		}
	}
	verify := func() {
		t.Helper()
		for round := range 3 {
			row, err := c.Get(ctx, fmt.Sprintf("run-%d-88", round))
			if err != nil || row.Metadata["kind"] != strings.Repeat("x", 1024) {
				t.Fatalf("run %d: %v", round, err)
			}
		}
		if got := documentQuery(t, db, "SELECT id FROM entities WHERE id='c'"); got.Total != 0 {
			t.Fatal("resurrected row")
		}
		if got := documentQuery(t, db, documentJoin+"a.id='row-00001'"); got.Total != 1 {
			t.Fatalf("edge lost %v", got)
		}
	}
	verify()
	if row, err := db.storage.(*singlefile.Engine).GetRecordAtLSN("entities", "a", old); err != nil || row == nil || row.Metadata["document_id"] != "page1" {
		t.Fatalf("history %v %v", row, err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	var b [1]byte
	if _, err = f.ReadAt(b[:], offset+16); err != nil {
		t.Fatal(err)
	}
	b[0] ^= 1
	if _, err = f.WriteAt(b[:], offset+16); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	db, c = openIndexedDocuments(t, path)
	verify()
}

func TestPagedSmallTransactionRun(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	for i := range 512 {
		documentQuery(t, db, fmt.Sprintf("UPDATE entities SET document_id='v%d' WHERE id='a'", i))
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, _ = openIndexedDocuments(t, path)
	if n := db.storage.(*singlefile.Engine).RecoveryStats().ReplayedTransactions; n != 512 {
		t.Fatalf("before run: %d", n)
	}
	documentQuery(t, db, "DELETE FROM entities WHERE id='b'")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, c := openIndexedDocuments(t, path)
	if n := db.storage.(*singlefile.Engine).RecoveryStats().ReplayedTransactions; n != 1 {
		t.Fatalf("after run: %d", n)
	}
	row, err := c.Get(context.Background(), "a")
	if err != nil || row.Metadata["document_id"] != "v511" {
		t.Fatalf("latest update %v %v", row, err)
	}
}

func TestPagedPrimaryPublication(t *testing.T) {
	_, c := pagedDocuments(t, true)
	p := c.currentIndex().(*pagedPrimary)
	ctx := context.Background()
	prepare := func(id string) index.PreparedMutation {
		t.Helper()
		m, err := p.PrepareMutations(ctx, []*index.VectorEntry{{ID: id}, {ID: id}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	for i := range 3 {
		n := p.Size()
		a, b := prepare(fmt.Sprintf("new-%d", i)), prepare("stale")
		if p.Size() != n {
			t.Fatal("prepared entries visible")
		}
		if err := a.Commit(); err != nil {
			t.Fatal(err)
		}
		if err := b.Commit(); !errors.Is(err, btree.ErrGenerationChanged) {
			t.Fatalf("stale commit %v", err)
		}
		if err := b.Abort(); err != nil {
			t.Fatal(err)
		}
		if p.Size() != n+1 {
			t.Fatal("incorrect size")
		}
		if _, _, _, err := p.Get(ctx, "stale"); err == nil {
			t.Fatal("stale entry visible")
		}
	}
}

func TestPagedDirectoryIndexPromotion(t *testing.T) {
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	rows := make([]VectorEntry, 1100)
	for i := range rows {
		rows[i] = VectorEntry{ID: fmt.Sprintf("bulk-%d", i), Metadata: map[string]any{"kind": strings.Repeat("y", 1024), "document_id": "elsewhere"}}
	}
	if err := c.InsertBatch(ctx, rows); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, _ = openIndexedDocuments(t, path)
	documentQuery(t, db, "DELETE FROM entities WHERE id='bulk-1'")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, c = openIndexedDocuments(t, path)
	p := c.currentIndex().(*pagedPrimary)
	if p.pages.VisitChanges == nil || p.ready.Load() {
		t.Fatal("expected paged checkpoint changes")
	}
	checkMovedDocument(t, db)
	node, err := db.GetNodeID(ctx, "entities", "bulk-5")
	if err != nil {
		t.Fatal(err)
	}
	if _, id, err := db.ResolveNodeID(ctx, node); err != nil || id != "bulk-5" {
		t.Fatalf("reverse %q %v", id, err)
	}
	if err := p.ensure(); err != nil {
		t.Fatal(err)
	}
	if p.Size() != 5199 {
		t.Fatalf("promoted tree has %d entries", p.Size())
	}
	if _, _, _, err := p.Get(ctx, "bulk-1"); err == nil {
		t.Fatal("deleted key in tree")
	}
	if _, _, _, err := p.Get(ctx, "bulk-5"); err != nil {
		t.Fatal(err)
	}
}

func TestPagedPackedHistory(t *testing.T) {
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	var lsns []uint64
	for i := range 8 {
		text := strings.Repeat(string(rune('a'+i)), 220<<10)
		if err := c.Update(ctx, "a", nil, map[string]any{"kind": text, "a": text, "b": text, "c": text, "d": text, "document_id": "page1"}); err != nil {
			t.Fatal(err)
		}
		lsn, err := db.LatestCommitLSN(ctx)
		if err != nil {
			t.Fatal(err)
		}
		lsns = append(lsns, lsn)
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		db, c = openIndexedDocuments(t, path)
	}
	// Publish the eighth interval, then exercise both the hint and a full
	// WAL fallback from an independent copy.
	documentQuery(t, db, "UPDATE entities SET document_id='other' WHERE id='b'")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	lost := t.TempDir() + "/no-hint.libravdb"
	copyFile(t, path, lost)
	f, err := os.OpenFile(lost, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.WriteAt(make([]byte, 40), 512); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	for _, src := range []string{path, lost} {
		d, _ := openIndexedDocuments(t, src)
		for i, lsn := range lsns {
			row, err := d.storage.(*singlefile.Engine).GetRecordAtLSN("entities", "a", lsn)
			if err != nil || row == nil || row.Metadata["kind"] != strings.Repeat(string(rune('a'+i)), 220<<10) {
				t.Fatalf("version %d at %d: %v", i, lsn, err)
			}
		}
	}
}

func TestPagedAutomaticReclamation(t *testing.T) {
	if testing.Short() {
		t.Skip("writes a full WAL interval")
	}
	db, c := pagedDocuments(t, true)
	ctx := context.Background()
	path := db.config.StoragePath
	db.config.Temporal.RetainDuration = time.Nanosecond
	old, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	documentQuery(t, db, "INSERT INTO entities (id,document_id,kind) VALUES ('gone','new','note')")
	node, err := db.GetNodeID(ctx, "entities", "gone")
	if err != nil {
		t.Fatal(err)
	}
	documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ('gone','DOC_LINK','c')")
	documentQuery(t, db, "DELETE FROM entities WHERE id='gone'")
	text := strings.Repeat("a", 220<<10)
	for i := range 61 {
		if err := c.Update(ctx, "a", nil, map[string]any{"kind": fmt.Sprint(i), "a": text, "b": text, "c": text, "d": text, "e": text, "document_id": "page1"}); err != nil {
			t.Fatal(err)
		}
	}
	before, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = db.Close(); err != nil {
		t.Fatal(err)
	}
	after, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if os.SameFile(before, after) || before.Size()-after.Size() < 60<<20 {
		t.Fatalf("no reclamation %d -> %d", before.Size(), after.Size())
	}
	db, c = openIndexedDocuments(t, path)
	if _, ok := c.currentIndex().(*pagedPrimary); !ok {
		t.Fatalf("lost paging: %T", c.currentIndex())
	}
	if _, _, err = db.ResolveNodeID(ctx, node); !errors.Is(err, storage.ErrTombstonedGraphNodeID) {
		t.Fatalf("lost tombstone: %v", err)
	}
	if r, err := c.Get(ctx, "a"); err != nil || r.Metadata["kind"] != "60" {
		t.Fatalf("lost current row: %v", err)
	}
	documentQuery(t, db, "INSERT INTO entities (id,document_id,kind) VALUES ('gone','new','note')")
	if r := documentQuery(t, db, documentJoin+"a.document_id = 'new'"); r.Total != 0 {
		t.Fatal("resurrected expired edge")
	}
	if _, err = db.SnapshotAtLSN(ctx, old); !errors.Is(err, ErrRetentionExpired) {
		t.Fatalf("retention floor: %v", err)
	}
}

func TestPagedRetainedGraphSuffix(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	documentQuery(t, db, "INSERT INTO entities (id,document_id,kind) VALUES ('retired','new','note')")
	documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ('retired','DOC_LINK','c')")
	documentQuery(t, db, "DELETE FROM entities WHERE id='retired'")
	documentQuery(t, db, "INSERT INTO entities (id,document_id,kind) VALUES ('live','new','note')")
	documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ('live','DOC_LINK','c')")
	if err := db.storage.(*singlefile.Engine).Compact(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, c := openIndexedDocuments(t, path)
	if _, ok := c.currentIndex().(*pagedPrimary); !ok {
		t.Fatalf("full recovery: %T", c.currentIndex())
	}
	if r := documentQuery(t, db, documentJoin+"a.document_id = 'new'"); r.Total != 1 || r.Results[0].ID != "live|c" {
		t.Fatal("wrong active edges")
	}
	if _, err := c.Get(ctx, "retired"); err == nil {
		t.Fatal("deleted row visible")
	}
}

func TestPagedReclaimRejectsShortReplay(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	before, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	documentQuery(t, db, "UPDATE entities SET document_id='other' WHERE id='a'")
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.WriteAt([]byte{0, 0, 0, 0}, before.Size()); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	if err = db.storage.(*singlefile.Engine).Compact(); !errors.Is(err, singlefile.ErrPageCorrupt) {
		t.Fatalf("accepted incomplete replay: %v", err)
	}
	after, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(before, after) {
		t.Fatal("published incomplete checkpoint")
	}
}

func TestPagedSealedBaseRecovery(t *testing.T) {
	if testing.Short() {
		t.Skip("crosses the incremental checkpoint threshold")
	}
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	b := make([]byte, 220<<10)
	rng := rand.New(rand.NewSource(55))
	var commits []uint64
	for i := range 65 {
		if _, err := rng.Read(b); err != nil {
			t.Fatal(err)
		}
		text := string(b)
		if err := c.Update(ctx, "a", nil, map[string]any{"kind": fmt.Sprint(i), "document_id": "page1", "a": text, "b": text, "c": text, "d": text, "e": text}); err != nil {
			t.Fatal(err)
		}
		lsn, err := db.LatestCommitLSN(ctx)
		if err != nil {
			t.Fatal(err)
		}
		commits = append(commits, lsn)
		if err = db.Close(); err != nil {
			t.Fatal(err)
		}
		db, c = openIndexedDocuments(t, path, WithTemporalRetention(time.Nanosecond))
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	var h [136]byte
	if _, err = f.Read(h[:]); err != nil {
		t.Fatal(err)
	}
	f.Close()
	le := binary.LittleEndian
	if le.Uint16(h[8:]) == 2 {
		// Filesystems without clone support never publish a packed WAL.
		// The 64 MiB full replacement must still have advanced retention.
		fallback, live := openIndexedDocuments(t, path)
		if _, err := fallback.SnapshotAtLSN(ctx, commits[0]); !errors.Is(err, ErrRetentionExpired) {
			t.Fatalf("full checkpoint failed to prune: %v", err)
		}
		if got, err := live.Get(ctx, "a"); err != nil || got.Metadata["kind"] != "64" {
			t.Fatal("lost latest row after fallback", err)
		}
		return
	}
	if le.Uint16(h[8:]) != 4 {
		t.Fatal("missing incremental base")
	}
	floor := le.Uint64(h[108:])
	root := int64(le.Uint64(h[116:]))
	idx := slices.Index(commits, floor)
	if idx < 1 || idx >= len(commits)-1 {
		t.Fatalf("bad retention boundary %d", floor)
	}
	for _, damage := range []string{"hint", "directory", "seal"} {
		t.Run(damage, func(t *testing.T) {
			copyPath := t.TempDir() + "/db"
			copyFile(t, path, copyPath)
			f, err := os.OpenFile(copyPath, os.O_RDWR, 0)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = f.WriteAt(make([]byte, 40), 512); err != nil {
				t.Fatal(err)
			}
			if damage == "directory" {
				if _, err = f.WriteAt(make([]byte, 8), root+16); err != nil {
					t.Fatal(err)
				}
			}
			if damage == "seal" {
				if _, err = f.WriteAt([]byte{h[108] ^ 1}, 108); err != nil {
					t.Fatal(err)
				}
			}
			if err = f.Close(); err != nil {
				t.Fatal(err)
			}
			if damage == "seal" {
				if corrupt, err := Open(WithStoragePath(copyPath)); err == nil {
					corrupt.Close()
					t.Fatal("opened damaged retention floor")
				}
				return
			}
			reopened, live := openIndexedDocuments(t, copyPath)
			if got, err := live.Get(ctx, "a"); err != nil || got.Metadata["kind"] != "64" {
				t.Fatal("lost latest value", err)
			}
			eng := reopened.storage.(*singlefile.Engine)
			if _, err := eng.GetRecordAtLSN("entities", "a", commits[idx-1]); !errors.Is(err, ErrRetentionExpired) {
				t.Fatal("lost retention boundary", err)
			}
			for i := idx; i < len(commits); i++ {
				got, err := eng.GetRecordAtLSN("entities", "a", commits[i])
				if err != nil || got == nil || got.Metadata["kind"] != fmt.Sprint(i) {
					t.Fatal("lost version", i, err)
				}
			}
		})
	}
	// Switching back to unlimited history must preserve an existing floor.
	for i := range 5 {
		reopened, live := openIndexedDocuments(t, path)
		if _, err := rng.Read(b); err != nil {
			t.Fatal(err)
		}
		text := string(b)
		if err := live.Update(ctx, "a", nil, map[string]any{"kind": fmt.Sprint(i + 65), "document_id": "page1", "a": text, "b": text, "c": text, "d": text, "e": text}); err != nil {
			t.Fatal(err)
		}
		if err := reopened.Close(); err != nil {
			t.Fatal(err)
		}
	}
	f, err = os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = f.ReadAt(h[:], 0)
	f.Close()
	if err != nil || le.Uint16(h[8:]) != 5 || le.Uint64(h[108:]) != floor {
		t.Fatal("lost previous floor on unlimited promotion", err)
	}
	reopened, _ := openIndexedDocuments(t, path)
	eng := reopened.storage.(*singlefile.Engine)
	if _, err := eng.GetRecordAtLSN("entities", "a", floor-1); !errors.Is(err, ErrRetentionExpired) {
		t.Fatal("resurrected expired version", err)
	}
	if got, err := eng.GetRecordAtLSN("entities", "a", floor); err != nil || got == nil || got.Metadata["kind"] != fmt.Sprint(idx) {
		t.Fatal("lost anchor", err)
	}
}

// Cross the physical reclamation threshold while keeping every version.
// Losing the mutable hint must leave a durable checkpoint and a usable
// ordered history, even after many replacements of the same row.
func TestPagedUnlimitedHistoryCheckpoints(t *testing.T) {
	if testing.Short() {
		t.Skip("writes more than 64 MiB")
	}
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := t.Context()
	rng := rand.New(rand.NewSource(87))
	buf := make([]byte, 1050<<10)
	// Each string stays below the per-field metadata limit.
	fields := func(i int) map[string]any {
		meta := map[string]any{"kind": fmt.Sprint(i), "document_id": "page1"}
		const size = 210 << 10
		for j := range 5 {
			meta[fmt.Sprintf("part%d", j)] = string(buf[j*size : (j+1)*size])
		}
		return meta
	}
	var commits []uint64
	var prior uint64
	var seals int
	for i := range 70 {
		if _, err := rng.Read(buf); err != nil {
			t.Fatal(err)
		}
		if err := c.Update(ctx, "a", nil, fields(i)); err != nil {
			t.Fatal(err)
		}
		lsn, err := db.LatestCommitLSN(ctx)
		if err != nil {
			t.Fatal(err)
		}
		commits = append(commits, lsn)
		if err = db.Close(); err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		var h [136]byte
		_, err = f.ReadAt(h[:], 0)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		le := binary.LittleEndian
		if le.Uint16(h[8:]) == 5 {
			end := le.Uint64(h[124:])
			if end < prior || end <= le.Uint64(h[116:]) || le.Uint64(h[108:]) != 0 {
				t.Fatal("invalid lossless checkpoint", i)
			}
			if end != prior {
				seals++
			}
			prior = end
		} else if prior != 0 || le.Uint16(h[8:]) != 2 {
			t.Fatal("missing lossless checkpoint", i)
		}
		if i < 69 {
			db, c = openIndexedDocuments(t, path)
		}
	}
	if seals == 1 {
		t.Fatal("checkpoint did not advance")
	}
	if seals == 0 {
		t.Log("filesystem did not publish a clone, checking fallback history")
	}
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = f.WriteAt(make([]byte, 40), 512)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	db, c = openIndexedDocuments(t, path)
	if got, err := c.Get(ctx, "a"); err != nil || got.Metadata["kind"] != "69" {
		t.Fatal("lost latest row", err)
	}
	rng = rand.New(rand.NewSource(87))
	for i, lsn := range commits {
		if _, err := rng.Read(buf); err != nil {
			t.Fatal(err)
		}
		got, err := db.storage.(*singlefile.Engine).GetRecordAtLSN("entities", "a", lsn)
		if err != nil || got == nil || !maps.Equal(got.Metadata, fields(i)) {
			t.Fatal("lost version", i, err)
		}
	}
}

func TestPagedHistoricalPoints(t *testing.T) {
	ctx := t.Context()
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	var lsns []uint64
	for i := range 131 {
		if err := c.Update(ctx, "a", nil, map[string]any{"kind": fmt.Sprint(i), "document_id": "page1"}); err != nil {
			t.Fatal(err)
		}
		lsn, err := db.LatestCommitLSN(ctx)
		if err != nil {
			t.Fatal(err)
		}
		lsns = append(lsns, lsn)
	}
	if err := c.Delete(ctx, "a"); err != nil {
		t.Fatal(err)
	}
	deleted, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.Vacuum(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, c = openIndexedDocuments(t, path)
	eng := db.storage.(*singlefile.Engine)
	for _, i := range []int{0, 65, 127, 128, 130} {
		snap, err := db.SnapshotAtLSN(ctx, lsns[i])
		if err != nil {
			t.Fatal(err)
		}
		at, err := db.SnapshotAt(ctx, snap.Timestamp)
		snap.Close()
		if err != nil {
			t.Fatal(err)
		}
		at.Close()
		if at.LSN != lsns[i] {
			t.Fatal("timestamp", i, at.LSN, lsns[i])
		}
		got, err := c.GetAtLSN(ctx, "a", lsns[i])
		if err != nil || got == nil || got.Metadata["kind"] != fmt.Sprint(i) {
			t.Fatal(i, err)
		}
		if !eng.RecoveryStats().Paged {
			t.Fatal("materialized snapshot", i)
		}
	}
	if got, err := c.GetAtLSN(ctx, "a", deleted); err != nil || got != nil {
		t.Fatal("deleted row visible", err)
	}
	for _, tc := range []struct {
		where string
		count int
	}{{"id='a'", 1}, {"id='a' AND kind='wrong'", 0}, {"id='a' LIMIT 1 OFFSET 1", 0}, {"id='missing'", 0}} {
		result, err := db.QueryAtLSN(ctx, lsns[0], "SELECT id,kind FROM entities WHERE "+tc.where, nil, nil)
		if err != nil || result.Total != tc.count {
			t.Fatal(tc.where, result, err)
		}
		if !eng.RecoveryStats().Paged {
			t.Fatal("historical point query materialized snapshot", tc.where)
		}
	}
}
