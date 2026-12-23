package singlefile

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sync"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func seedPaged(t *testing.T) (*Engine, string) {
	t.Helper()
	e := coordinationEngine(t, filepath.Join(t.TempDir(), "pages.db"))
	if err := e.createCollection("docs", storage.CollectionConfig{Dimension: 16}); err != nil {
		t.Fatal(err)
	}
	cursor := feedCheckpoint(t, e)
	ops := make([]storage.TxOperation, 4096)
	for i := range ops {
		ops[i] = lazyRow("base")
		ops[i].ID = fmt.Sprintf("%04d", i)
	}
	ops[0].Metadata["large"] = bytes.Repeat([]byte{7}, payloadPageSize+10)
	if _, err := e.CommitTxDurable(context.Background(), ops); err != nil {
		t.Fatal(err)
	}
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	return coordinationEngine(t, e.path), cursor
}

func TestPagedSnapshotProjectionAndLifetime(t *testing.T) {
	e, _ := seedPaged(t)
	records := e.state.Collections["docs"].Records
	row, other := records["2048"], records["0000"]
	if row.pages == nil || row.pages != other.pages {
		t.Fatal("missing page region")
	}
	cloneProjectedEntry(row, []string{})
	if _, ok := row.pages.cache.Load(row.pageOffset); ok {
		t.Fatal("empty projection loaded a payload")
	}
	checkConcurrentProjection(t, row)
	if row.payloadForRead().vector != nil {
		t.Fatal("metadata read decoded vector")
	}
	if _, ok := row.pages.cache.Load(other.pageOffset); ok {
		t.Fatal("unrelated slot decoded")
	}
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	verifyPageRows(t, row, other)
}

func verifyPageRows(t *testing.T, row, other *recordValue) {
	t.Helper()
	if row.readVector()[15] != 42 || row.readMetadata()["name"] != "base" {
		t.Fatal("incorrect projection")
	}
	if got := len(other.readMetadata()["large"].([]byte)); got != payloadPageSize+10 {
		t.Fatal(got)
	}
}

func TestPagedSnapshotWALAndBackup(t *testing.T) {
	e, cursor := seedPaged(t)
	before := feedRead(t, e, cursor, 3)
	if len(before.Rows.Operations) != 3 || !before.More {
		t.Fatal("missing change prefix")
	}
	op := lazyRow("tail")
	op.ID = "0001"
	if _, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{op}); err != nil {
		t.Fatal(err)
	}
	verifyPageTail(t, coordinationEngine(t, copyChangeFile(t, e.path)), cursor)
	path := filepath.Join(t.TempDir(), "copy.db")
	if err := e.Backup(context.Background(), path); err != nil {
		t.Fatal(err)
	}
	verifyPageTail(t, coordinationEngine(t, path), cursor)
}

func verifyPageTail(t *testing.T, e *Engine, cursor string) {
	t.Helper()
	rows := e.state.Collections["docs"].Records
	if rows["0001"].readMetadata()["name"] != "tail" {
		t.Fatal("stale payload after WAL or backup")
	}
	verifyPageRows(t, rows["2048"], rows["0000"])
	changes := feedRead(t, e, cursor, 5000)
	if len(changes.Rows.RecordIDs) != 4097 || changes.Rows.RecordIDs[4096] != "0001" {
		t.Fatalf("bad feed count %d", len(changes.Rows.RecordIDs))
	}
}

func TestPagedSnapshotWire(t *testing.T) {
	e, _ := seedPaged(t)
	wire, err := encodeStateBinary(e.state)
	if err != nil {
		t.Fatal(err)
	}
	if wire[0] != pageCodec || binary.LittleEndian.Uint32(wire[5:]) < 2 {
		t.Fatal("expected multiple pages")
	}
	eager, err := decodeStateBinary(wire)
	if err != nil {
		t.Fatal(err)
	}
	rows := eager.Collections["docs"].Records
	if rows["2048"].pages != nil || !reflect.DeepEqual(rows["2048"].Metadata, lazyRow("base").Metadata) {
		t.Fatal("bad eager decode")
	}
	verifyPageRows(t, rows["2048"], rows["0000"])
	checkPageDamage(t, wire)
}

func checkPageDamage(t *testing.T, wire []byte) {
	t.Helper()
	table := pageHeader + int(binary.LittleEndian.Uint32(wire[1:]))
	for _, pos := range []int{1, 5, pageHeader + 16, table, table + 4} {
		bad := bytes.Clone(wire)
		bad[pos] ^= 1
		if _, err := decodeSnapshot(bad, true); err == nil {
			t.Fatalf("accepted corruption at %d", pos)
		}
	}
	bad := bytes.Clone(wire)
	binary.LittleEndian.PutUint32(bad[pageHeader:], 0)
	end := binary.LittleEndian.Uint32(bad[table:])
	binary.LittleEndian.PutUint32(bad[table+4:], crc32.Checksum(bad[pageHeader:pageHeader+end], castagnoli))
	if _, err := decodeSnapshot(bad, true); err == nil {
		t.Fatal("accepted bad slot with valid CRC")
	}
}

func TestPagedSnapshotCorruptNewest(t *testing.T) {
	e, _ := seedPaged(t)
	op := lazyRow("updated")
	op.ID = "0002"
	if _, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{op}); err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	path := e.path
	corruptNewPage(t, path)
	recovered := coordinationEngine(t, path)
	if got := recovered.state.Collections["docs"].Records["0002"].readMetadata()["name"]; got != "updated" {
		t.Fatal(got)
	}
}

func corruptNewPage(t *testing.T, path string) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	engine := Engine{file: f}
	a, err := engine.readMetaPage(1)
	if err != nil {
		t.Fatal(err)
	}
	b, err := engine.readMetaPage(2)
	if err != nil {
		t.Fatal(err)
	}
	if a.SnapshotOffset == b.SnapshotOffset {
		t.Fatal("expected distinct roots")
	}
	if metaHoldsNewerSnapshot(b, a) {
		a = b
	}
	if _, err := f.WriteAt([]byte{255}, int64(a.SnapshotOffset)+16+pageHeader+3); err != nil {
		t.Fatal(err)
	}
}

func checkConcurrentProjection(t *testing.T, row *recordValue) {
	t.Helper()
	var wg sync.WaitGroup
	for range 10 {
		wg.Go(func() {
			got := cloneProjectedEntry(row, []string{"name"})
			if got.Metadata["name"] != "base" {
				t.Error(got)
			}
			got.Metadata["name"] = "local"
		})
	}
	wg.Wait()
}

func TestPagedSnapshotGraphChanges(t *testing.T) {
	e, _ := seedPaged(t)
	before := feedCheckpoint(t, e)
	start := e.lastLSN.Load()
	tail := appendPageEdge(t, e, 1)
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	restored := coordinationEngine(t, e.path)
	end := appendPageEdge(t, restored, 2)
	page := feedRead(t, restored, before, 2)
	if !reflect.DeepEqual(page.Rows.EdgeKinds, []uint8{1, 2}) || !reflect.DeepEqual(page.Rows.Targets, []uint64{3, 3}) {
		t.Fatal(page.Rows)
	}
	ids, _, err := restored.GraphCommitLSNs(context.Background(), start, end, 1)
	if err != nil || !reflect.DeepEqual(ids, []uint64{tail}) {
		t.Fatalf("filter %v %v", ids, err)
	}
}

func appendPageEdge(t *testing.T, e *Engine, kind uint8) uint64 {
	t.Helper()
	lsn, err := e.AppendGraphEdges(context.Background(), []storage.GraphEdgeOp{{Collection: "docs", Src: 1, Tgt: 3, Kind: kind, Weight: 1}}, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	return lsn
}

func TestPagedSnapshotBadAddress(t *testing.T) {
	e, _ := seedPaged(t)
	data, err := encodeStateBinary(e.state)
	if err != nil {
		t.Fatal(err)
	}
	root, _, err := splitPages(data, nil)
	if err != nil {
		t.Fatal(err)
	}
	id := bytes.Index(root, []byte{4, 0, 0, 0, '0', '0', '0', '0'})
	if id < 0 {
		t.Fatal("record missing")
	}
	address := root[id+8+37:]
	if binary.LittleEndian.Uint32(address) != pageAddress {
		t.Fatal("first payload must start at offset zero")
	}
	binary.LittleEndian.PutUint32(address, pageAddress+1)
	if _, err := decodeSnapshot(data, true); err == nil {
		t.Fatal("accepted non-boundary reference")
	}
}

func TestPagedSnapshotInlineAndBuffered(t *testing.T) {
	e, _ := seedPaged(t)
	state := captureState(e)
	state.Collections["docs"].Records["0999"] = &recordValue{Vector: []float32{7}, Metadata: map[string]any{"n": int64(42)}}
	wire, err := encodeStateBinary(state)
	if err != nil {
		t.Fatal(err)
	}
	buffered, err := decodeSnapshot(wire, true)
	if err != nil {
		t.Fatal(err)
	}
	rows := buffered.Collections["docs"].Records
	if rows["0999"].pages != nil || rows["0999"].readMetadata()["n"] != int64(42) {
		t.Fatal("bad inline record")
	}
	verifyPageRows(t, rows["2048"], rows["0000"])
}
