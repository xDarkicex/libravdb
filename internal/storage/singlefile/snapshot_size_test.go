package singlefile

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestSnapshotChunkBoundaries(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "sparse")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e := &Engine{file: f}
	// Exercise the real extent check without reading or allocating the payload.
	for _, size := range []uint32{1 << 31, 1<<31 + 1, 2432074401, 1<<32 - 1} {
		if err := f.Truncate(16 + int64(size)); err != nil {
			t.Fatal(err)
		}
		var h [16]byte
		binary.LittleEndian.PutUint32(h[:], chunkMagic)
		binary.LittleEndian.PutUint16(h[6:], formatVersion)
		binary.LittleEndian.PutUint32(h[8:], size)
		for _, kind := range []uint16{chunkTypeSnapshot, chunkTypeIndex, chunkTypeWAL} {
			binary.LittleEndian.PutUint16(h[4:], kind)
			if _, err := f.WriteAt(h[:], 0); err != nil {
				t.Fatal(err)
			}
			_, err := e.checkedChunkHeader(0, kind)
			wantOK := kind == chunkTypeSnapshot || size <= 1<<31
			if (err == nil) != wantOK || (checkChunkSize(kind, uint64(size)) == nil) != wantOK {
				t.Fatalf("kind %d size %d: %v", kind, size, err)
			}
		}
	}
	if checkChunkSize(chunkTypeSnapshot, math.MaxUint64) == nil {
		t.Fatal("snapshot length would wrap")
	}
}

func TestOversizedCheckpointPreservesMetapages(t *testing.T) {
	path := filepath.Join(t.TempDir(), "checkpoint.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"first", "second"} {
		if _, err := e.CommitTxDurable(context.Background(), backgroundPut(value)); err != nil {
			t.Fatal(err)
		}
		e.mu.Lock()
		err := e.checkpointLocked()
		e.mu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
	}
	read := func() []byte {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	before := read()
	for range 2 {
		err := func() error {
			e.mu.Lock()
			defer e.mu.Unlock()
			if err := e.beginCommit(); err != nil {
				t.Fatal(err)
			}
			defer e.endCommit()
			return e.publishCheckpointLocked(&snapshotImage{size: math.MaxUint64}, nil)
		}()
		if err == nil || !bytes.Equal(before, read()) {
			t.Fatalf("oversized publication changed store or succeeded: %v", err)
		}
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, path)
	if got := reopened.state.Collections["docs"].Records["a"].Metadata["v"]; got != "second" {
		t.Fatalf("recovered %v", got)
	}
}

// Opt in because this test writes several GiB to disk. All rows share one
// input string so the test also exercises bounded-memory encoding.
func TestStreamSnapshotBeyond4GiB(t *testing.T) {
	if os.Getenv("LIBRAVDB_LARGE_TEST") == "" {
		t.Skip("set LIBRAVDB_LARGE_TEST=1 for multi-GiB disk I/O")
	}
	path := filepath.Join(t.TempDir(), "large.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("docs", storage.CollectionConfig{Dimension: 2, IndexType: 2}); err != nil {
		t.Fatal(err)
	}
	const rows = 20481
	value := strings.Repeat("x", 256<<10)
	c := e.state.Collections["docs"]
	for i := range rows {
		id := fmt.Sprintf("%05d", i)
		c.Records[id] = &recordValue{Version: 1, GraphNodeID: uint64(i + 1), Vector: []float32{1, 2}, Ordinal: uint32(i), Metadata: map[string]any{"a": 1, "b": 2, "c": 3, "i": i, "value": value}}
	}
	e.state.NextGraphNodeID = rows + 1
	c.NextOrdinal = rows
	c.LiveCount = rows
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	verify := func(path string) *Engine {
		db := coordinationEngine(t, path)
		h, err := db.readHeader()
		if err != nil || h.FormatVersion != streamVersion {
			t.Fatalf("header %v %v", h, err)
		}
		m, err := db.readMetaPage(h.ActiveMetaPage)
		if err != nil || m.SnapshotLength <= math.MaxUint32 {
			t.Fatalf("meta %v %v", m, err)
		}
		t.Logf("snapshot bytes %d", m.SnapshotLength)
		col := db.state.Collections["docs"]
		if len(col.Records) != rows || col.Records[fmt.Sprintf("%05d", rows-1)].readMetadata()["value"] != value {
			t.Fatal("tail record lost")
		}
		return db
	}
	db := verify(path)
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = verify(path)
	backup := filepath.Join(t.TempDir(), "backup.db")
	if err := db.Backup(context.Background(), backup); err != nil {
		t.Fatal(err)
	}
	verify(backup)
}

func TestStreamFramingAndExtent(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "framing")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e := &Engine{file: f}
	for _, size := range []uint64{math.MaxUint32, 1 << 32, 17<<30 + 123} {
		h := snapshotHeader(size, 123)
		if (binary.LittleEndian.Uint32(h[:]) == streamMagic) != (size > math.MaxUint32) {
			t.Fatalf("wrong framing for %d", size)
		}
		if _, err := f.WriteAt(h[:], 0); err != nil {
			t.Fatal(err)
		}
		if err := f.Truncate(15 + int64(size)); err != nil {
			t.Fatal(err)
		}
		if _, err := e.checkedChunkHeader(0, chunkTypeSnapshot); err == nil {
			t.Fatal("accepted truncated snapshot")
		}
		if err := f.Truncate(16 + int64(size)); err != nil {
			t.Fatal(err)
		}
		got, err := e.checkedChunkHeader(0, chunkTypeSnapshot)
		if err != nil || got.PayloadLen != size || got.Checksum != 123 {
			t.Fatalf("size %d: %+v %v", size, got, err)
		}
		if _, err := e.checkedChunkHeader(0, chunkTypeWAL); err == nil {
			t.Fatal("accepted snapshot as WAL")
		}
	}
	for _, size := range []uint64{0, math.MaxUint32, math.MaxUint64} {
		h := snapshotHeader(1<<32, 0)
		binary.LittleEndian.PutUint64(h[8:], size)
		if decodeChunkHeader(h[:]).Magic == chunkMagic {
			t.Fatalf("accepted invalid wide length %d", size)
		}
	}
}

func TestWALAfterUnpublishedStream(t *testing.T) {
	path := filepath.Join(t.TempDir(), "wal.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	e.mu.Lock()
	err := e.checkpointLocked()
	e.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	stat, err := e.file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	// Emulate an abandoned snapshot with no metapage. Both peer refresh and
	// recovery must skip its full extent to find the following transaction.
	const size = 1<<32 + 17
	h := snapshotHeader(size, 0)
	if _, err := e.file.WriteAt(h[:], stat.Size()); err != nil {
		t.Fatal(err)
	}
	if err := e.file.Truncate(stat.Size() + 16 + size); err != nil {
		t.Fatal(err)
	}
	if _, err := e.CommitTxDurable(context.Background(), backgroundPut("after")); err != nil {
		t.Fatal(err)
	}
	db := coordinationEngine(t, path)
	if row := db.state.Collections["docs"].Records["a"]; row == nil || row.readMetadata()["v"] != "after" {
		t.Fatal("lost WAL after wide snapshot")
	}
}

func TestStreamSnapshotParityAndRollback(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stream.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("docs", storage.CollectionConfig{}); err != nil {
		t.Fatal(err)
	}
	for _, v := range []string{"old", "live"} {
		if _, err := e.CommitTxDurable(context.Background(), backgroundPut(v)); err != nil {
			t.Fatal(err)
		}
	}
	state := captureState(e)
	state.SQLCatalogData = []byte("catalog")
	c := state.Collections["docs"]
	for i := range 24 {
		c.Records[fmt.Sprint(i)] = &recordValue{Ordinal: uint32(i + 1), Version: 1, Metadata: map[string]any{"text": strings.Repeat("y", 200<<10)}}
	}
	img, err := streamSnapshot(path, state)
	if err != nil {
		t.Fatal(err)
	}
	defer img.close()
	data, err := os.ReadFile(img.spool.Name())
	if err != nil {
		t.Fatal(err)
	}
	expected, err := encodeStateBinary(state)
	if err != nil || len(data) <= streamBuffer || !bytes.Equal(data, expected) {
		t.Fatalf("v9 encoding differs: %v", err)
	}
	region := &pageRegion{data: data}
	got, err := decodeDirectory(data[1:], true, &pageReader{region: region, inline: true})
	if err != nil {
		t.Fatal(err)
	}
	if got.Collections["docs"].Records["a"].readMetadata()["v"] != "live" || len(got.Collections["docs"].HistoricalVersions["a"]) != 1 || !bytes.Equal(got.SQLCatalogData, state.SQLCatalogData) || got.ChangeRows.count() != state.ChangeRows.count() {
		t.Fatal("incomplete streamed state")
	}
	// Corrupt scratch after encoding. No bytes of the failed append may
	// survive and mask subsequent WAL on recovery.
	if _, err := img.spool.WriteAt([]byte{0}, 0); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.beginCommit(); err != nil {
		t.Fatal(err)
	}
	defer e.endCommit()
	if err := e.publishCheckpointLocked(img, nil); err == nil {
		t.Fatal("published corrupt spool")
	}
	after, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(before, after) {
		t.Fatalf("failed append changed store: %v", err)
	}
}
