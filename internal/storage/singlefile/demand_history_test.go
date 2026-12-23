package singlefile

import (
	"bytes"
	"encoding/gob"
	"errors"
	"hash/crc32"
	"os"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestDemandHistoryIntegrity(t *testing.T) {
	src := feedEngine(t)
	start := src.walAppliedOffset
	for i := range 3 {
		_, err := src.CommitTxDurable(t.Context(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "rows", ID: "a", Vector: []float32{float32(i + 1)}, Metadata: map[string]any{"v": strings.Repeat("data", 1024)}}})
		if err != nil {
			t.Fatal(err)
		}
	}
	raw := make([]byte, src.walAppliedOffset-start)
	if _, err := src.file.ReadAt(raw, start); err != nil {
		t.Fatal(err)
	}
	wal, compressed, err := packWAL(raw)
	if err != nil || !compressed {
		t.Fatal(err)
	}
	last := src.lastLSN.Load()
	ver := func(historyKey) (uint64, error) { return 3, nil }
	b, err := indexHistory(wal, start, last, ver)
	if err != nil || b == nil {
		t.Fatal(err)
	}
	key := historyKey{"rows", "a"}
	refs := b.Rows[key]
	if len(refs) != 3 || refs[1].Version != 2 {
		t.Fatal("wrong versions", refs)
	}
	if incomplete, err := indexHistory(wal, start, last+1, ver); err != nil || incomplete != nil {
		t.Fatal("indexed a partial frontier", err)
	}
	if _, err := indexHistory(wal[:len(wal)-1], start, last, ver); !errors.Is(err, ErrPageCorrupt) {
		t.Fatal("accepted short frame")
	}
	var encoded bytes.Buffer
	if err := gob.NewEncoder(&encoded).Encode(b); err != nil {
		t.Fatal(err)
	}
	f, err := os.CreateTemp(t.TempDir(), "db")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err = f.WriteAt(wal, start); err != nil {
		t.Fatal(err)
	}
	e := Engine{file: f, state: src.state, demand: &demandView{}}
	off, err := e.appendChunkLocked(directoryChunk, encoded.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	p := historyPage{Start: start, Offset: int64(off), End: int64(off) + 16 + int64(encoded.Len()), CRC: crc32.Checksum(encoded.Bytes(), castagnoli), First: b.Commits[0], Last: b.Commits[2]}
	for i := range p.Keys {
		p.Keys[i] = ^uint64(0)
	}
	e.walAppliedOffset = p.End
	e.demand.history.pages = []historyPage{p}
	e.paged.Store(true)
	// A bad value must not prevent a different version from being read.
	flip := func(at int64) {
		var x [1]byte
		if _, err := f.ReadAt(x[:], at); err != nil {
			t.Fatal(err)
		}
		x[0] ^= 1
		if _, err := f.WriteAt(x[:], at); err != nil {
			t.Fatal(err)
		}
	}
	flip(refs[0].Offset + 57)
	got, err := e.GetRecordAtLSN("rows", "a", refs[1].LSN)
	if err != nil || got == nil || got.Version != 2 || got.Vector[0] != 2 {
		t.Fatal("lost unaffected value", err)
	}
	if _, err = e.GetRecordAtLSN("rows", "a", refs[0].LSN); !errors.Is(err, ErrPageCorrupt) {
		t.Fatal("accepted damaged value", err)
	}
	flip(p.Offset + 16)
	e.demand.history.cache.Clear()
	if _, err = e.ResolveLSN(refs[1].LSN); !errors.Is(err, ErrPageCorrupt) {
		t.Fatal("accepted damaged history index", err)
	}
}

func TestDemandLiteralHeavy(t *testing.T) {
	if literalHeavy(bytes.Repeat([]byte("repeat"), 12000)) || literalHeavy([]byte("short")) {
		t.Fatal("selected literal coding for repetitive or small data")
	}
}
