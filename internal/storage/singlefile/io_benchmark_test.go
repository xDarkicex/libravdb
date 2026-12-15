package singlefile

import (
	"bytes"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func BenchmarkPositionalRead(b *testing.B) {
	path := filepath.Join(b.TempDir(), "read.db")
	const size = 16 << 20
	data := make([]byte, size)
	for i := 0; i < size; i += 4096 {
		data[i] = byte(i / 4096)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		b.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	for _, n := range []int{4096, 16384} {
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			buf := make([]byte, n)
			pos := 0
			b.SetBytes(int64(n))
			for b.Loop() {
				if _, err := f.ReadAt(buf, int64(pos)); err != nil {
					b.Fatal(err)
				}
				if buf[0] != data[pos] {
					b.Fatal("wrong offset")
				}
				pos = (pos + n) % size
			}
		})
	}
}

func BenchmarkGraphCompactScan(b *testing.B) {
	db, err := New(filepath.Join(b.TempDir(), "graph.db"), WithWALSync(false))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	e := db.(*Engine)
	rows := make([]storage.GraphEdgeOp, 128)
	for batch := range 256 {
		for i := range rows {
			rows[i] = storage.GraphEdgeOp{Collection: "edges", Src: uint64(batch + 1), Tgt: uint64(1000 + i), Kind: 1, Weight: 1}
		}
		if _, err := e.AppendGraphEdges(b.Context(), rows, nil, nil, nil); err != nil {
			b.Fatal(err)
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	want, err := e.collectCommittedGraphWALLocked()
	if err != nil || len(want) == 0 {
		b.Fatalf("graph WAL: %d bytes, %v", len(want), err)
	}
	b.SetBytes(int64(len(want)))
	var got []byte
	for b.Loop() {
		got, err = e.collectCommittedGraphWALLocked()
		if err != nil {
			b.Fatal(err)
		}
	}
	if !bytes.Equal(got, want) {
		b.Fatal("graph WAL changed")
	}
	edges, commits := 0, 0
	for len(got) > 0 {
		if len(got) < 16 {
			b.Fatal("short graph chunk")
		}
		end := 16 + int(decodeChunkHeader(got[:16]).PayloadLen)
		if end < 16 || end > len(got) {
			b.Fatal("invalid graph chunk length")
		}
		record, err := decodeWALRecord(got[16:end])
		if err != nil {
			b.Fatal(err)
		}
		if isEdgeBlock(record) {
			block, err := decodeEdgeBlock(record.Payload)
			if err != nil {
				b.Fatal(err)
			}
			edges += block.n
		} else if record.Header.RecordType == recordTypeTxCommit {
			commits++
		}
		got = got[end:]
	}
	if edges != 256*len(rows) || commits != 256 {
		b.Fatalf("preserved %d edges and %d commits", edges, commits)
	}
}

func BenchmarkStoreIO(b *testing.B) {
	db, err := New(filepath.Join(b.TempDir(), "io.libravdb"), WithWALSync(false))
	if err != nil {
		b.Fatal(err)
	}
	e := db.(*Engine)
	defer e.Close()
	c, err := e.CreateCollection("vectors", &storage.CollectionConfig{Dimension: 128, Metric: 2, RawVectorStore: "memory", RawStoreCap: 512})
	if err != nil {
		b.Fatal(err)
	}
	v := make([]float32, 128)
	for i := range 256 {
		if err := c.Insert(b.Context(), &index.VectorEntry{ID: strconv.Itoa(i), Vector: v}); err != nil {
			b.Fatal(err)
		}
	}
	b.Run("CommitLock", func(b *testing.B) {
		for b.Loop() {
			if err := e.lockFile(); err != nil {
				b.Fatal(err)
			}
			e.unlockFile()
		}
	})
	b.Run("CompactScan", func(b *testing.B) {
		for b.Loop() {
			data, err := e.collectCommittedGraphWALLocked()
			if err != nil || len(data) != 0 {
				b.Fatalf("unexpected graph WAL: %d bytes, %v", len(data), err)
			}
		}
	})
	b.Run("Refresh", func(b *testing.B) {
		for b.Loop() {
			if err := e.refreshIfBehind(); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("ReplayCheckpointed", func(b *testing.B) {
		for b.Loop() {
			before := e.replayedTxs
			if err := e.replayWALFrom(^uint64(0), 3*int64(pageSize)); err != nil {
				b.Fatal(err)
			}
			if e.replayedTxs == before {
				b.Fatal("empty replay")
			}
		}
	})
}
