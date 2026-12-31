package singlefile

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"os"
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func (e *Engine) checkpointIndexes(state *persistedState, lsn uint64, vectors bool) ([]byte, uint32, error) {
	entries, err := e.checkpointEntries(nil, state, lsn, vectors, indexBlockEntry{})
	if err != nil {
		return nil, 0, err
	}
	block := indexParts(entries, nil)
	return bytes.Join(block.parts, nil), block.crc, nil
}

// Independent contiguous v1.6.81 encoder for byte-for-byte comparison.
func encodeIndexBlock(entries []indexBlockEntry) []byte {
	buf := make([]byte, 0, indexBlockSize(entries))
	buf = binary.LittleEndian.AppendUint32(buf, indexBlockMagic)
	buf = binary.LittleEndian.AppendUint16(buf, indexBlockVersion)
	buf = binary.LittleEndian.AppendUint16(buf, 0)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(len(entries)))
	for _, e := range entries {
		buf = binary.LittleEndian.AppendUint16(buf, uint16(len(e.name)))
		buf = append(buf, []byte(e.name)...)
		buf = append(buf, e.indexType)
		buf = binary.LittleEndian.AppendUint16(buf, e.indexVersion)
		buf = binary.LittleEndian.AppendUint64(buf, e.appliedLSN)
		buf = binary.LittleEndian.AppendUint32(buf, uint32(len(e.payload)))
		buf = append(buf, e.payload...)
		buf = binary.LittleEndian.AppendUint32(buf, e.payloadChecksum)
	}
	return buf
}

func (e *Engine) collectCommittedGraphWALLocked() ([]byte, error) {
	return e.checkpointWAL(nil)
}

func TestCheckpointSegmentWireParity(t *testing.T) {
	var scratch checkpointBuffers
	defer scratch.release()
	b := demandBuilder{buffers: &scratch, limit: 6 << 20, start: 93}
	data := bytes.Repeat([]byte("0123456789abcdef"), 320000)
	b.add(data[:10])
	span := b.add(data[10:])
	b.data.push(b.page)
	if len(scratch.arenas) < 2 || span.Off != 103 || span.CRC != crc32.Checksum(data[10:], castagnoli) {
		t.Fatal("extent crossing arena boundary")
	}
	entries := []indexBlockEntry{{name: "symbols", payload: []byte("index"), indexVersion: 3, indexType: 1, appliedLSN: 17, payloadChecksum: crc32.Checksum([]byte("index"), castagnoli)}}
	block := indexParts(entries, &b.data)
	want := encodeIndexBlock(append(entries, indexBlockEntry{indexType: demandType, indexVersion: 1, payload: data, payloadChecksum: crc32.Checksum(data, castagnoli)}))
	if block.size != len(want) || block.crc != crc32.Checksum(want, castagnoli) {
		t.Fatal("index length or CRC differs")
	}
	checkCheckpointFile(t, block, want)
	scratch.release()
	if len(scratch.arenas) != 0 {
		t.Fatal("arenas retained")
	}
}

func checkCheckpointFile(t *testing.T, block checkpointParts, want []byte) {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e := Engine{file: f}
	off, err := e.appendIndex(block)
	if err != nil || off != 0 {
		t.Fatal(off, err)
	}
	if err := block.writeAt(f, int64(16+block.size)); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	checkWireBytes(t, block, want, got)
}

func checkWireBytes(t *testing.T, block checkpointParts, want, got []byte) {
	t.Helper()
	header := decodeChunkHeader(got[:16])
	if header.Kind != chunkTypeIndex || header.Checksum != block.crc || int(header.PayloadLen) != block.size {
		t.Fatal("invalid chunk header")
	}
	if !bytes.Equal(got[16:16+block.size], want) || !bytes.Equal(got[16+block.size:], want) {
		t.Fatal("checkpoint wire format changed")
	}
}

func TestCheckpointDemandLimit(t *testing.T) {
	b := demandBuilder{limit: 4}
	b.appendBytes([]byte("1234"))
	if b.overflow {
		t.Fatal("exact fit rejected")
	}
	b.appendBytes([]byte("5"))
	if !b.overflow || string(b.page) != "1234" {
		t.Fatal("directory beyond limit")
	}
}

func TestCheckpointGraphMixedBlocks(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mixed.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		t.Fatal(err)
	}
	first := imageEdge(t, e, 9)
	rows := make([]storage.GraphEdgeOp, 17003)
	for i := range rows {
		rows[i] = storage.GraphEdgeOp{Collection: "rows", Src: uint64(i%23 + 1), Tgt: uint64(i%101 + 1), Weight: 1, Kind: 2, Properties: binary.LittleEndian.AppendUint64(nil, uint64(i))}
	}
	mid, err := e.AppendGraphEdges(t.Context(), rows, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	last := imageEdge(t, e, 11)
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	checkReopenedRows(t, path, rows, first, mid, last)
}

func checkReopenedRows(t *testing.T, path string, rows []storage.GraphEdgeOp, first, mid, last uint64) {
	t.Helper()
	opened := coordinationEngine(t, path)
	log := new(edgeReplayLog)
	opened.SetGraphRecoveryTarget("rows", log)
	if len(log.rows) != len(rows)+2 || log.commits[0] != first || log.commits[len(rows)+1] != last {
		t.Fatal("missing transaction boundaries")
	}
	checkReplayedEdges(t, log, rows, mid)
}

func checkReplayedEdges(t *testing.T, log *edgeReplayLog, rows []storage.GraphEdgeOp, mid uint64) {
	t.Helper()
	for i, row := range rows {
		got := log.rows[i+1]
		if got.Src != row.Src || got.Tgt != row.Tgt || log.commits[i+1] != mid || !bytes.Equal(got.Properties, row.Properties) {
			t.Fatalf("row %d out of order", i)
		}
	}
}

func TestCheckpointGraphDirectoryOrder(t *testing.T) {
	var scratch checkpointBuffers
	defer scratch.release()
	b := demandBuilder{buffers: &scratch, limit: 1 << 20, root: demandRoot{Graph: make(map[string]*graphDirectory), LSN: 8}}
	var enc util.BinaryEncoder
	enc.WriteString("test")
	enc.WriteUint32(5)
	for _, row := range []storage.GraphRow{{Src: 9, Tgt: 3, Data: []byte("abc")}, {Src: 8, Tgt: 5}, {Src: 9, Tgt: 1}, {Op: storage.GraphRemove, Src: 8, Tgt: 5}, {Src: 1, Tgt: 1}} {
		writeGraphRow(&enc, row, 8)
	}
	if !b.graph(&util.BinaryDecoder{Data: enc.Buf}) {
		t.Fatal("valid directory rejected")
	}
	dir := b.root.Graph["test"]
	if dir.Count != 3 || len(dir.Tail) != 2 || dir.Tail[0].Op != storage.GraphRemove || dir.Tail[1].Src != 1 {
		t.Fatal("mutation tail reordered")
	}
	checkDirectoryOrdinals(t, &b, dir)
	if b.graph(&util.BinaryDecoder{Data: enc.Buf[:len(enc.Buf)-1]}) {
		t.Fatal("accepted truncated row")
	}
}

func checkDirectoryOrdinals(t *testing.T, b *demandBuilder, dir *graphDirectory) {
	t.Helper()
	for direction, want := range [][]uint32{{1, 0, 2}, {2, 0, 1}} {
		span := dir.Lists[direction][0].Span
		d := util.BinaryDecoder{Data: b.page[span.Off : span.Off+span.Size]}
		for _, ord := range want {
			got, err := d.ReadUint32()
			if err != nil || got != ord {
				t.Fatalf("ordinal %d, want %d", got, ord)
			}
			if _, err := readGraphRow(&d, 8); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// A checkpoint must sort and encode both adjacency directions. Keep setup
// out of the timer and report heap traffic separately from mapped storage.
func BenchmarkCheckpointGraphPages(b *testing.B) {
	const count = 65536
	var enc util.BinaryEncoder
	enc.WriteString("symbols")
	enc.WriteUint32(count)
	props := []byte("\x01" + `{"sites":[{"line":42,"ord":55,"site":"s1234"}]}`)
	for i := range count {
		writeGraphRow(&enc, storage.GraphRow{Src: uint64(i/12 + 1), Tgt: uint64((i*37)%4096 + 1), Weight: 1, Kind: 1, Data: props}, 1)
	}
	b.SetBytes(int64(len(enc.Buf)))
	b.ReportAllocs()
	for b.Loop() {
		var scratch checkpointBuffers
		builder := demandBuilder{buffers: &scratch, limit: maxIndexEntrySize, root: demandRoot{Graph: make(map[string]*graphDirectory), LSN: 1}}
		ok := builder.graph(&util.BinaryDecoder{Data: enc.Buf})
		parts := builder.finish()
		scratch.release()
		if !ok || parts == nil || parts.size < 2*len(enc.Buf) {
			b.Fatal("missing graph pages")
		}
	}
}

type textFixture struct{}

func (textFixture) SecondaryKeys(field string, m map[string]any) []string {
	if s, ok := m[field].(string); ok {
		return []string{"text:" + s}
	}
	if _, ok := m[field].(int); ok {
		return []string{"text:5", "number:5"}
	}
	return nil
}

type directTextFixture struct{ textFixture }

func (directTextFixture) SecondaryTextPrefix() string { return "text:" }

func TestSecondaryPackedKeyParity(t *testing.T) {
	col := &persistedCollection{ID: 7, Records: map[string]*recordValue{
		"a": {Ordinal: 3, Metadata: map[string]any{"k": "repeat"}},
		"b": {Ordinal: 1, Metadata: map[string]any{"k": "repeat"}},
		"c": {Ordinal: 2, Metadata: map[string]any{"k": ""}},
		"d": {Ordinal: 0, Metadata: map[string]any{"k": "prefix"}},
	}}
	for _, v := range []any{"prefix", 5, nil} {
		col.Records["d"].Metadata["k"] = v
		want := encodeSecondary(nil, "docs", "k", col, textFixture{})
		got := encodeSecondary(nil, "docs", "k", col, directTextFixture{})
		if !bytes.Equal(want, got) {
			t.Fatalf("secondary payload changed with value %v", v)
		}
	}
}

// Close detaches the live provider before publishing frozen primary images.
// Force a second, compacting publication and check its on-disk footer.
func TestCheckpointFrozenDirectorySurvivesCompaction(t *testing.T) {
	e, _ := seedPaged(t)
	e.mu.Lock()
	defer e.mu.Unlock()
	c := e.state.Collections["docs"]
	c.Config.IndexType = demandBTree
	c.NextOrdinal = 0
	for _, r := range c.Records {
		r.Ordinal = c.NextOrdinal
		c.NextOrdinal++
	}
	e.indexProvider = nil
	e.closeImages = map[string]CloseImage{"docs": {LSN: e.lastLSN.Load(), Count: c.LiveCount, Type: demandBTree, Version: 1, Data: []byte("tree")}}
	defer func() { e.closeImages = nil }()
	for range 4 {
		old := e.file
		e.dirty = true
		if err := e.checkpointLocked(); err != nil {
			t.Fatal(err)
		}
		if e.file == old {
			continue
		}
		m, err := e.readMetaPage(e.activeMetaPage)
		if err != nil {
			t.Fatal(err)
		}
		var magic [8]byte
		if _, err := e.file.ReadAt(magic[:], int64(m.IndexOffset+16+m.IndexLength)-12); err != nil {
			t.Fatal(err)
		}
		if string(magic[:]) != demandMagic && string(magic[:]) != demandHistoryMagic {
			t.Fatalf("compaction lost directory: %x", magic)
		}
		return
	}
	t.Fatal("no compaction")
}
