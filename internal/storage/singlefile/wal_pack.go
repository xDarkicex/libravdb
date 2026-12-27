package singlefile

import (
	"bytes"
	"compress/flate"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"runtime"
	"sync"
)

// Header v3 fences readers that cannot expand compressed record puts.
// Commit frames, graph operations and transaction boundaries remain verbatim.
const packedHeaderVersion = 3
const packedPut = 0xff
const maxPackedBody = 16 << 20
const packInterval = 4

func expandPackedPut(b []byte) ([]byte, error) {
	if len(b) < 5 {
		return nil, ErrPageCorrupt
	}
	n := binary.LittleEndian.Uint32(b[1:])
	if n == 0 || n > maxPackedBody {
		return nil, ErrPageCorrupt
	}
	z := flate.NewReader(bytes.NewReader(b[5:]))
	defer z.Close()
	out, err := io.ReadAll(io.LimitReader(z, int64(n)+1))
	if err != nil || len(out) != int(n) || out[0] == packedPut {
		return nil, ErrPageCorrupt
	}
	return out, nil
}

// Preserve all retained versions, including repeat anchors used by later
// puts. Only explicit CompactHistory may move the retention boundary.
func packWAL(raw []byte) ([]byte, bool, error) {
	var out, buf bytes.Buffer

	var speed, literals *flate.Writer
	compressed := false
	le := binary.LittleEndian
	for len(raw) > 0 {
		if len(raw) < 16 {
			return nil, false, ErrPageCorrupt
		}
		h := decodeChunkHeader(raw)
		if h.Magic != chunkMagic || h.PayloadLen > maxChunkSize || int64(h.PayloadLen) > int64(len(raw)-16) {
			return nil, false, ErrPageCorrupt
		}
		frame := raw[:16+int(h.PayloadLen)]
		raw = raw[len(frame):]
		if h.Kind == directoryChunk || h.Kind == chunkPagedRun {
			continue
		}
		if h.Kind != chunkTypeWAL || len(frame) < 56 || crc32.Checksum(frame[16:], castagnoli) != h.Checksum {
			return nil, false, ErrPageCorrupt
		}
		body := frame[56:]
		wh := decodeWALHeader(frame[16:])
		if int(wh.PayloadLen) != len(body) || crc32.Checksum(body, castagnoli) != wh.Checksum {
			return nil, false, ErrPageCorrupt
		}
		if wh.RecordType != recordTypeRecordPut || len(body) < 512 || len(body) > maxPackedBody || body[0] == packedPut {
			out.Write(frame)
			continue
		}
		buf.Reset()
		buf.WriteByte(packedPut)
		buf.Write(le.AppendUint32(nil, uint32(len(body))))
		// A non-final DEFLATE stored block lets the base builder read
		// the row identity without inflating the entire value. This remains
		// a normal raw DEFLATE stream for v3 readers.
		rest := body
		if _, id := plainIdentity(body); len(id) > 0 && len(id) <= 512 {
			n := uint16(len(id))
			buf.Write([]byte{0, byte(n), byte(n >> 8), byte(^n), byte(^n >> 8)})
			buf.Write(id)
			rest = body[len(id):]
		}
		level, writer := flate.BestSpeed, &speed
		if literalHeavy(rest) {
			level, writer = flate.HuffmanOnly, &literals
		}
		z := *writer
		if z == nil {
			var err error
			z, err = flate.NewWriter(&buf, level)
			*writer = z
			if err != nil {
				return nil, false, err
			}
		} else {
			z.Reset(&buf)
		}
		if _, err := z.Write(rest); err != nil {
			return nil, false, err
		}
		if err := z.Close(); err != nil {
			return nil, false, err
		}
		if buf.Len() >= len(body) {
			out.Write(frame)
			continue
		}
		compressed = true
		var hdr [56]byte
		copy(hdr[:], frame)
		le.PutUint32(hdr[8:], uint32(40+buf.Len()))
		le.PutUint32(hdr[48:], uint32(buf.Len()))
		le.PutUint32(hdr[52:], crc32.Checksum(buf.Bytes(), castagnoli))
		le.PutUint32(hdr[12:], crc32.Update(crc32.Checksum(hdr[16:], castagnoli), castagnoli, buf.Bytes()))
		out.Write(hdr[:])
		out.Write(buf.Bytes())
	}
	return out.Bytes(), compressed, nil
}

// Rebase only live checkpoint pages. The old file stays immutable for
// readers pinned to an earlier generation. No free slots cross the rename.
func (r *runDirectory) relocate(end int64) ([]byte, error) {
	defer runtime.KeepAlive(r)
	var data bytes.Buffer
	move := func(base, owner *int64, span *extent) error {
		raw := r.region(runExtent{Base: *base, Span: *span})
		if crc32.Checksum(raw, castagnoli) != span.CRC {
			return ErrPageCorrupt
		}
		*owner, *base = 0, 0
		span.Off = uint32(data.Len())
		data.Write(raw)
		return nil
	}
	for i := range r.GraphPages {
		p := &r.GraphPages[i]
		if err := move(&p.Base, &p.Owner, &p.Span); err != nil {
			return nil, err
		}
	}
	for _, c := range r.Collections {
		for i := range c.Pages {
			p := &c.Pages[i]
			if err := move(&p.Base, &p.Owner, &p.Span); err != nil {
				return nil, err
			}
		}
	}
	r.End = end
	r.PackedThrough = end
	r.Free = nil
	r.Graph = nil
	r.Intervals = 0
	return encodeRoot(&r.pagedRun, &data)
}

// Called with the commit lock and before admitting the next transaction.
// Compaction is opportunistic. Failure before rename leaves the synced
// original usable. Failure after publication must fence further writes.
func (e *Engine) packTailLocked(d *demandView) error {
	size := e.walAppliedOffset
	view := &demandView{seal: d.seal, meta: d.meta, demandRoot: d.demandRoot}
	view.readDirectories(e.file, size)
	if len(view.directories) != 1 || view.replayStart != size {
		return nil
	}
	root := view.directories[0]
	defer root.pin.Close()
	// The clone already contains earlier packed transactions. Leave that
	// prefix intact so work depends on new WAL and live checkpoint pages.
	start := max(d.end(), root.PackedThrough, d.seal.End)
	// The clone retains all prior history through the start of the sealed
	// directory. Replace that directory along with newer obsolete pages.
	// A new seal and its relocated pages are published in the same rename.
	promote := e.historyCheckpoints && e.walSync && root.pin != nil && root.origin == d.end()
	if promote {
		start = max(d.end(), d.seal.Offset)
	}
	if start > root.End || size-start > 64<<20 {
		return nil
	}
	raw := root.mapping.data[start-d.end() : root.End-d.end()]
	// On the lossless path publication is unconditional. Prepare the
	// private clone while the CPU compresses the immutable source. Join
	// before any exit so failed validation cannot leak a temporary file.
	var tmp *os.File
	var cloneErr error
	var ready sync.WaitGroup
	prepare := func() {
		tmp, cloneErr = cloneForPack(e.file, e.path)
		if cloneErr == nil {
			cloneErr = tmp.Truncate(start)
		}
	}
	if promote {
		ready.Go(prepare)
	}
	published := false
	defer func() {
		ready.Wait()
		if !published && tmp != nil {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	wal, compressed, err := collectIntervals(raw)
	if err != nil {
		return err
	}
	if promote && start == d.end() {
		if boot := d.bootChunk(); len(boot) > 0 {
			wal = append(boot, wal...)
		}
	}
	off := start + int64(len(wal))
	var history []byte
	if promote {
		history, err = view.packHistory(wal, start)
		if err != nil {
			return err
		}
		if len(history) > 0 {
			off += 16 + int64(len(history))
		}
	}
	payload, err := root.relocate(off)
	if err != nil {
		return err
	}
	final := off + 16 + int64(len(payload))
	if !promote {
		if final >= size {
			return nil
		}
		prepare()
	}
	ready.Wait()
	if cloneErr != nil {
		return cloneErr
	}
	if err = writeFullAt(tmp, wal, start); err != nil {
		return err
	}
	dst := Engine{file: tmp}
	if len(history) > 0 {
		if _, err = dst.appendChunkLocked(directoryChunk, history); err != nil {
			return err
		}
	}
	if _, err = dst.appendChunkLocked(directoryChunk, payload); err != nil {
		return err
	}
	seal := d.seal
	if compressed || promote {
		h, err := e.readHeader()
		if err != nil {
			return err
		}
		h.FormatVersion = max(h.FormatVersion, packedHeaderVersion)
		if promote {
			seal = baseSeal{Base: d.LSN, Floor: e.oldestRetainedLSN, Offset: off, End: final}
			h.FormatVersion = max(h.FormatVersion, historyVersion)
			h.Seal = seal
		}
		if err = writeFixedPage(tmp, 0, encodeHeader(h, make([]byte, pageSize))); err != nil {
			return err
		}
	}
	if err = d.publishHint(tmp, off); err != nil {
		return err
	}
	if err = validateReplacementMetadata(e.file, tmp, e.path); err != nil {
		return err
	}
	if err = tmp.Sync(); err != nil {
		return err
	}
	if err = e.replaceLocked(tmp.Name(), tmp); err != nil {
		return err
	}
	published = true
	e.walAppliedOffset = final
	if promote {
		e.seal, d.seal = seal, seal
		e.pagedBaseEnd = final
		d.history.pages = root.History
		d.history.through = 0
		if traceEnabled() {
			fmt.Fprintf(os.Stderr, "singlefile: history_checkpoint start=%d offset=%d end=%d oldest=%d\n", start, off, final, seal.Floor)
		}
	}
	if traceEnabled() {
		fmt.Fprintf(os.Stderr, "singlefile: packed_bytes=%d before=%d after=%d\n", size-final, size, final)
	}
	if err = syncDatabaseParent(e.path); err != nil {
		e.disableWrites()
		return err
	}
	return nil
}

// For large payloads with few repeated words, the LZ match search adds
// latency without much compression. Sample disjoint four-byte words and
// keep the normal compressor for repetitive input.
func literalHeavy(data []byte) bool {
	if len(data) < 64<<10 {
		return false
	}
	var seen [1024]uint32
	repeats := 0
	for i := len(data) / 2; i < len(data)/2+4096; i += 4 {
		w := binary.LittleEndian.Uint32(data[i:])
		slot := (w * 2654435761) >> 22
		if seen[slot] == w {
			repeats++
		}
		seen[slot] = w
	}
	return repeats < 8
}

// A staging chunk immediately follows the WAL it covers, before the next
// directory. It is disposable. Readers replay the original frames, and the
// next clone keeps only one copy. Bind both representations with CRC32C.
const stageMagic = "LVSTAGE1"

func stageInterval(f *os.File, start, end int64) ([]byte, error) {
	if end-start < 64<<10 || end-start > 2*runBytes {
		return nil, nil
	}
	raw := make([]byte, end-start)
	if _, err := f.ReadAt(raw, start); err != nil {
		return nil, err
	}
	packed, changed, err := packWAL(raw)
	if err != nil || !changed {
		return nil, err
	}
	b := make([]byte, 32, 32+len(packed))
	le := binary.LittleEndian
	le.PutUint32(b, chunkMagic)
	le.PutUint16(b[4:], directoryChunk)
	le.PutUint16(b[6:], formatVersion)
	le.PutUint32(b[8:], uint32(len(packed)+16))
	copy(b[16:], stageMagic)
	le.PutUint32(b[24:], uint32(len(raw)))
	le.PutUint32(b[28:], crc32.Checksum(raw, castagnoli))
	b = append(b, packed...)
	le.PutUint32(b[12:], crc32.Checksum(b[16:], castagnoli))
	return b, nil
}

// Walk chunk boundaries first. Never interpret marker bytes inside a row.
// Missing or damaged staged copies simply go through the ordinary packer.
func collectIntervals(raw []byte) ([]byte, bool, error) {
	var out []byte
	first := 0
	for pos := 0; pos < len(raw); {
		if len(raw)-pos < 16 {
			return nil, false, ErrPageCorrupt
		}
		h := decodeChunkHeader(raw[pos:])
		if h.Magic != chunkMagic || int64(h.PayloadLen) > int64(len(raw)-pos-16) {
			return nil, false, ErrPageCorrupt
		}
		end := pos + 16 + int(h.PayloadLen)
		b := raw[pos+16 : end]
		if h.Kind == directoryChunk && len(b) > 16 && string(b[:8]) == stageMagic && crc32.Checksum(b, castagnoli) == h.Checksum {
			from := pos - int(binary.LittleEndian.Uint32(b[8:]))
			if from >= first && crc32.Checksum(raw[from:pos], castagnoli) == binary.LittleEndian.Uint32(b[12:]) {
				prev, _, err := packWAL(raw[first:from])
				if err != nil {
					return nil, false, err
				}
				if out == nil {
					out = make([]byte, 0, min(len(raw), 4<<20))
				}
				out = append(out, prev...)
				out = append(out, b[16:]...)
				first = end
			}
		}
		pos = end
	}
	if first == 0 {
		return packWAL(raw)
	}
	rest, _, err := packWAL(raw[first:])
	return append(out, rest...), true, err
}
