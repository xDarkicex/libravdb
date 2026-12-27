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
	"time"

	"github.com/xDarkicex/libravdb/internal/util"
)

// V4 binds the durable base directory and history floor to the header.
// The mutable recovery hint can disappear without losing either.
const sealedVersion = 4

// V5 separates the physical checkpoint frontier from temporal expiration.
// The floor may predate the original snapshot, including zero.
const historyVersion = 5

// WithHistoryCheckpoints promotes lossless packs on unlimited-retention stores.
// Expiring stores must continue counting the whole tail toward pruning.
func WithHistoryCheckpoints(enabled bool) Option {
	return func(e *Engine) error {
		e.historyCheckpoints = enabled
		return nil
	}
}

type baseSeal struct {
	Base, Floor uint64
	Offset, End int64
}

func (s baseSeal) encode(b []byte) {
	le := binary.LittleEndian
	le.PutUint64(b[100:], s.Base)
	le.PutUint64(b[108:], s.Floor)
	le.PutUint64(b[116:], uint64(s.Offset))
	le.PutUint64(b[124:], uint64(s.End))
	le.PutUint32(b[132:], crc32.Checksum(b[:132], castagnoli))
}
func (s *baseSeal) decode(b []byte, history bool) bool {
	le := binary.LittleEndian
	if le.Uint32(b[132:]) != crc32.Checksum(b[:132], castagnoli) {
		return false
	}
	s.Base = le.Uint64(b[100:])
	s.Floor = le.Uint64(b[108:])
	s.Offset = int64(le.Uint64(b[116:]))
	s.End = int64(le.Uint64(b[124:]))
	return *s == (baseSeal{}) || s.Offset > 0 && s.End > s.Offset && (history || s.Floor > s.Base)
}

// Fold a covered prefix into a replayable delta. Keep every commit,
// identity, ordinal, graph operation and version transition. Only the
// vector and metadata of a put superseded at or before the floor can
// disappear. Never discard the row visible at the cutoff.
type deltaFrame struct {
	raw, identity []byte
	expired       bool
}
type deltaKey struct{ collection, id string }

func deltaIdentity(body []byte) (deltaKey, []byte, error) {
	if len(body) == 0 {
		return deltaKey{}, nil, ErrPageCorrupt
	}
	if body[0] == packedPut {
		if len(body) < 5 || binary.LittleEndian.Uint32(body[1:]) == 0 || binary.LittleEndian.Uint32(body[1:]) > maxPackedBody {
			return deltaKey{}, nil, ErrPageCorrupt
		}
		if len(body) >= 10 && body[5] == 0 {
			n := binary.LittleEndian.Uint16(body[6:])
			if ^n != binary.LittleEndian.Uint16(body[8:]) || int(n) > len(body)-10 {
				return deltaKey{}, nil, ErrPageCorrupt
			}
			if n > 0 && body[10] == codecVersion {
				key, id := plainIdentity(body[10 : 10+int(n)])
				if id != nil {
					return key, id, nil
				}
			}
		}
		// Only inflate the identity for large packed rows. Both checksums
		// covering the stored bytes have already been verified.
		z := flate.NewReader(bytes.NewReader(body[5:]))
		var prefix [512]byte
		n, err := io.ReadFull(z, prefix[:])
		z.Close()
		if err != nil && err != io.ErrUnexpectedEOF {
			return deltaKey{}, nil, ErrPageCorrupt
		}
		if n == len(prefix) {
			body = prefix[:]
		} else {
			if n != int(binary.LittleEndian.Uint32(body[1:])) {
				return deltaKey{}, nil, ErrPageCorrupt
			}
			body = prefix[:n]
		}
	}
	key, id := plainIdentity(body)
	return key, id, nil
}

func plainIdentity(body []byte) (deltaKey, []byte) {
	if len(body) == 0 || body[0] != codecVersion {
		return deltaKey{}, nil
	}
	dec := util.BinaryDecoder{Data: body, Off: 1}
	name, err := dec.ReadString()
	if err != nil {
		return deltaKey{}, nil
	}
	id, err := dec.ReadString()
	if err != nil || dec.Off+12 > len(body) {
		return deltaKey{}, nil
	}
	return deltaKey{name, id}, body[:dec.Off+12]
}

func (f deltaFrame) appendTo(dst []byte) []byte {
	if !f.expired || len(f.raw) <= 56+len(f.identity)+8 {
		return append(dst, f.raw...)
	}
	// Empty vector and metadata counts. Historical reads below the seal
	// are rejected, even after the optional directory hint is lost.
	at := len(dst)
	dst = append(dst, f.raw[:56]...)
	dst = append(dst, f.identity...)
	dst = append(dst, make([]byte, 8)...)
	b := dst[at:]
	le := binary.LittleEndian
	le.PutUint32(b[8:], uint32(len(b)-16))
	le.PutUint32(b[48:], uint32(len(b)-56))
	le.PutUint32(b[52:], crc32.Checksum(b[56:], castagnoli))
	le.PutUint32(b[12:], crc32.Checksum(b[16:], castagnoli))
	return dst
}

func foldDelta(raw []byte, base, frontier, pin uint64, cutoff int64) ([]byte, uint64, error) {
	var frames []deltaFrame
	latest := make(map[deltaKey]int)
	var tx, floor uint64
	last := base
	start := 0
	eligible := true
	for len(raw) > 0 {
		if len(raw) < 16 {
			return nil, 0, ErrPageCorrupt
		}
		h := decodeChunkHeader(raw)
		if h.Magic != chunkMagic || int64(h.PayloadLen) > int64(len(raw)-16) {
			return nil, 0, ErrPageCorrupt
		}
		frame := raw[:16+int(h.PayloadLen)]
		raw = raw[len(frame):]
		if h.Kind == directoryChunk || h.Kind == chunkPagedRun {
			continue
		}
		if h.Kind != chunkTypeWAL || len(frame) < 56 || crc32.Checksum(frame[16:], castagnoli) != h.Checksum {
			return nil, 0, ErrPageCorrupt
		}
		wh := decodeWALHeader(frame[16:])
		if int(wh.PayloadLen) != len(frame)-56 || crc32.Checksum(frame[56:], castagnoli) != wh.Checksum {
			return nil, 0, ErrPageCorrupt
		}
		if wh.RecordType == recordTypeTxBegin {
			if tx != 0 {
				return nil, 0, nil
			}
			tx = wh.TxID
			start = len(frames)
		}
		if tx == 0 || tx != wh.TxID || wh.RecordType == recordTypeTxAbort {
			return nil, 0, nil
		}
		frames = append(frames, deltaFrame{raw: frame})
		if wh.RecordType != recordTypeTxCommit {
			continue
		}
		tx = 0
		if wh.LSN <= last {
			return nil, 0, ErrPageCorrupt
		}
		last = wh.LSN
		commit, ok := decodeTxCommitPayload(frame[56:])
		eligible = eligible && ok && commit.Timestamp > 0 && commit.Timestamp <= cutoff && (pin == 0 || last <= pin)
		if !eligible {
			continue
		}
		floor = last
		for i := start + 1; i < len(frames)-1; i++ {
			f := &frames[i]
			var key deltaKey
			switch decodeWALHeader(f.raw[16:]).RecordType {
			case recordTypeRecordPut:
				k, p, err := deltaIdentity(f.raw[56:])
				if err != nil {
					return nil, 0, err
				}
				// Repeat puts depend on their earlier value. Fall back for those
				// and for identities which do not fit our bounded decoder.
				if p == nil {
					return nil, 0, nil
				}
				key, f.identity = k, p
			case recordTypeRecordDelete:
				p, err := decodeRecordDeletePayloadBinary(f.raw[56:])
				if err != nil {
					return nil, 0, err
				}
				key = deltaKey{p.Collection, p.ID}
			default:
				continue
			}
			if j, ok := latest[key]; ok {
				frames[j].expired = true
			}
			if f.identity == nil {
				delete(latest, key)
			} else {
				latest[key] = i
			}
		}
	}
	if tx != 0 || last != frontier {
		return nil, 0, ErrPageCorrupt
	}
	if floor == 0 {
		return nil, 0, nil
	}
	capacity := 0
	for _, f := range frames {
		if f.expired {
			capacity += min(len(f.raw), 64+len(f.identity))
		} else {
			capacity += len(f.raw)
		}
	}
	out := make([]byte, 0, capacity)
	for _, f := range frames {
		out = f.appendTo(out)
	}
	return out, floor, nil
}

// TryReplaceBase runs before freezing live indexes during close. The
// consolidated directory covers all but the small trailing transaction
// range. Readers retain the original inode. Unsupported layouts keep the
// full checkpoint path and the same physical reclamation threshold.
func (e *Engine) TryReplaceBase(retention time.Duration, pin uint64) (bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	d := e.demand
	if d == nil || retention <= 0 || e.closed.Load() || !e.keepPagedWAL() || e.walTransactions == 0 {
		return false, nil
	}
	tail := e.walAppliedOffset - d.end()
	// Between hard threshold checks, try once per packing interval.
	packed := len(d.directories) == 1 && d.directories[0].PackedThrough == d.directories[0].End && e.replayedTxs == 1
	if tail > 2*reclaimThreshold || (tail < reclaimThreshold && (!packed || tail < reclaimThreshold/2)) {
		return false, nil
	}
	if err := lockFileExclusive(e.file); err != nil {
		return false, err
	}
	defer e.unlockFile()
	size, same, err := storeFileIdentity(e.file, e.path)
	if err != nil || !same || size != e.walAppliedOffset {
		return false, err
	}
	view := &demandView{meta: d.meta, demandRoot: d.demandRoot, seal: d.seal}
	// After a packing rename the live descriptor may still carry the old
	// temporary name. Generation pins must open the published path.
	src, err := openDatabaseFile(e.path, os.O_RDONLY, 0)
	if err != nil {
		return false, err
	}
	defer src.Close()
	view.readDirectories(src, size)
	if len(view.directories) != 1 {
		return false, nil
	}
	root := view.directories[0]
	if root.pin == nil {
		return false, nil
	}
	defer root.pin.Close()
	defer runtime.KeepAlive(root)
	if root.origin != d.end() || size-view.replayStart > 2*runBytes {
		return false, nil
	}
	// Read in bulk to avoid one fault per mapped page on cloned files.
	prefix := make([]byte, root.End-d.end())
	if _, err = src.ReadAt(prefix, d.end()); err != nil {
		return false, err
	}
	wal, floor, err := foldDelta(prefix, d.LSN, root.LSN, pin, time.Now().Add(-retention).UnixNano())
	if err != nil || floor == 0 || floor < e.oldestRetainedLSN {
		return false, err
	}
	off := d.end() + int64(len(wal))
	root.History = nil // Folding rewrites frame offsets.
	payload, err := root.relocate(off)
	if err != nil {
		return false, err
	}
	end := off + 16 + int64(len(payload))
	final := end + (size - view.replayStart)
	if final-d.end() > tail*3/4 {
		return false, nil
	}
	h, err := e.readHeader()
	if err != nil {
		return false, err
	}
	h.FormatVersion = max(h.FormatVersion, sealedVersion)
	h.Seal = baseSeal{Base: d.LSN, Floor: floor, Offset: off, End: end}
	tmp, err := cloneForPack(e.file, e.path)
	if err != nil {
		return false, nil
	}
	defer func() {
		if tmp != e.file {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	if err = tmp.Truncate(d.end()); err != nil {
		return false, err
	}
	if err = writeFullAt(tmp, wal, d.end()); err != nil {
		return false, err
	}
	dst := Engine{file: tmp}
	if _, err = dst.appendChunkLocked(directoryChunk, payload); err != nil {
		return false, err
	}
	if _, err = io.CopyN(io.NewOffsetWriter(tmp, end), io.NewSectionReader(e.file, view.replayStart, size-view.replayStart), size-view.replayStart); err != nil {
		return false, err
	}
	if err = writeFixedPage(tmp, 0, encodeHeader(h, make([]byte, pageSize))); err != nil {
		return false, err
	}
	if err = view.publishHint(tmp, off); err != nil {
		return false, err
	}
	if err = validateReplacementMetadata(e.file, tmp, e.path); err != nil {
		return false, err
	}
	if err = tmp.Sync(); err != nil {
		return false, err
	}
	if err = e.replaceLocked(tmp.Name(), tmp); err != nil {
		return false, err
	}
	e.walAppliedOffset = final
	e.oldestRetainedLSN = floor
	e.seal = h.Seal
	d.seal = h.Seal
	if traceEnabled() {
		fmt.Fprintf(os.Stderr, "singlefile: incremental before=%d after=%d oldest=%d sealed=%d\n", size, final, floor, end)
	}
	if err = syncDatabaseParent(e.path); err != nil {
		e.disableWrites()
		return true, err
	}
	return true, nil
}
