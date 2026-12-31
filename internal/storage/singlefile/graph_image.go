package singlefile

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"maps"
	"slices"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// The graph image is derived data. Its empty owner keeps older readers on
// the retained graph WAL, as with secondary postings.
const graphImageType = 254
const graphImageVersion = 1

// Background checkpoints may have a suffix before the snapshot itself.
const graphAbsoluteOffset uint64 = 1 << 63

type graphImage struct {
	owners map[string][]storage.GraphRow
	start  int64
	txID   uint64
}

func nextGraphFrame(raw []byte) (walRecord, []byte, error) {
	if len(raw) < 16 {
		return walRecord{}, nil, fmt.Errorf("short graph WAL header")
	}
	h := decodeChunkHeader(raw[:16])
	if h.Magic != chunkMagic || h.Kind != chunkTypeWAL || uint64(h.PayloadLen) > uint64(len(raw)-16) {
		return walRecord{}, nil, fmt.Errorf("invalid graph WAL header")
	}
	end := 16 + int(h.PayloadLen)
	data := raw[16:end]
	if crc32.Checksum(data, castagnoli) != h.Checksum {
		return walRecord{}, nil, fmt.Errorf("graph checkpoint: invalid WAL checksum")
	}
	f, err := decodeWALRecord(data)
	return f, raw[end:], err
}

// Plan per committed WAL frame. A block of thousands of edges needs one
// descriptor, and its property bytes remain borrowed from the input WAL.
type graphPlan struct {
	blocks      []edgeColumns
	blockAt     []int
	singles     []storage.GraphRow
	stamps      []uint64
	count, size int
}

func planGraph(raw []byte, frontier uint64) (map[string]*graphPlan, error) {
	owners := make(map[string]*graphPlan)
	pending := make(map[uint64][]walRecord)
	for len(raw) > 0 {
		f, rest, err := nextGraphFrame(raw)
		raw = rest
		if err != nil {
			return nil, err
		}
		id := f.Header.TxID
		switch f.Header.RecordType {
		case recordTypeTxBegin:
			pending[id] = nil
		case recordTypeTxCommit:
			if f.Header.LSN > frontier {
				return nil, fmt.Errorf("graph checkpoint exceeds snapshot frontier")
			}
			if err := commitGraphRows(owners, pending[id], f.Header.LSN); err != nil {
				return nil, err
			}
			delete(pending, id)
		default:
			pending[id] = append(pending[id], f)
		}
	}
	return owners, nil
}

func commitGraphRows(owners map[string]*graphPlan, frames []walRecord, lsn uint64) error {
	for _, frame := range frames {
		name, block, single, err := planFrame(frame)
		if err != nil {
			return err
		}
		plan := owners[name]
		if plan == nil {
			plan = &graphPlan{}
			owners[name] = plan
		}
		plan.stamps = append(plan.stamps, lsn)
		if block.n == 0 {
			plan.singles = append(plan.singles, single)
		} else {
			plan.blockAt = append(plan.blockAt, len(plan.stamps)-1)
			plan.blocks = append(plan.blocks, block)
		}
		n := max(1, block.n)
		plan.count += n
		plan.size += 34*n + len(block.props) + len(single.Data)
	}
	return nil
}

func planFrame(frame walRecord) (string, edgeColumns, storage.GraphRow, error) {
	if isEdgeBlock(frame) {
		block, err := decodeEdgeBlock(frame.Payload)
		return block.name, block, storage.GraphRow{}, err
	}
	name, row, err := graphRow(frame)
	return name, edgeColumns{}, row, err
}

func (p *graphPlan) write(enc *util.BinaryEncoder) {
	next := 0
	for j, stamp := range p.stamps {
		if next == len(p.blocks) || p.blockAt[next] != j {
			writeGraphRow(enc, p.singles[j-next], stamp)
			continue
		}
		block := p.blocks[next]
		next++
		for i := 0; i < block.n; i++ {
			op := block.row(i)
			writeGraphRow(enc, storage.GraphRow{Src: op.Src, Tgt: op.Tgt, Weight: op.Weight, Kind: op.Kind, Data: op.Properties}, stamp)
		}
	}
}

func writeGraphRow(enc *util.BinaryEncoder, r storage.GraphRow, lsn uint64) {
	enc.WriteUint64(r.Src)
	enc.WriteUint64(r.Tgt)
	enc.WriteUint64(lsn)
	enc.WriteFloat32(r.Weight)
	enc.AppendByte(r.Kind)
	enc.AppendByte(r.Op)
	enc.WriteBytes(r.Data)
}

func graphRow(f walRecord) (string, storage.GraphRow, error) {
	switch f.Header.RecordType {
	case recordTypeGraphEdgeAdd:
		p, err := decodeGraphEdgeAddPayload(f.Payload)
		return p.Collection, storage.GraphRow{Src: p.Src, Tgt: p.Tgt, Weight: p.Weight, Kind: p.Kind, Data: p.Properties}, err
	case recordTypeGraphEdgeRemove:
		p, err := decodeGraphEdgeRemovePayload(f.Payload)
		return p.Collection, storage.GraphRow{Op: storage.GraphRemove, Src: p.Src, Tgt: p.Tgt, Kind: p.Kind}, err
	case recordTypeGraphNodeDrop:
		p, err := decodeGraphNodeDropPayload(f.Payload)
		return p.Collection, storage.GraphRow{Op: storage.GraphDrop, Src: p.NodeID}, err
	case recordTypeGraphVertexLabel:
		p, err := decodeGraphVertexLabelPayload(f.Payload)
		return p.Collection, storage.GraphRow{Op: storage.GraphLabel, Src: p.NodeID, Data: []byte(p.Label)}, err
	default:
		return "", storage.GraphRow{}, fmt.Errorf("invalid checkpoint graph record")
	}
}

func graphEntry(buffers *checkpointBuffers, raw []byte, lsn, txID, skip uint64) (indexBlockEntry, error) {
	owners, err := planGraph(raw, lsn)
	if err != nil {
		return indexBlockEntry{}, err
	}
	size := 16
	for name, p := range owners {
		size += 8 + len(name) + p.size
		if size > maxIndexEntrySize {
			return indexBlockEntry{}, nil
		}
	}
	enc := util.BinaryEncoder{Buf: buffers.reserve(size)}
	enc.WriteUint64(skip)
	enc.WriteUint64(txID)
	for _, name := range slices.Sorted(maps.Keys(owners)) {
		enc.WriteString(name)
		enc.WriteUint32(uint32(owners[name].count))
		owners[name].write(&enc)
	}
	return indexBlockEntry{indexType: graphImageType, indexVersion: graphImageVersion, hasAppliedLSN: true, appliedLSN: lsn, payload: enc.Buf, payloadChecksum: crc32.Checksum(enc.Buf, castagnoli)}, nil
}

func readGraphRow(d *util.BinaryDecoder, lsn uint64) (storage.GraphRow, error) {
	r, err := borrowGraphRow(d, lsn)
	r.Data = slices.Clone(r.Data)
	return r, err
}

// Only synchronous checkpoint construction may borrow data from the image.
func borrowGraphRow(d *util.BinaryDecoder, lsn uint64) (storage.GraphRow, error) {
	if len(d.Data)-d.Off < 34 {
		return storage.GraphRow{}, fmt.Errorf("truncated graph row")
	}
	var r storage.GraphRow
	r.Src, _ = d.ReadUint64()
	r.Tgt, _ = d.ReadUint64()
	r.LSN, _ = d.ReadUint64()
	r.Weight, _ = d.ReadFloat32()
	r.Kind, _ = d.ReadByte()
	r.Op, _ = d.ReadByte()
	if r.LSN == 0 || r.LSN > lsn || r.Op > storage.GraphLabel {
		return r, fmt.Errorf("invalid graph row")
	}
	n, _ := d.ReadUint32()
	if uint64(n) > uint64(len(d.Data)-d.Off) {
		return r, fmt.Errorf("truncated graph properties")
	}
	if n != 0 {
		r.Data = d.Data[d.Off : d.Off+int(n) : d.Off+int(n)]
		d.Off += int(n)
	}
	return r, nil
}

func validGraphCount(n uint32, remaining int) bool {
	return n > 0 && uint64(n)*34 <= uint64(remaining)
}

func readGraphOwner(d *util.BinaryDecoder, lsn uint64) (string, []storage.GraphRow, error) {
	name, err := d.ReadString()
	if err != nil {
		return "", nil, err
	}
	n, err := d.ReadUint32()
	if err != nil || !validGraphCount(n, len(d.Data)-d.Off) {
		return "", nil, fmt.Errorf("invalid graph checkpoint count")
	}
	rows := make([]storage.GraphRow, n)
	for i := range rows {
		rows[i], err = readGraphRow(d, lsn)
		if err != nil {
			return "", nil, err
		}
	}
	return name, rows, nil
}

func (e *Engine) loadGraphImage(entry indexBlockEntry, meta *metaPage) {
	if len(e.graphRecoveryTargets) > 0 || !validGraphEntry(entry, meta.LastAppliedLSN) {
		return
	}
	end := meta.IndexOffset + 16 + meta.IndexLength
	stat, err := e.file.Stat()
	if err != nil || end > uint64(stat.Size()) {
		return
	}
	skip := binary.LittleEndian.Uint64(entry.payload)
	if skip&graphAbsoluteOffset != 0 {
		offset := skip &^ graphAbsoluteOffset
		if offset >= 3*pageSize && offset <= meta.SnapshotOffset {
			e.decodeGraphImage(entry.payload, entry.appliedLSN, int64(offset))
		}
		return
	}
	if skip > uint64(stat.Size())-end {
		return
	}
	e.decodeGraphImage(entry.payload, entry.appliedLSN, int64(end+skip))
}

func validGraphEntry(entry indexBlockEntry, lsn uint64) bool {
	return entry.hasAppliedLSN && entry.appliedLSN == lsn && entry.indexVersion == graphImageVersion && len(entry.payload) >= 16 && crc32.Checksum(entry.payload, castagnoli) == entry.payloadChecksum
}

func (e *Engine) decodeGraphImage(data []byte, lsn uint64, start int64) {
	d := util.BinaryDecoder{Data: data, Off: 16}
	image := graphImage{owners: make(map[string][]storage.GraphRow), start: start, txID: binary.LittleEndian.Uint64(data[8:])}
	for d.Off < len(data) {
		name, rows, err := readGraphOwner(&d, lsn)
		if err != nil || image.owners[name] != nil {
			return
		}
		image.owners[name] = rows
	}
	if len(image.owners) > 0 {
		e.graphImage = image
	}
}

// A normal checkpoint appends its image after all covered WAL. A backup or
// compaction puts the retained graph prefix immediately after the index.
// Only skip that exact prefix, never an independently appended suffix.
func (e *Engine) graphCheckpoint(buffers *checkpointBuffers, raw []byte, lsn uint64, relocated bool) (indexBlockEntry, error) {
	if len(raw) == 0 || len(raw) > maxIndexEntrySize {
		return indexBlockEntry{}, nil
	}
	var skip uint64
	if relocated {
		skip = uint64(len(raw))
	}
	return graphEntry(buffers, raw, lsn, e.lastTxID.Load(), skip)
}

func (e *Engine) snapshotIndexes(buffers *checkpointBuffers, applied uint64, prefix *checkpointPoint, snapshot []byte, layout snapshotLayout) (checkpointParts, error) {
	if prefix != nil {
		raw, err := e.graphWALThrough(prefix.offset, buffers)
		if err != nil {
			return checkpointParts{}, err
		}
		var image indexBlockEntry
		if len(raw) > 0 && len(raw) <= maxIndexEntrySize {
			image, err = graphEntry(buffers, raw, applied, e.lastTxID.Load(), graphAbsoluteOffset|uint64(prefix.offset))
			if err != nil {
				return checkpointParts{}, err
			}
		}
		entries, err := e.checkpointEntries(buffers, e.state, applied, false, image)
		if err != nil {
			return checkpointParts{}, err
		}
		return indexParts(entries, nil), nil
	}
	raw, err := e.checkpointWAL(buffers)
	if err != nil {
		return checkpointParts{}, err
	}
	return e.indexesWithGraph(buffers, e.state, applied, true, raw, false, snapshot, layout)
}

func (e *Engine) indexesWithGraph(buffers *checkpointBuffers, state *persistedState, lsn uint64, vectors bool, raw []byte, relocated bool, snapshot []byte, layout snapshotLayout) (checkpointParts, error) {
	image, err := e.graphCheckpoint(buffers, raw, lsn, relocated)
	if err != nil {
		return checkpointParts{}, err
	}
	entries, err := e.checkpointEntries(buffers, state, lsn, vectors, image)
	if err != nil {
		return checkpointParts{}, err
	}
	// The page directory addresses entries by their final wire offsets. Build
	// it before serializing so the full index is copied and checksummed once.
	var demand *checkpointParts
	if len(snapshot) > 0 && snapshot[0] == pageCodec && len(entries) > 0 {
		prefix := 0
		if relocated {
			prefix = len(raw)
		}
		demand = e.demandPayload(buffers, snapshot, entries, prefix, len(raw) > 0, layout)
	}
	return indexParts(entries, demand), nil
}

func (e *Engine) restoreGraphOwner(collection string, t storage.GraphRecoveryTarget) error {
	for _, owner := range []string{"", collection} {
		if d := e.demand; d != nil && d.Graph[owner] != nil {
			target, ok := t.(storage.GraphPageTarget)
			if !ok {
				return fmt.Errorf("missing graph page target")
			}
			if err := target.AttachGraphPages(adjacencyPages{d, d.Graph[owner]}); err != nil {
				return err
			}
			for _, row := range d.Graph[owner].Tail {
				if err := row.Apply(t); err != nil {
					return err
				}
			}
			delete(d.Graph, owner)
		}
		rows := e.graphImage.owners[owner]
		if len(rows) == 0 {
			continue
		}
		if err := storage.RestoreGraphRows(t, rows); err != nil {
			return fmt.Errorf("graph checkpoint %q: %w", owner, err)
		}
		delete(e.graphImage.owners, owner)
	}
	return nil
}
