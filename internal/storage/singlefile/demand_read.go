package singlefile

import (
	"bytes"
	"encoding/binary"
	"encoding/gob"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

type demandView struct {
	pendingStart       int64
	history            historyIndex
	seal               baseSeal
	initialGraphFrames int
	packDue            bool
	deletedOrdinals    map[string]map[uint32]struct{}
	directories        []*runDirectory
	pendingRun         *pagedRun
	pendingReuse       []reuseWrite
	replayStart        int64
	postingOnce        sync.Once
	postingErr         error
	postingOffsets     map[postingField]map[string]uint32
	corrupt            atomic.Bool
	leaves             sync.Map
	demandRoot
	meta           metaPage
	index, payload *pageRegion
	names          map[uint64]string
	verified       sync.Map
}

// ErrPageCorrupt distinguishes a deferred I/O failure from an absent key.
var ErrPageCorrupt = errors.New("corrupt checkpoint page")

func (d *demandView) checked(span extent, payload bool) ([]byte, error) {
	data := d.index.data
	if payload {
		data = d.payload.data
	}
	end := uint64(span.Off) + uint64(span.Size)
	if span.Size == 0 || end > uint64(len(data)) {
		return nil, fmt.Errorf("%w: invalid extent at %d", ErrPageCorrupt, span.Off)
	}
	page := data[span.Off:end:end]
	key := struct {
		S       extent
		Payload bool
	}{span, payload}
	if _, ok := d.verified.Load(key); !ok {
		if crc32.Checksum(page, castagnoli) != span.CRC {
			d.corrupt.Store(true)
			return nil, fmt.Errorf("%w: checksum mismatch at %d (payload=%t)", ErrPageCorrupt, span.Off, payload)
		}
		d.verified.Store(key, true)
	}
	return page, nil
}

func (e *Engine) openDemand(m *metaPage) *persistedState {
	// Only a new handle may bind lazy roots. A live replacement must
	// reconcile changes against the already published mutable indexes.
	if e.metaEpoch != 0 || len(e.graphRecoveryTargets) != 0 {
		return nil
	}
	if m.IndexLength < 32 || m.SnapshotLength < pageHeader ||
		m.IndexOffset != m.SnapshotOffset+16+m.SnapshotLength || m.SnapshotOffset < 4*pageSize {
		return nil
	}
	if _, ok := e.indexProvider.(demandProvider); !ok {
		return nil
	}
	stat, err := e.file.Stat()
	if err != nil {
		return nil
	}
	sh, err := e.checkedChunkHeader(m.SnapshotOffset, chunkTypeSnapshot)
	if err != nil || uint64(sh.PayloadLen) != m.SnapshotLength {
		return nil
	}
	ih, err := e.checkedChunkHeader(m.IndexOffset, chunkTypeIndex)
	if err != nil || uint64(ih.PayloadLen) != m.IndexLength || ih.Checksum != m.IndexChecksum {
		return nil
	}
	end := m.IndexOffset + 16 + m.IndexLength
	if end > uint64(stat.Size()) {
		return nil
	}
	idx := mapSnapshot(e.file, int64(m.IndexOffset)+16, int(m.IndexLength))
	if idx == nil {
		return nil
	}
	defer runtime.KeepAlive(idx)
	footer := idx.data[len(idx.data)-20:]
	if string(footer[8:16]) != demandMagic && string(footer[8:16]) != demandHistoryMagic {
		return nil
	}
	n := int(binary.LittleEndian.Uint32(footer))
	if n > len(idx.data)-20 || n > 64<<20 {
		return nil
	}
	root := idx.data[len(idx.data)-20-n : len(idx.data)-20]
	if crc32.Checksum(root, castagnoli) != binary.LittleEndian.Uint32(footer[4:]) {
		return nil
	}
	d := &demandView{seal: e.seal, meta: *m, index: idx, names: make(map[uint64]string)}
	var hint [40]byte
	if e.seal.Offset > 0 {
		_, _ = e.file.ReadAt(hint[:], hintOffset)
	}
	if !d.readBoot(e.file, hint) && gob.NewDecoder(bytes.NewReader(root)).Decode(&d.demandRoot) != nil ||
		d.LSN != m.LastAppliedLSN || sh.Checksum != d.SnapshotCRC ||
		d.GraphBytes > uint64(stat.Size())-end || !d.acceptTail(e.file, stat.Size()) {
		return nil
	}
	d.payload = mapSnapshot(e.file, int64(m.SnapshotOffset)+16+pageHeader, int(m.SnapshotLength)-pageHeader)
	if d.payload == nil {
		return nil
	}
	s := &persistedState{
		TombstonedGraphNodeIDs: d.Tombstones, NextCollectionID: d.NextCollection, NextGraphNodeID: d.NextNode,
		EdgeKinds: d.Kinds, UndirectedEdgeKinds: d.Undirected,
		OldestRetainedLSN: d.Oldest, SQLCatalogData: d.Catalog, SQLCatalogLSN: d.CatalogLSN,
		Collections: make(map[string]*persistedCollection),
	}
	if d.Last.LSN != 0 {
		s.CommitCatalog = []commitEntry{d.Last}
	}
	for name, c := range d.Collections {
		if c == nil || c.Config.IndexType != demandBTree || c.ID == 0 || d.names[c.ID] != "" || c.Count > uint64(c.Next)+1 {
			return nil
		}
		d.names[c.ID] = name
		s.Collections[name] = &persistedCollection{
			ID: c.ID, Config: c.Config, NextOrdinal: c.Next, LiveCount: c.Count,
			CreatedLSN: c.Created, UpdatedLSN: c.Updated, complexGraphRows: true, demand: d,
			Records: make(map[string]*recordValue), changedOrdinals: make(map[uint32]string),
		}
	}
	e.demand = d
	return s
}

type demandProvider interface {
	InstallPagedPrimary(string, *storage.CollectionConfig, storage.PrimaryPages) error
}

func (e *Engine) attachDemand() error {
	d := e.demand
	defer runtime.KeepAlive(d)
	for name, c := range d.Collections {
		count := c.Count
		var visit func(func(string, uint32, uint32, uint64, bool)) error
		if len(d.directories) > 0 {
			count = d.directories[0].Collections[name].Count
			visit = func(fn func(string, uint32, uint32, uint64, bool)) error {
				rows, err := d.changedRows(name)
				if err != nil {
					return err
				}
				for id, v := range rows {
					fn(id, v.Ordinal, uint32(v.Version), v.Node, v.Deleted)
				}
				return nil
			}
		}
		err := e.indexProvider.(demandProvider).InstallPagedPrimary(name, &c.Config, storage.PrimaryPages{Count: int(count), BaseCount: int(c.Count), VisitChanges: visit, BaseLookup: func(id string) (uint32, uint32, uint64, error) {
			r, err := d.basePrimary(name, id)
			return r.ordinal, uint32(r.version), r.node, err
		}, Image: func() ([]byte, error) {
			defer runtime.KeepAlive(d)
			raw, err := d.checked(c.Tree, false)
			return bytes.Clone(raw), err
		}, Lookup: func(id string) (uint32, uint32, uint64, error) {
			r, err := d.primary(name, id)
			if err != nil {
				return 0, 0, 0, err
			}
			return r.ordinal, uint32(r.version), r.node, nil
		}})
		if err != nil {
			return err
		}
		e.restoredIndexes++
	}
	e.lastTxID.Store(d.Tx)
	e.pagedBaseEnd = d.end()
	if e.historyCheckpoints && d.seal.Base == d.LSN {
		e.pagedBaseEnd = max(e.pagedBaseEnd, d.seal.End)
	}
	e.walAppliedOffset = d.end()
	stat, err := e.file.Stat()
	if err != nil {
		return err
	}
	if err := e.restoreRuns(); err != nil {
		return err
	}
	start, base := d.replayStart, e.lastLSN.Load()
	graph, tombs := len(e.deferredGraphFrames), len(e.state.TombstonedGraphNodeIDs)
	if stat.Size() > d.end() {
		e.status.Store(int32(storage.StatusReplayingWAL))
		d.deletedOrdinals = make(map[string]map[uint32]struct{})
		if err := e.replayWALRange(base, start, stat.Size()); err != nil {
			return err
		}
		e.walAppliedOffset = stat.Size()
		e.nextGraphNodeID.Store(e.state.NextGraphNodeID)
	}
	if stat.Size()-start >= runBytes || e.replayedTxs >= runTransactions {
		if err := e.prepareRun(start, base, graph, tombs); err != nil {
			return err
		}
	}
	d.initialGraphFrames = len(e.deferredGraphFrames)
	d.deletedOrdinals = nil
	if traceEnabled() {
		fmt.Fprintf(os.Stderr, "singlefile: paged recovery wal_bytes=%d txs=%d\n", stat.Size()-start, e.replayedTxs)
	}
	e.status.Store(int32(storage.StatusReady))
	return nil
}

func (d *demandView) slot(pages []extent, id uint64) (uint64, error) {
	defer runtime.KeepAlive(d)
	if id/slotsPerPage >= uint64(len(pages)) {
		return 0, storage.ErrUnknownGraphNodeID
	}
	data, err := d.checked(pages[id/slotsPerPage], false)
	if err != nil {
		return 0, err
	}
	off := id % slotsPerPage * 8
	if off+8 > uint64(len(data)) {
		return 0, storage.ErrUnknownGraphNodeID
	}
	loc := binary.LittleEndian.Uint64(data[off:])
	if loc == 0 {
		return 0, storage.ErrUnknownGraphNodeID
	}
	return loc, nil
}

func (d *demandView) identify(pages []extent, id uint64) (string, string, error) {
	defer runtime.KeepAlive(d)
	loc, err := d.slot(pages, id)
	if err != nil {
		return "", "", err
	}
	name := d.names[loc>>48]
	c := d.Collections[name]
	page := int(loc >> 24 & 0xffffff)
	if c == nil || page >= len(c.Primary) {
		return "", "", fmt.Errorf("invalid primary locator")
	}
	raw, err := d.checked(c.Primary[page].Span, false)
	if err != nil {
		return "", "", err
	}
	dec := util.BinaryDecoder{Data: raw, Off: int(loc & 0xffffff)}
	key, err := dec.ReadString()
	return name, key, err
}

func (d *demandView) primary(name, id string) (primaryRow, error) {
	v, ok, err := d.runLookup(name, id)
	if err != nil {
		return primaryRow{}, err
	}
	if ok {
		if v.Deleted {
			return primaryRow{}, storage.ErrRecordNotFound
		}
		return primaryRow{ordinal: v.Ordinal, version: v.Version, node: v.Node, inline: v.Data}, nil
	}
	return d.basePrimary(name, id)
}
func (d *demandView) basePrimary(name, id string) (primaryRow, error) {
	defer runtime.KeepAlive(d)
	c := d.Collections[name]
	if c == nil {
		return primaryRow{}, storage.ErrRecordNotFound
	}
	i := sort.Search(len(c.Primary), func(i int) bool { return c.Primary[i].First > id }) - 1
	if i < 0 {
		return primaryRow{}, storage.ErrRecordNotFound
	}
	span := c.Primary[i].Span
	cached, ok := d.leaves.Load(span)
	if !ok {
		raw, err := d.checked(span, false)
		if err != nil {
			return primaryRow{}, err
		}
		rows, err := decodePrimaryLeaf(raw)
		if err != nil {
			return primaryRow{}, err
		}
		cached, _ = d.leaves.LoadOrStore(span, rows)
	}
	return cached.(primaryLeaf).find(id)
}

func (d *demandView) lookup(name, id string) (*recordValue, error) {
	defer runtime.KeepAlive(d)
	if v, ok, err := d.runLookup(name, id); err != nil {
		return nil, err
	} else if ok {
		if v.Deleted {
			return nil, storage.ErrRecordNotFound
		}
		return v.record()
	}
	return d.baseLookup(name, id)
}
func (d *demandView) baseLookup(name, id string) (*recordValue, error) {
	defer runtime.KeepAlive(d)
	row, err := d.basePrimary(name, id)
	if err != nil {
		return nil, err
	}
	return d.baseRecord(row)
}

func (d *demandView) baseRecord(row primaryRow) (*recordValue, error) {
	var err error
	ref, inline := row.ref, row.inline
	r := &recordValue{Ordinal: row.ordinal, Version: row.version, GraphNodeID: row.node}
	if ref < pageAddress {
		dec := util.BinaryDecoder{Data: inline}
		r.Vector, err = dec.ReadVector()
		if err != nil {
			return nil, err
		}
		r.Metadata, err = dec.ReadMetadata()
		return r, err
	}
	off := ref &^ pageAddress
	j := sort.Search(len(d.Payload), func(j int) bool { return d.Payload[j].Off > off }) - 1
	if j < 0 {
		return nil, fmt.Errorf("invalid payload address")
	}
	span := d.Payload[j]
	page, err := d.checked(span, true)
	if err != nil {
		return nil, err
	}
	if off-span.Off >= span.Size {
		return nil, fmt.Errorf("invalid row offset")
	}
	if _, err := checkPageRow(page[off-span.Off:]); err != nil {
		return nil, err
	}
	r.pages = d.payload
	r.pageOffset = off
	return r, nil
}

type primaryRow struct {
	ordinal, ref  uint32
	version, node uint64
	inline        []byte
}

// Keep only offsets for touched leaves. The mapped bytes contain the
// sorted keys and values, so a full range probe need not copy every ID.
type primaryLeaf struct {
	data    []byte
	offsets []uint32
}

func decodePrimaryLeaf(raw []byte) (primaryLeaf, error) {
	leaf := primaryLeaf{data: raw, offsets: make([]uint32, 0, len(raw)/96)}
	for at := 0; at < len(raw); {
		if len(raw)-at < 28 {
			return primaryLeaf{}, ErrPageCorrupt
		}
		n := int(binary.LittleEndian.Uint32(raw[at:]))
		if n > len(raw)-at-28 {
			return primaryLeaf{}, ErrPageCorrupt
		}
		leaf.offsets = append(leaf.offsets, uint32(at))
		at += 28 + n
		ref := binary.LittleEndian.Uint32(raw[at-4:])
		if ref < pageAddress {
			if int(ref) > len(raw)-at {
				return primaryLeaf{}, ErrPageCorrupt
			}
			at += int(ref)
		}
	}
	return leaf, nil
}

func (l primaryLeaf) find(id string) (primaryRow, error) {
	key := func(i int) []byte {
		buf := l.data[l.offsets[i]:]
		n := binary.LittleEndian.Uint32(buf)
		return buf[4 : 4+n]
	}
	i := sort.Search(len(l.offsets), func(i int) bool { return string(key(i)) >= id })
	if i == len(l.offsets) || string(key(i)) != id {
		return primaryRow{}, storage.ErrRecordNotFound
	}
	return l.row(int(l.offsets[i]) + 4 + len(id)), nil
}

// off follows the key in a leaf validated by decodePrimaryLeaf.
func (l primaryLeaf) row(off int) primaryRow {
	buf := l.data[off:]
	le := binary.LittleEndian
	row := primaryRow{ordinal: le.Uint32(buf), version: le.Uint64(buf[4:]), node: le.Uint64(buf[12:]), ref: le.Uint32(buf[20:])}
	if row.ref < pageAddress {
		row.inline = buf[24 : 24+row.ref]
	}
	return row
}

// Scans, unindexed history and checkpoints need the full directory. Rebuild
// privately from the snapshot and this handle’s committed WAL frontier.
// Graph targets already own the suffix, so scratch has no live targets.
func (e *Engine) materialize() error {
	if !e.paged.Load() {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.materializeLocked()
}

func (e *Engine) materializeLocked() error {
	d := e.demand
	if d == nil {
		return nil
	}
	if e.closed.Load() {
		return fmt.Errorf("database closed")
	}
	s, err := e.readSnapshotRegion(&d.meta)
	if err != nil {
		return err
	}
	for name, c := range s.Collections {
		old := e.state.Collections[name]
		if old == nil {
			return fmt.Errorf("paged collection mismatch")
		}
		c.secondary = old.secondary
	}
	// Build privately so a failed allocation cannot expose half a directory.
	scratch := Engine{oldestRetainedLSN: e.oldestRetainedLSN, state: s, file: e.file, reverseDirectoryLimit: e.reverseDirectoryLimit, commitCatalog: append([]commitEntry(nil), s.CommitCatalog...)}
	// Derived images are independently checksummed. A damaged posting
	// list can be rebuilt from the snapshot before applying the WAL suffix.
	for _, image := range d.TextIndexes {
		span := image.Span
		end := uint64(span.Off) + uint64(span.Size)
		if end <= uint64(len(d.index.data)) {
			scratch.restoreTextIndex(indexBlockEntry{hasAppliedLSN: true, appliedLSN: image.LSN, indexVersion: 1, payload: d.index.data[span.Off:end], payloadChecksum: span.CRC}, d.LSN)
		}
	}
	for _, c := range s.Collections {
		if !c.Deleted {
			c.ensureTextIndexes()
		}
	}
	if e.walAppliedOffset > d.end() {
		if err := scratch.replayWALRange(d.LSN, d.end(), e.walAppliedOffset); err != nil {
			freeStateVectorSlabs(s)
			return err
		}
	}
	// Replay tolerates a torn final append on ordinary open. A covered
	// frontier is already committed and must never be silently shortened
	// when materializing it for an atomic replacement.
	if max(d.LSN, scratch.lastLSN.Load()) < e.lastLSN.Load() {
		freeStateVectorSlabs(s)
		return fmt.Errorf("%w: replay stopped before committed frontier", ErrPageCorrupt)
	}
	if err := scratch.rebuildReverseDirectoryFromRecords(); err != nil {
		freeStateVectorSlabs(s)
		if scratch.reverseDir != nil {
			_ = scratch.reverseDir.close()
		}
		return err
	}
	if e.reverseDir != nil {
		_ = e.reverseDir.close()
	}
	e.reverseDir = scratch.reverseDir
	freeStateVectorSlabs(e.state)
	e.state = s
	e.commitCatalog = scratch.commitCatalog
	e.normalizeCommitCatalogLocked()
	e.initReservedOrdinals()
	e.demand = nil
	e.paged.Store(false)
	return nil
}

type adjacencyPages struct {
	view *demandView
	dir  *graphDirectory
}

func (p adjacencyPages) EdgeCount() uint32 { return p.dir.Count }
func (p adjacencyPages) VisitEdges(node uint64, reverse, all bool, visit func(uint32, storage.GraphRow) error) error {
	defer runtime.KeepAlive(p.view)
	pages := p.dir.Lists[0]
	if reverse {
		pages = p.dir.Lists[1]
	}
	if !all {
		pages = pages[sort.Search(len(pages), func(i int) bool { return pages[i].Last >= node }):]
	}
	for _, page := range pages {
		if !all && page.First > node {
			break
		}
		raw, err := p.view.checked(page.Span, false)
		if err != nil {
			return err
		}
		dec := util.BinaryDecoder{Data: raw}
		for dec.Off < len(raw) {
			pos, err := dec.ReadUint32()
			if err != nil || pos >= p.dir.Count {
				return fmt.Errorf("invalid edge position")
			}
			// Skip unrelated properties without allocating a decoded edge.
			if !all && len(raw)-dec.Off >= 34 {
				start := dec.Off
				at := start
				if reverse {
					at += 8
				}
				if binary.LittleEndian.Uint64(raw[at:]) != node {
					size := int(binary.LittleEndian.Uint32(raw[start+30:]))
					if size > len(raw)-start-34 {
						return ErrPageCorrupt
					}
					dec.Off = start + 34 + size
					continue
				}
			}
			r, err := readGraphRow(&dec, p.view.LSN)
			if err != nil {
				return err
			}
			id := r.Src
			if reverse {
				id = r.Tgt
			}
			if all || id == node {
				if err := visit(pos, r); err != nil {
					return err
				}
			}
		}
	}
	return nil
}
