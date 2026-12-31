package singlefile

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/gob"
	"hash/crc32"
	"maps"
	"slices"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// The final, anonymous index entry is optional. Its footer locates a small
// independently protected root without scanning the index block. All offsets
// are relative to the index payload except the v10 payload page table.
const (
	demandMagic        = "LVPG0001"
	demandHistoryMagic = "LVPG0002"
	demandType         = 253
	// Persisted IndexType for an ordered primary tree.
	demandBTree = 3
	// Name length, type, version, LSN and payload length.
	entryHeaderSize = 2 + 1 + 2 + 8 + 4
)

type extent struct{ Off, Size, CRC uint32 }
type leaf struct {
	First string
	Span  extent
}
type pagedCollection struct {
	CreatedPages                []extent
	Versions                    []versionLeaf
	Deleted                     map[string]runRow
	Config                      storage.CollectionConfig
	ID, Created, Updated, Count uint64
	Next                        uint32
	Primary                     []leaf
	Ordinals                    []extent
	Tree                        extent
}
type graphLeaf struct {
	First, Last uint64
	Span        extent
}
type graphDirectory struct {
	Tail  []storage.GraphRow
	Count uint32
	Lists [2][]graphLeaf
}
type textExtent struct {
	Span extent
	LSN  uint64
}
type demandRoot struct {
	TextIndexes                                                       []textExtent
	CommitPages                                                       []commitLeaf
	Tombstones                                                        []uint64
	LSN, Tx, NextNode, NextCollection, GraphBytes, Oldest, CatalogLSN uint64
	SnapshotCRC                                                       uint32
	Catalog                                                           []byte
	Kinds                                                             map[string]uint8
	Undirected                                                        map[string]bool
	Last                                                              commitEntry
	Collections                                                       map[string]*pagedCollection
	Nodes                                                             []extent
	Payload                                                           []extent
	Secondary                                                         []extent
	Graph                                                             map[string]*graphDirectory
}
type demandBuilder struct {
	root     demandRoot
	start    int
	buffers  *checkpointBuffers
	data     checkpointParts
	page     []byte
	limit    int
	overflow bool
}

// Pack small extents into arena slabs. Extents can cross a slab boundary
// because readers use logical offsets from the start of the index block.
func (b *demandBuilder) appendBytes(data []byte) {
	if b.overflow || len(data) > b.limit-b.data.size-len(b.page) {
		b.overflow = true
		return
	}
	for len(data) > 0 {
		if len(b.page) == cap(b.page) {
			b.data.push(b.page)
			size := 4 << 20
			if b.data.size == 0 && len(data) < 64<<10 {
				size = 64 << 10
			}
			b.page = b.buffers.reserve(min(size, b.limit-b.data.size))
		}
		n := min(len(data), cap(b.page)-len(b.page))
		b.page = append(b.page, data[:n]...)
		data = data[n:]
	}
}

func (b *demandBuilder) add(data []byte) extent {
	s := extent{uint32(b.start + b.data.size + len(b.page)), uint32(len(data)), crc32.Checksum(data, castagnoli)}
	b.appendBytes(data)
	return s
}

const slotsPerPage = 2048

func (b *demandBuilder) slots(ids []uint64) []extent {
	var pages []extent
	var enc util.BinaryEncoder
	enc.Buf = make([]byte, 0, 8*min(len(ids), slotsPerPage))
	for batch := range slices.Chunk(ids, slotsPerPage) {
		enc.Buf = enc.Buf[:0]
		for _, id := range batch {
			enc.WriteUint64(id)
		}
		pages = append(pages, b.add(enc.Buf))
	}
	return pages
}

// A locator packs a collection number, primary leaf number and byte offset.
// Payloads already in v10 pages are referenced directly, never copied.
func (b *demandBuilder) records(s *persistedState, snapshot []byte, layout snapshotLayout) bool {
	b.root.Tombstones = s.TombstonedGraphNodeIDs
	if s.NextGraphNodeID > uint64(len(snapshot))/8 || s.NextGraphNodeID > 1<<26 {
		return false
	}
	var scratch checkpointBuffers
	defer scratch.release()
	zeroed := func(n int) []uint64 {
		v := reserveColumn[uint64](&scratch, n)[:n]
		clear(v)
		return v
	}
	nodes := zeroed(int(s.NextGraphNodeID) + 1)
	var off uint32
	for _, name := range slices.Sorted(maps.Keys(s.Collections)) {
		c := s.Collections[name]
		if c.Deleted || c.ID == 0 || c.ID > 65535 || uint64(c.NextOrdinal) > uint64(c.recordCount())*4+4096 || c.Config.IndexType != demandBTree {
			return false
		}
		pc := &pagedCollection{Config: c.Config, ID: c.ID, Created: c.CreatedLSN, Updated: c.UpdatedLSN, Next: c.NextOrdinal, Count: c.LiveCount}
		b.root.Collections[name] = pc
		ord := zeroed(int(c.NextOrdinal) + 1)
		created := zeroed(int(c.NextOrdinal))
		var page util.BinaryEncoder
		var first string
		flush := func() {
			if len(page.Buf) > 0 {
				pc.Primary = append(pc.Primary, leaf{first, b.add(page.Buf)})
				page.Buf = page.Buf[:0]
			}
		}
		part, ok := layout[c]
		if !ok || len(part.ids) != c.recordCount() {
			return false
		}
		for _, id := range part.ids {
			r := c.record(id, &recordValue{})
			external := r.externalPayload()
			ref := off
			if external {
				if int(off)+pageHeader+4 > len(snapshot) {
					return false
				}
				off += binary.LittleEndian.Uint32(snapshot[pageHeader+off:])
			}
			if r.Deleted {
				// Reinsertions need the original version and ordinal even when
				// no live primary leaf contains this key.
				if pc.Deleted == nil {
					pc.Deleted = make(map[string]runRow)
				}
				pc.Deleted[id] = runRow{Version: r.Version, Created: r.CreatedLSN, Updated: r.UpdatedLSN, Node: r.GraphNodeID, Ordinal: r.Ordinal, Deleted: true}
				continue
			}
			if len(page.Buf) >= 16384 {
				flush()
			}
			if len(page.Buf) == 0 {
				first = id
			}
			if len(pc.Primary) >= 1<<24 || r.GraphNodeID == 0 || r.GraphNodeID >= uint64(len(nodes)) || r.Ordinal >= c.NextOrdinal {
				return false
			}
			loc := c.ID<<48 | uint64(len(pc.Primary))<<24 | uint64(len(page.Buf))
			if nodes[r.GraphNodeID] != 0 || ord[r.Ordinal] != 0 {
				return false
			}
			nodes[r.GraphNodeID] = loc
			ord[r.Ordinal] = loc
			created[r.Ordinal] = r.CreatedLSN
			page.WriteString(id)
			page.WriteUint32(r.Ordinal)
			page.WriteUint64(r.Version)
			page.WriteUint64(r.GraphNodeID)
			if external {
				page.WriteUint32(ref | pageAddress)
			} else {
				at := len(page.Buf)
				page.WriteUint32(0)
				if r.writePayload(&page) != nil {
					return false
				}
				binary.LittleEndian.PutUint32(page.Buf[at:], uint32(len(page.Buf)-at-4))
			}
		}
		flush()
		pc.Ordinals = b.slots(ord)
		pc.CreatedPages = b.slots(created)
	}
	if off != binary.LittleEndian.Uint32(snapshot[1:]) {
		return false
	}
	b.root.Nodes = b.slots(nodes)
	table := snapshot[pageHeader+off:]
	var prev uint32
	for range binary.LittleEndian.Uint32(snapshot[5:]) {
		end := binary.LittleEndian.Uint32(table)
		b.root.Payload = append(b.root.Payload, extent{prev, end - prev, binary.LittleEndian.Uint32(table[4:])})
		table = table[8:]
		prev = end
	}
	return true
}

// The image is already in graph-row wire format. Sort ordinal columns
// against borrowed row offsets, then copy the exact encoded record once.
// Only the suffix after the first non-add needs materialization for gob.
func (b *demandBuilder) graph(d *util.BinaryDecoder) bool {
	owner, err := d.ReadString()
	if err != nil {
		return false
	}
	count, err := d.ReadUint32()
	if err != nil || !validGraphCount(count, len(d.Data)-d.Off) {
		return false
	}
	var scratch checkpointBuffers
	defer scratch.release()
	offsets := reserveColumn[uint32](&scratch, int(count)+1)
	dir := &graphDirectory{}
	end := d.Off
	for i := uint32(0); i < count; i++ {
		start := d.Off
		r, err := borrowGraphRow(d, b.root.LSN)
		if err != nil {
			return false
		}
		if dir.Tail != nil || r.Op != storage.GraphAdd {
			dir.Tail = append(dir.Tail, r)
			continue
		}
		offsets = append(offsets, uint32(start))
		end = d.Off
	}
	dir.Count = uint32(len(offsets))
	b.root.Graph[owner] = dir
	if dir.Count == 0 {
		return true
	}
	offsets = append(offsets, uint32(end))
	b.graphPages(&scratch, dir, d.Data, offsets)
	return !b.overflow
}

func (b *demandBuilder) graphPages(scratch *checkpointBuffers, dir *graphDirectory, raw []byte, offsets []uint32) {
	n := int(dir.Count)
	order := reserveColumn[uint32](scratch, n)[:n]
	keys := reserveColumn[uint64](scratch, n)[:n]
	for i := range order {
		order[i] = uint32(i)
	}
	var counts []uint32
	for direction := range 2 {
		var highest uint64
		for i := range keys {
			keys[i] = binary.LittleEndian.Uint64(raw[int(offsets[i])+8*direction:])
			highest = max(highest, keys[i])
		}
		// Stable counting order preserves the row number tie-break. Bound
		// scratch by edge count even for sparse or externally assigned IDs.
		if n >= 4096 && highest < uint64(n) {
			if counts == nil {
				counts = reserveColumn[uint32](scratch, n)[:n]
			}
			denseGraphOrder(order, keys, counts[:highest+1])
			dir.Lists[direction] = b.graphLeaves(order, keys, raw, offsets)
			continue
		}
		slices.SortFunc(order, func(i, j uint32) int {
			if c := cmp.Compare(keys[i], keys[j]); c != 0 {
				return c
			}
			return cmp.Compare(i, j)
		})
		dir.Lists[direction] = b.graphLeaves(order, keys, raw, offsets)
	}
}

func (b *demandBuilder) graphLeaves(order []uint32, keys []uint64, raw []byte, offsets []uint32) []graphLeaf {
	var leaves []graphLeaf
	var first uint64
	var page []byte
	for pos, i := range order {
		if len(page) == 0 {
			first = keys[i]
		}
		page = binary.LittleEndian.AppendUint32(page, i)
		page = append(page, raw[offsets[i]:offsets[i+1]]...)
		if len(page) >= 16384 || pos == len(order)-1 {
			leaves = append(leaves, graphLeaf{first, keys[i], b.add(page)})
			if b.overflow {
				return nil
			}
			page = page[:0]
		}
	}
	return leaves
}

func (e *Engine) demandPayload(buffers *checkpointBuffers, snapshot []byte, entries []indexBlockEntry, graphBytes int, hasGraph bool, layout snapshotLayout) *checkpointParts {
	if len(snapshot) < pageHeader {
		return nil
	}
	size := indexBlockSize(entries)
	s := e.state
	limit := min(maxIndexEntrySize, maxChunkSize-size-entryHeaderSize-4)
	if limit <= 0 {
		return nil
	}
	b := demandBuilder{start: size + entryHeaderSize, buffers: buffers, limit: limit}
	b.root = demandRoot{
		LSN: e.lastLSN.Load(), Tx: e.lastTxID.Load(), NextNode: s.NextGraphNodeID,
		NextCollection: s.NextCollectionID, Oldest: s.OldestRetainedLSN,
		CatalogLSN: s.SQLCatalogLSN, Catalog: e.catalogData,
		Kinds: s.EdgeKinds, Undirected: s.UndirectedEdgeKinds,
		SnapshotCRC: crc32.Checksum(snapshot, castagnoli), GraphBytes: uint64(graphBytes),
		Collections: make(map[string]*pagedCollection), Graph: make(map[string]*graphDirectory),
	}
	if n := len(s.CommitCatalog); n > 0 {
		b.root.Last = s.CommitCatalog[n-1]
	}
	if !b.records(s, snapshot, layout) || !b.snapshotHistory(s, snapshot, layout) {
		return nil
	}
	if !b.attachEntries(entries, size, hasGraph) {
		return nil
	}
	return b.finish()
}

func (b *demandBuilder) attachEntries(entries []indexBlockEntry, size int, hasGraph bool) bool {
	pos := 12
	for _, entry := range entries {
		pos += entryHeaderSize + len(entry.name)
		span := extent{uint32(pos), uint32(len(entry.payload)), entry.payloadChecksum}
		pos += len(entry.payload) + 4
		if !b.attachEntry(entry, span) {
			return false
		}
	}
	if pos != size || hasGraph && len(b.root.Graph) == 0 {
		return false
	}
	for _, c := range b.root.Collections {
		if c.Tree.Size == 0 {
			return false
		}
	}
	return true
}

func (b *demandBuilder) attachEntry(entry indexBlockEntry, span extent) bool {
	switch entry.indexType {
	case bm25Type:
		b.root.TextIndexes = append(b.root.TextIndexes, textExtent{span, entry.appliedLSN})
	case secondaryType:
		b.root.Secondary = append(b.root.Secondary, span)
	case graphImageType:
		return b.attachGraph(entry)
	default:
		c := b.root.Collections[entry.name]
		if c == nil || entry.indexType != demandBTree || entry.indexVersion != 1 || !entry.hasAppliedLSN || entry.appliedLSN != b.root.LSN {
			return false
		}
		c.Tree = span
	}
	return true
}

func (b *demandBuilder) attachGraph(entry indexBlockEntry) bool {
	if !validGraphEntry(entry, b.root.LSN) {
		return false
	}
	d := util.BinaryDecoder{Data: entry.payload, Off: 16}
	for d.Off < len(d.Data) {
		if !b.graph(&d) {
			return false
		}
	}
	return true
}

func (b *demandBuilder) finish() *checkpointParts {
	var root bytes.Buffer
	if gob.NewEncoder(&root).Encode(b.root) != nil {
		return nil
	}
	span := b.add(root.Bytes())
	var footer [16]byte
	binary.LittleEndian.PutUint32(footer[:], span.Size)
	binary.LittleEndian.PutUint32(footer[4:], span.CRC)
	copy(footer[8:], b.magic())
	b.appendBytes(footer[:])
	if b.overflow {
		return nil
	}
	b.data.push(b.page)
	return &b.data
}

func (b *demandBuilder) magic() string {
	// Older readers must fall back to the authoritative snapshot and
	// graph WAL rather than silently ignoring the additional root fields.
	magic := demandMagic
	if len(b.root.Tombstones) > 0 {
		magic = demandHistoryMagic
	}
	for _, c := range b.root.Collections {
		if len(c.Deleted) > 0 {
			magic = demandHistoryMagic
		}
	}
	for _, g := range b.root.Graph {
		if len(g.Tail) > 0 {
			magic = demandHistoryMagic
		}
	}
	return magic
}

func denseGraphOrder(order []uint32, keys []uint64, counts []uint32) {
	clear(counts)
	for _, k := range keys {
		counts[k]++
	}
	var offset uint32
	for i, n := range counts {
		counts[i] = offset
		offset += n
	}
	for i, k := range keys {
		order[counts[k]] = uint32(i)
		counts[k]++
	}
}
