package singlefile

import (
	"bytes"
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
	root  demandRoot
	start int
	data  util.BinaryEncoder
}

func (b *demandBuilder) add(data []byte) extent {
	s := extent{uint32(b.start + len(b.data.Buf)), uint32(len(data)), crc32.Checksum(data, castagnoli)}
	b.data.Buf = append(b.data.Buf, data...)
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
	nodes := make([]uint64, s.NextGraphNodeID+1)
	var off uint32
	for _, name := range slices.Sorted(maps.Keys(s.Collections)) {
		c := s.Collections[name]
		if c.Deleted || c.ID == 0 || c.ID > 65535 || uint64(c.NextOrdinal) > uint64(len(c.Records))*4+4096 || c.Config.IndexType != demandBTree {
			return false
		}
		pc := &pagedCollection{Config: c.Config, ID: c.ID, Created: c.CreatedLSN, Updated: c.UpdatedLSN, Next: c.NextOrdinal, Count: c.LiveCount}
		b.root.Collections[name] = pc
		ord := make([]uint64, int(c.NextOrdinal)+1)
		created := make([]uint64, c.NextOrdinal)
		var page util.BinaryEncoder
		var first string
		flush := func() {
			if len(page.Buf) > 0 {
				pc.Primary = append(pc.Primary, leaf{first, b.add(page.Buf)})
				page.Buf = page.Buf[:0]
			}
		}
		part, ok := layout[c]
		if !ok || len(part.ids) != len(c.Records) {
			return false
		}
		for _, id := range part.ids {
			r := c.Records[id]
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

func (b *demandBuilder) graph(owner string, rows []storage.GraphRow) bool {
	// A drop or removal must see the preceding adjacency. Keep the
	// add-only prefix paged and replay the suffix in original order.
	dir := &graphDirectory{}
	if i := slices.IndexFunc(rows, func(r storage.GraphRow) bool { return r.Op != storage.GraphAdd }); i >= 0 {
		dir.Tail = rows[i:]
		rows = rows[:i]
	}
	dir.Count = uint32(len(rows))
	b.root.Graph[owner] = dir
	order := make([]int, len(rows))
	for i := range rows {
		order[i] = i
	}
	for direction := range 2 {
		endpoint := func(i int) uint64 {
			if direction == 0 {
				return rows[i].Src
			}
			return rows[i].Tgt
		}
		slices.SortFunc(order, func(i, j int) int {
			a, z := endpoint(i), endpoint(j)
			if a < z {
				return -1
			}
			if a > z {
				return 1
			}
			return i - j
		})
		var enc util.BinaryEncoder
		var first uint64
		for pos, i := range order {
			if len(enc.Buf) == 0 {
				first = endpoint(i)
			}
			r := rows[i]
			enc.WriteUint32(uint32(i))
			enc.WriteUint64(r.Src)
			enc.WriteUint64(r.Tgt)
			enc.WriteUint64(r.LSN)
			enc.WriteFloat32(r.Weight)
			enc.AppendByte(r.Kind)
			enc.AppendByte(r.Op)
			enc.WriteBytes(r.Data)
			if len(enc.Buf) >= 16384 || pos == len(order)-1 {
				dir.Lists[direction] = append(dir.Lists[direction], graphLeaf{first, endpoint(i), b.add(enc.Buf)})
				enc.Buf = enc.Buf[:0]
			}
		}
	}
	return true
}

func (e *Engine) demandEntries(snapshot []byte, entries []indexBlockEntry, graphBytes int, hasGraph bool, layout snapshotLayout) []indexBlockEntry {
	if len(snapshot) < pageHeader {
		return entries
	}
	size := indexBlockSize(entries)
	s := e.state
	b := demandBuilder{start: size + entryHeaderSize}
	// Reserve space for the primary keys, ordinal and graph directories.
	// Bound speculative allocation for large or unsupported checkpoints.
	b.data.Buf = make([]byte, 0, min(32<<20, size*2))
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
		return entries
	}
	pos := 12
	for _, entry := range entries {
		pos += entryHeaderSize + len(entry.name)
		span := extent{uint32(pos), uint32(len(entry.payload)), entry.payloadChecksum}
		pos += len(entry.payload) + 4
		switch entry.indexType {
		case bm25Type:
			b.root.TextIndexes = append(b.root.TextIndexes, textExtent{span, entry.appliedLSN})
		case secondaryType:
			b.root.Secondary = append(b.root.Secondary, span)
		case graphImageType:
			if !validGraphEntry(entry, b.root.LSN) {
				return entries
			}
			d := util.BinaryDecoder{Data: entry.payload, Off: 16}
			for d.Off < len(d.Data) {
				name, rows, err := readGraphOwner(&d, b.root.LSN)
				if err != nil || !b.graph(name, rows) {
					return entries
				}
			}
		default:
			c := b.root.Collections[entry.name]
			if c == nil || entry.indexType != demandBTree || entry.indexVersion != 1 || !entry.hasAppliedLSN || entry.appliedLSN != b.root.LSN {
				return entries
			}
			c.Tree = span
		}
	}
	if pos != size || hasGraph && len(b.root.Graph) == 0 {
		return entries
	}
	for _, c := range b.root.Collections {
		if c.Tree.Size == 0 {
			return entries
		}
	}
	var root bytes.Buffer
	if gob.NewEncoder(&root).Encode(b.root) != nil {
		return entries
	}
	span := b.add(root.Bytes())
	b.data.WriteUint32(span.Size)
	b.data.WriteUint32(span.CRC)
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
	b.data.Buf = append(b.data.Buf, magic...)
	extra := indexBlockEntry{indexType: demandType, indexVersion: 1, payload: b.data.Buf, payloadChecksum: crc32.Checksum(b.data.Buf, castagnoli)}
	if !fitsGraph(entries, extra) {
		return entries
	}
	return append(entries, extra)
}
