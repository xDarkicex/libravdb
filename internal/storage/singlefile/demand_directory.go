package singlefile

import (
	"bytes"
	"encoding/binary"
	"encoding/gob"
	"hash/crc32"
	"maps"
	"os"
	"runtime"
	"slices"
	"sort"
	"sync"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// The hint lives outside the header CRC. Its loss only costs a WAL scan.
// A separate chunk kind lets old readers ignore these optional directories.
const directoryChunk = 0x5053
const hintOffset = 512
const legacyDirectoryMagic = "LVRD0001"
const sharedDirectoryMagic = "LVRD0002"
const directoryMagic = "LVRD0003"

// Base is zero only while writing a page local to the new chunk.
type runExtent struct {
	Decoded uint32
	Owner   int64
	Packed  bool
	Level   uint8
	Base    int64
	Span    extent
}

type rowPage struct {
	Owner            int64
	Base             int64
	First, Last      string
	Low, High        uint32
	MinNode, MaxNode uint64
	Span             extent
}
type runDirectory struct {
	pin      *os.File
	rootSize uint32
	Length   uint32
	origin   int64
	pagedRun
	mapping *pageRegion
	cache   sync.Map
}

func encodeRunDirectory(r *pagedRun) ([]byte, error) {
	var data bytes.Buffer
	if len(r.Graph) > 0 {
		if err := r.mergeGraph(nil); err != nil {
			return nil, err
		}
	}
	if len(r.graphData) > 0 {
		p := &r.GraphPages[len(r.GraphPages)-1]
		if err := r.alloc.alloc(r.graphData, &p.Owner, &p.Base, &p.Span); err != nil {
			return nil, err
		}
		if p.Base == 0 {
			data.Write(r.graphData)
		}
	}
	for name, c := range r.Collections {
		// A new page must never span a retained key range.
		retained := c.Pages
		c.Pages = nil
		keys := slices.Sorted(maps.Keys(c.Rows))
		for len(keys) > 0 {
			for len(retained) > 0 && retained[0].Last < keys[0] {
				c.Pages = append(c.Pages, retained[0])
				retained = retained[1:]
			}
			if len(retained) > 0 && retained[0].First <= keys[0] {
				return nil, ErrPageCorrupt
			}
			p := rowPage{First: keys[0], Low: ^uint32(0), MinNode: ^uint64(0)}
			rows := make(map[string]runRow)
			for size := 0; len(keys) > 0 && size < 32768 && (len(retained) == 0 || keys[0] < retained[0].First); {
				id := keys[0]
				keys = keys[1:]
				v := c.Rows[id]
				rows[id] = v
				size += len(id) + len(v.Data) + 64
				p.Last = id
				p.Low = min(p.Low, v.Ordinal)
				p.High = max(p.High, v.Ordinal)
				p.MinNode = min(p.MinNode, v.Node)
				p.MaxNode = max(p.MaxNode, v.Node)
			}
			start := data.Len()
			if err := gob.NewEncoder(&data).Encode(rows); err != nil {
				return nil, err
			}
			p.Span = extent{uint32(start), uint32(data.Len() - start), crc32.Checksum(data.Bytes()[start:], castagnoli)}
			if err := r.alloc.alloc(data.Bytes()[start:], &p.Owner, &p.Base, &p.Span); err != nil {
				return nil, err
			}
			if p.Base != 0 {
				w := &r.alloc.writes[len(r.alloc.writes)-1]
				w.data = bytes.Clone(w.data)
				data.Truncate(start)
			}
			c.Pages = append(c.Pages, p)
		}
		c.Pages = append(c.Pages, retained...)
		c.Rows = nil
		r.Collections[name] = c
	}
	r.Free = r.alloc.finish()
	return encodeRoot(r, &data)
}
func encodeRoot(r *pagedRun, data *bytes.Buffer) ([]byte, error) {
	var root bytes.Buffer
	if err := gob.NewEncoder(&root).Encode(r); err != nil {
		return nil, err
	}
	buf := append([]byte(directoryMagic), make([]byte, 8)...)
	binary.LittleEndian.PutUint32(buf[8:], uint32(root.Len()))
	binary.LittleEndian.PutUint32(buf[12:], crc32.Checksum(root.Bytes(), castagnoli))
	return append(append(buf, root.Bytes()...), data.Bytes()...), nil
}

func (d *demandView) publishHint(f *os.File, off int64) error {
	h := d.hint(off)
	_, err := f.WriteAt(h[:], hintOffset)
	return err
}

func (d *demandView) hint(off int64) [40]byte {
	var h [40]byte
	copy(h[:], directoryMagic)
	binary.LittleEndian.PutUint64(h[8:], uint64(d.end()))
	binary.LittleEndian.PutUint64(h[16:], d.LSN)
	binary.LittleEndian.PutUint64(h[24:], uint64(off))
	binary.LittleEndian.PutUint32(h[32:], d.meta.IndexChecksum)
	binary.LittleEndian.PutUint32(h[36:], crc32.Checksum(h[:36], castagnoli))
	return h
}

func (d *demandView) readDirectories(f *os.File, size int64) {
	var h [40]byte
	if _, err := f.ReadAt(h[:], hintOffset); err == nil {
		d.readHint(f, size, h)
	}
	if len(d.directories) == 0 && d.seal.Base == d.LSN && d.seal.Offset > 0 {
		d.readHint(f, size, d.hint(d.seal.Offset))
	}
}

func (d *demandView) readHint(f *os.File, size int64, h [40]byte) {
	le := binary.LittleEndian
	if (string(h[:8]) != directoryMagic && string(h[:8]) != legacyDirectoryMagic && string(h[:8]) != sharedDirectoryMagic) || le.Uint32(h[36:]) != crc32.Checksum(h[:36], castagnoli) || le.Uint64(h[8:]) != uint64(d.end()) || le.Uint64(h[16:]) != d.LSN || le.Uint32(h[32:]) != d.meta.IndexChecksum {
		return
	}
	pinned := string(h[:8]) == directoryMagic
	legacy := string(h[:8]) == legacyDirectoryMagic
	off := int64(le.Uint64(h[24:]))
	var dirs []*runDirectory
	limit := size
	for off != 0 {
		if off < d.end() || off > limit-32 {
			return
		}
		var b [32]byte
		if _, err := f.ReadAt(b[:], off); err != nil {
			return
		}
		ch := decodeChunkHeader(b[:16])
		end := off + 16 + int64(ch.PayloadLen)
		n := le.Uint32(b[24:])
		if ch.Magic != chunkMagic || ch.Kind != directoryChunk || ch.PayloadLen > maxChunkSize || end > limit || !bytes.Equal(b[16:24], h[:8]) || int64(n)+16 > int64(ch.PayloadLen) {
			return
		}
		if len(dirs) > 0 && end != limit {
			return
		}
		root := make([]byte, n)
		if _, err := f.ReadAt(root, off+32); err != nil || crc32.Checksum(root, castagnoli) != le.Uint32(b[28:]) {
			return
		}
		r := new(runDirectory)
		if gob.NewDecoder(bytes.NewReader(root)).Decode(&r.pagedRun) != nil || r.End != off || r.Start < d.end() || r.Start > off || r.Previous < 0 || r.Previous >= r.Start {
			return
		}
		if !legacy && r.Previous != 0 || legacy && len(r.GraphPages) != 0 {
			return
		}
		if len(dirs) > 0 && dirs[len(dirs)-1].Base != r.LSN {
			return
		}
		if r.Previous == 0 && (r.Start != d.end() || r.Base != d.LSN) {
			return
		}
		start := off + 32 + int64(n)
		if pinned {
			r.pin = pinGeneration(f, off)
			if r.pin == nil {
				return
			}
			r.rootSize = n
		} else if len(r.Free) > 0 {
			return
		}
		// The chunk header itself has no checksum. Derive the frontier
		// independently from the protected directory before skipping any WAL.
		var total uint64
		// Local offsets are relative to the new data section. Shared offsets
		// must be entirely within the already committed prefix.
		bind := func(owner, base *int64, s extent) bool {
			n := int64(s.Off) + int64(s.Size)
			if *base == 0 {
				*base = start
				if pinned {
					*owner = off
				}
				total += uint64(s.Size)
				return n <= end-start
			}
			return !legacy && *base >= d.end() && *base <= off-n
		}
		for _, c := range r.Collections {
			for i := range c.Pages {
				p := &c.Pages[i]
				if !bind(&p.Owner, &p.Base, p.Span) || p.First > p.Last || i > 0 && c.Pages[i-1].Last >= p.First {
					return
				}
			}
		}
		for i := range r.GraphPages {
			p := &r.GraphPages[i]
			if !bind(&p.Owner, &p.Base, p.Span) {
				return
			}
		}
		if total != uint64(end-start) || !r.validFree(max(d.end(), d.seal.End), off) {
			return
		}
		r.origin = d.end()
		if legacy {
			r.origin = start
		}
		if end > r.origin {
			r.mapping = mapSnapshot(f, r.origin, int(end-r.origin))
			if r.mapping == nil {
				return
			}
		}
		for _, p := range r.GraphPages {
			raw := r.region(p)
			if p.Packed {
				data, err := graphBlock(p, raw)
				if err != nil || !r.unpackGraph(data) {
					return
				}
				continue
			}
			var g []runGraph
			if crc32.Checksum(raw, castagnoli) != p.Span.CRC || gob.NewDecoder(bytes.NewReader(raw)).Decode(&g) != nil {
				return
			}
			r.Graph = append(r.Graph, g...)
		}
		runtime.KeepAlive(r)
		r.Length = uint32(ch.PayloadLen)
		dirs = append(dirs, r)
		limit, off = r.Start, r.Previous
	}
	if len(dirs) > 0 {
		d.directories = dirs
		d.replayStart = dirs[0].End + 16 + int64(dirs[0].Length)
	}
}

// Bounds are checked while binding the protected directory.
func (r *runDirectory) region(p runExtent) []byte {
	return r.mapping.data[p.Base-r.origin+int64(p.Span.Off):][:p.Span.Size]
}

func (r *runDirectory) page(d *demandView, p rowPage) (map[string]runRow, error) {
	key := runExtent{Base: p.Base, Span: p.Span}
	if x, ok := r.cache.Load(key); ok {
		return x.(map[string]runRow), nil
	}
	defer runtime.KeepAlive(r)
	s := p.Span
	if r.mapping != nil {
		raw := r.region(key)
		var rows map[string]runRow
		if crc32.Checksum(raw, castagnoli) == s.CRC && gob.NewDecoder(bytes.NewReader(raw)).Decode(&rows) == nil {
			x, _ := r.cache.LoadOrStore(key, rows)
			return x.(map[string]runRow), nil
		}
	}
	d.corrupt.Store(true)
	return nil, ErrPageCorrupt
}

func (d *demandView) runLookup(name, id string) (runRow, bool, error) {
	for _, r := range d.directories {
		pages := r.Collections[name].Pages
		i := sort.Search(len(pages), func(i int) bool { return pages[i].Last >= id })
		if i == len(pages) || pages[i].First > id {
			continue
		}
		rows, err := r.page(d, pages[i])
		if err != nil {
			return runRow{}, false, err
		}
		if v, ok := rows[id]; ok {
			return v, true, nil
		}
	}
	if c := d.Collections[name]; c != nil {
		v, ok := c.Deleted[id]
		return v, ok, nil
	}
	return runRow{}, false, nil
}

func (v runRow) record() (*recordValue, error) {
	row := &recordValue{Version: v.Version, CreatedLSN: v.Created, UpdatedLSN: v.Updated, GraphNodeID: v.Node, Ordinal: v.Ordinal, Deleted: v.Deleted}
	if !v.Deleted {
		dec := util.BinaryDecoder{Data: v.Data}
		var err error
		row.Vector, err = dec.ReadVector()
		if err != nil {
			return nil, err
		}
		row.Metadata, err = dec.ReadMetadata()
		if err != nil {
			return nil, err
		}
	}
	return row, nil
}

func (d *demandView) runIdentity(name string, ord uint32, node uint64) (string, string, error) {
	for _, r := range d.directories {
		if node != 0 && slices.Contains(r.Tombstones, node) {
			return "", "", storage.ErrTombstonedGraphNodeID
		}
		for n, c := range r.Collections {
			if node == 0 && n != name {
				continue
			}
			if node == 0 && slices.Contains(c.Holes, ord) {
				return "", "", storage.ErrRecordNotFound
			}
			for _, p := range c.Pages {
				if node == 0 && (ord < p.Low || ord > p.High) || node != 0 && (node < p.MinNode || node > p.MaxNode) {
					continue
				}
				rows, err := r.page(d, p)
				if err != nil {
					return "", "", err
				}
				for id, v := range rows {
					if node == 0 && v.Ordinal == ord || node != 0 && v.Node == node {
						if v.Deleted {
							return "", "", storage.ErrTombstonedGraphNodeID
						}
						return n, id, nil
					}
				}
			}
		}
	}
	if node != 0 {
		if slices.Contains(d.Tombstones, node) {
			return "", "", storage.ErrTombstonedGraphNodeID
		}
		return d.identify(d.Nodes, node)
	}
	return d.identify(d.Collections[name].Ordinals, uint64(ord))
}

func (d *demandView) changedRows(name string) (map[string]runRow, error) {
	out := make(map[string]runRow)
	for _, r := range d.directories {
		for _, p := range r.Collections[name].Pages {
			rows, err := r.page(d, p)
			if err != nil {
				return nil, err
			}
			for id, v := range rows {
				if _, ok := out[id]; !ok {
					out[id] = v
				}
			}
		}
	}
	return out, nil
}
