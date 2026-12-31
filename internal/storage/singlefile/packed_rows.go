package singlefile

import (
	"encoding/binary"
	"runtime"

	"github.com/xDarkicex/libravdb/internal/util"
	"github.com/xDarkicex/memory"
)

// PackedRow references one immutable, vectorless page slot. The directory
// stays GC-visible. Only the wire bytes are owned by the arena.
type PackedRow struct {
	region *pageRegion
	offset uint32
}

func (p *PackedRow) MetadataBytes() []byte {
	r := recordValue{pages: p.region, pageOffset: p.offset}
	return r.pageSlot()[4:]
}

func (p *PackedRow) Fields() map[string]any {
	defer runtime.KeepAlive(p)
	d := util.BinaryDecoder{Data: p.MetadataBytes()}
	m, err := d.ReadMetadata()
	if err != nil {
		panic(err)
	} // generated locally by PackRows
	return m
}

// PackRows takes sorted non-ID column positions and a flat non-null string tape.
func PackRows(cols []string, order []int, values [][]byte) []PackedRow {
	if len(cols) == 0 || len(values)%len(cols) != 0 || len(order) > util.MaxMetadataFields {
		return nil
	}
	n := len(values) / len(cols)
	size := 12 * n
	for _, j := range order {
		if len(cols[j]) == 0 || len(cols[j]) > util.MaxMetadataKeyLen {
			return nil
		}
		size += n * (9 + len(cols[j]))
		for i := j; i < len(values); i += len(cols) {
			if len(values[i]) > util.MaxStringLen {
				return nil
			}
			size += len(values[i])
		}
	}
	if size <= 0 || uint64(size) >= uint64(pageAddress) {
		return nil
	}
	a, err := memory.NewArena(uint64(size)+64, 64)
	if err != nil {
		return nil
	}
	buf, err := memory.ArenaSliceUninitialized[byte](a, size)
	if err != nil {
		_ = a.Free()
		return nil
	}
	enc := util.BinaryEncoder{Buf: buf[:0]}
	region := &pageRegion{}
	rows := make([]PackedRow, n)
	for i := range rows {
		start := len(enc.Buf)
		rows[i] = PackedRow{region, uint32(start)}
		enc.WriteUint32(0)
		enc.WriteUint32(0)
		enc.WriteUint32(uint32(len(order)))
		for _, j := range order {
			enc.WriteString(cols[j])
			enc.WriteTextBytes(values[i*len(cols)+j])
		}
		binary.LittleEndian.PutUint32(enc.Buf[start:], uint32(len(enc.Buf)-start))
	}
	region.data = enc.Buf
	runtime.AddCleanup(region, func(a *memory.Arena) { _ = a.Free() }, a)
	return rows
}

// FreshIDs excludes tombstones, historical rows and demand-loaded bases.
func (c *Collection) FreshIDs(ids []string) bool {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	col := c.engine.state.Collections[c.name]
	if c.closed.Load() || c.engine.closed.Load() || col == nil || col.Deleted || col.demand != nil || len(col.textIndexes) > 0 {
		return false
	}
	for _, id := range ids {
		if col.Records[id] != nil || len(col.HistoricalVersions[id]) != 0 {
			return false
		}
	}
	return true
}
