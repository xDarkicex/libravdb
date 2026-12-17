package singlefile

import (
	"math"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/memory"
)

// Derived live data only. Engine.mu protects publication, growth and release.
// Limit both field count and ID span so sparse graphs cannot force large maps.
type graphColumn struct {
	arena         *memory.Arena
	values        []int64
	valid, floats []uint64
}

func (c *graphColumn) grow(n int) bool {
	size := max(256, len(c.values))
	for size < n {
		size *= 2
	}
	arena, err := memory.NewArena(uint64(size)*8+uint64(size)/4+192, 64)
	if err != nil {
		return false
	}
	values, e1 := memory.ArenaSlice[int64](arena, size)
	masks, e2 := memory.ArenaSlice[uint64](arena, size/32)
	if e1 != nil || e2 != nil {
		_ = arena.Free()
		return false
	}
	values, masks = values[:size], masks[:size/32]
	valid, floats := masks[:size/64], masks[size/64:]
	copy(values, c.values)
	copy(valid, c.valid)
	copy(floats, c.floats)
	if c.arena != nil {
		_ = c.arena.Free()
	}
	*c = graphColumn{arena, values, valid, floats}
	return true
}

// Keep only ordinal+1 off heap. String ownership stays with ordinalToID.
// Zero denotes a hole, a deleted record or an unsupported node.
type graphOrdinals struct {
	arena *memory.Arena
	slots []uint32
}

func (o *graphOrdinals) put(node uint64, ordinal uint32) {
	if node >= uint64(len(o.slots)) {
		size := max(256, len(o.slots))
		for size <= int(node) {
			size *= 2
		}
		arena, err := memory.NewArena(uint64(size)*4+64, 64)
		if err != nil {
			return
		}
		slots, err := memory.ArenaSlice[uint32](arena, size)
		if err != nil {
			_ = arena.Free()
			return
		}
		slots = slots[:size]
		copy(slots, o.slots)
		if o.arena != nil {
			_ = o.arena.Free()
		}
		o.slots, o.arena = slots, arena
	}
	o.slots[node] = ordinal + 1
}

func (c *persistedCollection) freeGraphColumns() {
	if c.graphIDs.arena != nil {
		_ = c.graphIDs.arena.Free()
		c.graphIDs = graphOrdinals{}
	}
	for _, col := range c.graphColumns {
		if col.arena != nil {
			_ = col.arena.Free()
		}
	}
	c.graphColumns = nil
}

func (c *persistedCollection) invalidateNumber(node uint64) {
	if node < uint64(len(c.graphIDs.slots)) {
		c.graphIDs.slots[node] = 0
	}
	for _, col := range c.graphColumns {
		if node < uint64(len(col.values)) {
			col.valid[node>>6] &^= 1 << (node & 63)
		}
	}
}

func (c *persistedCollection) indexNumbers(node uint64, ordinal uint32, metadata map[string]any) {
	if c.complexGraphRows {
		if c.graphColumns != nil || c.graphIDs.arena != nil {
			c.freeGraphColumns()
		}
		return
	}
	if node == 0 || node > 2*uint64(len(c.Records))+256 || node >= 1<<30 {
		return
	}
	c.graphIDs.put(node, ordinal)
	for key, v := range metadata {
		var bits int64
		floating := false
		switch x := v.(type) {
		case int:
			bits = int64(x)
		case int32:
			bits = int64(x)
		case int64:
			bits = x
		case uint64:
			if x > math.MaxInt64 {
				continue
			}
			bits = int64(x)
		case float32:
			bits = int64(math.Float64bits(float64(x)))
			floating = true
		case float64:
			bits = int64(math.Float64bits(x))
			floating = true
		default:
			continue
		}
		col := c.graphColumns[key]
		if col == nil {
			if len(c.graphColumns) >= 4 {
				continue
			}
			if c.graphColumns == nil {
				c.graphColumns = make(map[string]*graphColumn)
			}
			col = &graphColumn{}
			c.graphColumns[key] = col
		}
		if node >= uint64(len(col.values)) && !col.grow(int(node)+1) {
			continue
		}
		col.values[node] = bits
		mask := uint64(1) << (node & 63)
		col.valid[node>>6] |= mask
		if floating {
			col.floats[node>>6] |= mask
		} else {
			col.floats[node>>6] &^= mask
		}
	}
}

func (e *Engine) ReadGraphNumbers(collection, key string, snapshot uint64, dst *storage.GraphNumbers, n int) {
	dst.Valid, dst.Floats = 0, 0
	clear(dst.IDs[:])
	e.mu.RLock()
	defer e.mu.RUnlock()
	if n < 1 || n > len(dst.Nodes) || len(e.commitCatalog) == 0 || e.commitCatalog[len(e.commitCatalog)-1].LSN != snapshot || snapshot < e.oldestRetainedLSN {
		return
	}
	c := e.state.Collections[collection]
	if c == nil || c.Deleted {
		return
	}
	col := c.graphColumns[key]
	for i, node := range dst.Nodes[:n] {
		if node < uint64(len(c.graphIDs.slots)) {
			ord := c.graphIDs.slots[node]
			if ord != 0 && uint64(ord) <= uint64(len(c.ordinalToID)) {
				dst.IDs[i] = c.ordinalToID[ord-1]
			}
		}
		if col == nil || key == "" {
			continue
		}
		mask := uint64(1) << (node & 63)
		if node >= uint64(len(col.values)) || col.valid[node>>6]&mask == 0 {
			continue
		}
		dst.Values[i] = col.values[node]
		dst.Valid |= 1 << i
		if col.floats[node>>6]&mask != 0 {
			dst.Floats |= 1 << i
		}
	}
}
