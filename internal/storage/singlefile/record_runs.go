package singlefile

import (
	"hash/maphash"
	"math"
	"runtime"
	"sort"
	"sync"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/memory"
)

// Immutable fresh puts have consecutive ordinals, one commit LSN and one
// page region. Only numeric offsets live in the arena. IDs can escape via
// public results, so each run owns a single Go string for their bytes.
type recordRun struct {
	ids   string
	pages *pageRegion
	slots []runSlot
	lsn   uint64
	first uint32
}

type runSlot struct {
	node                     uint64
	start, end, offset, size uint32
}

func (r *recordRun) id(i int) string {
	s := r.slots[i]
	id := r.ids[s.start:s.end]
	runtime.KeepAlive(r)
	return id
}

func (r *recordRun) read(i int, dst *recordValue) {
	s := r.slots[i]
	*dst = recordValue{pages: r.pages, pageOffset: s.offset, payloadSize: s.size, Version: 1, CreatedLSN: r.lsn, UpdatedLSN: r.lsn, Ordinal: r.first + uint32(i), GraphNodeID: s.node}
	runtime.KeepAlive(r)
}

// A snapshot takes a fixed prefix of runs. Later inserts can share the
// append-only hash index, but positions beyond that prefix are invisible.
// Each slot holds a 10-bit hash tag, a 22-bit one-based run number and
// a 32-bit row number. At least 1024 rows per run fit the ordinal space.
type recordRuns struct {
	low, high string
	blocks    []*recordRun
	index     *runIndex
	count     int
	promoted  int
}

type runIndex struct {
	mu    sync.RWMutex
	seed  maphash.Seed
	table *runTable
}

type runTable struct {
	slots   []uint64
	arena   *memory.Arena
	cleanup runtime.Cleanup
}

const runTag uint64 = 0xffc0000000000000

func (t *runTable) put(hash, pos uint64) {
	mask := uint64(len(t.slots) - 1)
	for i := hash & mask; ; i = (i + 1) & mask {
		if t.slots[i] == 0 {
			t.slots[i] = pos | (hash & runTag)
			return
		}
	}
}

func (d *recordRuns) append(r *recordRun) bool {
	if d.index == nil {
		d.index = &runIndex{seed: maphash.MakeSeed()}
	}
	x := d.index
	x.mu.Lock()
	defer x.mu.Unlock()
	needed := uint64(d.count) + uint64(len(r.slots))
	if needed > math.MaxUint32 || len(d.blocks) >= (1<<22)-1 {
		return false
	}
	if x.table == nil || needed*4 > uint64(len(x.table.slots))*3 {
		size := uint64(2048)
		for size*3 < needed*4 {
			size *= 2
		}
		a, err := memory.NewArena(size*8+64, 64)
		if err != nil {
			return false
		}
		slots, err := memory.ArenaSlice[uint64](a, int(size))
		if err != nil {
			_ = a.Free()
			return false
		}
		t := &runTable{slots: slots[:size], arena: a}
		t.cleanup = runtime.AddCleanup(t, func(a *memory.Arena) { _ = a.Free() }, a)
		for j, b := range d.blocks {
			for i := range b.slots {
				t.put(maphash.String(x.seed, b.id(i)), uint64(j+1)<<32|uint64(i))
			}
		}
		if old := x.table; old != nil {
			old.cleanup.Stop()
			_ = old.arena.Free()
			runtime.KeepAlive(old)
		}
		x.table = t
	}
	base := uint64(len(d.blocks)+1) << 32
	for i := range r.slots {
		x.table.put(maphash.String(x.seed, r.id(i)), base|uint64(i))
	}
	if first := r.id(0); d.count == 0 || first < d.low {
		d.low = first
	}
	if last := r.id(len(r.slots) - 1); last > d.high {
		d.high = last
	}
	d.blocks = append(d.blocks, r)
	d.count += len(r.slots)
	return true
}

func (d *recordRuns) find(id string, dst *recordValue) *recordValue {
	if id < d.low || id > d.high {
		return nil
	}
	x := d.index
	x.mu.RLock()
	defer x.mu.RUnlock()
	slots := x.table.slots
	mask := uint64(len(slots) - 1)
	hash := maphash.String(x.seed, id)
	for i := hash & mask; ; i = (i + 1) & mask {
		pos := slots[i]
		if pos == 0 {
			return nil
		}
		if pos&runTag != hash&runTag {
			continue
		}
		j, k := int((pos&^runTag)>>32)-1, int(uint32(pos))
		if j < len(d.blocks) && d.blocks[j].id(k) == id {
			d.blocks[j].read(k, dst)
			return dst
		}
	}
}

// Mutable entries, including tombstones, shadow their immutable originals.
func (c *persistedCollection) record(id string, dst *recordValue) *recordValue {
	if r := c.Records[id]; r != nil || c.runs.count == 0 {
		return r
	}
	return c.runs.find(id, dst)
}

func (c *persistedCollection) mutableRecord(id string) *recordValue {
	if r := c.Records[id]; r != nil || c.runs.count == 0 {
		return r
	}
	if r := c.runs.find(id, new(recordValue)); r != nil {
		c.Records[id] = r
		c.runs.promoted++
		return r
	}
	return nil
}

func (c *persistedCollection) recordCount() int {
	return len(c.Records) + c.runs.count - c.runs.promoted
}

// The yielded header is borrowed until the next iteration.
func (c *persistedCollection) allRecords(yield func(string, *recordValue) bool) {
	for id, r := range c.Records {
		if !yield(id, r) {
			return
		}
	}
	var tmp recordValue
	for _, b := range c.runs.blocks {
		for i := range b.slots {
			id := b.id(i)
			if c.Records[id] != nil {
				continue
			}
			b.read(i, &tmp)
			if !yield(id, &tmp) {
				return
			}
		}
	}
}

func (c *persistedCollection) ordinalLimit() int {
	if c.runs.count == 0 {
		return len(c.ordinalToID)
	}
	return int(c.NextOrdinal)
}

func (c *persistedCollection) ordinalID(ord uint32) string {
	if c.runs.count != 0 {
		if id, ok := c.changedOrdinals[ord]; ok {
			return id
		}
		blocks := c.runs.blocks
		i := sort.Search(len(blocks), func(i int) bool { return blocks[i].first > ord })
		if i > 0 {
			b := blocks[i-1]
			if j := ord - b.first; uint64(j) < uint64(len(b.slots)) {
				return b.id(int(j))
			}
		}
	}
	if uint64(ord) < uint64(len(c.ordinalToID)) {
		return c.ordinalToID[ord]
	}
	return ""
}

// Publish only after WAL sync. Any unsupported shape or failed native
// reservation falls back to ordinary per-row publication before state changes.
func (e *Engine) publishRecordRun(ops []storage.TxOperation, sizes []uint32, lsn uint64) bool {
	if len(ops) < 1024 || len(sizes) != len(ops) || ops[0].Packed == nil {
		return false
	}
	first := &ops[0]
	c := e.state.Collections[first.Collection]
	if c == nil || c.demand != nil || c.Config.Dimension != 0 || len(c.textIndexes) > 0 || uint64(first.Ordinal)+uint64(len(ops)) != uint64(c.NextOrdinal) {
		return false
	}
	// The reservation WAL advances NextOrdinal before the put frames.
	// Earlier concurrent reservations may finish later on the ordinary path.
	if n := len(c.runs.blocks); n > 0 {
		last := c.runs.blocks[n-1]
		if first.Ordinal < last.first+uint32(len(last.slots)) {
			return false
		}
	}
	var region *pageRegion
	for i := range ops {
		op := &ops[i]
		p, ok := op.Packed.(*PackedRow)
		if !ok || p == nil || op.Type != storage.TxOperationPut || op.Collection != first.Collection || len(op.Vector) != 0 || op.GraphNodeID == 0 {
			return false
		}
		if op.Ordinal != first.Ordinal+uint32(i) || (i > 0 && ops[i-1].ID >= op.ID) || c.record(op.ID, &recordValue{}) != nil {
			return false
		}
		if i == 0 {
			region = p.region
		}
		if p.region != region || region == nil || uint64(p.keyStart)+uint64(len(op.ID)) > uint64(len(region.keys)) || region.keys[int(p.keyStart):int(p.keyStart)+len(op.ID)] != op.ID {
			return false
		}
	}
	a, err := memory.NewArena(24*uint64(len(ops))+64, 64)
	if err != nil {
		return false
	}
	slots, err := memory.ArenaSliceUninitialized[runSlot](a, len(ops))
	if err != nil {
		_ = a.Free()
		return false
	}
	for i := range ops {
		op := &ops[i]
		p := op.Packed.(*PackedRow)
		slots = append(slots, runSlot{op.GraphNodeID, p.keyStart, p.keyStart + uint32(len(op.ID)), p.offset, sizes[i]})
	}
	b := &recordRun{ids: region.keys, pages: region, slots: slots, lsn: lsn, first: first.Ordinal}
	if !c.runs.append(b) {
		_ = a.Free()
		return false
	}
	runtime.AddCleanup(b, func(a *memory.Arena) { _ = a.Free() }, a)
	if c.changedOrdinals == nil {
		c.changedOrdinals = make(map[uint32]string)
	}
	c.Config.CostModelStats = nil
	c.complexGraphRows = true
	c.freeGraphColumns()
	c.LiveCount += uint64(len(ops))
	c.NextOrdinal = first.Ordinal + uint32(len(ops))
	advanceReservedOrdinal(c, c.NextOrdinal-1)
	for i := range ops {
		op := &ops[i]
		c.secondaryChanged(lsn, op.Ordinal)
		if op.GraphNodeID >= e.state.NextGraphNodeID {
			e.state.NextGraphNodeID = op.GraphNodeID + 1
		}
		if e.reverseDir != nil {
			_ = e.reverseDir.put(op.GraphNodeID, reverseEntry{collectionID: c.ID, ordinal: op.Ordinal})
		}
	}
	c.UpdatedLSN = lsn
	return true
}
