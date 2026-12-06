package btree

import (
	"sync"
	"unsafe"
)

// pageRegistry provides sharded, lock-free-read page lookup.
// Same 64-shard RWMutex pattern as internal/graph/registry.go.
type pageRegistry struct {
	nextID uint32
	shards [64]*registryShard
}

type registryShard struct {
	sync.RWMutex
	pages map[uint32]uintptr
}

func newPageRegistry() *pageRegistry {
	r := &pageRegistry{nextID: 1}
	for i := 0; i < 64; i++ {
		r.shards[i] = &registryShard{
			pages: make(map[uint32]uintptr),
		}
	}
	return r
}

// reserveID allocates a unique non-zero slot ID without publishing a page.
// Callers must hold BTree.mu.
func (r *pageRegistry) reserveID() uint32 {
	id := r.nextID
	r.nextID++
	return id
}

// registerWithID publishes page at a previously reserved slot ID.
func (r *pageRegistry) registerWithID(slotID uint32, page *BTreePage) {
	if slotID == 0 {
		return
	}
	shard := r.shards[slotID%64]
	shard.Lock()
	page.Header.PageSlot = slotID
	shard.pages[slotID] = uintptr(unsafe.Pointer(page))
	shard.Unlock()
}

func (r *pageRegistry) register(page *BTreePage) uint32 {
	id := r.reserveID()
	r.registerWithID(id, page)
	return id
}

func (r *pageRegistry) get(id uint32) *BTreePage {
	if id == 0 {
		return nil
	}
	shard := r.shards[id%64]
	shard.RLock()
	ptr := shard.pages[id]
	shard.RUnlock()
	if ptr == 0 {
		return nil
	}
	return (*BTreePage)(unsafe.Pointer(ptr))
}

func (r *pageRegistry) unregister(id uint32) {
	if id == 0 {
		return
	}
	shard := r.shards[id%64]
	shard.Lock()
	delete(shard.pages, id)
	shard.Unlock()
}

// replace atomically replaces the page at slotID with a new page.
// Keeps the same slot ID so child pointers remain valid.
func (r *pageRegistry) replace(slotID uint32, newPage *BTreePage) {
	if slotID == 0 {
		return
	}
	shard := r.shards[slotID%64]
	shard.Lock()
	shard.pages[slotID] = uintptr(unsafe.Pointer(newPage))
	shard.Unlock()
	newPage.Header.PageSlot = slotID
}

// snapshotIDs returns all registered page IDs (for persistence).
func (r *pageRegistry) snapshotIDs() []uint32 {
	ids := make([]uint32, 0, int(r.nextID))
	for i := 0; i < 64; i++ {
		shard := r.shards[i]
		shard.RLock()
		for id := range shard.pages {
			ids = append(ids, id)
		}
		shard.RUnlock()
	}
	return ids
}
