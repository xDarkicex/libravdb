package libravdb

import (
	"slices"
	"strings"
	"sync"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
	"github.com/xDarkicex/memory"
)

const maxBatchScratch = 8192

// A session lends these Go roots to one epoch at a time. Only successful
// synchronous commits can return a live mutation buffer to the session.
type rowBatchScratch struct {
	mutations []txMutation
	rows      []singlefile.PackedRow
	nodes     map[string]uint64
	ids       []string
	seen      map[string]struct{}
}

// The native directory is ordered by ID. Its row numbers refer to the
// original staged operations; no string, interface or pointer is hidden
// from the collector. The Go views are borrowed only through publication.
type insertSlot struct {
	row, ordinal uint32
}

type insertScratch struct {
	ids []string
	ops []storage.TxOperation
}

var insertPools [4]sync.Pool // 1K, 2K, 4K and 8K; larger batches bypass reuse.

func insertPool(n int) (*sync.Pool, int) {
	for i := range insertPools {
		if size := 1024 << i; n <= size {
			return &insertPools[i], size
		}
	}
	return nil, n
}

func borrowInserts(n int) *insertScratch {
	pool, size := insertPool(n)
	if pool != nil {
		if p, ok := pool.Get().(*insertScratch); ok {
			return p
		}
	}
	return &insertScratch{ids: make([]string, size), ops: make([]storage.TxOperation, size)}
}

func (p *insertScratch) release() {
	if pool, _ := insertPool(len(p.ops)); pool != nil {
		clear(p.ids)
		clear(p.ops)
		pool.Put(p)
	}
}

func newInsertDirectory(ops []txMutation, p *insertScratch) *flatTxCollectionState {
	n := len(ops)
	f := &flatTxCollectionState{bulk: true, inserts: p}
	a, err := memory.NewArena(8*uint64(n)+64, 64)
	if err == nil {
		slots, err := memory.ArenaSliceUninitialized[insertSlot](a, n)
		if err == nil {
			f.arena = a
			f.directory = slots[:n]
		} else {
			_ = a.Free()
		}
	}
	if f.directory == nil {
		f.directory = make([]insertSlot, n)
	}
	for i := range f.directory {
		f.directory[i] = insertSlot{row: uint32(i)}
	}
	slices.SortFunc(f.directory, func(x, y insertSlot) int { return strings.Compare(ops[x.row].id, ops[y.row].id) })
	for i, slot := range f.directory {
		op := &ops[slot.row]
		p.ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: op.collection, ID: op.id, Packed: op.packed}
	}
	return f
}

func (f *flatTxCollectionState) insertAt(i int) (string, uint32) {
	slot := f.directory[i]
	return f.inserts.ids[slot.row], slot.ordinal
}

// A rebuild or alternate index may keep these entries after publication.
func (f *flatTxCollectionState) insertEntries() []*index.VectorEntry {
	headers := make([]index.VectorEntry, len(f.directory))
	puts := make([]*index.VectorEntry, len(f.directory))
	for i := range f.directory {
		headers[i].ID, headers[i].Ordinal = f.insertAt(i)
		puts[i] = &headers[i]
	}
	return puts
}
