package libravdb

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"sync"
	"sync/atomic"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/index/btree"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// Point probes consult the committed changes before checkpoint leaves.
// Preparation releases the writer lock before storage admission. As with
// B-tree COW deltas, publication checks that the base generation still
// matches before making the new entries visible.
type pagedPrimary struct {
	index.Index
	pages  storage.PrimaryPages
	writer sync.RWMutex
	delta  *primaryDelta
	once   sync.Once
	ready  atomic.Bool
	err    error
}

func (b *indexPersistenceBridge) InstallPagedPrimary(name string, cfg *storage.CollectionConfig, pages storage.PrimaryPages) error {
	idx, err := b.createIndexFromEngineConfig(cfg)
	if err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.cache[name] = &pagedPrimary{Index: idx, pages: pages}
	return nil
}

func (p *pagedPrimary) ensure() error {
	p.writer.Lock()
	defer p.writer.Unlock()
	return p.ensureLocked()
}

func (p *pagedPrimary) ensureLocked() error {
	p.once.Do(func() {
		raw, err := p.pages.Image()
		if err == nil {
			err = p.DeserializeFromBytes(context.Background(), raw)
		}
		if err == nil {
			err = p.Tree().ReconcilePrimary(uint64(p.pages.BaseCount), func(key []byte) (uint32, uint32, uint64, bool) {
				ord, ver, node, err := p.pages.BaseLookup(string(key))
				return ord, ver, node, err == nil
			})
		}
		changes := p.delta
		if p.pages.VisitChanges != nil && err == nil {
			all := &primaryDelta{entries: make(map[string]primaryValue)}
			err = p.pages.VisitChanges(func(id string, o, v uint32, n uint64, deleted bool) { all.entries[id] = primaryValue{o, v, n, deleted} })
			if changes != nil {
				maps.Copy(all.entries, changes.entries)
			}
			changes = all
		}
		if changes != nil && err == nil && len(changes.entries) > 0 {
			var puts []*index.VectorEntry
			var deletes []string
			for id, v := range changes.entries {
				if v.deleted {
					deletes = append(deletes, id)
				} else {
					puts = append(puts, &index.VectorEntry{ID: id, Ordinal: v.ordinal, GraphNodeID: v.node, Version: uint64(v.version)})
				}
			}
			var staged index.PreparedMutation
			staged, err = p.Index.(index.DeltaIndex).PrepareMutations(context.Background(), puts, deletes)
			if err == nil {
				err = staged.Commit()
			}
		}
		p.err = err
		p.ready.Store(err == nil)
	})
	return p.err
}

func (p *pagedPrimary) Size() int {
	p.writer.RLock()
	defer p.writer.RUnlock()
	if !p.ready.Load() {
		if d := p.delta; d != nil {
			return d.count
		}
		return p.pages.Count
	}
	return p.Index.Size()
}

func (p *pagedPrimary) Get(ctx context.Context, id string) (uint32, uint32, uint64, error) {
	p.writer.RLock()
	defer p.writer.RUnlock()
	if !p.ready.Load() {
		return p.probe(p.delta, id)
	}
	return p.Index.(interface {
		Get(context.Context, string) (uint32, uint32, uint64, error)
	}).Get(ctx, id)
}

func (p *pagedPrimary) Tree() *btree.BTree { return p.Index.(interface{ Tree() *btree.BTree }).Tree() }

type primaryValue struct {
	ordinal, version uint32
	node             uint64
	deleted          bool
}
type primaryDelta struct {
	entries map[string]primaryValue
	count   int
}
type stagedPrimary struct {
	owner      *pagedPrimary
	base, next *primaryDelta
}

func (m *stagedPrimary) Commit() error {
	p := m.owner
	p.writer.Lock()
	defer p.writer.Unlock()
	if m.next == nil {
		return fmt.Errorf("primary mutation already closed")
	}
	if p.ready.Load() || p.delta != m.base {
		return btree.ErrGenerationChanged
	}
	// Merge only this transaction under the lock. The new pointer is the
	// generation token for any other staged mutations.
	if m.base != nil {
		maps.Copy(m.base.entries, m.next.entries)
		m.next.entries = m.base.entries
	}
	p.delta = m.next
	m.next = nil
	return nil
}

func (m *stagedPrimary) Abort() error {
	m.owner.writer.Lock()
	defer m.owner.writer.Unlock()
	m.next = nil
	return nil
}

func (p *pagedPrimary) probe(d *primaryDelta, id string) (uint32, uint32, uint64, error) {
	if d != nil {
		if v, ok := d.entries[id]; ok {
			if v.deleted {
				return 0, 0, 0, storage.ErrRecordNotFound
			}
			return v.ordinal, v.version, v.node, nil
		}
	}
	return p.pages.Lookup(id)
}

func (p *pagedPrimary) Insert(ctx context.Context, v *index.VectorEntry) error {
	return p.BatchInsert(ctx, []*index.VectorEntry{v})
}

func (p *pagedPrimary) BatchInsert(ctx context.Context, v []*index.VectorEntry) error {
	m, err := p.PrepareMutations(ctx, v, nil)
	if err != nil {
		return err
	}
	return m.Commit()
}

func (p *pagedPrimary) Delete(ctx context.Context, id string) error {
	m, err := p.PrepareMutations(ctx, nil, []string{id})
	if err != nil {
		return err
	}
	return m.Commit()
}

func (p *pagedPrimary) PrepareMutations(ctx context.Context, puts []*index.VectorEntry, deletes []string) (index.PreparedMutation, error) {
	p.writer.Lock()
	defer p.writer.Unlock()
	prev := p.delta
	n := len(puts) + len(deletes)
	if p.ready.Load() {
		return p.Index.(index.DeltaIndex).PrepareMutations(ctx, puts, deletes)
	}
	next := &primaryDelta{entries: make(map[string]primaryValue, n), count: p.pages.Count}
	if prev != nil {

		next.count = prev.count
	}
	update := func(id string, v primaryValue) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if id == "" {
			return fmt.Errorf("btree entry ID cannot be empty")
		}
		var err error
		if _, staged := next.entries[id]; staged {
			_, _, _, err = p.probe(next, id)
		} else {
			_, _, _, err = p.probe(prev, id)
		}
		if err != nil && !errors.Is(err, storage.ErrRecordNotFound) {
			return err
		}
		if v.deleted && err == nil {
			next.count--
		}
		if !v.deleted && err != nil {
			next.count++
		}
		next.entries[id] = v
		return nil
	}
	for _, v := range puts {
		if v == nil {
			return nil, fmt.Errorf("nil btree entry")
		}
		if err := update(v.ID, primaryValue{ordinal: v.Ordinal, version: uint32(v.Version), node: v.GraphNodeID}); err != nil {
			return nil, err
		}
	}
	for _, id := range deletes {
		if err := update(id, primaryValue{deleted: true}); err != nil {
			return nil, err
		}
	}
	return &stagedPrimary{owner: p, base: prev, next: next}, nil
}

func (p *pagedPrimary) SerializeToBytes() ([]byte, error) {
	p.writer.RLock()
	pristine := !p.ready.Load() && p.delta == nil && p.pages.VisitChanges == nil
	p.writer.RUnlock()
	if pristine {
		return p.pages.Image()
	}
	if err := p.ensure(); err != nil {
		return nil, err
	}
	return p.Index.SerializeToBytes()
}

func (p *pagedPrimary) SaveToDisk(ctx context.Context, path string) error {
	if err := p.ensure(); err != nil {
		return err
	}
	return p.Index.SaveToDisk(ctx, path)
}
