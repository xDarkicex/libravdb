package libravdb

import (
	"context"
	"sync"
	"sync/atomic"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/index/btree"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// Point probes use the sorted checkpoint leaves. A range cursor or the first
// mutation needs a mutable tree, published only after full deserialization.
type pagedPrimary struct {
	index.Index
	count  int
	lookup func(string) (uint32, uint32, uint64, error)
	image  func() ([]byte, error)
	once   sync.Once
	ready  atomic.Bool
	err    error
}

func (b *indexPersistenceBridge) InstallPagedPrimary(name string, cfg *storage.CollectionConfig, n int, image func() ([]byte, error), lookup func(string) (uint32, uint32, uint64, error)) error {
	idx, err := b.createIndexFromEngineConfig(cfg)
	if err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.cache[name] = &pagedPrimary{Index: idx, count: n, image: image, lookup: lookup}
	return nil
}

func (p *pagedPrimary) ensure() error {
	p.once.Do(func() {
		raw, err := p.image()
		if err == nil {
			err = p.Index.DeserializeFromBytes(context.Background(), raw)
		}
		if err == nil {
			err = p.Tree().ReconcilePrimary(uint64(p.count), func(key []byte) (uint32, uint32, uint64, bool) {
				ord, ver, node, err := p.lookup(string(key))
				return ord, ver, node, err == nil
			})
		}
		p.err = err
		p.ready.Store(err == nil)
	})
	return p.err
}

func (p *pagedPrimary) Size() int {
	if !p.ready.Load() {
		return p.count
	}
	return p.Index.Size()
}

func (p *pagedPrimary) Get(ctx context.Context, id string) (uint32, uint32, uint64, error) {
	if !p.ready.Load() {
		return p.lookup(id)
	}
	return p.Index.(interface {
		Get(context.Context, string) (uint32, uint32, uint64, error)
	}).Get(ctx, id)
}

func (p *pagedPrimary) Tree() *btree.BTree { return p.Index.(interface{ Tree() *btree.BTree }).Tree() }
func (p *pagedPrimary) Insert(ctx context.Context, v *index.VectorEntry) error {
	if err := p.ensure(); err != nil {
		return err
	}
	return p.Index.Insert(ctx, v)
}

func (p *pagedPrimary) BatchInsert(ctx context.Context, v []*index.VectorEntry) error {
	if err := p.ensure(); err != nil {
		return err
	}
	return p.Index.BatchInsert(ctx, v)
}

func (p *pagedPrimary) Delete(ctx context.Context, id string) error {
	if err := p.ensure(); err != nil {
		return err
	}
	return p.Index.Delete(ctx, id)
}

func (p *pagedPrimary) PrepareMutations(ctx context.Context, v []*index.VectorEntry, ids []string) (index.PreparedMutation, error) {
	if err := p.ensure(); err != nil {
		return nil, err
	}
	return p.Index.(index.DeltaIndex).PrepareMutations(ctx, v, ids)
}

func (p *pagedPrimary) SerializeToBytes() ([]byte, error) {
	if !p.ready.Load() {
		return p.image()
	}
	return p.Index.SerializeToBytes()
}

func (p *pagedPrimary) SaveToDisk(ctx context.Context, path string) error {
	if err := p.ensure(); err != nil {
		return err
	}
	return p.Index.SaveToDisk(ctx, path)
}
