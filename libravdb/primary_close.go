package libravdb

import (
	"errors"
	"fmt"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/index/btree"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// RecoveryIndexTypeVersion uses the recovered catalog, since the bridge
// is attached to the database only after engine recovery completes.
func (*indexPersistenceBridge) RecoveryIndexTypeVersion(config *storage.CollectionConfig) (uint8, uint16) {
	return uint8(config.IndexType), 1
}

// IndexRecoveryStats counts successful primary index operations during open.
type IndexRecoveryStats struct{ RestoredIndexes, RebuiltIndexes uint64 }

// IndexRecoveryStats excludes secondary postings and individual WAL deltas.
func (db *Database) IndexRecoveryStats() IndexRecoveryStats {
	engine, ok := db.storage.(*singlefile.Engine)
	if !ok {
		return IndexRecoveryStats{}
	}
	stats := engine.RecoveryStats()
	return IndexRecoveryStats{RestoredIndexes: stats.RestoredIndexes, RebuiltIndexes: stats.RebuiltIndexes}
}

// prepareStorageClose runs under db.mu before collection teardown. Never
// call the normal checkpoint provider here, since it acquires db.mu again.
func (db *Database) prepareStorageClose() func() error {
	engine, ok := db.storage.(*singlefile.Engine)
	if !ok {
		return db.storage.Close
	}
	lsn, dirty := engine.CloseFrontier()
	if d := db.config.Temporal.RetainDuration; d > 0 && db.activeSnaps.mu.TryLock() {
		replaced, err := engine.TryReplaceBase(d, db.activeSnaps.minLSN)
		db.activeSnaps.mu.Unlock()
		if err != nil {
			return func() error { return errors.Join(err, engine.Close()) }
		}
		if replaced {
			return engine.Close
		}
	}
	if !dirty {
		return engine.Close
	}
	images := db.freezePrimaries(lsn)
	return func() error {
		// Never wait for snapshot registration while holding the database lock.
		// If it is busy, preserve all history for this cycle.
		if d := db.config.Temporal.RetainDuration; d > 0 && db.activeSnaps.mu.TryLock() {
			defer db.activeSnaps.mu.Unlock()
			return engine.CloseRetaining(images, d, db.activeSnaps.minLSN)
		}
		return engine.CloseWithIndexes(images)
	}
}

// Caller holds db.mu. The engine rejects images if a newer writer
// advances the frontier before the checkpoint lock is acquired.
func (db *Database) freezePrimaries(lsn uint64) map[string]singlefile.CloseImage {
	images := make(map[string]singlefile.CloseImage)
	for name, c := range db.collections {
		if img, ok := c.freezeBTree(lsn); ok {
			images[name] = img
		}
	}
	return images
}

func (c *Collection) freezeBTree(lsn uint64) (singlefile.CloseImage, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	idx := c.currentIndex()
	if c.closed || c.config.IndexType != BTree || c.shards != nil || c.asyncIndex != nil || idx == nil {
		return singlefile.CloseImage{}, false
	}
	data, err := idx.SerializeToBytes()
	if err != nil || len(data) == 0 {
		return singlefile.CloseImage{}, false
	}
	return singlefile.CloseImage{LSN: lsn, Count: uint64(idx.Size()), Type: uint8(BTree), Version: 1, Data: data}, true
}

func (b *indexPersistenceBridge) validateRestoredIndex(name string, idx index.Index, count int) error {
	if size := idx.Size(); count >= 0 && count != size {
		return fmt.Errorf("HNSW snapshot has %d nodes for %d records", size, count)
	}

	tree, ok := idx.(interface{ Tree() *btree.BTree })
	engine, single := b.engine.(*singlefile.Engine)
	if !ok || !single {
		return nil
	}
	return engine.ReconcilePrimary(name, tree.Tree().ReconcilePrimary)
}
