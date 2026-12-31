package libravdb

import (
	"context"
	"fmt"
	"sync"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// indexPersistenceBridge implements singlefile.IndexSnapshotProvider to bridge
// the storage engine's checkpoint/recovery with the libravdb index layer.
type indexPersistenceBridge struct {
	engine storage.Engine
	db     *Database
	cache  map[string]index.Index
	mu     sync.Mutex
}

func (b *indexPersistenceBridge) SetEngine(e storage.Engine) {
	b.engine = e
}

// takeCachedIndex returns and removes a cached index for the given collection,
// or nil if no index was deserialized/rebuilt during recovery.
func (b *indexPersistenceBridge) takeCachedIndex(name string) index.Index {
	b.mu.Lock()
	defer b.mu.Unlock()
	idx := b.cache[name]
	delete(b.cache, name)
	return idx
}

func (b *indexPersistenceBridge) closeCachedIndexes() {
	b.mu.Lock()
	for name, idx := range b.cache {
		if idx != nil {
			idx.Close()
		}
		delete(b.cache, name)
	}
	b.mu.Unlock()
}

// SerializeIndex returns serialized bytes for a collection's index.
// Returns (nil, nil) for empty collections (no index to persist).
// The engine skips nil entries in the index chunk; on recovery these
// collections are rebuilt from Records.
func (b *indexPersistenceBridge) SerializeIndex(collectionName string) ([]byte, error) {
	indexBytes, _, err := b.SerializeIndexAt(collectionName, 0)
	return indexBytes, err
}

// SerializeIndexAt captures an index together with the exact transaction
// frontier represented by that image. Async HNSW workers are paused only for
// the serialization window; WAL admission remains independent and bounded.
func (b *indexPersistenceBridge) SerializeIndexAt(collectionName string, checkpointLSN uint64) ([]byte, uint64, error) {
	b.mu.Lock()
	db := b.db
	b.mu.Unlock()
	if db == nil {
		return nil, checkpointLSN, nil
	}
	db.mu.RLock()
	col, ok := db.collections[collectionName]
	db.mu.RUnlock()
	if !ok || col == nil {
		return nil, checkpointLSN, nil
	}
	idx := col.currentIndex()
	if idx == nil {
		return nil, checkpointLSN, nil
	}
	if q := col.liveAsyncIndex.Load(); q != nil {
		q.applyGate.Lock()
		defer q.applyGate.Unlock()
		if err := q.failureValue(); err != nil {
			return nil, q.applied.Load(), err
		}
		appliedLSN := q.preciseAppliedLocked()
		if appliedLSN > checkpointLSN {
			// The live index cannot be rewound to an older checkpoint frontier.
			// Omit the image so recovery rebuilds from checkpoint records.
			return nil, checkpointLSN, nil
		}
		indexBytes, err := idx.SerializeToBytes()
		return indexBytes, appliedLSN, err
	}
	indexBytes, err := idx.SerializeToBytes()
	return indexBytes, checkpointLSN, err
}

// DeserializeIndex restores a collection's index from serialized bytes.
func (b *indexPersistenceBridge) DeserializeIndex(collectionName string, indexBytes []byte, config *storage.CollectionConfig) error {
	idx, err := b.createIndexFromEngineConfig(config)
	if err != nil {
		return fmt.Errorf("deserialize: create index for %s: %w", collectionName, err)
	}
	restore := idx.DeserializeFromBytes
	count := -1
	if IndexType(config.IndexType) == HNSW && b.engine != nil {
		col, err := b.engine.GetCollection(collectionName)
		if err != nil {
			idx.Close()
			return err
		}
		count, err = col.Count(context.Background())
		if err != nil {
			idx.Close()
			return err
		}
		restore = recoveryVectorLoader(col, idx, DistanceMetric(config.Metric))
	}
	if err := restore(context.Background(), indexBytes); err != nil {
		idx.Close()
		return fmt.Errorf("deserialize: load index for %s: %w", collectionName, err)
	}
	if err := b.validateRestoredIndex(collectionName, idx, count); err != nil {
		idx.Close()
		return err
	}
	b.mu.Lock()
	b.cache[collectionName] = idx
	b.mu.Unlock()
	return nil
}

func recoveryVectorLoader(col storage.Collection, idx index.Index, metric DistanceMetric) func(context.Context, []byte) error {
	restore := idx.DeserializeFromBytes
	source, canShare := col.(interface {
		WithRecoveryVectors(func(func(string) []float32) error) error
	})
	dest, canRestore := idx.(interface {
		RestoreWithVectors(context.Context, []byte, func(string, []float32) ([]float32, error)) error
	})
	if canShare && canRestore {
		restore = func(ctx context.Context, data []byte) error {
			return source.WithRecoveryVectors(func(lookup func(string) []float32) error {
				if lookup == nil {
					return idx.DeserializeFromBytes(ctx, data)
				}
				// A checksum and node count do not prove the graph represents
				// these records. Check the same normalization used for inserts.
				return dest.RestoreWithVectors(ctx, data, func(id string, indexed []float32) ([]float32, error) {
					raw := lookup(id)
					if !matchesIndexVector(metric, raw, indexed) {
						return nil, fmt.Errorf("HNSW snapshot disagrees with record %q", id)
					}
					return raw, nil
				})
			})
		}
	}

	return restore
}

func recoveryEntries(ctx context.Context, col storage.Collection, kind IndexType) ([]*index.VectorEntry, error) {
	var entries []*index.VectorEntry
	visit := func(entry *index.VectorEntry) error {
		// Legacy sentinel records were never indexed.
		if entry.ID != "" {
			entries = append(entries, entry)
		}
		return nil
	}
	projected, ok := col.(interface {
		IterateProjected(context.Context, []string, func(*index.VectorEntry) error) error
	})
	if kind == BTree && ok {
		// B-trees need only ID, ordinal, version and graph node ID.
		// An empty projection keeps these fields. Nil requests the full record.
		err := projected.IterateProjected(ctx, []string{}, visit)
		return entries, err
	}
	err := col.Iterate(ctx, visit)
	return entries, err
}

func populateRecoveredIndex(ctx context.Context, collectionName string, idx index.Index, metric DistanceMetric, entries []*index.VectorEntry) error {
	if len(entries) == 0 {
		return nil
	}
	if err := prepareIndexForEntries(ctx, idx, metric, entries); err != nil {
		return fmt.Errorf("rebuild: prepare entries for %s: %w", collectionName, err)
	}
	// Single-file Iterate clones each record and its vector. Reuse these
	// private copies after training instead of cloning the whole batch again.
	if metric == CosineDistance {
		for _, entry := range entries {
			entry.Vector = cosineVectorInto(entry.Vector, entry.Vector)
		}
	}
	if err := idx.BatchInsert(ctx, entries); err != nil {
		return fmt.Errorf("rebuild: insert entries for %s: %w", collectionName, err)
	}
	return nil
}

// RebuildIndex rebuilds a collection's index from storage records.
func (b *indexPersistenceBridge) RebuildIndex(collectionName string, config *storage.CollectionConfig) error {
	idx, err := b.createIndexFromEngineConfig(config)
	if err != nil {
		return fmt.Errorf("rebuild: create index for %s: %w", collectionName, err)
	}

	col, err := b.engine.GetCollection(collectionName)
	if err != nil {
		idx.Close()
		return fmt.Errorf("rebuild: get storage for %s: %w", collectionName, err)
	}

	ctx := context.Background()
	entries, err := recoveryEntries(ctx, col, IndexType(config.IndexType))
	if err != nil {
		idx.Close()
		return fmt.Errorf("rebuild: iterate records for %s: %w", collectionName, err)
	}

	if err := populateRecoveredIndex(ctx, collectionName, idx, DistanceMetric(config.Metric), entries); err != nil {
		idx.Close()
		return err
	}

	b.mu.Lock()
	if previous := b.cache[collectionName]; previous != nil {
		previous.Close()
	}
	b.cache[collectionName] = idx
	b.mu.Unlock()
	return nil
}

// CanApplyIndexDeltas keeps recovery incremental only for index families whose
// restored/rebuilt base can accept online mutations without a training phase.
func (b *indexPersistenceBridge) CanApplyIndexDeltas(_ string, config *storage.CollectionConfig) bool {
	return config != nil && IndexType(config.IndexType) != IVFPQ
}

// CanApplyLiveIndexDeltas permits reconciliation after another process compacts
// the store. Unlike cold recovery, a live IVFPQ index is already trained.
func (b *indexPersistenceBridge) CanApplyLiveIndexDeltas(name string) bool {
	_, err := b.cachedRecoveryIndex(name)
	return err == nil
}

// ApplyIndexPut advances a recovered index by one committed WAL put. Replaced
// ordinals are removed first, matching the normal update/upsert path.
func (b *indexPersistenceBridge) ApplyIndexPut(
	collectionName string,
	entry *index.VectorEntry,
	replace bool,
	previousOrdinal uint32,
	config *storage.CollectionConfig,
) error {
	idx, err := b.cachedRecoveryIndex(collectionName)
	if err != nil {
		return err
	}
	// Skip entries with empty IDs — these are legacy sentinel/root entries
	// from databases created before v1.3.x. The flat index validator rejects
	// empty IDs, but they carry no searchable content and are safe to skip
	// during recovery.
	if entry.ID == "" {
		return nil
	}
	if replace {
		if err := deleteIndexEntry(context.Background(), idx, entry.ID, previousOrdinal); err != nil {
			return fmt.Errorf("delete replaced index entry %s/%s: %w", collectionName, entry.ID, err)
		}
	}
	if err := idx.Insert(context.Background(), entryForIndex(DistanceMetric(config.Metric), entry)); err != nil {
		return fmt.Errorf("insert recovered index entry %s/%s: %w", collectionName, entry.ID, err)
	}
	return nil
}

// ApplyIndexDelete advances a recovered index by one committed WAL delete.
func (b *indexPersistenceBridge) ApplyIndexDelete(
	collectionName, id string,
	ordinal uint32,
	_ *storage.CollectionConfig,
) error {
	// Skip deletes for empty IDs — legacy sentinel entries that were never
	// indexed continue to be absent after recovery.
	if id == "" {
		return nil
	}
	idx, err := b.cachedRecoveryIndex(collectionName)
	if err != nil {
		return err
	}
	if err := deleteIndexEntry(context.Background(), idx, id, ordinal); err != nil {
		return fmt.Errorf("delete recovered index entry %s/%s: %w", collectionName, id, err)
	}
	return nil
}

func (b *indexPersistenceBridge) cachedRecoveryIndex(collectionName string) (index.Index, error) {
	b.mu.Lock()
	idx, db := b.cache[collectionName], b.db
	b.mu.Unlock()
	// Recovery transfers ownership out of cache when a collection opens. Later
	// inode replacements must update that live index rather than a detached copy.
	if idx == nil && db != nil {
		db.mu.RLock()
		col := db.collections[collectionName]
		db.mu.RUnlock()
		if col != nil {
			idx = col.currentIndex()
		}
	}
	if idx == nil {
		return nil, fmt.Errorf("recovery index %s is not initialized", collectionName)
	}
	return idx, nil
}

// DiscardIndex removes a checkpoint-restored index for a collection deleted by
// post-checkpoint WAL replay.
func (b *indexPersistenceBridge) DiscardIndex(collectionName string) {
	b.mu.Lock()
	if previous := b.cache[collectionName]; previous != nil {
		previous.Close()
		delete(b.cache, collectionName)
	}
	b.mu.Unlock()
}

// IndexTypeVersion returns the index type code and format version.
func (b *indexPersistenceBridge) IndexTypeVersion(collectionName string) (indexType uint8, indexVersion uint16) {
	b.mu.Lock()
	db := b.db
	b.mu.Unlock()
	if db == nil {
		return 0, 1
	}
	db.mu.RLock()
	col, ok := db.collections[collectionName]
	db.mu.RUnlock()
	if !ok || col == nil {
		return 0, 1
	}
	return uint8(col.config.IndexType), 1
}

// SnapshotVectors copies node vectors from provider-backed indexes into local
// storage so that subsequent SerializeIndex calls do not re-enter the provider.
func (b *indexPersistenceBridge) SnapshotVectors(ctx context.Context) error {
	b.mu.Lock()
	db := b.db
	b.mu.Unlock()
	if db == nil {
		return nil
	}
	db.mu.RLock()
	defer db.mu.RUnlock()
	for name, col := range db.collections {
		if col.liveAsyncIndex.Load() != nil {
			continue
		}
		idx := col.currentIndex()
		if idx == nil {
			continue
		}
		if snapshotter, ok := idx.(interface {
			SnapshotVectorsFromProvider(context.Context) error
		}); ok {
			if err := snapshotter.SnapshotVectorsFromProvider(ctx); err != nil {
				return fmt.Errorf("snapshot vectors for %s: %w", name, err)
			}
		}
	}
	return nil
}

// createIndexFromEngineConfig creates an empty index from a storage.CollectionConfig.
// The index is not backed by a storage provider (no GetByOrdinal/Distance) since
// deserialization and rebuild don't need storage access — they populate the index
// with all data up front and the index owns its vector store internally.
func (b *indexPersistenceBridge) createIndexFromEngineConfig(config *storage.CollectionConfig) (index.Index, error) {
	libraConfig := &CollectionConfig{
		Dimension:      config.Dimension,
		Metric:         DistanceMetric(config.Metric),
		IndexType:      IndexType(config.IndexType),
		M:              config.M,
		EfConstruction: config.EfConstruction,
		EfSearch:       config.EfSearch,
		ML:             config.ML,
		NClusters:      config.NClusters,
		NProbes:        config.NProbes,
		RawVectorStore: config.RawVectorStore,
		RawStoreCap:    config.RawStoreCap,
		IDMapCapacity:  config.IDMapCapacity,
	}
	return createIndexForCollection(libraConfig, nil)
}

// SecondaryKeys is called under the storage lock, including during Close.
// Keep key generation independent of the runtime database and its locks.
// SecondaryTextPrefix allows the checkpoint writer to borrow string
// values directly. Numeric and computed fields still use SecondaryKeys.
func (*indexPersistenceBridge) SecondaryTextPrefix() string { return "text:" }

func (*indexPersistenceBridge) SecondaryKeys(field string, metadata map[string]any) []string {
	return secondaryKeys(field, metadata)
}

func secondaryKeys(field string, metadata map[string]any) []string {
	value, ok := metadata[field]
	if !ok {
		value, ok = logicalRecordColumnValue(&Record{Metadata: metadata}, field)
	}
	if !ok {
		return nil
	}
	return metadataPostingKeys(value)
}
