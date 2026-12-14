package libravdb

import (
	"context"
	"math"
	"slices"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// Bound incremental repair to small batches. Large changes and quantized
// indexes retain the full training and rebuild path. Collection locks exclude
// writers and searches until WAL success and index publication.
func canCopyHNSW(c *Collection, n int) bool {
	if c.config.IndexType != HNSW || c.config.Quantization != nil || c.asyncIndex != nil {
		return false
	}
	if c.transactionShard != nil || c.index == nil {
		return false
	}
	_, ok := c.storage.(*singlefile.Collection)
	return ok && n > 0 && n <= c.index.Size()/16
}

func (state *txCollectionState) copyHNSW(ctx context.Context) index.Index {
	c := state.collection
	if state.flat == nil || !canCopyHNSW(c, len(state.flat.entries)) || state.hasReplacements() {
		return nil
	}
	store := c.storage.(*singlefile.Collection)
	count, err := store.Count(ctx)
	if err != nil || count != c.index.Size() {
		return nil
	}
	candidate, err := createIndexForCollection(c.config, store)
	if err != nil {
		return nil
	}
	validate := c.validateCandidateVector(ctx, store)
	if !index.CopyHNSWTopology(ctx, candidate, c.index, validate) || !state.applyHNSWChanges(ctx, candidate) {
		_ = candidate.Close()
		return nil
	}
	return candidate
}

func (c *Collection) validateCandidateVector(ctx context.Context, store *singlefile.Collection) func(string, uint32, []float32) bool {
	return func(id string, ordinal uint32, vector []float32) bool {
		key, err := store.GetOrdinal(ctx, id)
		if err != nil || key != ordinal {
			return false
		}
		raw, err := store.GetByOrdinal(key)
		return err == nil && matchesIndexVector(c.config.Metric, raw, vector)
	}
}

// Compare against vectorForIndex without allocating a normalized vector.
func matchesIndexVector(metric DistanceMetric, raw, stored []float32) bool {
	if len(raw) != len(stored) {
		return false
	}
	if metric != CosineDistance {
		return slices.Equal(raw, stored)
	}
	var sum float64
	for _, v := range raw {
		sum += float64(v) * float64(v)
	}
	norm := math.Sqrt(sum)
	if norm == 0 || math.Abs(norm-1) <= 1e-5 {
		return slices.Equal(raw, stored)
	}
	inv := float32(1 / norm)
	for i, v := range raw {
		if stored[i] != v*inv {
			return false
		}
	}
	return true
}

// Detect updates before allocating a private index. They follow the
// existing full rebuild path, including changed vector payloads.
func (state *txCollectionState) hasReplacements() bool {
	for _, entry := range state.flat.entries {
		if entry.base != nil && entry.current != nil {
			return true
		}
	}
	return false
}

func (state *txCollectionState) applyHNSWChanges(ctx context.Context, candidate index.Index) bool {
	state.flat.sortEntries()
	for _, entry := range state.flat.entries {
		if entry.base != nil && candidate.Delete(ctx, entry.id) != nil {
			return false
		}
	}
	for _, entry := range state.flat.entries {
		if entry.current != nil && candidate.Insert(ctx, entryForIndex(state.collection.config.Metric, entry.current)) != nil {
			return false
		}
	}
	return true
}
