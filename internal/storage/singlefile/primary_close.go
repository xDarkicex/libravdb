package singlefile

import (
	"fmt"
	"hash/crc32"
	"maps"
	"slices"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// Recovery precedes registration of the live database and its collections.
func (e *Engine) recoveryDescriptor(name string, config *storage.CollectionConfig) (uint8, uint16) {
	if p, ok := e.indexProvider.(interface {
		RecoveryIndexTypeVersion(*storage.CollectionConfig) (uint8, uint16)
	}); ok {
		return p.RecoveryIndexTypeVersion(config)
	}
	return e.indexProvider.IndexTypeVersion(name)
}

// CloseImage is an immutable synchronous index at a specific storage frontier.
type CloseImage struct {
	LSN, Count uint64
	Type       uint8
	Version    uint16
	Data       []byte
}

// CloseFrontier avoids copying indexes on an unchanged handle.
func (e *Engine) CloseFrontier() (uint64, bool) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.lastLSN.Load(), e.reclaimDueLocked() || ((e.dirty || e.catalogDirty) && !e.keepPagedWAL())
}

func (e *Engine) frozenIndexes(state *persistedState, lsn uint64) []indexBlockEntry {
	var entries []indexBlockEntry
	for _, name := range slices.Sorted(maps.Keys(e.closeImages)) {
		img := e.closeImages[name]
		col := state.Collections[name]
		if col == nil || col.Deleted || img.LSN != lsn || img.Count != col.LiveCount || img.Type != uint8(col.Config.IndexType) {
			continue
		}
		entries = append(entries, indexBlockEntry{name: name, indexType: img.Type, indexVersion: img.Version, appliedLSN: lsn, hasAppliedLSN: true, payload: img.Data, payloadChecksum: crc32.Checksum(img.Data, castagnoli)})
	}
	return entries
}

// ReconcilePrimary lends checkpoint rows to an unpublished tree. The caller
// must not retain the lookup or call back into the storage engine.
func (e *Engine) ReconcilePrimary(name string, reconcile func(uint64, func([]byte) (uint32, uint32, uint64, bool)) error) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	col := e.state.Collections[name]
	if col == nil || col.Deleted || e.status.Load() != int32(storage.StatusRecoveringIndexes) {
		return fmt.Errorf("no recovery snapshot for %q", name)
	}
	return reconcile(col.LiveCount, func(key []byte) (uint32, uint32, uint64, bool) {
		r := col.record(string(key), &recordValue{})
		if r == nil || r.Deleted {
			return 0, 0, 0, false
		}
		return r.Ordinal, uint32(r.Version), r.GraphNodeID, true
	})
}

// CompactWithFrozenIndexes avoids calling back into the live database
// while holding the engine lock. Non-B-tree indexes rebuild on reopen.
func (e *Engine) CompactWithFrozenIndexes(images map[string]CloseImage) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed.Load() {
		return fmt.Errorf("compact: database is closed")
	}
	if images == nil {
		images = make(map[string]CloseImage)
	}
	e.closeImages = images
	defer func() { e.closeImages = nil }()
	return e.compactFile()
}
