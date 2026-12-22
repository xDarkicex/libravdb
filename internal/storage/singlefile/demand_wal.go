package singlefile

import (
	"errors"
	"fmt"
	"os"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// Keep short, synced CLI transactions in the ordinary WAL. The bound is
// cumulative across opens, so repeated small commits still reach a checkpoint.
const maxPagedWAL = 1 << 20

func (d *demandView) end() int64 {
	return int64(d.meta.IndexOffset + 16 + d.meta.IndexLength + d.GraphBytes)
}

// Only ordinary row and graph changes can be represented in a sparse view.
// Before binding any live indexes, reject catalog changes, torn frames or a
// replacement checkpoint and let standard recovery handle them.
func (d *demandView) acceptTail(f *os.File, size int64) bool {
	n := size - d.end()
	if n == 0 {
		return true
	}
	if n < 0 || n > maxPagedWAL {
		return false
	}
	raw := make([]byte, n)
	if _, err := f.ReadAt(raw, d.end()); err != nil {
		return false
	}
	for len(raw) > 0 {
		frame, rest, err := nextGraphFrame(raw)
		if err != nil || frame.Header.LSN <= d.LSN {
			return false
		}
		switch frame.Header.RecordType {
		case recordTypeTxBegin, recordTypeTxCommit, recordTypeTxAbort,
			recordTypeGraphIDReserve, recordTypeOrdinalReserve, recordTypeRecordPut, recordTypeRecordDelete,
			recordTypeGraphEdgeAdd, recordTypeGraphEdgeRemove, recordTypeGraphNodeDrop, recordTypeGraphVertexLabel:
		default:
			return false
		}
		raw = rest
	}
	return true
}

func (e *Engine) keepPagedWAL() bool {
	return e.demand != nil && e.walSync && !e.catalogDirty && len(e.pendingCommunityChunk) == 0 && e.walAppliedOffset-e.demand.end() <= maxPagedWAL
}

// Seed only the prior rows a write needs. Reads check this map first,
// including tombstones. Historical operations restore the full base and
// replay the exact WAL prefix instead of relying on these partial histories.
func (e *Engine) seedRow(name, id string) error {
	if e.demand == nil {
		return nil
	}
	c := e.state.Collections[name]
	if c == nil || c.Records[id] != nil {
		return nil
	}
	row, err := e.demand.lookup(name, id)
	if errors.Is(err, storage.ErrRecordNotFound) {
		return nil
	}
	if err != nil {
		return err
	}
	c.Records[id] = row
	return nil
}

func (e *Engine) seedOps(ops []storage.TxOperation) error {
	if e.demand == nil {
		return nil
	}
	for _, op := range ops {
		if op.Type == storage.TxOperationPut || op.Type == storage.TxOperationDelete || op.Type == storage.TxOperationGraphVertexLabel {
			if err := e.seedRow(op.Collection, op.ID); err != nil {
				return err
			}
		}
	}
	return nil
}

func (c *persistedCollection) pagedID(ordinal uint32) (string, error) {
	if id, ok := c.changedOrdinals[ordinal]; ok {
		if id == "" {
			return "", fmt.Errorf("ordinal %d not found", ordinal)
		}
		return id, nil
	}
	d := c.demand
	_, key, err := d.identify(d.Collections[d.names[c.ID]].Ordinals, uint64(ordinal))
	return key, err
}

// A sparse writer may stay paged only while the locked file still ends at
// its applied frontier. Peer changes require normal replacement and refresh.
func (e *Engine) beginRowCommit() error {
	if e.demand == nil {
		return e.beginCommit()
	}
	if e.demand.corrupt.Load() {
		return ErrPageCorrupt
	}
	// Crossing the sparse limit must not serialize a yet-unpublished
	// index delta. Promote on the next operation or checkpoint at close.
	if !e.keepPagedWAL() {
		return e.beginCommit()
	}
	return e.lockAndRefresh()
}
