package singlefile

import (
	"errors"
	"fmt"
	"os"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func (d *demandView) end() int64 {
	return int64(d.meta.IndexOffset + 16 + d.meta.IndexLength + d.GraphBytes)
}

// Only ordinary row and graph changes can be represented in a sparse view.
// Before binding any live indexes, reject catalog changes, torn frames or a
// replacement checkpoint and let standard recovery handle them.
func (d *demandView) acceptTail(f *os.File, size int64) bool {
	// Inspect only framing here. replayWALRange validates both checksums
	// before applying each record. Avoid allocating a contiguous copy of the WAL.
	reader := replayReader{file: f, end: size}
	var buf [16 + 40]byte
	d.replayStart = d.end()
	d.readDirectories(f, size)
	off := d.replayStart
	for off < size {
		if reader.read(buf[:], off, true) != nil {
			return false
		}
		h := decodeChunkHeader(buf[:16])
		if h.Magic == chunkMagic && (h.Kind == chunkPagedRun || h.Kind == directoryChunk) && h.PayloadLen <= maxChunkSize && int64(h.PayloadLen) <= size-off-16 {
			off += 16 + int64(h.PayloadLen)
			continue
		}
		if h.Magic != chunkMagic || h.Kind != chunkTypeWAL || h.PayloadLen < 40 || h.PayloadLen > maxChunkSize || int64(h.PayloadLen) > size-off-16 {
			return false
		}
		frame := decodeWALHeader(buf[16:])
		if frame.LSN <= d.LSN || uint64(frame.PayloadLen) != h.PayloadLen-40 {
			return false
		}
		switch frame.RecordType {
		case recordTypeTxBegin, recordTypeTxCommit, recordTypeTxAbort,
			recordTypeGraphIDReserve, recordTypeOrdinalReserve, recordTypeRecordPut, recordTypeRecordDelete,
			recordTypeGraphEdgeAdd, recordTypeGraphEdgeRemove, recordTypeGraphNodeDrop, recordTypeGraphVertexLabel:
		default:
			return false
		}
		off += 16 + int64(h.PayloadLen)
	}
	return off == size
}

func (e *Engine) keepPagedWAL() bool {
	return e.demand != nil && e.walSync && !e.catalogDirty && len(e.pendingCommunityChunk) == 0
}

// Seed only the prior rows a write needs. Reads check this map first,
// including tombstones. Unindexed historical operations restore the base and
// replay the exact WAL prefix instead of relying on these partial histories.
func (e *Engine) seedRow(name, id string) error {
	if e.demand == nil {
		return nil
	}
	c := e.state.Collections[name]
	if c == nil || c.Records[id] != nil {
		return nil
	}
	v, found, err := e.demand.runLookup(name, id)
	if err != nil {
		return err
	}
	if found && v.Deleted {
		c.Records[id], err = v.record()
		return err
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
	_, key, err := d.runIdentity(d.names[c.ID], ordinal, 0)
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
	if !e.keepPagedWAL() {
		return e.beginCommit()
	}
	if err := e.lockAndRefresh(); err != nil {
		return err
	}
	// Only publish a summary of the exact prefix captured on open. The
	// following WAL sync covers both the optional chunk and the new write.
	if d := e.demand; d != nil && d.pendingRun != nil {
		data, stage, err := e.encodePending(d)
		if err != nil {
			e.endCommit()
			return err
		}
		if data == nil {
			return nil
		}
		// Recycled ranges were unreachable before this commit. A crash before
		// publishing the new hint leaves the previous root and WAL intact.
		for _, w := range d.pendingReuse {
			if _, err := e.file.WriteAt(w.data, w.off); err != nil {
				e.endCommit()
				return err
			}
		}
		if traceEnabled() {
			var reused int
			for _, w := range d.pendingReuse {
				reused += len(w.data)
			}
			fmt.Fprintf(os.Stderr, "singlefile: reused_bytes=%d\n", reused)
		}
		d.pendingReuse = nil
		off := e.walAppliedOffset
		if len(stage) > 0 {
			if err := writeFullAt(e.file, stage, off); err != nil {
				rollback := e.file.Truncate(off)
				e.endCommit()
				return errors.Join(err, rollback)
			}
			off += int64(len(stage))
		}
		if _, err := e.appendChunkLocked(directoryChunk, data); err != nil {
			rollback := e.file.Truncate(e.walAppliedOffset)
			e.endCommit()
			return errors.Join(err, rollback)
		}
		e.walAppliedOffset = off + 16 + int64(len(data))
		if err := d.publishHint(e.file, off); err != nil {
			e.endCommit()
			return err
		}
		if d.packDue {
			prior := e.file
			if err := e.packTailLocked(d); err != nil {
				if prior != e.file || errors.Is(err, ErrPageCorrupt) {
					e.endCommit()
					return err
				}
				if traceEnabled() {
					fmt.Fprintf(os.Stderr, "singlefile: tail compaction skipped: %v\n", err)
				}
			}
		}

	}
	return nil
}
