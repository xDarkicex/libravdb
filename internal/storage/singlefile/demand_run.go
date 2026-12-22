package singlefile

import (
	"bytes"
	"encoding/gob"
	"fmt"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/util"
)

// A run summarizes a disjoint interval of committed WAL. Ordinary recovery
// skips these optional chunks and retains the complete temporal history.
const chunkPagedRun = 0x5052
const runBytes = 1 << 20
const runTransactions = 512

type pagedRun struct {
	Start, End          int64
	Base, LSN, Tx, Node uint64
	Last                commitEntry
	Collections         map[string]runCollection
	Tombstones          []uint64
	Graph               []runGraph
}
type runCollection struct {
	Next           uint32
	Count, Updated uint64
	Rows           map[string]runRow
	Holes          []uint32
}
type runRow struct {
	Version, Created, Updated, Node uint64
	Ordinal                         uint32
	Deleted                         bool
	Data                            []byte
}
type runGraph struct {
	Header  walFrameHeader
	Payload []byte
	Commit  uint64
}

// Track only holes made by this suffix, including delete/reinsert pairs.
// Copying all earlier holes into every run makes repeated deletes quadratic.
func (d *demandView) noteDeletion(name string, ordinal uint32) {
	if d.deletedOrdinals == nil {
		return
	}
	if d.deletedOrdinals[name] == nil {
		d.deletedOrdinals[name] = make(map[uint32]struct{})
	}
	d.deletedOrdinals[name][ordinal] = struct{}{}
}

func (e *Engine) prepareRun(start int64, base uint64, graph, tombs int) error {
	r := pagedRun{Start: start, End: e.walAppliedOffset, Base: base, LSN: e.lastLSN.Load(), Tx: e.lastTxID.Load(), Node: e.state.NextGraphNodeID, Collections: make(map[string]runCollection), Tombstones: e.state.TombstonedGraphNodeIDs[tombs:]}
	if n := len(e.commitCatalog); n > 0 {
		r.Last = e.commitCatalog[n-1]
	}
	for _, f := range e.deferredGraphFrames[graph:] {
		r.Graph = append(r.Graph, runGraph{f.record.Header, f.record.Payload, f.commitLSN})
	}
	for name, c := range e.state.Collections {
		a := runCollection{Next: c.NextOrdinal, Count: c.LiveCount, Updated: c.UpdatedLSN, Rows: make(map[string]runRow)}
		for id, v := range c.Records {
			if v.UpdatedLSN <= base {
				continue
			}
			var enc util.BinaryEncoder
			if !v.Deleted {
				if err := v.writePayload(&enc); err != nil {
					return err
				}
			}
			a.Rows[id] = runRow{v.Version, v.CreatedLSN, v.UpdatedLSN, v.GraphNodeID, v.Ordinal, v.Deleted, enc.Buf}
		}
		for ord := range e.demand.deletedOrdinals[name] {
			if c.changedOrdinals[ord] == "" {
				a.Holes = append(a.Holes, ord)
			}
		}
		r.Collections[name] = a
	}
	var b bytes.Buffer
	if err := gob.NewEncoder(&b).Encode(r); err != nil {
		return err
	}
	if b.Len() <= maxChunkSize {
		e.demand.pendingRun = b.Bytes()
	}
	return nil
}

func (e *Engine) restoreRuns() error {
	provider, ok := e.indexProvider.(IncrementalIndexRecoveryProvider)
	if !ok && len(e.demand.runs) > 0 {
		return fmt.Errorf("missing incremental provider")
	}
	for _, r := range e.demand.runs {
		for name, a := range r.Collections {
			c := e.state.Collections[name]
			if c == nil {
				return ErrPageCorrupt
			}
			c.NextOrdinal, c.LiveCount, c.UpdatedLSN = a.Next, a.Count, a.Updated
			for _, ord := range a.Holes {
				c.changedOrdinals[ord] = ""
			}
			for id, v := range a.Rows {
				row := &recordValue{Version: v.Version, CreatedLSN: v.Created, UpdatedLSN: v.Updated, GraphNodeID: v.Node, Ordinal: v.Ordinal, Deleted: v.Deleted}
				c.Records[id] = row
				if v.Deleted {
					if err := provider.ApplyIndexDelete(name, id, v.Ordinal, &c.Config); err != nil {
						return err
					}
					continue
				}
				if err := row.loadPayload(&util.BinaryDecoder{Data: v.Data}, &c.labels, false); err != nil {
					return err
				}
				ensureOrdinalSlot(c, v.Ordinal, id)
				if err := provider.ApplyIndexPut(name, &index.VectorEntry{ID: id, Version: v.Version, Ordinal: v.Ordinal, GraphNodeID: v.Node}, false, 0, &c.Config); err != nil {
					return err
				}
			}
		}
		for _, g := range r.Graph {
			e.deferredGraphFrames = append(e.deferredGraphFrames, deferredGraphFrame{walRecord{Header: g.Header, Payload: g.Payload}, g.Commit})
		}
		e.state.TombstonedGraphNodeIDs = append(e.state.TombstonedGraphNodeIDs, r.Tombstones...)
		e.state.NextGraphNodeID = r.Node
		e.lastLSN.Store(r.LSN)
		e.lastTxID.Store(r.Tx)
		if r.Last.LSN != 0 {
			e.recordCommitLocked(r.Last.LSN, r.Last.Timestamp)
		}
	}
	if len(e.demand.runs) > 0 {
		e.demand.runs = nil
		return e.rebuildReverseDirectoryFromRecords()
	}
	return nil
}
