package singlefile

import (
	"github.com/xDarkicex/libravdb/internal/util"
)

// A run summarizes a disjoint interval of committed WAL. Ordinary recovery
// skips these optional chunks and retains the complete temporal history.
const chunkPagedRun = 0x5052
const runBytes = 1 << 20
const runTransactions = 512

type pagedRun struct {
	History             []historyPage
	Intervals           uint32
	PackedThrough       int64
	Free                []freeSlot
	alloc               runAllocator
	graphData           []byte
	Previous            int64
	Start, End          int64
	Base, LSN, Tx, Node uint64
	Last                commitEntry
	Collections         map[string]runCollection
	Tombstones          []uint64
	Graph               []runGraph
	GraphPages          []runExtent
}
type runCollection struct {
	Pages          []rowPage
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
	if dirs := e.demand.directories; len(dirs) > 0 && len(dirs[0].Free) > 0 && olderGenerationsIdle(e.file, dirs[0].End) {
		r.alloc.f = e.file
	}
	if err := e.demand.consolidate(&r); err != nil {
		return err
	}
	r.Intervals = 1
	if dirs := e.demand.directories; len(dirs) > 0 {
		r.Intervals += dirs[0].Intervals
		r.PackedThrough = dirs[0].PackedThrough
		r.History = dirs[0].History
	}
	e.demand.packDue = r.Intervals%packInterval == 0
	e.demand.pendingRun = &r
	e.demand.pendingStart = start
	return nil
}

// Compression and encoding only belong to a writer about to publish this
// frontier. A read-only open has no reason to construct the output bytes.
func (e *Engine) encodePending(d *demandView) (data, stage []byte, err error) {
	r := d.pendingRun
	d.pendingRun = nil
	if r.End != e.walAppliedOffset {
		return nil, nil, nil
	}
	if e.historyCheckpoints && d.seal.Offset > 0 && !d.packDue {
		stage, err = stageInterval(e.file, d.pendingStart, r.End)
		if err != nil {
			return nil, nil, err
		}
		r.End += int64(len(stage))
	}
	data, err = encodeRunDirectory(r)
	if err != nil || len(data) > maxChunkSize {
		return nil, nil, err
	}
	d.pendingReuse = r.alloc.writes
	return data, stage, nil
}

func (e *Engine) restoreRuns() error {
	dirs := e.demand.directories
	if len(dirs) == 1 {
		e.demand.history.pages = dirs[0].History
	}
	for i := len(dirs) - 1; i >= 0; i-- {
		r := dirs[i]
		for name, a := range r.Collections {
			c := e.state.Collections[name]
			if c == nil {
				return ErrPageCorrupt
			}
			c.NextOrdinal, c.LiveCount, c.UpdatedLSN = a.Next, a.Count, a.Updated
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
	return nil
}
