package singlefile

import (
	"context"
	"encoding/binary"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// GraphSeed belongs to the same committed snapshot as its node ID.
type GraphSeed struct {
	Node   uint64
	Record storage.TemporalRecord
}

// CurrentGraphSeeds rejects definite string mismatches before decoding nested
// values. Changed paged collections need a merged scan in the epoch reader.
func (e *Engine) CurrentGraphSeeds(ctx context.Context, name string, snapshot uint64, field, want string) ([]GraphSeed, bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	c := e.state.Collections[name]
	if c == nil || c.Deleted || !e.currentGraphSnapshot(snapshot) {
		return nil, false, nil
	}
	var seeds []GraphSeed
	add := func(id string, r *recordValue) {
		if !r.Deleted && !r.graphStringMismatch(field, want) {
			seeds = append(seeds, GraphSeed{r.GraphNodeID, graphPointRecord(id, r)})
		}
	}
	if d := c.demand; d != nil {
		if len(d.directories) != 0 || c.recordCount() != 0 {
			return nil, false, nil
		}
		for _, page := range d.Collections[name].Primary {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			raw, err := d.checked(page.Span, false)
			if err != nil {
				return nil, false, err
			}
			leaf, err := decodePrimaryLeaf(raw)
			if err != nil {
				return nil, false, err
			}
			for _, at := range leaf.offsets {
				n := binary.LittleEndian.Uint32(raw[at:])
				id := string(raw[at+4 : at+4+n])
				row, err := d.baseRecord(leaf.row(int(at + 4 + n)))
				if err != nil {
					return nil, false, err
				}
				add(id, row)
			}
		}
	} else {
		for id, r := range c.allRecords {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			add(id, r)
		}
	}
	return seeds, true, nil
}

func (e *Engine) currentGraphSnapshot(snapshot uint64) bool {
	return len(e.commitCatalog) > 0 && e.commitCatalog[len(e.commitCatalog)-1].LSN == snapshot && snapshot >= e.oldestRetainedLSN
}

func graphPointRecord(id string, r *recordValue) storage.TemporalRecord {
	return storage.TemporalRecord{ID: id, Vector: cloneVector(r.readVector()), Metadata: r.readMetadata(), Ordinal: r.Ordinal, Version: r.Version}
}

// GraphSnapshotCurrent validates a batch of candidate IDs, including an empty posting.
func (e *Engine) GraphSnapshotCurrent(snapshot uint64) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.currentGraphSnapshot(snapshot)
}
