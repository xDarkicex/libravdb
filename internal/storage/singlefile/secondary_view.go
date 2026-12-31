package singlefile

import (
	"context"
	"errors"
	"slices"
)

// SecondaryView keeps postings, WAL replacements and row payloads at the
// same committed version. All slices and row data are borrowed until return.
type SecondaryView struct {
	c   *Collection
	col *persistedCollection
}

var errMaterializeSecondary = errors.New("secondary view needs materialization")

// WithSecondary retries a missing paged index against materialized rows.
// visit must not re-enter storage or emit results before resolving its probes.
func (c *Collection) WithSecondary(ctx context.Context, visit func(SecondaryView) error) error {
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := c.readSecondary(visit)
		if err != errMaterializeSecondary {
			return err
		}
		if err := c.engine.materialize(); err != nil {
			return err
		}
	}
}

func (c *Collection) readSecondary(visit func(SecondaryView) error) error {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	col, err := c.readOnlyCollectionLocked()
	if err != nil {
		return err
	}
	return visit(SecondaryView{c, col})
}

func (v SecondaryView) Version() (uint64, uint64) { return v.col.ID, v.col.UpdatedLSN }
func (v SecondaryView) Len() int                  { return int(v.col.LiveCount) }
func (v SecondaryView) Indexed(field string) bool {
	return slices.Contains(v.col.Config.IndexedFields, field)
}

// Postings reads the same checkpoint lists as SecondaryIDs, without expanding
// ordinals into IDs before the planner has chosen its access path.
func (v SecondaryView) Postings(ctx context.Context, field string, keys []string) (map[string][]uint32, bool, error) {
	return v.c.secondaryPostings(ctx, v.col, field, keys)
}

func (v SecondaryView) EachMetadata(ctx context.Context, fn func(uint32, string, map[string]any)) error {
	if v.col.demand != nil {
		return errMaterializeSecondary
	}
	for ord := 0; ord < v.col.ordinalLimit(); ord++ {
		id := v.col.ordinalID(uint32(ord))
		if id == "" {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		row := v.col.record(id, &recordValue{})
		if row != nil && !row.Deleted {
			fn(uint32(ord), id, row.readMetadata())
		}
	}
	return nil
}

func (v SecondaryView) Visit(ord uint32, fn func(string, uint32, uint64, []float32, map[string]any) error) error {
	if v.col.demand == nil {
		if int(ord) >= v.col.ordinalLimit() {
			return ErrPageCorrupt
		}
		return visitReadOnlyOrdinal(v.col, ord, fn)
	}
	id, err := v.col.pagedID(ord)
	if err != nil {
		return err
	}
	row := v.col.record(id, &recordValue{})
	if row == nil {
		row, err = v.col.demand.lookup(v.c.name, id)
		if err != nil {
			return err
		}
	}
	if row == nil || row.Deleted || row.Ordinal != ord {
		return ErrPageCorrupt
	}
	return fn(id, ord, row.Version, row.readVector(), row.readMetadata())
}

// A bounded journal lets SQL refresh a warm index without retaining row
// payloads. A missed interval (including a schema change) forces a rebuild.
type secondaryChange struct {
	lsn uint64
	ord uint32
}

func (col *persistedCollection) secondaryChanged(lsn uint64, ord uint32) {
	if len(col.Config.IndexedFields) == 0 || col.demand != nil {
		return
	}
	if len(col.secondaryChanges) == 0 {
		col.secondaryBase = col.UpdatedLSN
	}
	if len(col.secondaryChanges) == 256 {
		// Keep the last half. Never claim coverage of a partial commit.
		col.secondaryBase = col.secondaryChanges[127].lsn
		col.secondaryChanges = col.secondaryChanges[:copy(col.secondaryChanges, col.secondaryChanges[128:])]
	}
	col.secondaryChanges = append(col.secondaryChanges, secondaryChange{lsn, ord})
}

// ChangesSince supplies the current metadata for each changed ordinal. An
// ordinal may appear more than once. A nil payload removes its previous keys.
func (v SecondaryView) ChangesSince(lsn uint64, fn func(uint32, map[string]any)) bool {
	col := v.col
	log := col.secondaryChanges
	if col.demand != nil || len(log) == 0 || lsn < col.secondaryBase || lsn >= col.UpdatedLSN || log[len(log)-1].lsn != col.UpdatedLSN {
		return false
	}
	for i := len(log) - 1; i >= 0 && log[i].lsn > lsn; i-- {
		ord := log[i].ord
		var metadata map[string]any
		if int(ord) < col.ordinalLimit() {
			if id := col.ordinalID(ord); id != "" {
				if row := col.record(id, &recordValue{}); row != nil && !row.Deleted {
					metadata = row.readMetadata()
				}
			}
		}
		fn(ord, metadata)
	}
	return true
}
