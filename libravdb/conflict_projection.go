package libravdb

import (
	"context"

	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func projectConflictRows(ctx context.Context, c *Collection, target []string, entries []VectorEntry) (conflictRows, bool, error) {
	if len(target) != 1 || epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil {
		return conflictRows{}, false, nil
	}
	keys := make(map[string]struct{}, len(entries))
	ids := make(map[string]struct{}, len(entries))
	for _, entry := range entries {
		ids[entry.ID] = struct{}{}
		if key, ok := namedUniqueKey(entry.ID, entry.Metadata, target); ok {
			keys[key] = struct{}{}
		}
	}
	return c.projectTextKeys(ctx, target, keys, ids)
}

func (c *Collection) projectTextKeys(ctx context.Context, target []string, keys, ids map[string]struct{}) (conflictRows, bool, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	store, ok := c.storage.(*singlefile.Collection)
	if !ok || c.shards != nil || c.closed {
		return conflictRows{}, false, nil
	}
	projection, used, err := store.ProjectTextKey(ctx, target[0], keys, ids)
	if !used || err != nil {
		return conflictRows{}, used, err
	}
	trackSQLRowsExamined(ctx, projection.Examined)
	w := conflictRows{col: c, target: target, owners: projection.Owners, rows: make(map[string]Record, len(ids)+len(projection.Matches))}
	for _, hit := range projection.Matches {
		w.rows[hit.ID] = recordFromIndexEntry(hit)
	}
	return w, true, nil
}

func (w *conflictRows) takenByOther(key, id string) bool {
	owner := w.owners[key]
	return owner != "" && owner != id
}
