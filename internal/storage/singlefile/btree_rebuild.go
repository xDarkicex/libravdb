package singlefile

import (
	"fmt"

	"github.com/xDarkicex/libravdb/internal/index"
)

// WithCurrentBTreeEntries supplies the scalar index keys and values from
// the current committed records. The callback publishes the rebuilt index
// before the engine can refresh the WAL again, and must not reenter it.
func (e *Engine) WithCurrentBTreeEntries(name string, publish func([]*index.VectorEntry) error) error {
	if err := e.materialize(); err != nil {
		return err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}
	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found", name)
	}
	entries := make([]*index.VectorEntry, 0, collection.recordCount())
	for id, record := range collection.allRecords {
		if id == "" || record.Deleted {
			continue
		}
		entries = append(entries, &index.VectorEntry{
			ID:          id,
			Ordinal:     record.Ordinal,
			Version:     record.Version,
			GraphNodeID: record.GraphNodeID,
		})
	}
	return publish(entries)
}
