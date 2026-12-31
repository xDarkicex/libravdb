package singlefile

import (
	"context"
	"fmt"
	"strings"

	"github.com/xDarkicex/libravdb/internal/index"
)

// TextKeyProjection contains only immutable string keys and owned copies of
// records requested by key or physical ID. It never exports live metadata.
type TextKeyProjection struct {
	Owners   map[string]string
	Matches  []*index.VectorEntry
	Examined int
}

// ProjectTextKey reads one consistent view. Unsupported column representations
// fall back to the executor's general key encoder.
func (c *Collection) ProjectTextKey(ctx context.Context, column string, keys, ids map[string]struct{}) (TextKeyProjection, bool, error) {
	if err := c.engine.materialize(); err != nil {
		return TextKeyProjection{}, false, err
	}

	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	var out TextKeyProjection
	if c.closed.Load() || c.engine.closed.Load() {
		return out, false, fmt.Errorf("collection %s is closed", c.name)
	}
	col := c.engine.state.Collections[c.name]
	if col == nil || col.Deleted {
		return out, false, fmt.Errorf("collection %s not found", c.name)
	}
	out.Owners = make(map[string]string, col.LiveCount)
	for id, rec := range col.allRecords {
		if rec.Deleted {
			continue
		}
		if err := ctx.Err(); err != nil {
			return out, false, err
		}
		if !out.add(id, rec, column, keys, ids) {
			return TextKeyProjection{}, false, nil
		}
	}
	return out, true, nil
}

func (p *TextKeyProjection) add(id string, rec *recordValue, column string, keys, ids map[string]struct{}) bool {
	p.Examined++
	_, wanted := ids[id]
	for name, value := range rec.readMetadata() {
		if !strings.EqualFold(name, column) || value == nil {
			continue
		}
		text, ok := value.(string)
		if !ok || name != column || p.Owners[text] != "" {
			return false
		}
		p.Owners[text] = id
		if _, hit := keys[text]; hit {
			wanted = true
		}
	}
	if wanted {
		entry := cloneEntry(rec)
		entry.ID = id
		p.Matches = append(p.Matches, entry)
	}
	return true
}
