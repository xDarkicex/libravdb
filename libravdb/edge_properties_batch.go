package libravdb

import (
	"context"
	"fmt"
	"runtime"
	"sync"

	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/storage"
)

const parallelPropertyThreshold = 1024

// Only the caller touches session state. Workers write disjoint property
// fields. Join before returning scratch or publishing anything to the epoch.
func (w *edgeScratch) prepareLarge(ctx context.Context, db *Database, b edgeInput) error {
	n := len(b.Properties)
	workers := min(8, runtime.GOMAXPROCS(0), n/512)
	var wg sync.WaitGroup
	var failed [8]int
	var errs [8]error
	for k := range workers {
		lo, hi := k*n/workers, (k+1)*n/workers
		wg.Go(func() {
			failed[k], errs[k] = normalizeRange(ctx, w.rows, b.Properties, lo, hi)
		})
	}
	index, err := w.resolveRange(ctx, db, b)
	wg.Wait()
	// Preserve serial error order: endpoints precede properties on ties.
	for k := range workers {
		if errs[k] != nil && failed[k] < index {
			index, err = failed[k], errs[k]
		}
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		return fmt.Errorf("GRAPH_EDGES row %d: %w", index+1, err)
	}
	return nil
}

func (w *edgeScratch) resolveRange(ctx context.Context, db *Database, b edgeInput) (int, error) {
	for i, target := range b.Targets {
		if err := ctx.Err(); err != nil {
			return i, err
		}
		if w.cache != nil {
			w.cache.row = i
		}
		row, err := w.resolveRow(ctx, db, b.fields(i), target)
		if err != nil {
			return i, err
		}
		r := &w.rows[i]
		r.Collection, r.Kind, r.Src, r.Tgt, r.Weight = row.Collection, row.Kind, row.Src, row.Tgt, row.Weight
	}
	return len(b.Targets), nil
}

func normalizeRange(ctx context.Context, rows []storage.GraphEdgeOp, raw [][]byte, lo, hi int) (int, error) {
	var free []byte
	for i := lo; i < hi; i++ {
		if err := ctx.Err(); err != nil {
			return i, err
		}
		if len(raw[i]) == 0 {
			continue
		}
		if len(free) < len(raw[i])+1 && len(raw[i]) < 4096 {
			free = make([]byte, min(32768, (hi-i)*64+len(raw[i])))
		}
		p, err := graph.NormalizeEdgePropertiesInto(free[:0], raw[i])
		if err != nil {
			return i, err
		}
		rows[i].Properties = p[:len(p):len(p)]
		if len(p) > 0 {
			free = p[len(p):cap(p)]
		}
	}
	return hi, nil
}
