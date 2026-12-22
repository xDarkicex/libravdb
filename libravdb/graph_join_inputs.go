package libravdb

import (
	"context"
	"errors"
	"strings"

	"github.com/xDarkicex/libravdb/internal/optimizer"
)

// Only a single live join can discard non-seeds and resolve destinations from
// committed storage. Other paths need their merged or shared record set.
type graphJoinInputs struct {
	seeds   []Record
	live    *Collection
	visible map[string]*Record
}

func loadGraphJoinInputs(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan) (graphJoinInputs, error) {
	if len(plan.GraphJoins) == 1 && liveRelationalScan(ctx, plan) {
		predicates := graphJoinSourcePredicates(plan.Predicates, plan.GraphJoins[0], plan.CollectionName)
		if len(predicates) > 0 {
			seeds, err := filteredGraphSeeds(ctx, col, predicates)
			return graphJoinInputs{seeds: seeds, live: col}, err
		}
	}
	rows, err := recordsVisibleInContext(ctx, col)
	if err != nil {
		return graphJoinInputs{}, err
	}
	visible := make(map[string]*Record, len(rows))
	for i := range rows {
		visible[rows[i].ID] = &rows[i]
	}
	return graphJoinInputs{seeds: rows, visible: visible}, nil
}

func filteredGraphSeeds(ctx context.Context, col *Collection, predicates []optimizer.RelationalPredicate) ([]Record, error) {
	if id, ok := exactStringID(predicates); ok {
		trackSQLIndexHit(ctx, 1)
		trackSQLRowsExamined(ctx, 1)
		row, found, err := graphJoinLookup(ctx, col, id)
		if err != nil || !found || !recordMatchesPredicatesTracked(ctx, row, predicates) {
			return nil, err
		}
		return []Record{row}, nil
	}
	if rows, used, err := indexedGraphSeeds(ctx, col, predicates); used || err != nil {
		return rows, err
	}
	return scanGraphSeeds(ctx, col, predicates)
}

// A posting list restricts candidates only. Recheck every source conjunct,
// including the indexed comparison, against the current owned record.
func indexedGraphSeeds(ctx context.Context, col *Collection, predicates []optimizer.RelationalPredicate) ([]Record, bool, error) {
	for _, pred := range predicates {
		field, ok := col.graphTextIndex(pred)
		if !ok {
			continue
		}
		rows, used, err := col.lookupIndexedMetadata(ctx, field, string(pred.PredicateValue().Bytes()))
		if err != nil || !used {
			return nil, used, err
		}
		trackSQLIndexHit(ctx, 1)
		trackSQLRowsExamined(ctx, len(rows))
		seeds := rows[:0]
		for _, row := range rows {
			if recordMatchesPredicatesTracked(ctx, row, predicates) {
				seeds = append(seeds, row)
			}
		}
		clear(rows[len(seeds):])
		return seeds, true, ctx.Err()
	}
	return nil, false, nil
}

func (c *Collection) graphTextIndex(pred optimizer.RelationalPredicate) (string, bool) {
	if !isPlainEquality(pred) || strings.EqualFold(pred.Column, "uuid") {
		return "", false
	}
	value := pred.PredicateValue()
	if value.Kind != optimizer.ScalarString && value.Kind != optimizer.ScalarBytes {
		return "", false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	for _, field := range c.config.IndexedFields {
		kind, declared := c.config.MetadataSchema[field]
		if declared && kind == StringField && strings.EqualFold(field, pred.Column) {
			return field, true
		}
	}
	return "", false
}

func scanGraphSeeds(ctx context.Context, col *Collection, predicates []optimizer.RelationalPredicate) ([]Record, error) {
	var seeds []Record
	examined := 0
	err := col.scanReadOnly(ctx, func(row Record) error {
		examined++
		if recordMatchesPredicatesTracked(ctx, row, predicates) {
			// Borrowed rows cannot escape the scan or reenter storage.
			row.Metadata = cloneMetadata(row.Metadata)
			row.Vector = cloneVector(row.Vector)
			seeds = append(seeds, row)
		}
		return nil
	})
	trackSQLRowsExamined(ctx, examined)
	return seeds, err
}

func (in graphJoinInputs) destination(ctx context.Context, id string) (Record, bool, error) {
	if in.live != nil {
		return graphJoinLookup(ctx, in.live, id)
	}
	row, ok := in.visible[id]
	if !ok {
		return Record{}, false, nil
	}
	return *row, true, nil
}

func graphJoinLookup(ctx context.Context, col *Collection, id string) (Record, bool, error) {
	if err := ctx.Err(); err != nil {
		return Record{}, false, err
	}
	row, err := col.Get(ctx, id)
	if errors.Is(err, ErrRecordNotFound) {
		return Record{}, false, ctx.Err()
	}
	return row, err == nil, err
}
