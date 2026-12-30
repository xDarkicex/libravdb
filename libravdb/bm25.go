package libravdb

import (
	"container/heap"
	"context"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

type rankedHit struct {
	id    string
	ord   uint32
	score float64
}

// Keep the worst retained row at the root. IDs break ties independently
// of map iteration order and survive compaction and historical scans.
type rankedWindow struct {
	hits []rankedHit
	asc  bool
}

func (w rankedWindow) Len() int { return len(w.hits) }
func (w rankedWindow) worse(a, b rankedHit) bool {
	if a.score == b.score {
		return a.id > b.id
	}
	if w.asc {
		return a.score > b.score
	}
	return a.score < b.score
}
func (w rankedWindow) Less(i, j int) bool { return w.worse(w.hits[i], w.hits[j]) }
func (w rankedWindow) Swap(i, j int)      { w.hits[i], w.hits[j] = w.hits[j], w.hits[i] }
func (w *rankedWindow) Push(v any)        { w.hits = append(w.hits, v.(rankedHit)) }
func (w *rankedWindow) Pop() any          { n := w.Len() - 1; v := w.hits[n]; w.hits = w.hits[:n]; return v }

func (e *Executor) executeBM25(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan) (*SearchResults, error) {
	stats := explainRanking(ctx)
	if stats != nil {
		defer stats.finish(time.Now())
	}
	search := plan.BM25
	var rows []Record
	var ranks []rankedHit
	selectRows := func(x *bm25.Index, read singlefile.BM25Reader) error {
		if plan.Limit == 0 {
			return nil
		}
		scores, err := scoreBM25(ctx, x, search.Query, stats)
		if err != nil {
			return err
		}
		if plan.SnapshotLSN == 0 && epochFromContext(ctx) == nil && transactionFromContext(ctx) == nil {
			trackSQLRowsExamined(ctx, len(scores))
		}
		size := math.MaxInt
		if plan.Limit >= 0 && plan.Limit <= math.MaxInt-plan.Offset {
			size = plan.Offset + plan.Limit
		}
		w := rankedWindow{asc: plan.OrderBy != "" && !plan.IsDesc, hits: make([]rankedHit, 0, min(size, len(scores), 128))}
		fields := singlefile.BM25ID
		if planHasPredicates(plan) || len(plan.FTSPredicates) > 0 {
			fields = singlefile.BM25Metadata
		}
		for ord, score := range scores {
			if err := ctx.Err(); err != nil {
				return err
			}
			item := read(ord, fields)
			if fields == singlefile.BM25Metadata {
				r := Record{ID: item.ID, Metadata: item.Metadata, Ordinal: item.Ordinal, Version: item.Version}
				if !planMatchesRecord(plan, r) || !recordMatchesFTSPredicates(r, plan.FTSPredicates) {
					continue
				}
			}
			if stats != nil {
				stats.BM25Candidates++
			}
			hit := rankedHit{item.ID, ord, score}
			if w.Len() < size {
				w.hits = append(w.hits, hit)
				if w.Len() == size {
					heap.Init(&w)
				}
			} else if w.worse(w.hits[0], hit) {
				w.hits[0] = hit
				heap.Fix(&w, 0)
			}
		}
		sort.Sort(sort.Reverse(&w))
		ranks = w.hits[min(plan.Offset, w.Len()):]
		rows = make([]Record, len(ranks))
		for i, hit := range ranks {
			v := read(hit.ord, singlefile.BM25Full)
			rows[i] = Record{ID: v.ID, Ordinal: v.Ordinal, Version: v.Version, Metadata: cloneMetadata(v.Metadata), Vector: slices.Clone(v.Vector)}
		}
		return nil
	}
	if err := withBM25(ctx, col, plan, search.Index, selectRows); err != nil {
		return nil, err
	}
	if search.Star {
		copy := *plan
		copy.Projections = append(collectionColumns(col), search.Alias)
		plan = &copy
	}
	result := &SearchResults{Total: len(rows), Columns: plan.Projections, ColumnTypes: collectionColumnTypes(col, plan.Projections)}
	for i, name := range result.Columns {
		if name == search.Alias {
			result.ColumnTypes[i] = catalog.TypeFloat
		}
	}
	for i, row := range rows {
		hit := &SearchResult{ID: row.ID, Ordinal: row.Ordinal, Version: row.Version, Score: float32(ranks[i].score)}
		setProjectedValue(hit, search.Alias, ranks[i].score)
		result.Results = append(result.Results, e.attachRecordMetadata(col, hit, plan, row))
	}
	return result, nil
}

func withBM25(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan, name string, selectRows func(*bm25.Index, singlefile.BM25Reader) error) error {
	if plan.SnapshotLSN == 0 && epochFromContext(ctx) == nil && transactionFromContext(ctx) == nil {
		native, ok := col.storage.(*singlefile.Collection)
		if !ok {
			return fmt.Errorf("BM25 requires single-file storage")
		}
		err := native.WithBM25(ctx, name, func(x *bm25.Index, view singlefile.BM25View) error {
			trackSQLIndexHit(ctx, 1)
			return selectRows(x, view.Read)
		})
		if err != nil {
			return err
		}
	} else {
		// Never mix a live document frequency or length with an older row set.
		var x *bm25.Index
		for _, def := range col.Config().SQLIndexes {
			if def.BM25 != nil && strings.EqualFold(def.Name, name) {
				x = bm25.New(def.Columns, *def.BM25)
				break
			}
		}
		if x == nil {
			return fmt.Errorf("BM25 index %q not found", name)
		}
		var visible []Record
		err := forEachAggregateRecord(ctx, col, plan, func(r Record) error {
			x.Add(uint32(len(visible)), r.ID, r.Metadata)
			visible = append(visible, r)
			return nil
		})
		if err != nil {
			return err
		}
		if err := selectRows(x, func(ord uint32, _ singlefile.BM25Fields) singlefile.BM25Row {
			r := visible[ord]
			return singlefile.BM25Row{ID: r.ID, Ordinal: r.Ordinal, Metadata: r.Metadata, Version: r.Version, Vector: r.Vector}
		}); err != nil {
			return err
		}
	}
	return nil
}

func scoreBM25(ctx context.Context, x *bm25.Index, query string, stats *SQLExplainRanking) (map[uint32]float64, error) {
	if stats == nil {
		return x.Scores(ctx, query)
	}
	return x.ScoresWithVisits(ctx, query, &stats.PostingsExamined)
}

// RRF gives no lexical contribution to non-matches. Keep its candidate set
// intact and attach just the matching scores by physical ID.
func bm25Signal(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan, c optimizer.RRFComponent) (map[string]float64, error) {
	var values map[string]float64
	err := withBM25(ctx, col, plan, c.TextColumn, func(x *bm25.Index, read singlefile.BM25Reader) error {
		scores, err := scoreBM25(ctx, x, c.TextQuery, explainRanking(ctx))
		if err != nil {
			return err
		}
		values = make(map[string]float64, len(scores))
		for ord, score := range scores {
			values[read(ord, singlefile.BM25ID).ID] = score
		}
		return nil
	})
	return values, err
}
