package libravdb

import (
	"context"
	"slices"
	"strings"
	"sync"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// Query-time bindings determine the comparison domain. Keep the derived keys
// distinct from native metadata equality (SQL compares numeric strings too).
type sqlSecondaryField struct {
	name   string
	domain optimizer.ScalarKind
}
type sqlSecondaryCache struct {
	compound map[string]*tupleIndex
	mu       sync.Mutex
	id, lsn  uint64
	fields   map[sqlSecondaryField]*sqlPostings
}
type sqlPostings struct {
	lists    map[string][]uint32
	reverse  map[uint32]string
	ordered  []string
	residual []uint32
}

type sqlIndexProbe struct {
	field, index string
	optimizer.SecondaryProbe
}

// Match single-column declarations only. Composite indexes require their own
// key semantics. Native indexed fields without a SQL name use the field name.
func secondaryName(cfg *CollectionConfig, column string) (string, string) {
	if strings.EqualFold(column, "id") || strings.EqualFold(column, "uuid") {
		return "", ""
	}
	for _, field := range cfg.IndexedFields {
		if !strings.EqualFold(field, column) {
			continue
		}
		for _, idx := range cfg.SQLIndexes {
			if idx.BM25 == nil && idx.WhereColumn == "" && len(idx.Columns) == 1 && strings.EqualFold(idx.Columns[0], field) {
				return field, idx.Name
			}
		}
		if !slices.Contains(cfg.SQLIndexedFields, field) {
			return field, field
		}
	}
	return "", ""
}

func secondaryClause(cfg *CollectionConfig, preds []optimizer.RelationalPredicate) []sqlIndexProbe {
	var probes []sqlIndexProbe
	for _, pred := range preds {
		field, index := secondaryName(cfg, pred.Column)
		if field == "" {
			continue
		}
		if probe, ok := optimizer.PlanSecondary(pred); ok {
			probes = append(probes, sqlIndexProbe{field, index, probe})
		}
	}
	return probes
}

// An OR can be driven by postings only if every branch has a safe superset.
func (c *Collection) secondaryClauses(plan *optimizer.PhysicalPlan) [][]sqlIndexProbe {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed || c.shards != nil || len(c.config.IndexedFields) == 0 {
		return nil
	}
	if len(plan.PredicateAlternatives) == 0 {
		if probes := secondaryClause(c.config, plan.Predicates); len(probes) > 0 {
			return [][]sqlIndexProbe{probes}
		}
		return nil
	}
	clauses := make([][]sqlIndexProbe, 0, len(plan.PredicateAlternatives))
	for _, preds := range plan.PredicateAlternatives {
		probes := secondaryClause(c.config, preds)
		if len(probes) == 0 {
			return nil
		}
		clauses = append(clauses, probes)
	}
	return clauses
}

type sqlIndexRead struct {
	ctx       context.Context
	view      singlefile.SecondaryView
	cache     *sqlSecondaryCache
	cat       *catalog.Catalog
	table     *catalog.TableDef
	buildRows int
	indexes   []string
	hits      int
	ranged    bool
}

// Use checkpoint postings directly for text equality. Other comparisons
// need lossless scalar keys (e.g. float formatting differs from native text).
func (r *sqlIndexRead) checkpoint(p sqlIndexProbe) (map[string][]uint32, bool, error) {
	if p.Domain != optimizer.ScalarString || p.Op != lexer.KindEquals || r.table == nil {
		return nil, false, nil
	}
	if _, _, expr := expressionField(p.field); expr {
		return nil, false, nil
	}
	column, err := r.cat.GetColumn(r.table, catalog.HashIdentifier(p.field))
	if err != nil || column.Type != catalog.TypeString {
		return nil, false, nil
	}
	keys := make([]string, len(p.Keys))
	for i, key := range p.Keys {
		keys[i] = "text:" + key
	}
	lists, used, err := r.view.Postings(r.ctx, p.field, keys)
	if !used || err != nil {
		return nil, used, err
	}
	out := make(map[string][]uint32, len(keys))
	for i, k := range keys {
		out[p.Keys[i]] = lists[k]
	}
	return out, true, nil
}

// Build missing or ordered postings once per committed collection version.
// The engine read lock pins that version through candidate verification.
func (r *sqlIndexRead) postings(p sqlIndexProbe) (*sqlPostings, error) {
	c := r.cache
	id, lsn := r.view.Version()
	key := sqlSecondaryField{p.field, p.Domain}
	if c.id != id || c.fields == nil || (c.lsn != lsn && !r.view.ChangesSince(c.lsn, c.refresh)) {
		c.id = id
		c.fields = make(map[sqlSecondaryField]*sqlPostings)
	}
	c.lsn = lsn
	x := c.fields[key]
	if x == nil {
		lists, used, err := r.checkpoint(p)
		if err != nil {
			return nil, err
		}
		if used {
			return &sqlPostings{lists: lists}, nil
		}
		x = &sqlPostings{lists: make(map[string][]uint32)}
		col, grams := trigramColumn(p.field)
		if !grams {
			x.reverse = make(map[uint32]string, r.view.Len())
		}
		err = r.view.EachMetadata(r.ctx, func(ord uint32, _ string, m map[string]any) {
			r.buildRows++
			if grams {
				v, found := recordMetadataValue(m, col)
				if text, valid := v.(string); valid {
					for g := range trigrams(text) {
						x.lists[g] = append(x.lists[g], ord)
					}
				} else if found && v != nil {
					x.residual = append(x.residual, ord)
				}
				return
			}
			v, ok := secondaryValue(m, p.field)
			if !ok || v == nil {
				return
			}
			k, ok := optimizer.SecondaryKey(v, p.Domain)
			if !ok {
				x.residual = append(x.residual, ord)
				return
			}
			x.reverse[ord] = k
			x.lists[k] = append(x.lists[k], ord)
		})
		if err != nil {
			return nil, err
		}
		c.fields[key] = x
	}
	if p.Op != lexer.KindEquals && x.ordered == nil {
		x.ordered = make([]string, 0, len(x.lists))
		for k := range x.lists {
			x.ordered = append(x.ordered, k)
		}
		slices.Sort(x.ordered)
	}
	return x, nil
}

func (c *sqlSecondaryCache) refresh(ord uint32, m map[string]any) {
	for field, x := range c.fields {
		// Trigram postings have multiple keys per ordinal. Rebuild on next use.
		if _, ok := trigramColumn(field.name); ok {
			delete(c.fields, field)
			continue
		}
		v, exists := secondaryValue(m, field.name)
		key, valid := optimizer.SecondaryKey(v, field.domain)
		old, had := x.reverse[ord]
		if had && valid && key == old {
			continue
		}
		if had {
			list := x.lists[old]
			i, _ := slices.BinarySearch(list, ord)
			list = slices.Delete(list, i, i+1)
			if len(list) == 0 {
				delete(x.lists, old)
				x.ordered = nil
			} else {
				x.lists[old] = list
			}
			delete(x.reverse, ord)
		} else if i, ok := slices.BinarySearch(x.residual, ord); ok {
			x.residual = slices.Delete(x.residual, i, i+1)
		}
		if !exists || v == nil {
			continue
		}
		if !valid {
			i, _ := slices.BinarySearch(x.residual, ord)
			x.residual = slices.Insert(x.residual, i, ord)
			continue
		}
		list := x.lists[key]
		if len(list) == 0 {
			x.ordered = nil
		}
		i, _ := slices.BinarySearch(list, ord)
		x.lists[key] = slices.Insert(list, i, ord)
		x.reverse[ord] = key
	}
}

func rangeBounds(keys []string, p sqlIndexProbe) (int, int) {
	i, found := slices.BinarySearch(keys, p.Keys[0])
	if found && (p.Op == lexer.KindGreaterThan || p.Op == lexer.KindLessEqual) {
		i++
	}
	if p.Op == lexer.KindGreaterThan || p.Op == lexer.KindGreaterEqual {
		return i, len(keys)
	}
	return 0, i
}

// Reject dense probes before copying their lists. A selective conjunct can
// still drive this branch and the full WHERE rechecks every omitted condition.
func (r *sqlIndexRead) probe(clause []sqlIndexProbe, i, budget int) ([]uint32, bool, error) {
	p := clause[i]
	if _, _, expr := expressionField(p.field); !expr && !r.view.Indexed(p.field) {
		return nil, false, nil
	}
	x, err := r.postings(p)
	if err != nil {
		return nil, false, err
	}
	keys := p.Keys
	if p.Op != lexer.KindEquals {
		lo, hi := rangeBounds(x.ordered, p)
		for j, q := range clause {
			if q.field != p.field || q.Domain != p.Domain || q.Op == lexer.KindEquals || j == i {
				continue
			}
			if j < i {
				return nil, false, nil
			}
			a, b := rangeBounds(x.ordered, q)
			lo, hi = max(lo, a), min(hi, b)
		}
		keys = x.ordered[lo:max(hi, lo)]
		if len(keys) > budget {
			return nil, false, nil
		}
	} else if len(keys) > 1 {
		slices.Sort(keys)
		keys = slices.Compact(keys)
	}
	n := len(x.residual)
	for _, key := range keys {
		n += len(x.lists[key])
		if n > budget {
			return nil, false, nil
		}
	}
	if n > budget {
		return nil, false, nil
	}
	if !slices.Contains(r.indexes, p.index) {
		r.indexes = append(r.indexes, p.index)
	}
	if p.Op != lexer.KindEquals {
		r.ranged = true
		r.hits++
	} else {
		r.hits += len(keys)
	}
	if len(keys) == 1 && len(x.residual) == 0 {
		return x.lists[keys[0]], true, nil
	}
	ords := make([]uint32, 0, n)
	ords = append(ords, x.residual...)
	for _, key := range keys {
		ords = append(ords, x.lists[key]...)
	}
	slices.Sort(ords)
	return slices.Compact(ords), true, nil
}

func intersectOrdinals(left, right []uint32) []uint32 {
	if len(left) > len(right) {
		left, right = right, left
	}
	out := make([]uint32, 0, len(left))
	for _, ord := range left {
		if _, ok := slices.BinarySearch(right, ord); ok {
			out = append(out, ord)
		}
	}
	return out
}

func (r *sqlIndexRead) candidates(clauses [][]sqlIndexProbe) ([]uint32, bool, error) {
	r.cache.mu.Lock()
	defer r.cache.mu.Unlock()
	budget := max(64, r.view.Len()/4)
	var union []uint32
	for _, clause := range clauses {
		var selected []uint32
		used := false
		for i := range clause {
			if err := r.ctx.Err(); err != nil {
				return nil, false, err
			}
			list, ok, err := r.probe(clause, i, budget)
			if err != nil {
				return nil, false, err
			}
			if !ok {
				continue
			}
			if used {
				selected = intersectOrdinals(selected, list)
			} else {
				selected = list
				used = true
			}
			if len(selected) == 0 {
				break
			}
		}
		if !used || len(union)+len(selected) > budget {
			return nil, false, nil
		}
		if len(clauses) == 1 {
			return selected, true, nil
		}
		union = append(union, selected...)
	}
	slices.Sort(union)
	return slices.Compact(union), true, nil
}

// Borrow candidates under one read view, then release the storage lock
// before projection, sorting, or any operation that may re-enter storage.
func (c *Collection) secondaryRows(ctx context.Context, plan *optimizer.PhysicalPlan, selector *scanTopK) ([]Record, bool, error) {
	native, ok := c.storage.(*singlefile.Collection)
	if !ok {
		return nil, false, nil
	}
	if cp := c.planCompound(plan); cp != nil {
		if rows, used, err := c.readIndexRows(ctx, plan, selector, native, nil, cp); used || err != nil {
			return rows, used, err
		}
	}
	clauses := c.secondaryClauses(plan)
	if len(clauses) == 0 {
		return nil, false, nil
	}
	return c.readSecondary(ctx, plan, selector, native, clauses)
}
func (c *Collection) readSecondary(ctx context.Context, plan *optimizer.PhysicalPlan, selector *scanTopK, native *singlefile.Collection, clauses [][]sqlIndexProbe) ([]Record, bool, error) {
	return c.readIndexRows(ctx, plan, selector, native, clauses, nil)
}

func (c *Collection) readIndexRows(ctx context.Context, plan *optimizer.PhysicalPlan, selector *scanTopK, native *singlefile.Collection, clauses [][]sqlIndexProbe, cp *compoundPlan) ([]Record, bool, error) {
	cat := c.catalogSnapshot()
	var table *catalog.TableDef
	if cat != nil {
		table, _ = cat.GetTable(catalog.HashIdentifier(c.name))
	}
	var rows []Record
	var used bool
	err := native.WithSecondary(ctx, func(view singlefile.SecondaryView) error {
		r := sqlIndexRead{ctx: ctx, view: view, cache: &c.secondarySQL, cat: cat, table: table}
		var ords []uint32
		var ok bool
		var err error
		var covered map[uint32]Record
		if cp != nil {
			x, built, buildErr := r.cache.tuples(ctx, view, cp)
			if buildErr != nil {
				return buildErr
			}
			r.buildRows = built
			ords, ok, err = x.lookup(ctx, cp, max(64, view.Len()/4))
			r.indexes = []string{cp.def.Name}
			r.hits = 1
			r.ranged = cp.parts[len(cp.parts)-1][0].Op != lexer.KindEquals
			if cp.cover {
				covered = x.rows
			}
		} else {
			ords, ok, err = r.candidates(clauses)
		}
		if err != nil {
			return err
		}
		details := explainDetails(ctx)
		if details != nil {
			details.IndexBuildRows += uint64(r.buildRows)
		}
		if !ok {
			return nil
		}
		used = true
		if details != nil {
			details.Index = r.indexes[0]
			details.Indexes = r.indexes
			if cp != nil {
				details.IndexKeyColumns = len(cp.parts)
				details.CoveringIndex = cp.cover
				details.PartialIndex = len(cp.guard) > 0
			}
			switch {
			case len(clauses) > 1:
				details.Strategy = "secondary_index_union"
			case len(r.indexes) > 1:
				details.Strategy = "secondary_index_intersection"
			case r.ranged:
				details.Strategy = "secondary_index_range"
			default:
				details.Strategy = "secondary_index_lookup"
			}
		}
		trackSQLIndexHit(ctx, r.hits)
		trackSQLRowsExamined(ctx, len(ords))
		predicates := prepareFTSPredicates(plan.FTSPredicates)
		// Keep the ordinary bounded sort for pages smaller than the posting
		// list. A non-transitive single-key comparison must retry unbounded.
		bounded := selector != nil && len(ords) > selector.limit
		matched := 0
		visit := func(id string, ord uint32, version uint64, vector []float32, metadata map[string]any) error {
			rec := Record{ID: id, Ordinal: ord, Version: version, Vector: vector, Metadata: metadata}
			if planMatchesRecord(plan, rec) && matchesPreparedFTS(rec, predicates) {
				matched++
				if bounded {
					return selector.add(rec)
				}
				rec.Metadata = cloneMetadata(metadata)
				rec.Vector = cloneVector(vector)
				rows = append(rows, rec)
			}
			return nil
		}
		for {
			retry := false
			for pos, ord := range ords {
				if err := ctx.Err(); err != nil {
					return err
				}
				var err error
				if covered != nil {
					rec := covered[ord]
					err = visit(rec.ID, ord, 0, nil, rec.Metadata)
				} else {
					err = view.Visit(ord, visit)
				}
				if err != nil {
					if bounded && err == errScanTopKFallback {
						trackSQLRowsExamined(ctx, pos+1)
						matched = 0
						bounded = false
						retry = true
						break
					}
					return err
				}
			}
			if !retry {
				break
			}
		}
		if bounded {
			if details != nil {
				details.Sort = "bounded_top_k"
			}
			rows = make([]Record, len(selector.ids))
			for i, id := range selector.ids {
				rows[i] = Record{ID: id, Ordinal: selector.ordinals[i], Version: selector.versions[i], Vector: selector.vectors[i], Metadata: selector.metadata[i]}
			}
		}
		trackSQLPredicateRejection(ctx, len(ords)-matched)
		return nil
	})
	return rows, used, err
}
