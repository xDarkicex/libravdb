package libravdb

import (
	"context"
	"slices"
	"sort"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// A probe constrains consecutive leading columns. Equality (including IN)
// can extend the prefix. A range ends it, even if later columns have filters.
type compoundPlan struct {
	def   SQLIndexDefinition
	parts [][]optimizer.SecondaryProbe
	guard []optimizer.RelationalPredicate
	cover bool
}

func (idx SQLIndexDefinition) compound() bool {
	return idx.BM25 == nil && !idx.Unique && (len(idx.Columns) > 1 || len(idx.Include) > 0 || idx.WhereColumn != "")
}

// Prove implication from bound predicates on every execution. A comparison
// cannot be true on NULL. For equality require the same typed literal.
func partialGuard(idx SQLIndexDefinition, preds []optimizer.RelationalPredicate) ([]optimizer.RelationalPredicate, bool) {
	if idx.WhereColumn == "" {
		return nil, true
	}
	guard := optimizer.RelationalPredicate{Column: idx.WhereColumn}
	switch idx.WhereTest {
	case "IS NULL":
		guard.NullTest = optimizer.NullTestIsNull
	case "IS NOT NULL":
		guard.NullTest = optimizer.NullTestNotNull
	default:
		raw, ok := strings.CutPrefix(idx.WhereTest, "= ")
		if !ok {
			return nil, false
		}
		guard.Operator = uint8(lexer.KindEquals)
		if len(raw) >= 2 && raw[0] == '\'' {
			guard.TypedValue = optimizer.StringValue(strings.ReplaceAll(raw[1:len(raw)-1], "''", "'"))
		} else {
			guard.TypedValue = optimizer.ScalarFromLiteralBytes([]byte(raw))
		}
	}
	for _, p := range preds {
		if !strings.EqualFold(p.Column, guard.Column) {
			continue
		}
		if guard.NullTest != 0 {
			if p.NullTest == guard.NullTest || guard.NullTest == optimizer.NullTestNotNull && p.NullTest == 0 {
				return []optimizer.RelationalPredicate{guard}, true
			}
			continue
		}
		if p.Operator != guard.Operator || p.Not || p.InList || len(p.InValues) > 0 || p.Like || p.ILike || p.NullTest != 0 || p.ValueIsNull {
			continue
		}
		a, b := guard.TypedValue, p.PredicateValue()
		if (a.Kind == b.Kind || a.Kind == optimizer.ScalarString && b.Kind == optimizer.ScalarBytes) && slices.Equal(a.Bytes(), b.Bytes()) {
			return []optimizer.RelationalPredicate{guard}, true
		}
	}
	return nil, false
}

func indexCovers(idx SQLIndexDefinition, p *optimizer.PhysicalPlan) bool {
	if p.Kind != optimizer.QueryKindRelational || len(p.Projections) == 0 || len(p.Passages)+len(p.FTSPredicates)+len(p.FTSProjections)+len(p.FTSRankProjections)+len(p.VectorFuncProjections)+len(p.VectorOperatorProjections) > 0 {
		return false
	}
	has := func(name string) bool {
		same := func(s string) bool { return strings.EqualFold(s, name) }
		return same("id") || same(idx.WhereColumn) || slices.ContainsFunc(idx.Columns, same) || slices.ContainsFunc(idx.Include, same)
	}
	for _, name := range scanProjectionColumns(p) {
		if !has(name) {
			return false
		}
	}
	for _, pred := range p.Predicates {
		if !has(pred.Column) {
			return false
		}
	}
	for _, key := range p.OrderKeys {
		if !has(key.Source) {
			return false
		}
	}
	return p.OrderBy == "" || has(projectionSourceName(p, p.OrderBy))
}

func (c *Collection) planCompound(p *optimizer.PhysicalPlan) *compoundPlan {
	if len(p.PredicateAlternatives) > 0 || len(p.Predicates) == 0 {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed || c.shards != nil {
		return nil
	}
	var best *compoundPlan
	for _, idx := range c.config.SQLIndexes {
		if !idx.compound() {
			continue
		}
		guard, ok := partialGuard(idx, p.Predicates)
		if !ok {
			continue
		}
		candidate := compoundPlan{def: idx, guard: guard}
		for _, col := range idx.Columns {
			var part []optimizer.SecondaryProbe
			for _, pred := range p.Predicates {
				if !strings.EqualFold(pred.Column, col) {
					continue
				}
				probe, ok := optimizer.PlanSecondary(pred)
				if !ok {
					continue
				}
				if probe.Op == lexer.KindEquals {
					slices.Sort(probe.Keys)
					probe.Keys = slices.Compact(probe.Keys)
					part = []optimizer.SecondaryProbe{probe}
					break
				}
				if len(part) == 0 || part[0].Domain == probe.Domain {
					part = append(part, probe)
				}
			}
			if len(part) == 0 {
				break
			}
			candidate.parts = append(candidate.parts, part)
			if part[0].Op != lexer.KindEquals {
				break
			}
		}
		if len(candidate.parts) == 0 {
			continue
		}
		candidate.cover = indexCovers(idx, p)
		if best == nil || candidate.prefer(best) {
			best = &candidate
		}
	}
	return best
}

func (p *compoundPlan) prefer(other *compoundPlan) bool {
	if len(p.parts) != len(other.parts) {
		return len(p.parts) > len(other.parts)
	}
	if p.cover != other.cover {
		return p.cover
	}
	return len(p.guard) > len(other.guard)
}

type tupleEntry struct {
	keys []string
	ord  uint32
}
type tupleIndex struct {
	id, lsn  uint64
	def      SQLIndexDefinition
	domains  []optimizer.ScalarKind
	entries  []tupleEntry
	residual []uint32
	rows     map[uint32]Record
}

// The cache owns its payloads and is immutable once published. The storage
// read lock pins the version through candidate rechecks and any base reads.
func (cache *sqlSecondaryCache) tuples(ctx context.Context, v singlefile.SecondaryView, p *compoundPlan) (*tupleIndex, int, error) {
	cache.mu.Lock()
	defer cache.mu.Unlock()
	id, lsn := v.Version()
	def := p.def
	domains := make([]optimizer.ScalarKind, len(p.parts))
	for i, part := range p.parts {
		domains[i] = part[0].Domain
	}
	old := cache.compound[def.Name]
	if old != nil && old.id == id && old.lsn == lsn && slices.Equal(old.domains, domains) &&
		slices.Equal(old.def.Columns, def.Columns) && slices.Equal(old.def.Include, def.Include) &&
		old.def.WhereColumn == def.WhereColumn && old.def.WhereTest == def.WhereTest && (!p.cover || old.rows != nil) {
		return old, 0, nil
	}
	x := &tupleIndex{id: id, lsn: lsn, def: def, domains: domains}
	fields := map[string]struct{}{}
	if p.cover {
		x.rows = make(map[uint32]Record)
		for _, cols := range [][]string{def.Columns, def.Include, {def.WhereColumn}} {
			for _, name := range cols {
				fields[strings.ToLower(name)] = struct{}{}
			}
		}
	}
	built := 0
	err := v.EachMetadata(ctx, func(ord uint32, id string, m map[string]any) {
		built++
		rec := Record{ID: id, Ordinal: ord, Metadata: m}
		if !recordMatchesPredicates(rec, p.guard) {
			return
		}
		keys := make([]string, len(domains))
		valid := true
		for i, d := range domains {
			value, ok := logicalRecordColumnValue(&rec, def.Columns[i])
			if !ok || value == nil {
				return
			}
			key, ok := optimizer.SecondaryKey(value, d)
			if !ok {
				valid = false
				break
			}
			keys[i] = strings.Clone(key)
		}
		if valid {
			x.entries = append(x.entries, tupleEntry{keys, ord})
		} else {
			x.residual = append(x.residual, ord)
		}
		if p.cover {
			rec.ID = strings.Clone(id)
			rec.Metadata = cloneMetadataForVirtualColumns(m, fields)
			x.rows[ord] = rec
		}
	})
	if err != nil {
		return nil, 0, err
	}
	slices.SortFunc(x.entries, func(a, b tupleEntry) int { return slices.Compare(a.keys, b.keys) })
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if cache.compound == nil {
		cache.compound = make(map[string]*tupleIndex)
	}
	cache.compound[def.Name] = x
	return x, built, nil
}

// Within an equal prefix the next key is sorted, so each bound is a binary
// search. Restore ordinal order for unsorted LIMIT and stable ties.
func (x *tupleIndex) lookup(ctx context.Context, p *compoundPlan, budget int) ([]uint32, bool, error) {
	out := slices.Clone(x.residual)
	visits := 0
	var walk func([]tupleEntry, int) bool
	walk = func(rows []tupleEntry, i int) bool {
		if len(rows) == 0 {
			return true
		}
		if i == len(p.parts) {
			if len(out)+len(rows) > budget {
				return false
			}
			for _, row := range rows {
				out = append(out, row.ord)
			}
			return true
		}
		bound := func(key string, after bool) int {
			return sort.Search(len(rows), func(j int) bool { v := rows[j].keys[i]; return v > key || !after && v == key })
		}
		part := p.parts[i]
		if part[0].Op == lexer.KindEquals {
			for _, key := range part[0].Keys {
				visits++
				if visits > 4096 || ctx.Err() != nil || !walk(rows[bound(key, false):bound(key, true)], i+1) {
					return false
				}
			}
			return true
		}
		lo, hi := 0, len(rows)
		for _, probe := range part {
			k := probe.Keys[0]
			switch probe.Op {
			case lexer.KindGreaterThan:
				lo = max(lo, bound(k, true))
			case lexer.KindGreaterEqual:
				lo = max(lo, bound(k, false))
			case lexer.KindLessThan:
				hi = min(hi, bound(k, false))
			case lexer.KindLessEqual:
				hi = min(hi, bound(k, true))
			}
		}
		return walk(rows[lo:max(lo, hi)], i+1)
	}
	if len(out) > budget || !walk(x.entries, 0) {
		return nil, false, ctx.Err()
	}
	slices.Sort(out)
	return out, true, nil
}
