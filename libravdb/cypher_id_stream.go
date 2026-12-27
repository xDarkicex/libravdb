package libravdb

import (
	"cmp"
	"context"
	"math"
	"strings"

	"github.com/xDarkicex/lexer/parser"
)

type cypherIDStream struct {
	direct          []SearchResult
	projections     []parser.Projection
	columns         []string
	rows            []virtualSQLRow
	aliases         []string
	windowed        bool
	skip, remaining int
	top             *bestK[rankedIDRow]
	scratch         []string
	seen            int
	distinctIDs     map[string]struct{}
}

func qualifiedIDReturn(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if stmt.ProjectionsCount == 0 {
		return false
	}
	for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
		if p.Star || p.Expr.Kind != parser.NodeKindIdentifier || p.Expr.ID < 0 || int(p.Expr.ID) >= len(doc.Identifiers) {
			return false
		}
		id := doc.Identifiers[p.Expr.ID]
		if id.QualEnd <= id.QualStart || sourceSpan(src, id.Start, id.End) != "id" {
			return false
		}
	}
	return true
}

// Stream only qualified vertex IDs from read-only terminal projections.
// Predicates, WITH, writes and whole-vertex returns still get full bindings.
func (q *cypherMultiPathQuery) prepareIDReturn() {
	if q.vectorName == "id" || len(q.graphOwners) > 0 || !qualifiedIDReturn(q.src, q.doc, q.stmt) {
		return
	}
	// Hidden keys require the original binding until ordering is complete.
	if len(q.stmt.OrderTerms) > 0 {
		if _, err := cypherReturnOrderNames(q.src, q.doc, q.stmt); err != nil {
			return
		}
	}
	s := &cypherIDStream{projections: q.doc.Projections[q.stmt.ProjectionsStart : q.stmt.ProjectionsStart+q.stmt.ProjectionsCount], remaining: -1}
	for _, p := range s.projections {
		id := q.doc.Identifiers[p.Expr.ID]
		s.aliases = append(s.aliases, sourceSpan(q.src, id.QualStart, id.QualEnd))
		s.columns = append(s.columns, cypherProjectionName(q.src, q.doc, p))
	}
	s.windowed = !q.stmt.Distinct && len(q.stmt.OrderTerms) == 0
	// A single direct ID in a mandatory fixed chain has no null-extension
	// or shadowing. Keep the first row per ID before applying SKIP/LIMIT.
	if q.stmt.Distinct && len(s.aliases) == 1 && len(q.stmt.OrderTerms) == 0 &&
		len(q.stages) == 1 && len(q.stages[0].paths) == 1 {
		p := &q.stages[0].paths[0]
		if q.canFuse(p) && s.aliases[0] == p.vertices[len(p.edges)].alias {
			s.windowed = true
		}
	}
	if s.windowed {
		s.skip = virtualClauseInt(q.doc, q.src, q.stmt.Offset, q.stmt.OffsetExpr, q.params)
		s.remaining = virtualClauseInt(q.doc, q.src, q.stmt.Limit, q.stmt.LimitExpr, q.params)
		if q.stmt.Distinct {
			// Only the single-ID DISTINCT case above is windowed. Cap
			// speculative storage independently of user LIMIT and SKIP.
			hint := 0
			if q.lookup != nil && s.remaining > 0 {
				hint = min(256, min(256, s.remaining)+min(256, max(0, s.skip)), q.graphReadSize())
			}
			s.distinctIDs = make(map[string]struct{}, hint)
		}
		if q.lookup != nil && s.distinctIDs != nil && s.remaining > 0 && s.remaining <= 256 {
			// A bounded direct ID projection already has its public shape.
			// Allocate result objects together and publish pointers only at EOF.
			s.direct = make([]SearchResult, 0, min(s.remaining, q.graphReadSize()))
		}
	}
	if !s.windowed && !q.stmt.Distinct {
		s.prepareTop(q)
	}
	q.idStream = s
}

// Called after reserveBinding. Even discarded matches consume work and
// check cancellation. Only a direct endpoint ID can stream DISTINCT.
func (q *cypherMultiPathQuery) streamIDRow(input *virtualSQLRow) error {
	s := q.idStream
	if s.top != nil {
		s.offerIDs(q.binding)
		return nil
	}
	if s.distinctIDs != nil {
		if s.remaining == 0 {
			return nil
		}
		id := q.binding.vertices[s.aliases[0]].ID
		if _, seen := s.distinctIDs[id]; seen {
			return nil
		}
		s.distinctIDs[id] = struct{}{}
	}
	if s.skip > 0 {
		s.skip--
		return nil
	}
	if s.remaining == 0 {
		return nil
	}
	if s.remaining > 0 {
		s.remaining--
	}
	if s.canReadIDs(q.binding) {
		values := make(map[string]any, len(s.columns))
		for i, alias := range s.aliases {
			values[s.columns[i]] = q.binding.vertices[alias].ID
		}
		if s.direct != nil {
			s.direct = append(s.direct, SearchResult{ID: bindingResultID(q.binding), Score: 1, Metadata: values})
		} else {
			s.rows = append(s.rows, virtualSQLRow{ID: bindingResultID(q.binding), Values: values})
		}
		return nil
	}
	if s.direct != nil {
		for _, r := range s.direct {
			s.rows = append(s.rows, virtualSQLRow{ID: r.ID, Values: r.Metadata})
		}
		s.direct = nil
	}
	var row virtualSQLRow
	if input == nil {
		row = q.bindingRow(q.binding)
	} else {
		row = *input
	}
	projected, err := q.db.projectCypherRow(q.ctx, q.src, q.doc, s.projections, row, q.params, q.legacy)
	if err != nil {
		return err
	}
	s.rows = append(s.rows, projected)
	return nil
}

// Missing aliases, optional nulls, and values shadowing a vertex need the
// ordinary expression evaluator. Only direct vertex IDs bypass scope maps.
func (s *cypherIDStream) canReadIDs(b cypherMatchBinding) bool {
	if len(b.edges) > 0 || len(b.base.Scopes) > 0 {
		return false
	}
	for _, alias := range s.aliases {
		if _, ok := b.vertices[alias]; !ok {
			return false
		}
		if _, ok := lookupVirtualMapValue(b.base.Values, alias); ok {
			return false
		}
	}
	return true
}

// Match cypherBindingRowWithKinds: choose the first nonempty vertex ID
// in lexical alias order, independently of projection order.
func bindingResultID(b cypherMatchBinding) string {
	if b.base.ID != "" {
		return b.base.ID
	}
	var first, id string
	for alias, record := range b.vertices {
		if record.ID != "" && (id == "" || alias < first) {
			first, id = alias, record.ID
		}
	}
	return id
}

type rankedIDRow struct {
	id      string
	values  []string
	ordinal int
}

// Use bounded ordering only when the keys are known non-null vertex IDs
// from mandatory MATCH clauses. Mixed numeric and textual ID comparisons
// need the original stable sorter because their ordering is not transitive.
func (s *cypherIDStream) prepareTop(q *cypherMultiPathQuery) {
	limit := virtualClauseInt(q.doc, q.src, q.stmt.Limit, q.stmt.LimitExpr, q.params)
	offset := max(0, virtualClauseInt(q.doc, q.src, q.stmt.Offset, q.stmt.OffsetExpr, q.params))
	if limit <= 0 || limit > math.MaxInt-offset {
		return
	}
	for _, stage := range q.stages {
		if len(stage.paths) == 0 || (stage.match != nil && stage.match.optional) {
			return
		}
		for _, path := range stage.paths {
			if path.named != nil {
				return
			}
			for _, edge := range path.edges {
				if edge.alias != "" {
					return
				}
			}
		}
	}
	for _, alias := range s.aliases {
		if !q.hasVertexAlias(alias) || alias != strings.ToLower(alias) {
			return
		}
	}
	names, err := cypherReturnOrderNames(q.src, q.doc, q.stmt)
	if err != nil {
		return
	}
	for _, rec := range q.records {
		if numericStringCandidate(strings.TrimSpace(rec.ID)) {
			return
		}
	}
	keys := make([]int, len(names))
	for i, name := range names {
		// Duplicate column names are overwritten by the last projection.
		for j, col := range s.columns {
			if name == col {
				keys[i] = j
			}
		}
	}
	terms := q.stmt.OrderTerms
	s.skip = offset
	s.top = &bestK[rankedIDRow]{k: limit + offset, compare: func(a, b rankedIDRow) int {
		for i, key := range keys {
			if c := strings.Compare(a.values[key], b.values[key]); c != 0 {
				if terms[i].IsDesc {
					return -c
				}
				return c
			}
		}
		if c := strings.Compare(a.id, b.id); c != 0 {
			return c
		}
		return cmp.Compare(a.ordinal, b.ordinal)
	}}
}

func (s *cypherIDStream) offerIDs(b cypherMatchBinding) {
	if s.scratch == nil {
		s.scratch = make([]string, len(s.aliases))
	}
	for i, alias := range s.aliases {
		s.scratch[i] = b.vertices[alias].ID
	}
	discarded := s.top.offer(rankedIDRow{id: bindingResultID(b), values: s.scratch, ordinal: s.seen})
	s.scratch = discarded.values
	s.seen++
}

func (s *cypherIDStream) finishTop(ctx context.Context) ([]virtualSQLRow, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if s.skip >= len(s.top.items) {
		return nil, nil
	}
	winners := s.top.sorted()[s.skip:]
	rows := make([]virtualSQLRow, len(winners))
	for i, w := range winners {
		values := make(map[string]any, len(s.columns))
		for j, col := range s.columns {
			values[col] = w.values[j]
		}
		rows[i] = virtualSQLRow{ID: w.id, Values: values}
	}
	return rows, nil
}
