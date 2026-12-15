package libravdb

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

// graphVersions evaluates a read-only graph block at the inclusive lower
// bound and each subsequent commit. The oldest pin protects the range.
func (db *Database) graphVersions(ctx context.Context, h sqlparse.GraphHistory, work *int, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig) (*SearchResults, error) {
	first, last, err := db.graphHistoryBounds(ctx, h, params)
	if err != nil {
		return nil, err
	}
	if first > last {
		return nil, fmt.Errorf("graph range starts after its end")
	}
	reader, err := db.changeReader()
	if err != nil && first != last {
		return nil, err
	}
	return db.readGraphHistory(ctx, h, first, last, work, params, legacy, config, reader)
}

func (db *Database) readGraphHistory(ctx context.Context, h sqlparse.GraphHistory, first, last uint64, work *int, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig, reader changeReader) (*SearchResults, error) {
	src := h.Select
	doc := new(parser.QueryDoc)
	if err := sqlparse.Parse(src, doc); err != nil {
		return nil, err
	}
	root := rootSelectIndex(doc)
	if root < 0 || !isMixedGraphRead(doc, &doc.SelectStmts[root]) {
		return nil, fmt.Errorf("expected read-only graph range")
	}
	pin, err := db.SnapshotAtLSN(ctx, first)
	if err != nil {
		return nil, err
	}
	defer pin.Close()
	end, err := db.SnapshotAtLSN(ctx, last)
	if err != nil {
		return nil, err
	}
	defer end.Close()
	out := &SearchResults{}
	var previous []historyRow
	var open map[string][]*SearchResult
	if h.Intervals {
		open = make(map[string][]*SearchResult)
	}
	// Share only the compiled clauses within this range. Every visit still
	// binds a fresh epoch, graph, vertices, and mutable match state.
	plans := make(graphHistoryPlans)
	visit := func(lsn uint64) error {
		(*work)--
		if *work <= 0 {
			return ErrCypherMultiPathWorkBudget
		}
		point := context.WithValue(ctx, querySnapshotLSNKey{}, lsn)
		rows, err := db.executeMixedWithBudget(point, src, doc, &doc.SelectStmts[root], params, legacy, config, work, plans)
		if err != nil {
			return err
		}
		if len(out.Columns) == 0 && len(rows.Columns) > 0 {
			out.Columns = rows.Columns
			out.ColumnTypes = make([]uint16, len(rows.Columns))
			copy(out.ColumnTypes, rows.ColumnTypes)
			extra := []string{"snapshot_lsn"}
			if h.Changes {
				extra = append(extra, "change_kind")
			}
			if h.Intervals {
				extra = []string{"valid_from_lsn", "valid_until_lsn"}
			}
			for _, reserved := range extra {
				for _, name := range rows.Columns {
					if strings.EqualFold(name, reserved) {
						return fmt.Errorf("%s is reserved by graph ranges", name)
					}
				}
				out.Columns = append(out.Columns, reserved)
				typ := uint16(catalog.TypeBigInt)
				if reserved == "change_kind" {
					typ = catalog.TypeString
				}
				out.ColumnTypes = append(out.ColumnTypes, typ)
			}
		}
		if h.Changes || h.Intervals {
			current := make([]historyRow, len(rows.Results))
			for i, row := range rows.Results {
				key, err := historyRowKey(row.Metadata)
				if err != nil {
					return err
				}
				current[i] = historyRow{row, key}
			}
			if lsn != first || h.Intervals {
				out.Results = appendHistoryChanges(out.Results, previous, current, lsn, open)
			}
			previous = current
			out.Total = len(out.Results)
			return nil
		}
		for _, row := range rows.Results {
			row.Metadata["snapshot_lsn"] = lsn
			out.Results = append(out.Results, row)
		}
		out.Total = len(out.Results)
		return nil
	}
	if err := visit(first); err != nil {
		return nil, err
	}
	plan := planGraphHistory(ctx, doc, h, reader)
	if plan.index != nil {
		for after := first; after < last; {
			commits, next, err := plan.index.GraphCommitLSNs(ctx, after, last, plan.kind)
			if err != nil {
				return nil, err
			}
			for _, lsn := range commits {
				if err := visit(lsn); err != nil {
					return nil, err
				}
			}
			after = next
		}
		return out, nil
	}
	cursor := ""
	seen := first
	for seen < last {
		page, err := reader.ReadChanges(ctx, cursor, 512)
		if err != nil {
			return nil, err
		}
		if page.StartLSN > first {
			return nil, fmt.Errorf("graph range precedes available change history")
		}
		commits := page.Rows.CommitLSNs
		if len(page.EmptyCommitLSNs) > 0 {
			commits = append(slices.Clone(commits), page.EmptyCommitLSNs...)
			slices.Sort(commits)
		}
		for _, lsn := range commits {
			if lsn > last {
				break
			}
			if lsn <= seen {
				continue
			}
			if err := visit(lsn); err != nil {
				return nil, err
			}
			seen = lsn
		}
		if !page.More || len(commits) > 0 && commits[len(commits)-1] >= last {
			break
		}
		cursor = page.Next
	}
	if seen < last {
		if err := visit(last); err != nil {
			return nil, err
		}
	}
	return out, nil
}

type graphHistoryPlans map[*parser.SelectStmt]cypherCachedPlan
type graphHistoryKey struct{}
type graphHistoryRows map[*parser.SelectStmt][]virtualSQLRow
type historyColumnsKey struct{}

// Materialize histories before the outer reader opens its point epoch.
// Each range has its own retained bounds and shares the statement budget.
func (db *Database) executeGraphHistory(ctx context.Context, src []byte, histories []sqlparse.GraphHistory, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig) (*SearchResults, error) {
	if _, pinned := querySnapshotLSN(ctx); pinned || epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil {
		return nil, ErrEpochSnapshotMismatch
	}
	work := db.config.cypherMultiPathWork
	if work <= 0 {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	if histories[0].CTE < 0 {
		return db.graphVersions(ctx, histories[0], &work, params, legacy, config)
	}
	doc := new(parser.QueryDoc)
	if err := sqlparse.Parse(src, doc); err != nil {
		return nil, err
	}
	root := rootSelectIndex(doc)
	if root < 0 || doc.Explain {
		return nil, fmt.Errorf("graph history requires a read-only SELECT")
	}
	stmt := &doc.SelectStmts[root]
	materialized := make(graphHistoryRows, len(histories))
	schemas := make(map[string][]string, len(histories))
	for _, h := range histories {
		if h.CTE < 0 || h.CTE >= int(stmt.CTEsCount) {
			return nil, fmt.Errorf("invalid graph history source")
		}
		cte := doc.CTEs[int(stmt.CTEsStart)+h.CTE]
		if cte.Recursive || cte.Body.Kind != parser.NodeKindSelectStmt {
			return nil, fmt.Errorf("expected nonrecursive history CTE")
		}
		res, err := db.graphVersions(ctx, h, &work, params, legacy, config)
		if err != nil {
			return nil, err
		}
		rows := make([]virtualSQLRow, len(res.Results))
		for i, row := range res.Results {
			rows[i] = virtualSQLRow{ID: row.ID, Values: row.Metadata}
		}
		materialized[&doc.SelectStmts[cte.Body.ID]] = rows
		schemas[virtualCTEName(sourceSpan(src, cte.NameStart, cte.NameEnd))] = res.Columns
	}
	ctx = context.WithValue(ctx, graphHistoryKey{}, materialized)
	ctx = context.WithValue(ctx, historyColumnsKey{}, schemas)
	return db.executeMixedWithBudget(ctx, src, doc, stmt, params, legacy, config, &work, nil)
}

func (db *Database) graphHistoryBounds(ctx context.Context, h sqlparse.GraphHistory, params *optimizer.ParameterSet) (uint64, uint64, error) {
	if !h.Timestamp {
		first, err := parseTemporalLSN(h.Lower, 0, uint32(len(h.Lower)), params)
		if err != nil {
			return 0, 0, err
		}
		last, err := parseTemporalLSN(h.Upper, 0, uint32(len(h.Upper)), params)
		return first, last, err
	}
	start, err := parseTemporalRangeTime(h.Lower, 0, uint32(len(h.Lower)), params)
	if err != nil {
		return 0, 0, err
	}
	end, err := parseTemporalRangeTime(h.Upper, 0, uint32(len(h.Upper)), params)
	if err != nil {
		return 0, 0, err
	}
	if end.Before(start) {
		return 0, 0, fmt.Errorf("graph range starts after its end")
	}
	a, err := db.SnapshotAt(ctx, start)
	if err != nil {
		return 0, 0, err
	}
	defer a.Close()
	b, err := db.SnapshotAt(ctx, end)
	if err != nil {
		return 0, 0, err
	}
	defer b.Close()
	return a.LSN, b.LSN, nil
}

// The common graph projections are one ID or a pair of IDs. Build the
// same canonical JSON as encoding/json for plain strings, so mixed rows
// and values requiring escaping still compare by the original rules.
func historyRowKey(values map[string]any) (string, error) {
	if len(values) == 1 || len(values) == 2 {
		var k, v string
		first := true
		for key, value := range values {
			s, ok := value.(string)
			if !ok || !plainHistoryString(key) || !plainHistoryString(s) {
				break
			}
			if len(values) == 1 {
				return `{"` + key + `":"` + s + `"}`, nil
			}
			if first {
				k, v = key, s
				first = false
				continue
			}
			if key < k {
				k, key = key, k
				v, s = s, v
			}
			return `{"` + k + `":"` + v + `","` + key + `":"` + s + `"}`, nil
		}
	}
	encoded, err := json.Marshal(values)
	return string(encoded), err
}

func plainHistoryString(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < 0x20 || c >= 0x7f || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&' {
			return false
		}
	}
	return true
}

type historyRow struct {
	row *SearchResult
	key string
}

// Compare bags of projected bindings, preserving multiplicity and traversal
// order. A replacement emits the old projection before the new one.
func appendHistoryChanges(out []*SearchResult, previous, current []historyRow, lsn uint64, open map[string][]*SearchResult) []*SearchResult {
	counts := make(map[string]int, len(previous))
	for _, r := range previous {
		counts[r.key]--
	}
	for _, r := range current {
		counts[r.key]++
	}
	emit := func(rows []historyRow, sign int, kind string) {
		for _, r := range rows {
			if counts[r.key]*sign <= 0 {
				continue
			}
			counts[r.key] -= sign
			// Identical copies are indistinguishable. Close the newest
			// copy first so older continuous observations retain their start.
			if open != nil && sign < 0 {
				stack := open[r.key]
				last := len(stack) - 1
				stack[last].Metadata["valid_until_lsn"] = lsn
				if last == 0 {
					delete(open, r.key)
				} else {
					open[r.key] = stack[:last]
				}
				continue
			}
			event := *r.row
			event.Metadata = maps.Clone(event.Metadata)
			if open != nil {
				event.Metadata["valid_from_lsn"] = lsn
				event.Metadata["valid_until_lsn"] = nil
				open[r.key] = append(open[r.key], &event)
			} else {
				event.Metadata["snapshot_lsn"] = lsn
				event.Metadata["change_kind"] = kind
			}
			out = append(out, &event)
		}
	}
	emit(previous, -1, "removed")
	emit(current, 1, "added")
	return out
}

type graphCommitIndex interface {
	GraphCommitLSNs(context.Context, uint64, uint64, uint8) ([]uint64, uint64, error)
}
