package libravdb

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// selectHasTemporalRange reports whether the query's root relation is a
// VERSIONS OF source. Such sources are query-local virtual relations and must
// bypass catalog/physical-plan binding just like derived tables and CTEs.
func selectHasTemporalRange(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil || stmt.FromTable.Kind != parser.NodeKindTableExpr {
		return false
	}
	ref := stmt.FromTable
	return ref.ID >= 0 && int(ref.ID) < len(doc.TableExprs) && doc.TableExprs[ref.ID].TemporalRange
}

func parseTemporalLSN(src []byte, start, end uint32, params *optimizer.ParameterSet) (uint64, error) {
	if start >= end || end > uint32(len(src)) {
		return 0, fmt.Errorf("empty LSN bound")
	}
	text := strings.TrimSpace(string(src[start:end]))
	if len(text) > 1 && (text[0] == '$' || text[0] == '@') {
		if params == nil {
			return 0, fmt.Errorf("LSN parameter %q is not bound", text)
		}
		value, ok := params.Lookup(src, start, end)
		if !ok {
			return 0, fmt.Errorf("LSN parameter %q is not bound", text)
		}
		switch value.Kind {
		case optimizer.ScalarInt:
			if value.Int < 0 {
				return 0, fmt.Errorf("LSN parameter %q must be non-negative", text)
			}
			if value.Int == 0 {
				return 0, fmt.Errorf("AS OF LSN must be greater than zero")
			}
			return uint64(value.Int), nil
		case optimizer.ScalarString, optimizer.ScalarBytes:
			text = strings.TrimSpace(string(value.BytesData))
		default:
			return 0, fmt.Errorf("LSN parameter %q must be an integer", text)
		}
	}
	if len(text) >= 2 && text[0] == '\'' && text[len(text)-1] == '\'' {
		text = strings.TrimSpace(text[1 : len(text)-1])
	}
	lsn, err := strconv.ParseUint(text, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid AS OF LSN %q: %w", text, err)
	}
	if lsn == 0 {
		return 0, fmt.Errorf("AS OF LSN must be greater than zero")
	}
	return lsn, nil
}

func parseTemporalRangeTime(src []byte, start, end uint32, params *optimizer.ParameterSet) (time.Time, error) {
	if start >= end || end > uint32(len(src)) {
		return time.Time{}, fmt.Errorf("empty temporal range bound")
	}
	text := string(src[start:end])
	if len(text) > 1 && (text[0] == '$' || text[0] == '@') {
		if params == nil {
			return time.Time{}, fmt.Errorf("temporal range parameter %q is not bound", text)
		}
		value, ok := params.Lookup(src, start, end)
		if !ok {
			return time.Time{}, fmt.Errorf("temporal range parameter %q is not bound", text)
		}
		switch value.Kind {
		case optimizer.ScalarString, optimizer.ScalarBytes:
			text = string(value.BytesData)
		case optimizer.ScalarTimestamp:
			return value.Time.UTC(), nil
		default:
			return time.Time{}, fmt.Errorf("temporal range parameter %q must be text or timestamp", text)
		}
	}
	if len(text) >= 2 && text[0] == '\'' && text[len(text)-1] == '\'' {
		text = text[1 : len(text)-1]
	}
	text = strings.TrimSpace(text)
	layouts := [...]string{
		time.RFC3339Nano,
		"2006-01-02 15:04:05.999999999",
		"2006-01-02 15:04:05",
	}
	for _, layout := range layouts {
		if parsed, err := time.Parse(layout, text); err == nil {
			return parsed.UTC(), nil
		}
	}
	return time.Time{}, fmt.Errorf("invalid temporal range timestamp %q", text)
}

func (db *Database) temporalRangeRows(ctx context.Context, src []byte, doc *parser.QueryDoc, table *parser.TableExpr, params *optimizer.ParameterSet, projection temporalReadProjection, exactID *string) ([]virtualSQLRow, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if table == nil || !table.TemporalRange {
		return nil, fmt.Errorf("invalid temporal range source")
	}
	start, err := parseTemporalRangeTime(src, table.RangeStartStart, table.RangeStartEnd, params)
	if err != nil {
		return nil, fmt.Errorf("temporal range start: %w", err)
	}
	end, err := parseTemporalRangeTime(src, table.RangeEndStart, table.RangeEndEnd, params)
	if err != nil {
		return nil, fmt.Errorf("temporal range end: %w", err)
	}
	if end.Before(start) {
		return nil, fmt.Errorf("temporal range end precedes start")
	}
	startSnap, err := db.SnapshotAt(ctx, start)
	if err != nil {
		return nil, fmt.Errorf("resolve temporal range start: %w", err)
	}
	defer startSnap.Close()
	endSnap, err := db.SnapshotAt(ctx, end)
	if err != nil {
		return nil, fmt.Errorf("resolve temporal range end: %w", err)
	}
	defer endSnap.Close()
	reader, ok := db.storage.(storage.TemporalRangeReader)
	if !ok {
		return nil, fmt.Errorf("storage engine does not support temporal version ranges")
	}
	collection := sourceSpan(src, table.Start, table.End)
	alias := sourceSpan(src, table.Alias, table.AliasEnd)
	if alias == "" {
		alias = collection
	}
	rows := make([]virtualSQLRow, 0)
	vectorColumn := db.vectorColumnName(collection)
	switch strings.ToLower(vectorColumn) {
	case "id", "version", "ordinal", "begin_lsn", "end_lsn", "version_start", "version_end":
		return nil, fmt.Errorf("vector column %q conflicts with a reserved VERSIONS field", vectorColumn)
	}
	metadata, vector := projection.fields == nil, vectorColumn != ""
	if projection.fields != nil {
		vector = false
		for name := range projection.fields {
			switch name {
			case "id", "version", "ordinal", "begin_lsn", "end_lsn", "version_start", "version_end":
			default:
				metadata = true
			}
			if strings.EqualFold(name, vectorColumn) {
				vector = true
			}
		}
	}
	owned, transfers := reader.(storage.OwnedTemporalRangeReader)
	visit := func(version *storage.TemporalVersion) bool {
		if err := ctx.Err(); err != nil {
			return false
		}
		values := version.Metadata
		vector := version.Vector
		if !transfers {
			values = cloneMetadata(values)
			if vectorColumn != "" {
				vector = cloneVector(vector)
			}
		}
		if values == nil {
			values = make(map[string]interface{})
		}
		values["id"] = version.ID
		if vectorColumn != "" && len(version.Vector) > 0 {
			values[vectorColumn] = vector
		}
		values["version"] = version.Version
		values["ordinal"] = version.Ordinal
		values["begin_lsn"] = version.BeginLSN
		values["end_lsn"] = version.EndLSN
		values["version_start"] = version.BeginTime
		if version.EndTime.IsZero() {
			values["version_end"] = nil
		} else {
			values["version_end"] = version.EndTime
		}
		row := virtualSQLRow{ID: version.ID, Values: values}
		qualifyVirtualRow(&row, alias)
		rows = append(rows, row)
		return projection.prefix == 0 || len(rows) < projection.prefix
	}
	if transfers {
		err = owned.ListOwnedVersionsBetween(collection, startSnap.LSN, endSnap.LSN, storage.TemporalRangeOptions{ID: exactID, Metadata: metadata, Vector: vector}, visit)
	} else {
		err = reader.ListVersionsBetween(collection, startSnap.LSN, endSnap.LSN, visit)
	}
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}

type temporalReadProjection struct {
	reduction    walkReduction
	compact      bool
	preserveCase bool
	target       *string
	fields       map[string]bool
	prefix       int // zero means unlimited
}

// Restrict pruning to direct reads. Joins, expressions and predicates can
// consume columns outside the projection, so leave those rows intact.
func temporalProjection(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, params *optimizer.ParameterSet) temporalReadProjection {
	if stmt == nil || stmt.ProjectionsCount == 0 || len(stmt.Joins) > 0 || len(stmt.GroupBy) > 0 || stmt.WhereExpr.Kind != parser.NodeKindUnknown || stmt.HavingExpr.Kind != parser.NodeKindUnknown || stmt.SetOp != parser.SetOpNone || stmt.OrderBy.Kind != parser.NodeKindUnknown || len(stmt.OrderTerms) > 0 {
		return temporalReadProjection{}
	}
	fields := make(map[string]bool)
	var preserveCase bool
	for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
		if p.Star || p.Expr.Kind != parser.NodeKindIdentifier || p.Expr.ID < 0 || int(p.Expr.ID) >= len(doc.Identifiers) {
			return temporalReadProjection{}
		}
		id := doc.Identifiers[p.Expr.ID]
		name := sourceSpan(src, id.Start, id.End)
		lower := strings.ToLower(name)
		preserveCase = preserveCase || name != lower
		fields[lower] = true
	}
	out := temporalReadProjection{fields: fields, preserveCase: preserveCase}
	// Keep the offset in the prefix. The ordinary result boundary applies it.
	if i := rootSelectIndex(doc); !stmt.Distinct && i >= 0 && i < len(doc.SelectStmts) && stmt == &doc.SelectStmts[i] {
		limit := virtualClauseInt(doc, src, stmt.Limit, stmt.LimitExpr, params)
		offset := max(0, virtualClauseInt(doc, src, stmt.Offset, stmt.OffsetExpr, params))
		if limit > 0 && limit <= math.MaxInt-offset {
			out.prefix = limit + offset
		}
	}
	return out
}

// Push down a single string equality before loading historical payloads.
// The ordinary WHERE evaluation still runs. Never coerce non-string parameters.
func temporalStringFilter(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, column string, params *optimizer.ParameterSet) *string {
	if stmt == nil || len(stmt.Joins) != 0 || mixedGraphReadFrom(ctx) != nil || stmt.WhereExpr.Kind != parser.NodeKindBinaryExpr {
		return nil
	}
	be := doc.BinaryExprs[stmt.WhereExpr.ID]
	if lexer.Kind(be.Operator) != lexer.KindEquals || be.NullTest != parser.NullTestNone || be.Left.Kind != parser.NodeKindIdentifier {
		return nil
	}
	id := doc.Identifiers[be.Left.ID]
	if id.QualEnd > id.QualStart || sourceSpan(src, id.Start, id.End) != column {
		return nil
	}
	if be.Right.Kind == parser.NodeKindIdentifier {
		rhs := doc.Identifiers[be.Right.ID]
		if rhs.QualEnd > rhs.QualStart {
			return nil
		}
		value, ok := params.Lookup(src, rhs.Start, rhs.End)
		if !ok || value.Kind != optimizer.ScalarString {
			return nil
		}
		want := string(value.BytesData)
		return &want
	}
	if be.Right.Kind != parser.NodeKindString {
		return nil
	}
	literal := doc.Strings[be.Right.ID]
	if literal.End <= literal.Start+1 {
		return nil
	}
	want := sourceSpan(src, literal.Start+1, literal.End-1)
	// Both operands are strings, so sqlValueEqual uses exact string equality.
	return &want
}
