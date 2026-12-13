package libravdb

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func cypherProjectionAggregate(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if ref.Kind == parser.NodeKindAggregateExpr {
		return true
	}
	name, _ := cypherFunction(src, doc, ref)
	return name == "collect"
}

func (b *cypherMatchPlanBuilder) validateProjection(ref parser.NodeRef, clause string) error {
	if ref.Kind == parser.NodeKindAggregateExpr {
		aggregate := b.doc.AggregateExprs[ref.ID]
		if aggregate.HasWindow || aggregate.OrderedSet {
			return catalog.ErrMultiPathSourceUnsupported
		}
		switch aggregate.Func {
		case parser.AggCount, parser.AggSum, parser.AggAvg, parser.AggMin, parser.AggMax:
		default:
			return catalog.ErrMultiPathSourceUnsupported
		}
		if aggregate.Expr.Kind == parser.NodeKindUnknown {
			return nil
		}
		return b.validateScalar(aggregate.Expr, clause)
	}
	if name, args := cypherFunction(b.src, b.doc, ref); name == "collect" {
		if len(args) != 1 {
			return fmt.Errorf("collect() expects one argument")
		}
		return b.validateScalar(args[0], clause)
	}
	return b.validateScalar(ref, clause)
}

func (db *Database) cypherGroupedAggregateRows(ctx context.Context, src []byte, doc *parser.QueryDoc, projections []parser.Projection, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	groupKeys := make([]parser.Projection, 0, len(projections))
	for _, p := range projections {
		if !cypherProjectionAggregate(src, doc, p.Expr) {
			groupKeys = append(groupKeys, p)
		}
	}
	type group struct {
		key  virtualSQLRow
		rows []virtualSQLRow
	}
	var groups []group
	if len(groupKeys) == 0 {
		groups = append(groups, group{key: virtualSQLRow{Values: make(map[string]interface{})}, rows: rows})
	} else {
		byKey := make(map[string]int)
		for _, row := range rows {
			key, err := db.projectCypherRow(ctx, src, doc, groupKeys, row, params, legacy)
			if err != nil {
				return nil, err
			}
			value := cypherRowKey(src, doc, groupKeys, key)
			i, found := byKey[value]
			if !found {
				i = len(groups)
				byKey[value] = i
				groups = append(groups, group{key: key})
			}
			groups[i].rows = append(groups[i].rows, row)
		}
	}
	out := make([]virtualSQLRow, 0, len(groups))
	for _, group := range groups {
		row := group.key
		for _, p := range projections {
			if cypherProjectionAggregate(src, doc, p.Expr) {
				value, err := db.cypherGroupedAggregate(ctx, src, doc, p.Expr, group.rows, params, legacy)
				if err != nil {
					return nil, err
				}
				row.Values[cypherProjectionName(src, doc, p)] = value
			}
		}
		out = append(out, row)
	}
	return out, nil
}

func cypherRowKey(src []byte, doc *parser.QueryDoc, projections []parser.Projection, row virtualSQLRow) string {
	var key []byte
	for _, projection := range projections {
		name := cypherProjectionName(src, doc, projection)
		value, _ := lookupVirtualMapValue(row.Values, name)
		part := cypherValueKey(value)
		for _, scope := range row.Scopes {
			if scope.CypherNode != 0 && strings.EqualFold(scope.Alias, name) {
				part = "node:" + strconv.FormatUint(scope.CypherNode, 10)
				break
			}
		}
		key = strconv.AppendInt(key, int64(len(part)), 10)
		key = append(key, ':')
		key = append(key, part...)
	}
	return string(key)
}

func (db *Database) cypherGroupedAggregate(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, error) {
	collect := ref.Kind == parser.NodeKindFunctionExpr
	var aggregate parser.AggregateExpr
	if collect {
		_, args := cypherFunction(src, doc, ref)
		aggregate.Expr = args[0]
	} else {
		aggregate = doc.AggregateExprs[ref.ID]
	}
	query, _ := ctx.Value(cypherValueContextKey{}).(*cypherMultiPathQuery)
	if query != nil {
		if err := query.chargeWork(len(rows)); err != nil {
			return nil, err
		}
	}
	if aggregate.Expr.Kind == parser.NodeKindUnknown {
		return int64(len(rows)), nil
	}
	var seen map[string]struct{}
	if aggregate.Distinct {
		seen = make(map[string]struct{})
	}
	var list []interface{}
	if collect {
		list = make([]interface{}, 0, len(rows))
	}
	var count, integer int64
	var total float64
	var floats bool
	var best interface{}
	for _, row := range rows {
		value, _, err := db.virtualExprValue(ctx, src, doc, aggregate.Expr, row, params, legacy)
		if err != nil {
			return nil, err
		}
		if value == nil {
			continue
		}
		if seen != nil {
			key := cypherValueKey(value)
			if _, duplicate := seen[key]; duplicate {
				continue
			}
			seen[key] = struct{}{}
		}
		count++
		if collect {
			list = append(list, value)
			continue
		}
		switch aggregate.Func {
		case parser.AggSum, parser.AggAvg:
			switch value := value.(type) {
			case int, int32, int64, uint64:
				x, ok := toInt64(value)
				if !ok || (x > 0 && integer > math.MaxInt64-x) || (x < 0 && integer < math.MinInt64-x) {
					return nil, fmt.Errorf("Cypher aggregate integer overflow")
				}
				integer += x
			case float32:
				floats, total = true, total+float64(value)
			case float64:
				floats, total = true, total+value
			default:
				return nil, fmt.Errorf("Cypher numeric aggregate expects a number")
			}
		case parser.AggMin, parser.AggMax:
			if best == nil || aggregate.Func == parser.AggMin && compareVirtualValues(value, best) < 0 ||
				aggregate.Func == parser.AggMax && compareVirtualValues(value, best) > 0 {
				best = value
			}
		}
	}
	if collect {
		return list, nil
	}
	switch aggregate.Func {
	case parser.AggCount:
		return count, nil
	case parser.AggSum:
		if floats {
			return total + float64(integer), nil
		}
		return integer, nil
	case parser.AggAvg:
		if count != 0 {
			return (total + float64(integer)) / float64(count), nil
		}
	}
	return best, nil
}

func cypherDistinctRows(src []byte, doc *parser.QueryDoc, projections []parser.Projection, rows []virtualSQLRow) []virtualSQLRow {
	out := rows[:0]
	seen := make(map[string]struct{}, len(rows))
	for _, row := range rows {
		key := cypherRowKey(src, doc, projections, row)
		if _, exists := seen[key]; !exists {
			seen[key] = struct{}{}
			out = append(out, row)
		}
	}
	return out
}

func cypherValueKey(value interface{}) string {
	if vertex, ok := value.(cypherVertexValue); ok {
		return "node:" + strconv.FormatUint(vertex.node, 10)
	}
	value, _ = publicCypherValue(value)
	if encoded, err := json.Marshal(value); err == nil {
		return string(encoded)
	}
	return aggregateValueKey(value)
}
