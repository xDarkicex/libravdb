// Package sqlparse extends the published SQL grammar without changing source
// offsets used by binders, prepared statements and parameter descriptions.
package sqlparse

import (
	"bytes"
	"fmt"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

type Options struct {
	IfNotExists              bool
	SourceTable, TargetTable parser.NodeRef
}

func Parse(src []byte, doc *parser.QueryDoc) error {
	_, err := ParseExtended(src, doc)
	return err
}

func ParseExtended(src []byte, doc *parser.QueryDoc) (Options, error) {
	var opts Options
	err := parser.Parse(src, doc)
	// The upstream parser accepts IF as an edge kind and can silently
	// ignore the rest of the clause, so inspect successful edge DDL too.
	if err == nil && len(doc.CreateEdgeTypeStmts) == 0 {
		return opts, nil
	}
	var scan lexer.Scanner
	scan.Reset(src)
	next := func() lexer.Token {
		for {
			t, ok := scan.Next()
			if !ok {
				return lexer.Token{}
			}
			if t.Kind != lexer.KindWhitespace {
				return t
			}
		}
	}
	word := func(t lexer.Token, s string) bool { return bytes.EqualFold(src[t.Start:t.End], []byte(s)) }
	first := next()
	switch {
	case word(first, "CREATE"):
		t := next()
		if word(t, "GRAPH") {
			t = next()
		}
		if word(t, "EDGE") {
			if !word(next(), "TYPE") {
				return opts, err
			}
		} else if !word(t, "TABLE") {
			return opts, err
		}
		start := next()
		if !word(start, "IF") {
			return opts, err
		}
		not := next()
		if !word(not, "NOT") {
			if word(not, "EXISTS") {
				return opts, fmt.Errorf("expected IF NOT EXISTS")
			}
			return opts, err
		}
		end := next()
		if !word(end, "EXISTS") {
			return opts, fmt.Errorf("expected EXISTS after IF NOT")
		}
		normalized := bytes.Clone(src)
		for i := start.Start; i < end.End; i++ {
			normalized[i] = ' '
		}
		opts.IfNotExists = true
		return opts, parser.Parse(normalized, doc)
	case word(first, "INSERT") && word(next(), "INTO"):
		table := next()
		if !word(table, "GRAPH_EDGES") || !word(next(), "(") {
			return opts, err
		}
		// Ask the ordinary INSERT parser for column/value refs. Only the virtual
		// table token is masked, leaving every literal and parameter intact.
		normalized := bytes.Clone(src)
		normalized[table.Start] = 'X'
		if parser.Parse(normalized, doc) != nil || len(doc.InsertStmts) != 1 {
			return opts, err
		}
		stmt := doc.InsertStmts[0]
		if len(stmt.Columns) != len(stmt.Values) || stmt.HasSelect || stmt.ConflictAction != 0 || stmt.ReturningStar || len(stmt.Returning) > 0 {
			return opts, err
		}
		var edge parser.InsertGraphEdgeStmt
		for i, col := range stmt.Columns {
			id := doc.Identifiers[col.ID]
			// These columns belong to the virtual relation, outside catalog scope.
			doc.Identifiers[col.ID].ResolvedKind = parser.ResolvedKindColumn
			name := strings.ToLower(string(src[id.Start:id.End]))
			var dst *parser.NodeRef
			switch name {
			case "source_table":
				dst = &opts.SourceTable
			case "target_table":
				dst = &opts.TargetTable
			case "source", "src":
				dst = &edge.SrcExpr
			case "target", "tgt":
				dst = &edge.TgtExpr
			case "type", "kind", "edge_kind":
				dst = &edge.EdgeKindExpr
			case "properties", "property":
				dst = &edge.PropertiesExpr
				edge.HasProperties = true
			default:
				return opts, err
			}
			if dst.Kind != parser.NodeKindUnknown {
				return opts, fmt.Errorf("duplicate GRAPH_EDGES column %q", name)
			}
			*dst = stmt.Values[i]
		}
		if opts.SourceTable.Kind == parser.NodeKindUnknown && opts.TargetTable.Kind == parser.NodeKindUnknown {
			return opts, err
		}
		if opts.SourceTable.Kind == parser.NodeKindUnknown || opts.TargetTable.Kind == parser.NodeKindUnknown {
			return opts, fmt.Errorf("qualified GRAPH_EDGES requires both source_table and target_table")
		}
		if edge.SrcExpr.Kind == parser.NodeKindUnknown || edge.TgtExpr.Kind == parser.NodeKindUnknown || edge.EdgeKindExpr.Kind == parser.NodeKindUnknown {
			return opts, fmt.Errorf("GRAPH_EDGES requires source, type and target")
		}
		doc.InsertStmts = nil
		doc.InsertGraphEdgeStmts = []parser.InsertGraphEdgeStmt{edge}
		return opts, nil
	}
	return opts, err
}
