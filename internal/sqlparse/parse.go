// Package sqlparse extends the published SQL grammar without changing source
// offsets used by binders, prepared statements and parameter descriptions.
package sqlparse

import (
	"bytes"
	"fmt"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/bm25"
)

type Options struct {
	Include                []string
	WhereColumn, WhereTest string
	IndexFunction          string
	BM25                   *bm25.Options
	IfNotExists            bool
	EdgeTables             [][2]parser.NodeRef
}

func Parse(src []byte, doc *parser.QueryDoc) error {
	_, err := ParseExtended(src, doc)
	return err
}

func ParseExtended(src []byte, doc *parser.QueryDoc) (Options, error) {
	var opts Options
	err := parser.Parse(src, doc)
	if err != nil || len(doc.CreateIndexStmts) > 0 {
		if opts, matched, err := parseIndexOptions(src, doc); matched {
			return opts, err
		}
		if opts, matched, err := parseExpressionIndex(src, doc); matched {
			return opts, err
		}
		if opts, matched, err := parseBM25(src, doc); matched {
			return opts, err
		}
	}
	if err != nil && parseDistinctCount(src, doc) {
		return opts, nil
	}
	if err == nil && len(doc.InsertGraphEdgeStmts) > 0 {
		_, n, err := edgeShape(src, 0)
		if err == nil && n != len(doc.InsertGraphEdgeStmts) {
			err = fmt.Errorf("GRAPH_EDGES row count mismatch")
		}
		return opts, err
	}
	// The upstream parser accepts IF as an edge kind and can silently
	// ignore the rest of the clause, so inspect successful edge DDL too.
	if err == nil && len(doc.CreateEdgeTypeStmts) == 0 {
		return opts, nil
	}
	return parseExtension(src, doc, err)
}

type tokenReader struct {
	src  []byte
	scan lexer.Scanner
}

func (r *tokenReader) next() lexer.Token {
	for {
		t, ok := r.scan.Next()
		if !ok {
			return lexer.Token{}
		}
		if t.Kind != lexer.KindWhitespace {
			return t
		}
	}
}

func (r *tokenReader) word(t lexer.Token, s string) bool {
	return bytes.EqualFold(r.src[t.Start:t.End], []byte(s))
}

func parseExtension(src []byte, doc *parser.QueryDoc, err error) (Options, error) {
	r := tokenReader{src: src}
	r.scan.Reset(src)
	next, word := r.next, r.word
	var opts Options
	first := next()
	switch {
	case word(first, "CREATE"):
		return r.create(doc, err)
	case word(first, "INSERT") && word(next(), "INTO"):
		table := next()
		if !word(table, "GRAPH_EDGES") {
			return opts, err
		}
		// Ask the ordinary INSERT parser for column/value refs. Only the virtual
		// table token is masked, leaving every literal and parameter intact.
		normalized := bytes.Clone(src)
		normalized[table.Start] = 'X'
		if parser.Parse(normalized, doc) != nil || len(doc.InsertStmts) != 1 {
			return opts, err
		}
		return graphInsert(src, doc)
	}
	return opts, err
}

func (r *tokenReader) create(doc *parser.QueryDoc, err error) (Options, error) {
	next, word := r.next, r.word
	var opts Options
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
	return r.ifNotExists(doc, err)
}

func (r *tokenReader) ifNotExists(doc *parser.QueryDoc, err error) (Options, error) {
	next, word, src := r.next, r.word, r.src
	var opts Options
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
}

func graphInsert(src []byte, doc *parser.QueryDoc) (Options, error) {
	stmt := doc.InsertStmts[0]
	width, n, err := edgeShape(src, len(stmt.Columns))
	if err != nil {
		return Options{}, err
	}
	if invalidInsert(stmt, width) || len(stmt.Values) != width*n {
		return Options{}, fmt.Errorf("invalid GRAPH_EDGES insert")
	}
	opts := Options{EdgeTables: make([][2]parser.NodeRef, n)}
	edges := make([]parser.InsertGraphEdgeStmt, n)
	for i := 0; i < width; i++ {
		name := edgeName(doc, src, stmt.Columns, i)
		for row := range edges {
			dst := edgeColumn(name, &edges[row], &opts.EdgeTables[row])
			if dst == nil {
				return Options{}, fmt.Errorf("unsupported GRAPH_EDGES column %q", name)
			}
			if dst.Kind != parser.NodeKindUnknown {
				return Options{}, fmt.Errorf("duplicate GRAPH_EDGES column %q", name)
			}
			*dst = stmt.Values[row*width+i]
		}
	}
	if err := checkTables(&opts); err != nil {
		return Options{}, err
	}
	doc.InsertStmts = nil
	doc.InsertGraphEdgeStmts = edges
	return opts, nil
}

func edgeColumn(name string, e *parser.InsertGraphEdgeStmt, tables *[2]parser.NodeRef) *parser.NodeRef {
	switch name {
	case "source_table":
		return &tables[0]
	case "target_table":
		return &tables[1]
	case "source", "src":
		return &e.SrcExpr
	case "target", "tgt":
		return &e.TgtExpr
	case "type", "kind", "edge_kind":
		return &e.EdgeKindExpr
	case "properties", "property":
		e.HasProperties = true
		return &e.PropertiesExpr
	}
	return nil
}

// The ordinary INSERT AST flattens tuples. Check separators and widths on
// the original tokens so a short row cannot borrow a field from the next.
func edgeShape(src []byte, width int) (int, int, error) {
	r := tokenReader{src: src}
	r.scan.Reset(src)
	for {
		t := r.next()
		if t.Kind == lexer.KindValues {
			return r.edgeRows(width)
		}
		if t.Start == t.End {
			return 0, 0, fmt.Errorf("missing GRAPH_EDGES VALUES")
		}
	}
}
func (r *tokenReader) edgeRows(width int) (int, int, error) {
	for n := 1; ; n++ {
		fields := r.rowWidth()
		if width == 0 && validPositionalWidth(fields) {
			width = fields
		}
		if fields == 0 || fields != width {
			return 0, 0, fmt.Errorf("invalid GRAPH_EDGES tuple %d", n)
		}
		tail := r.next()
		if tail.Kind == lexer.KindComma {
			continue
		}
		// The scanner stops at a semicolon. Inspect the remaining bytes
		// directly so a second statement cannot hide behind its EOF.
		if tail.Start != tail.End && !r.terminal(tail) {
			return 0, 0, fmt.Errorf("unexpected input after GRAPH_EDGES tuple %d", n)
		}
		return width, n, nil
	}
}
func (r *tokenReader) rowWidth() int {
	if r.next().Kind != lexer.KindLeftParen {
		return 0
	}
	for fields := 1; ; fields++ {
		switch r.next().Kind {
		case lexer.KindEOF, lexer.KindComma, lexer.KindLeftParen, lexer.KindRightParen:
			return 0
		}
		switch r.next().Kind {
		case lexer.KindRightParen:
			return fields
		case lexer.KindComma:
			continue
		default:
			return 0
		}
	}
}

func invalidInsert(stmt parser.InsertStmt, width int) bool {
	return width < 3 || width > 6 || stmt.HasSelect || stmt.ConflictAction != 0 || stmt.ReturningStar || len(stmt.Returning) > 0
}

func checkTables(opts *Options) error {
	pair := opts.EdgeTables[0]
	a, b := pair[0].Kind == parser.NodeKindUnknown, pair[1].Kind == parser.NodeKindUnknown
	if a != b {
		return fmt.Errorf("qualified GRAPH_EDGES requires both source_table and target_table")
	}
	if a {
		opts.EdgeTables = nil
	}
	return nil
}

func edgeName(doc *parser.QueryDoc, src []byte, cols []parser.NodeRef, i int) string {
	if len(cols) == 0 {
		return [...]string{"source", "type", "target", "properties"}[i]
	}
	id := &doc.Identifiers[cols[i].ID]
	id.ResolvedKind = parser.ResolvedKindColumn
	return strings.ToLower(string(src[id.Start:id.End]))
}

func validPositionalWidth(n int) bool { return n == 3 || n == 4 }

func (r *tokenReader) terminal(t lexer.Token) bool {
	return r.word(t, ";") && len(bytes.TrimSpace(r.src[t.End:])) == 0
}

// ValidateExplainInput guards the inner span before it is described or
// executed. The parser includes trailing statements in ExplainQueryEnd.
func ValidateExplainInput(src []byte, doc *parser.QueryDoc) error {
	if doc.ExplainQueryStart == 0 || doc.ExplainQueryEnd <= doc.ExplainQueryStart || doc.ExplainQueryEnd > uint32(len(src)) {
		return fmt.Errorf("invalid EXPLAIN query span")
	}
	var scan lexer.Scanner
	scan.Reset(src)
	ended := false
	for {
		t, ok := scan.Next()
		if !ok || t.Kind == lexer.KindEOF {
			break
		}
		if t.Kind == lexer.KindWhitespace {
			continue
		}
		if ended {
			return fmt.Errorf("EXPLAIN requires a single statement")
		}
		ended = t.End == t.Start+1 && src[t.Start] == ';'
	}
	writes := len(doc.InsertStmts) + len(doc.InsertGraphEdgeStmts) + len(doc.UpdateStmts) + len(doc.DeleteStmts)
	schema := len(doc.CreateTableStmts) + len(doc.CreateIndexStmts) + len(doc.CreateEdgeTypeStmts) +
		len(doc.DropTableStmts) + len(doc.DropIndexStmts) + len(doc.AlterTableStmts)
	session := len(doc.TransactionStmts) + len(doc.ExecuteStmts) + len(doc.PrepareStmts) + len(doc.SessionSettingStmts)
	if writes+schema+session != 0 || (doc.ExplainAnalyze && len(doc.MergeStmts) > 0) {
		return fmt.Errorf("EXPLAIN requires a single read-only query")
	}
	return nil
}
