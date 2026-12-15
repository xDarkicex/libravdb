package sqlparse

import (
	"bytes"
	"strings"
	"sync"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

var graphSelectDocs = sync.Pool{New: func() any { return new(parser.QueryDoc) }}

// LowerGraphQuery translates MATCH bodies to read-only CALL sources. Callers
// must use the returned source for all subsequent parsing and binding.
func LowerGraphQuery(src []byte) ([]byte, []GraphHistory) {
	if h, ok := graphRange(src, -1); ok {
		return h.Select, []GraphHistory{h}
	}
	var histories []GraphHistory
	r := tokenReader{src: src}
	r.scan.Reset(src)
	t := r.next()
	if r.word(t, "explain") {
		t = r.next()
		if r.word(t, "analyze") {
			t = r.next()
		}
	}
	if !r.word(t, "with") {
		return src, nil
	}
	word := func(t lexer.Token) string { return string(src[t.Start:t.End]) }
	var out bytes.Buffer
	var last uint32
	var previous string
	for ordinal := 0; ; ordinal++ {
		name := word(r.next())
		if name == "" || !r.word(r.next(), "as") || r.next().Kind != lexer.KindLeftParen {
			break
		}
		first := r.next()
		graph := r.word(first, "match")
		depth := 1
		for t = first; depth > 0; t = r.next() {
			if t.Kind == lexer.KindEOF || t.End == 0 {
				return src, nil
			}
			switch word(t) {
			case "(", "[", "{":
				depth++
			case ")", "]", "}":
				depth--
			}
			if depth == 0 {
				break
			}
		}
		if graph {
			body := src[first.Start:t.Start]
			var selectSQL []byte
			var ok bool
			if h, found := graphRange(body, ordinal); found {
				histories = append(histories, h)
				selectSQL, ok = h.Select, true
			} else {
				selectSQL, ok = GraphSelect(body, previous)
			}
			if !ok {
				return src, nil
			}
			out.Write(src[last:first.Start])
			out.Write(selectSQL)
			last = t.Start
		}
		previous = name
		if r.next().Kind != lexer.KindComma {
			break
		}
	}
	if last == 0 {
		return src, nil
	}
	out.Write(src[last:])
	return out.Bytes(), histories
}

// GraphSelect projects only the block's exported columns. A qualified
// reference to the preceding CTE makes CALL run once per input binding.
func GraphSelect(body []byte, previous string) ([]byte, bool) {
	call := "CALL { " + string(body) + " } graph_rows"
	src := []byte("SELECT * FROM " + call)
	// Parse resets the document. Only the generated SQL escapes this call.
	// Keep unusually large graph blocks out of the shared pool.
	doc := graphSelectDocs.Get().(*parser.QueryDoc)
	if len(src) <= 16<<10 {
		defer graphSelectDocs.Put(doc)
	}
	if parser.Parse(src, doc) != nil || len(doc.Nodes) == 0 {
		return nil, false
	}
	root := doc.Nodes[len(doc.Nodes)-1]
	if root.Kind != parser.NodeKindSelectStmt {
		return nil, false
	}
	table := doc.SelectStmts[root.ID].FromTable
	if table.Kind != parser.NodeKindTableExpr {
		return nil, false
	}
	source, ok := any(doc.TableExprs[table.ID]).(interface{ GraphTableCall() parser.NodeRef })
	if !ok {
		return nil, false
	}
	blocks, ok := any(doc).(interface {
		GraphSubquery(parser.NodeRef) (string, parser.NodeRef)
	})
	if !ok {
		return nil, false
	}
	mode, block := blocks.GraphSubquery(source.GraphTableCall())
	if mode != "call" || block.Kind != parser.NodeKindSelectStmt {
		return nil, false
	}
	stmt := doc.SelectStmts[block.ID]
	var columns []string
	seen := map[string]bool{}
	for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
		var name string
		if p.AliasEnd > p.Alias {
			name = string(src[p.Alias:p.AliasEnd])
		} else if p.Expr.Kind == parser.NodeKindIdentifier {
			id := doc.Identifiers[p.Expr.ID]
			name = string(src[id.Start:id.End])
		}
		key := strings.ToLower(name)
		if name == "" || seen[key] {
			return nil, false
		}
		seen[key] = true
		columns = append(columns, "graph_rows."+name)
	}
	if len(columns) == 0 {
		return nil, false
	}
	if previous != "" {
		for _, id := range doc.Identifiers {
			if id.QualEnd > id.QualStart && strings.EqualFold(string(src[id.QualStart:id.QualEnd]), previous) {
				call = previous + " JOIN " + call + " ON true"
				break
			}
		}
	}
	return []byte("SELECT " + strings.Join(columns, ",") + " FROM " + call), true
}
