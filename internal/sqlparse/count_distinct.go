package sqlparse

import (
	"bytes"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

// The published parser has AggregateExpr.Distinct but doesn't consume the
// keyword inside COUNT. Mask only that token, retaining every source offset.
// Match arguments by position, since nested SELECTs can reorder AST entries.
func parseDistinctCount(src []byte, doc *parser.QueryDoc) bool {
	r := tokenReader{src: src}
	r.scan.Reset(src)
	var normalized []byte
	var args map[uint32]struct{}
	for {
		t := r.next()
		if t.Kind == lexer.KindEOF || t.End == 0 {
			break
		}
		if t.Kind != lexer.KindCount || r.next().Kind != lexer.KindLeftParen {
			continue
		}
		modifier := r.next()
		if modifier.Kind != lexer.KindDistinct {
			continue
		}
		arg := r.next()
		if arg.End == 0 {
			return false
		}
		if normalized == nil {
			normalized = bytes.Clone(src)
			args = make(map[uint32]struct{})
		}
		for i := modifier.Start; i < modifier.End; i++ {
			normalized[i] = ' '
		}
		args[arg.Start] = struct{}{}
	}
	if normalized == nil || parser.Parse(normalized, doc) != nil {
		return false
	}
	for i := range doc.AggregateExprs {
		a := &doc.AggregateExprs[i]
		if a.Func != parser.AggCount || a.Expr.Kind != parser.NodeKindIdentifier {
			continue
		}
		id := doc.Identifiers[a.Expr.ID]
		start := id.Start
		if id.QualEnd > id.QualStart {
			start = id.QualStart
		}
		if _, ok := args[start]; !ok {
			continue
		}
		if a.HasWindow {
			return false
		}
		a.Distinct = true
		delete(args, start)
	}
	return len(args) == 0
}
