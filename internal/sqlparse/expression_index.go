package sqlparse

import (
	"bytes"
	"fmt"
	"strings"

	"github.com/xDarkicex/lexer/parser"
)

// Mask the function wrapper only, retaining all binder offsets.
func parseExpressionIndex(src []byte, doc *parser.QueryDoc) (Options, bool, error) {
	r := tokenReader{src: src}
	r.scan.Reset(src)
	next, word := r.next, r.word
	var o Options
	if !word(next(), "CREATE") {
		return o, false, nil
	}
	t := next()
	unique := word(t, "UNIQUE")
	if unique {
		t = next()
	}
	if !word(t, "INDEX") {
		return o, false, nil
	}
	if word(next(), "IF") {
		if !word(next(), "NOT") || !word(next(), "EXISTS") {
			return o, false, nil
		}
		o.IfNotExists = true
		next()
	}
	if !word(next(), "ON") {
		return o, false, nil
	}
	next()
	if !word(next(), "(") {
		return o, false, nil
	}
	fn := next()
	if !word(next(), "(") {
		return o, false, nil
	}
	invalid := func() (Options, bool, error) {
		return Options{}, true, fmt.Errorf("expected a non-unique index on LOWER(column), UPPER(column) TRIM(column) or TRIGRAM(column)")
	}
	if unique || (!word(fn, "lower") && !word(fn, "upper") && !word(fn, "trim") && !word(fn, "trigram")) {
		return invalid()
	}
	col := next()
	closeArg := next()
	if !word(closeArg, ")") || !word(next(), ")") {
		return invalid()
	}
	end := next()
	if word(end, ";") {
		end = next()
	}
	if end.End != 0 {
		return invalid()
	}
	masked := bytes.Clone(src)
	for i := fn.Start; i < col.Start; i++ {
		masked[i] = ' '
	}
	masked[closeArg.Start] = ' '
	if parser.Parse(masked, doc) != nil || len(doc.CreateIndexStmts) != 1 {
		return invalid()
	}
	o.IndexFunction = strings.ToLower(string(src[fn.Start:fn.End]))
	return o, true, nil
}
