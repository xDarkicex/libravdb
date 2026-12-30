package sqlparse

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

// Parse only a suffix on ordinary column indexes. Leave the key list and
// its original offsets to the upstream parser and binder.
func parseIndexOptions(src []byte, doc *parser.QueryDoc) (Options, bool, error) {
	var o Options
	r := tokenReader{src: src}
	r.scan.Reset(src)
	next, word := r.next, r.word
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
	depth := 1
	for depth > 0 {
		t = next()
		switch {
		case t.End == 0 || word(t, ";"):
			return o, false, nil
		case word(t, "("):
			depth++
		case word(t, ")"):
			depth--
		}
	}
	end := t.End
	t = next()
	if !word(t, "INCLUDE") && !word(t, "WHERE") {
		return o, false, nil
	}
	bad := func() (Options, bool, error) {
		return Options{}, true, fmt.Errorf("expected non-unique column index with INCLUDE (columns) or WHERE column = literal, IS NULL or IS NOT NULL")
	}
	if unique || parser.Parse(src[:end], doc) != nil || len(doc.CreateIndexStmts) != 1 || doc.CreateIndexStmts[0].JSONPathEnd > 0 {
		return bad()
	}
	text := func(tok lexer.Token) string { return string(src[tok.Start:tok.End]) }
	if word(t, "INCLUDE") {
		if !word(next(), "(") {
			return bad()
		}
		for {
			col := next()
			if col.End == 0 || word(col, ",") || word(col, ")") {
				return bad()
			}
			o.Include = append(o.Include, text(col))
			sep := next()
			if word(sep, ")") {
				break
			}
			if !word(sep, ",") {
				return bad()
			}
		}
		t = next()
	}
	if word(t, "WHERE") {
		o.WhereColumn = text(next())
		op := next()
		switch {
		case word(op, "IS"):
			n := next()
			o.WhereTest = "IS NULL"
			if word(n, "NOT") {
				o.WhereTest = "IS NOT NULL"
				n = next()
			}
			if !word(n, "NULL") {
				return bad()
			}
		case word(op, "="):
			v := next()
			raw := text(v)
			if raw == "-" {
				raw += text(next())
			}
			quoted := len(raw) >= 2 && raw[0] == '\'' && raw[len(raw)-1] == '\''
			boolean := strings.EqualFold(raw, "true") || strings.EqualFold(raw, "false")
			if !quoted && !boolean {
				if n, err := strconv.ParseFloat(raw, 64); err != nil || math.IsNaN(n) || math.IsInf(n, 0) {
					return bad()
				}
			}
			o.WhereTest = "= " + raw
		default:
			return bad()
		}
		t = next()
	}
	if word(t, ";") {
		t = next()
	}
	if t.End != 0 {
		return bad()
	}
	return o, true, nil
}
