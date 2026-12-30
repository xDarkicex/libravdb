package sqlparse

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/bm25"
)

// Mask only the index method and options. All table, index and column spans
// remain offsets into the caller's SQL for the ordinary DDL planner.
func parseBM25(src []byte, doc *parser.QueryDoc) (Options, bool, error) {
	r := tokenReader{src: src}
	r.scan.Reset(src)
	next, word := r.next, r.word
	var opts Options
	if !word(next(), "CREATE") || !word(next(), "INDEX") {
		return opts, false, nil
	}
	name := next()
	if word(name, "IF") {
		if !word(next(), "NOT") || !word(next(), "EXISTS") {
			return opts, false, nil
		}
		opts.IfNotExists = true
		next()
	}
	if !word(next(), "ON") {
		return opts, false, nil
	}
	next()
	using := next()
	if !word(using, "USING") || !word(next(), "BM25") {
		return opts, false, nil
	}
	invalid := func() (Options, bool, error) { return Options{}, true, fmt.Errorf("invalid BM25 index definition") }
	open := next()
	if !word(open, "(") {
		return invalid()
	}
	for {
		t := next()
		if t.End == 0 || word(t, "(") || word(t, ";") {
			return invalid()
		}
		if word(t, ")") {
			break
		}
	}
	o := &bm25.Options{Tokenizer: "simple"}
	t := next()
	end := t.Start
	if word(t, "WITH") {
		if !word(next(), "(") {
			return invalid()
		}
		seen := map[string]bool{}
		for {
			key := next()
			k := strings.ToLower(string(src[key.Start:key.End]))
			if seen[k] || !word(next(), "=") {
				return invalid()
			}
			seen[k] = true
			value := next()
			raw := string(src[value.Start:value.End])
			if len(raw) < 2 || raw[0] != '\'' || raw[len(raw)-1] != '\'' {
				return invalid()
			}
			raw = raw[1 : len(raw)-1]
			switch k {
			case "tokenizer":
				o.Tokenizer = strings.ToLower(raw)
			case "weights":
				if strings.Contains(raw, "null") || !strings.HasPrefix(strings.TrimSpace(raw), "[") || json.Unmarshal([]byte(raw), &o.Weights) != nil {
					return invalid()
				}
			default:
				return invalid()
			}
			sep := next()
			if word(sep, ")") {
				break
			}
			if !word(sep, ",") {
				return invalid()
			}
		}
		t = next()
	}
	if word(t, ";") {
		t = next()
	}
	if t.End != 0 {
		return invalid()
	}
	normalized := bytes.Clone(src)
	for i := using.Start; i < open.Start; i++ {
		normalized[i] = ' '
	}
	if end > 0 {
		for i := int(end); i < len(normalized); i++ {
			normalized[i] = ' '
		}
	}
	if err := parser.Parse(normalized, doc); err != nil || len(doc.CreateIndexStmts) != 1 {
		return invalid()
	}
	stmt := doc.CreateIndexStmts[0]
	if stmt.JSONPathEnd > stmt.JSONPathStart {
		return invalid()
	}
	n := len(stmt.Columns)
	if n == 0 && stmt.ColEnd > stmt.ColStart {
		n = 1
	}
	if o.Weights == nil {
		for range n {
			o.Weights = append(o.Weights, 1)
		}
	}
	opts.BM25 = o
	return opts, true, o.Validate(n)
}
