package sqlparse

import (
	"strings"

	"github.com/xDarkicex/lexer"
)

// LiteralEdges is reusable session storage for the common qualified INSERT.
// Parse returns false for anything requiring the general parser or binder.
// The columns borrow the statement until Reset, including on partial matches.
type LiteralEdges struct {
	src                                                 []byte
	SourceTables, Sources, Kinds, TargetTables, Targets []string
	Properties                                          [][]byte
}

func (b *LiteralEdges) Reset() {
	if cap(b.src) > 64<<10 || cap(b.Targets) > 1024 {
		*b = LiteralEdges{}
		return
	}
	for _, col := range []*[]string{&b.SourceTables, &b.Sources, &b.Kinds, &b.TargetTables, &b.Targets} {
		clear(*col)
		*col = (*col)[:0]
	}
	clear(b.Properties)
	b.Properties = b.Properties[:0]
	clear(b.src)
	b.src = b.src[:0]
}

func (b *LiteralEdges) Parse(sql string) bool {
	b.src = append(b.src, sql...)
	r := tokenReader{src: b.src}
	r.scan.Reset(b.src)
	props, ok := r.literalEdgeHeader()
	if !ok {
		return false
	}
	for {
		if !b.readTuple(&r, sql, props) {
			return false
		}
		tail := r.next()
		if tail.Kind != lexer.KindComma {
			return tail.Start == tail.End || r.terminal(tail)
		}
	}
}

func (r *tokenReader) literalEdgeHeader() (props, ok bool) {
	for _, word := range [...]string{"INSERT", "INTO", "GRAPH_EDGES", "(", "source_table", ",", "source", ",", "type", ",", "target_table", ",", "target"} {
		if !r.word(r.next(), word) {
			return false, false
		}
	}
	t := r.next()
	if t.Kind == lexer.KindComma {
		if !r.word(r.next(), "properties") {
			return false, false
		}
		props = true
		t = r.next()
	}
	return props, t.Kind == lexer.KindRightParen && r.next().Kind == lexer.KindValues
}

func (b *LiteralEdges) readTuple(r *tokenReader, sql string, props bool) bool {
	if r.next().Kind != lexer.KindLeftParen {
		return false
	}
	for i, col := range [...]*[]string{&b.SourceTables, &b.Sources, &b.Kinds, &b.TargetTables, &b.Targets} {
		if i > 0 && r.next().Kind != lexer.KindComma {
			return false
		}
		v, ok := r.plainEdgeString(sql)
		if !ok {
			return false
		}
		*col = append(*col, v)
	}
	if props && !b.readProperties(r) {
		return false
	}
	return r.next().Kind == lexer.KindRightParen
}

func (b *LiteralEdges) readProperties(r *tokenReader) bool {
	if r.next().Kind != lexer.KindComma {
		return false
	}
	t := r.next()
	if t.Kind != lexer.KindString {
		return false
	}
	raw, ok := lexer.DecodeStringLiteralInto(r.src, t.Start, t.End, nil)
	if ok {
		b.Properties = append(b.Properties, raw)
	}
	return ok
}

// Escaped strings need decoding by the ordinary literal lowering path.
func (r *tokenReader) plainEdgeString(sql string) (string, bool) {
	t := r.next()
	if t.Kind != lexer.KindString || t.End-t.Start <= 2 {
		return "", false
	}
	v := sql[t.Start+1 : t.End-1]
	return v, !strings.ContainsAny(v, "'\\")
}
