package sqlparse

import (
	"bytes"

	"github.com/xDarkicex/lexer"
)

// GraphHistory holds a read-only point query and the original bound tokens.
// CTE is the zero-based ordinal in the outer WITH, or -1 for standalone MATCH.
type GraphHistory struct {
	CTE                           int
	Select, Lower, Upper          []byte
	Changes, Intervals, Timestamp bool
}

func graphRange(src []byte, cte int) (GraphHistory, bool) {
	h := GraphHistory{CTE: cte}
	r := tokenReader{src: src}
	r.scan.Reset(src)
	if !r.word(r.next(), "match") {
		return h, false
	}
	depth := 0
	for {
		t := r.next()
		if t.Kind == lexer.KindEOF || t.End == 0 {
			return h, false
		}
		switch string(src[t.Start:t.End]) {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			depth--
		}
		if depth != 0 || (!r.word(t, "versions") && !r.word(t, "changes") && !r.word(t, "intervals")) {
			continue
		}
		h.Changes = r.word(t, "changes")
		h.Intervals = r.word(t, "intervals")
		if !r.word(r.next(), "between") {
			return h, false
		}
		unit := r.next()
		h.Timestamp = r.word(unit, "timestamp")
		if !h.Timestamp && !r.word(unit, "lsn") {
			return h, false
		}
		lo := r.next()
		if !r.word(r.next(), "and") {
			return h, false
		}
		hi := r.next()
		if hi.End == 0 {
			return h, false
		}
		h.Lower, h.Upper = src[lo.Start:lo.End], src[hi.Start:hi.End]
		body := bytes.Join([][]byte{src[:t.Start], src[hi.End:]}, []byte(" "))
		var ok bool
		h.Select, ok = GraphSelect(bytes.TrimSuffix(bytes.TrimSpace(body), []byte(";")), "")
		return h, ok
	}
}
