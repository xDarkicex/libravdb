package bm25

import (
	"slices"
	"sort"
	"strings"
)

// Matcher is an immutable query shared by passage projections.
type Matcher struct {
	root     *booleanNode
	terms    []term
	words    map[string]bool
	prefixes []string
}

func CompileMatcher(query string) (*Matcher, error) {
	root, err := parseBoolean(query)
	if err != nil {
		return nil, err
	}
	m := &Matcher{}
	m.root = root.normalize(false, make(map[term]posting), &m.terms)
	m.words = make(map[string]bool)
	for _, t := range m.terms {
		if t.prefix {
			m.prefixes = append(m.prefixes, t.text)
			continue
		}
		for _, w := range strings.Split(t.text, " ") {
			m.words[w] = true
		}
	}
	return m, nil
}

// Span is a half-open interval in Unicode code points of the original field.
type Span = [2]int

type fieldTokens struct {
	spans     []Span
	positions map[string][]int
}

func (m *Matcher) wanted(word string) bool {
	if m.words[word] {
		return true
	}
	for _, prefix := range m.prefixes {
		if strings.HasPrefix(word, prefix) {
			return true
		}
	}
	return false
}

func (m *Matcher) tokenizeField(text []rune, identifier bool) fieldTokens {
	f := fieldTokens{positions: make(map[string][]int)}
	start := -1
	for i := 0; i <= len(text); i++ {
		if i < len(text) && !wordBreak(text[i]) {
			if start < 0 {
				start = i
			}
			continue
		}
		if start < 0 {
			continue
		}
		f.spans = append(f.spans, Span{start, i})
		start = -1
	}
	// The index and renderer give all identifier aliases one position.
	tokens(string(text), identifier, func(word string, pos uint32) {
		if m.wanted(word) {
			f.positions[word] = append(f.positions[word], int(pos))
		}
	})
	return f
}

func (f fieldTokens) matches(t term) []int {
	if t.prefix {
		var hits []int
		for word, positions := range f.positions {
			if strings.HasPrefix(word, t.text) {
				hits = append(hits, positions...)
			}
		}
		return hits
	}
	if !strings.Contains(t.text, " ") {
		return f.positions[t.text]
	}
	words := strings.Split(t.text, " ")
	hits := f.ordered(words, t.gap)
	if t.unordered && words[0] != words[1] {
		slices.Reverse(words)
		hits = append(hits, f.ordered(words, t.gap)...)
	}
	return hits
}

// Use the earliest successor at each step, as in orderedFrequency. Only
// participating tokens are marked, leaving proximity gaps as ordinary text.
func (f fieldTokens) ordered(words []string, gap uint32) []int {
	var hits []int
	path := make([]int, len(words))
starts:
	for _, start := range f.positions[words[0]] {
		path[0] = start
		for i := 1; i < len(words); i++ {
			list := f.positions[words[i]]
			j := sort.SearchInts(list, path[i-1]+1)
			if j == len(list) {
				continue starts
			}
			path[i] = list[j]
		}
		if uint64(path[len(path)-1]-start-len(path)+1) <= uint64(gap) {
			hits = append(hits, path...)
		}
	}
	return hits
}

// Find evaluates Boolean membership across fields, but phrases stay within
// one field and only successful positive clauses mark the requested text.
func (m *Matcher) Find(text []rune, identifier bool, other []string) []Span {
	f := m.tokenizeField(text, identifier)
	terms := make(map[term]posting, len(m.terms))
	positions := make(map[term][]int)
	present := posting{0: occurrence{tf: 1}}
	for _, t := range m.terms {
		if p := f.matches(t); len(p) > 0 {
			terms[t] = present
			positions[t] = p
		}
	}
	for _, s := range other {
		if len(terms) == len(m.terms) {
			break
		}
		extra := m.tokenizeField([]rune(s), identifier)
		for _, t := range m.terms {
			if terms[t] == nil && len(extra.matches(t)) > 0 {
				terms[t] = present
			}
		}
	}
	var hits []term
	m.root.match(0, terms, &hits)
	marked := make([]bool, len(f.spans))
	for _, t := range hits {
		for _, i := range positions[t] {
			marked[i] = true
		}
		delete(positions, t)
	}
	spans := make([]Span, 0)
	for i, yes := range marked {
		if yes {
			spans = append(spans, f.spans[i])
		}
	}
	return spans
}

// Choose the window with the most complete hits, preferring the tightest
// cluster and then the earliest one. Width excludes markers and ellipses.
func passageWindow(size, width int, spans []Span) (int, int) {
	if width <= 0 || width >= size {
		return 0, size
	}
	left, count, density, start := 0, 0, size, 0
	for right, span := range spans {
		for left < right && span[1]-spans[left][0] > width {
			left++
		}
		length := span[1] - spans[left][0]
		n := right - left + 1
		if n > count || n == count && length < density {
			count, density = n, length
			start = max(0, min(size-width, spans[left][0]-max(0, width-length)/2))
		}
	}
	return start, start + width
}

func Render(text []rune, spans []Span, width int, open, close string) string {
	start, end := passageWindow(len(text), width, spans)
	var b strings.Builder
	if start > 0 {
		b.WriteRune('…')
	}
	pos := start
	for _, s := range spans {
		if s[1] <= start {
			continue
		}
		if s[0] >= end {
			break
		}
		lo, hi := max(start, s[0]), min(end, s[1])
		b.WriteString(string(text[pos:lo]))
		b.WriteString(open)
		b.WriteString(string(text[lo:hi]))
		b.WriteString(close)
		pos = hi
	}
	b.WriteString(string(text[pos:end]))
	if end < len(text) {
		b.WriteRune('…')
	}
	return b.String()
}
