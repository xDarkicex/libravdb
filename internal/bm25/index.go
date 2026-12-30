// Package bm25 maintains a derived inverted index. Its owner serializes
// mutations against readers, including WAL replay and checkpoint capture.
package bm25

import (
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"
	"unicode"
)

type Options struct {
	Tokenizer string
	Weights   []float64
}

func (o *Options) Clone() *Options {
	if o == nil {
		return nil
	}
	return &Options{o.Tokenizer, slices.Clone(o.Weights)}
}

func (o Options) Validate(columns int) error {
	if o.Tokenizer != "simple" && o.Tokenizer != "identifier" {
		return fmt.Errorf("BM25 tokenizer must be simple or identifier")
	}
	if columns == 0 || len(o.Weights) != columns {
		return fmt.Errorf("BM25 requires one weight per column")
	}
	positive := false
	for _, w := range o.Weights {
		if w < 0 || math.IsNaN(w) || math.IsInf(w, 0) || w > math.MaxFloat32 {
			return fmt.Errorf("invalid BM25 weight %g", w)
		}
		positive = positive || w > 0
	}
	if !positive {
		return fmt.Errorf("BM25 requires a positive weight")
	}
	return nil
}

// The high 32 bits identify the indexed column. Token offsets in the
// low 32 bits restart at zero per column. Identifier aliases share a slot.
type occurrence struct {
	tf        float64
	positions []uint64
}
type posting map[uint32]occurrence
type Index struct {
	columns []string
	options Options
	lengths map[uint32]uint32
	total   uint64
	terms   map[string]posting
	sorted  []string
	once    sync.Once
}

func New(columns []string, options Options) *Index {
	return &Index{columns: columns, options: options, lengths: make(map[uint32]uint32), terms: make(map[string]posting)}
}

func wordBreak(r rune) bool { return r != '_' && !unicode.IsLetter(r) && !unicode.IsDigit(r) }

// Keep the whole identifier searchable as well as its parts. Components
// are aliases and do not inflate document length.
func tokens(text string, identifier bool, emit func(string, uint32)) uint32 {
	var length uint32
	for _, word := range strings.FieldsFunc(text, wordBreak) {
		length++
		emit(strings.ToLower(word), length-1)
		if !identifier {
			continue
		}
		runes := []rune(word)
		start := 0
		for i, r := range runes {
			if r == '_' {
				if i > start {
					emit(strings.ToLower(string(runes[start:i])), length-1)
				}
				start = i + 1
				continue
			}
			if i == start {
				continue
			}
			prev := runes[i-1]
			acronym := unicode.IsUpper(prev) && unicode.IsUpper(r) && i+1 < len(runes) && unicode.IsLower(runes[i+1])
			if unicode.IsDigit(prev) != unicode.IsDigit(r) || unicode.IsLower(prev) && unicode.IsUpper(r) || acronym {
				emit(strings.ToLower(string(runes[start:i])), length-1)
				start = i
			}
		}
		if start > 0 && start < len(runes) {
			emit(strings.ToLower(string(runes[start:])), length-1)
		}
	}
	return length
}

func (x *Index) change(ord uint32, id string, meta map[string]any, remove bool) {
	var length uint32
	for i, col := range x.columns {
		w := x.options.Weights[i]
		if w == 0 {
			continue
		}
		text, _ := meta[col].(string)
		if strings.EqualFold(col, "id") {
			text = id
		}
		length += tokens(text, x.options.Tokenizer == "identifier", func(term string, offset uint32) {
			p := x.terms[term]
			if remove {
				if p == nil {
					return
				}
				delete(p, ord)
				if len(p) == 0 {
					delete(x.terms, term)
					x.once = sync.Once{}
				}
				return
			}
			if p == nil {
				p = make(posting)
				x.terms[strings.Clone(term)] = p
				x.once = sync.Once{}
			}
			hit := p[ord]
			hit.tf += w
			pos := uint64(i)<<32 | uint64(offset)
			if len(hit.positions) == 0 || hit.positions[len(hit.positions)-1] != pos {
				hit.positions = append(hit.positions, pos)
			}
			p[ord] = hit
		})
	}
	if remove {
		x.total -= uint64(x.lengths[ord])
		delete(x.lengths, ord)
	} else {
		x.lengths[ord] = length
		x.total += uint64(length)
	}
}

func (x *Index) Add(ord uint32, id string, meta map[string]any)    { x.change(ord, id, meta, false) }
func (x *Index) Remove(ord uint32, id string, meta map[string]any) { x.change(ord, id, meta, true) }

type term struct {
	text      string
	prefix    bool
	gap       uint32
	unordered bool
}

// Query terms are alternatives. Accept both "auth"* OR "login"* and
// auth:* | login:* without interpreting user input as SQL.
func parse(query string) []term {
	var out []term
	seen := map[term]bool{}
	for _, part := range strings.FieldsFunc(query, func(r rune) bool { return unicode.IsSpace(r) || r == '|' }) {
		if strings.EqualFold(part, "or") {
			continue
		}
		prefix := strings.HasSuffix(part, "*")
		for _, w := range strings.FieldsFunc(part, wordBreak) {
			t := term{text: strings.ToLower(w), prefix: prefix}
			if !seen[t] {
				seen[t] = true
				out = append(out, t)
			}
		}
	}
	return out
}

func (x *Index) dictionary() []string {
	x.once.Do(func() { x.sorted = slices.Sorted(maps.Keys(x.terms)) })
	return x.sorted
}

func (x *Index) lookup(ctx context.Context, t term, visits *uint64) (posting, error) {
	if strings.Contains(t.text, " ") {
		return x.positional(ctx, t, visits)
	}
	if !t.prefix {
		if visits != nil {
			*visits += uint64(len(x.terms[t.text]))
		}
		return x.terms[t.text], nil
	}
	words := x.dictionary()
	start, _ := slices.BinarySearch(words, t.text)
	var matches posting
	copied := false
	for _, word := range words[start:] {
		if !strings.HasPrefix(word, t.text) {
			break
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		p := x.terms[word]
		if visits != nil {
			*visits += uint64(len(p))
		}
		if matches == nil {
			matches = p
			continue
		}
		if !copied {
			matches = maps.Clone(matches)
			copied = true
		}
		// A whole identifier and one of its aliases may share a prefix.
		// Count the strongest matching spelling once per document.
		for ord, hit := range p {
			if hit.tf > matches[ord].tf {
				matches[ord] = hit
			}
		}
	}
	return matches, nil
}

func (x *Index) contribution(ord uint32, tf, idf, avg float64) float64 {
	const k1, b = 1.2, 0.75
	norm := k1 * (1 - b + b*float64(x.lengths[ord])/avg)
	return idf * (tf * (k1 + 1)) / (tf + norm)
}

// Scores uses positive Robertson IDF and weighted term frequency before
// saturation. Corpus statistics include all visible rows, before SQL filters.
func (x *Index) Scores(ctx context.Context, query string) (map[uint32]float64, error) {
	return x.ScoresWithVisits(ctx, query, nil)
}

// ScoresWithVisits counts posting entries before prefix matches are merged.
func (x *Index) ScoresWithVisits(ctx context.Context, query string, visits *uint64) (map[uint32]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if strings.ContainsAny(query, "()|&!\"") {
		return x.booleanScores(ctx, query, visits)
	}
	for _, word := range strings.Fields(query) {
		if isNear(word) || strings.EqualFold(word, "and") || strings.EqualFold(word, "not") || strings.EqualFold(word, "or") {
			return x.booleanScores(ctx, query, visits)
		}
	}
	if x.total == 0 {
		return nil, nil
	}
	n := float64(len(x.lengths))
	avg := float64(x.total) / n
	scores := make(map[uint32]float64)
	for _, t := range parse(query) {
		p, err := x.lookup(ctx, t, visits)
		if err != nil {
			return nil, err
		}
		df := float64(len(p))
		idf := math.Log1p((n - df + 0.5) / (df + 0.5))
		for ord, hit := range p {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			scores[ord] += x.contribution(ord, hit.tf, idf, avg)
		}
	}
	return scores, nil
}
