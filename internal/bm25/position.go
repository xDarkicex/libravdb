package bm25

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

func isNear(s string) bool { return len(s) >= 5 && strings.EqualFold(s[:5], "near/") }

func parseGap(s string) (uint32, error) {
	n, err := strconv.ParseUint(s, 10, 32)
	if err != nil {
		return 0, fmt.Errorf("expected a nonnegative BM25 gap, got %q", s)
	}
	return uint32(n), nil
}

// Quoted text is one Boolean operand. Operators inside it are literal words.
func queryToken(q string) (string, string, error) {
	q = strings.TrimLeftFunc(q, unicode.IsSpace)
	if q == "" {
		return "", "", nil
	}
	start := 0
	if q[0] == '"' {
		end := strings.IndexByte(q[1:], '"')
		if end < 0 {
			return "", "", fmt.Errorf("unterminated BM25 phrase")
		}
		start = end + 2
	}
	i := strings.IndexFunc(q[start:], func(r rune) bool { return unicode.IsSpace(r) || strings.ContainsRune("()|&!\"", r) })
	if i < 0 {
		return q, "", nil
	}
	end := start + i
	if end == 0 {
		end = 1
	}
	return q[:end], q[end:], nil
}

func queryAtoms(s string) ([]term, error) {
	if isNear(s) || s == "AND" || s == "OR" || s == "NOT" {
		return nil, fmt.Errorf("missing BM25 operand")
	}
	if !strings.HasPrefix(s, "\"") {
		return parse(s), nil
	}
	body, suffix, _ := strings.Cut(s[1:], "\"")
	words := strings.FieldsFunc(strings.ToLower(body), wordBreak)
	if len(words) == 0 || len(words) > 64 {
		return nil, fmt.Errorf("BM25 phrase requires 1 to 64 words")
	}
	t := term{text: strings.Join(words, " ")}
	switch {
	case suffix == "":
	case len(words) == 1 && (suffix == "*" || suffix == ":*"):
		t.prefix = true
	case len(words) > 1 && strings.HasPrefix(suffix, "~"):
		gap, err := parseGap(suffix[1:])
		if err != nil {
			return nil, err
		}
		t.gap = gap
	default:
		return nil, fmt.Errorf("invalid BM25 phrase suffix %q", suffix)
	}
	return []term{t}, nil
}

// Treat a phrase as one scoring unit. Its document frequency counts only
// matching rows. Each qualifying start contributes the column weight once.
func (x *Index) positional(ctx context.Context, t term, visits *uint64) (posting, error) {
	out := make(posting)
	err := x.eachPositionMatch(ctx, t, visits, func(ord uint32, tf float64) { out[ord] = occurrence{tf: tf} })
	return out, err
}

// A standalone phrase needs no Boolean candidate set. Reuse its frequency
// map for the output once the matching document count is known.
func (x *Index) positionScores(ctx context.Context, t term, visits *uint64) (map[uint32]float64, error) {
	scores := make(map[uint32]float64)
	err := x.eachPositionMatch(ctx, t, visits, func(ord uint32, tf float64) { scores[ord] = tf })
	if err != nil || len(scores) == 0 {
		return scores, err
	}
	n, df := float64(len(x.lengths)), float64(len(scores))
	avg := float64(x.total) / n
	idf := math.Log1p((n - df + 0.5) / (df + 0.5))
	for ord, tf := range scores {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		scores[ord] = x.contribution(ord, tf, idf, avg)
	}
	return scores, nil
}

func (x *Index) eachPositionMatch(ctx context.Context, t term, visits *uint64, emit func(uint32, float64)) error {
	words := strings.Split(t.text, " ")
	lists := make([]posting, len(words))
	rare := 0
	for i, w := range words {
		lists[i] = x.terms[w]
		if len(lists[i]) == 0 {
			return nil
		}
		if len(lists[i]) < len(lists[rare]) {
			rare = i
		}
	}
	positions := make([][]uint64, len(words))
rows:
	for ord := range lists[rare] {
		if err := ctx.Err(); err != nil {
			return err
		}
		for i, list := range lists {
			if visits != nil {
				*visits++
			}
			positions[i] = list[ord].positions
			if len(positions[i]) == 0 {
				continue rows
			}
		}
		tf, err := x.orderedFrequency(ctx, positions, t.gap)
		if err != nil {
			return err
		}
		if t.unordered && words[0] != words[1] {
			positions[0], positions[1] = positions[1], positions[0]
			reverse, err := x.orderedFrequency(ctx, positions, t.gap)
			if err != nil {
				return err
			}
			tf += reverse
		}
		if tf > 0 {
			emit(ord, tf)
		}
	}
	return nil
}

// For a fixed start, greedily choosing the earliest successor minimizes
// the total number of intervening tokens. Positions cannot cross fields.
func (x *Index) orderedFrequency(ctx context.Context, lists [][]uint64, gap uint32) (float64, error) {
	var tf float64
starts:
	for i, start := range lists[0] {
		if i%256 == 0 && ctx.Err() != nil {
			return 0, ctx.Err()
		}
		last := start
		for _, list := range lists[1:] {
			j := sort.Search(len(list), func(j int) bool { return list[j] > last })
			if j == len(list) || list[j]>>32 != start>>32 {
				continue starts
			}
			last = list[j]
		}
		if last-start-uint64(len(lists)-1) <= uint64(gap) {
			tf += x.options.Weights[start>>32]
		}
	}
	return tf, nil
}
