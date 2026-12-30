package libravdb

import (
	"fmt"
	"math"
	"strings"
)

// Two leading and one trailing space make short identifiers searchable.
func trigrams(s string) map[string]struct{} {
	grams := make(map[string]struct{})
	if s == "" {
		return grams
	}
	r := []rune("  " + strings.ToLower(s) + " ")
	for i := 2; i < len(r); i++ {
		grams[string(r[i-2:i+1])] = struct{}{}
	}
	return grams
}

func trigramSimilarity(a, b string) float64 {
	x, y := trigrams(a), trigrams(b)
	if len(x) == 0 || len(y) == 0 {
		return 0
	}
	common := 0
	for g := range x {
		if _, ok := y[g]; ok {
			common++
		}
	}
	return float64(common) / float64(len(x)+len(y)-common)
}

// Keep one row of the dynamic program. Bound quadratic work per call.
func editDistance(a, b string) (int64, error) {
	x, y := []rune(a), []rune(b)
	for len(x) > 0 && len(y) > 0 && x[0] == y[0] {
		x, y = x[1:], y[1:]
	}
	for len(x) > 0 && len(y) > 0 && x[len(x)-1] == y[len(y)-1] {
		x, y = x[:len(x)-1], y[:len(y)-1]
	}
	if len(x) < len(y) {
		x, y = y, x
	}
	if len(y) == 0 {
		return int64(len(x)), nil
	}
	if len(x) > 16_000_000/len(y) {
		return 0, fmt.Errorf("levenshtein exceeds 16 million comparison cells")
	}
	row := make([]int, len(y)+1)
	for j := range row {
		row[j] = j
	}
	for i, r := range x {
		diag := row[0]
		row[0] = i + 1
		for j, s := range y {
			cost := 0
			if r != s {
				cost = 1
			}
			diag, row[j+1] = row[j+1], min(row[j]+1, row[j+1]+1, diag+cost)
		}
	}
	return int64(row[len(y)]), nil
}

func fuzzyScalar(name, a string, args []any) (any, error) {
	b, ok := args[1].(string)
	if !ok {
		return nil, fmt.Errorf("%s expects two text values", name)
	}
	if name == "levenshtein" {
		return editDistance(a, b)
	}
	if name == "trigram_similarity" {
		return trigramSimilarity(a, b), nil
	}
	threshold := 0.3
	if len(args) == 3 {
		threshold, ok = toFloat(args[2])
		if !ok || threshold < 0 || threshold > 1 || math.IsNaN(threshold) {
			return nil, fmt.Errorf("fuzzy_match threshold must be between 0 and 1")
		}
	}
	return trigramSimilarity(a, b) >= threshold, nil
}
