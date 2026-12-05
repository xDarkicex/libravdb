package libravdb

import (
	"math/rand"
	"strings"
	"testing"
)

func linearSimpleFTSTerm(text, term string) bool {
	start := -1
	for i, r := range text {
		if ftsLexemeRune(r) {
			if start < 0 {
				start = i
			}
			continue
		}
		if start >= 0 && equalSimpleFTSLexeme(text[start:i], term) {
			return true
		}
		start = -1
	}
	return start >= 0 && equalSimpleFTSLexeme(text[start:], term)
}

func TestFastFTSDifferential(t *testing.T) {
	random := rand.New(rand.NewSource(42))
	alphabet := []rune("abcXYZ_ 012-KſςΣ☃İ")
	terms := []string{"a", "b", "xyz", "k", "s", "σ", "i", "", "abc", "0"}
	for n := 0; n < 5000; n++ {
		var text strings.Builder
		for i := random.Intn(256); i > 0; i-- {
			text.WriteRune(alphabet[random.Intn(len(alphabet))])
		}
		for _, term := range terms {
			doc := text.String()
			if got, want := containsSimpleFTSTerm(doc, term), linearSimpleFTSTerm(doc, term); got != want {
				t.Fatalf("text %q term %q: got %v, want %v", doc, term, got, want)
			}
		}
	}
}

func TestFastFTSTokenBoundaries(t *testing.T) {
	for _, prefix := range []string{strings.Repeat(" ", 63), strings.Repeat(" ", 64), strings.Repeat(" ", 65), strings.Repeat("a", 80) + " "} {
		for _, suffix := range []string{"alpha", "ABC", "aK", "Kalpha", "ÄBC", "a\xffb", "needle_end", "needles"} {
			text := prefix + suffix
			for _, term := range []string{"alpha", "ABC", "ak", "kalpha", "äbc", "a", "b", "needle_end", "needle"} {
				if got, want := containsSimpleFTSTerm(text, term), linearSimpleFTSTerm(text, term); got != want {
					t.Fatalf("text %q term %q: got %v, want %v", text, term, got, want)
				}
			}
		}
	}
}
