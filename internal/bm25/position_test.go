package bm25

import (
	"context"
	"errors"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func TestBM25Positions(t *testing.T) {
	x := New([]string{"title", "body", "ignored"}, Options{"identifier", []float64{4, 1, 0}})
	for i, pair := range [][2]string{
		{"red fox", ""}, {"", "red fox"}, {"red", "fox"}, {"red quick fox", ""}, {"fox red", ""}, {"red one two fox", ""}, {"red red red", ""}, {"Été AND hiver", ""}, {"HTTPAuth token", ""}, {"red quick fox jumps high", ""},
	} {
		x.Add(uint32(i), "", map[string]any{"title": pair[0], "body": pair[1], "ignored": "red fox"})
	}
	for q, want := range map[string][]uint32{
		`"red fox"`: {0, 1}, `"red fox"~1`: {0, 1, 3, 9}, `"red fox"~2`: {0, 1, 3, 5, 9},
		`red NEAR/0 fox`: {0, 1, 4}, `fox near/1 red`: {0, 1, 3, 4, 9},
		`"red fox high"~1`: nil, `"red fox high"~2`: {9},
		`"red red red"`: {6}, `red NEAR/1 red`: {6},
		`"été AND hiver"`: {7}, `"auth token"`: {8}, `"http auth"`: nil,
		`("red fox" OR "auth token") NOT http*`: {0, 1},
		`red AND NOT "red fox"~4294967295`:      {2, 4, 6},
		`"no such word"`:                        nil,
	} {
		got, err := x.Scores(t.Context(), q)
		if err != nil || !slices.Equal(slices.Sorted(maps.Keys(got)), want) {
			t.Errorf("%s: got %v %v want %v", q, got, err, want)
		}
	}
	scores, _ := x.Scores(t.Context(), `"red fox"`)
	if scores[0] <= scores[1] {
		t.Fatal("field weights lost", scores)
	}
	tf, err := x.positional(t.Context(), term{text: "red red"}, nil)
	if err != nil || tf[6].tf != 8 {
		t.Fatal("overlapping starts", tf, err)
	}
	for _, q := range []string{`"red`, `""`, `"red fox"~`, `"red fox"~-1`, `"red fox"~4294967296`, `red NEAR/2`, `red NEAR/2 AND`, `NEAR/3 fox`, `red NEAR/a fox`, `red* NEAR/1 fox`, `"` + strings.Repeat("red ", 65) + `"`} {
		if _, err := x.Scores(t.Context(), q); err == nil {
			t.Errorf("accepted %q", q)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := x.Scores(ctx, `"red fox"`); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	var enc util.BinaryEncoder
	x.Encode(&enc)
	y := Decode(&util.BinaryDecoder{Data: enc.Buf}, x.columns, x.options, 10, func(ord uint32) bool { return ord < 10 })
	if y == nil {
		t.Fatal("decode")
	}
	again, err := y.Scores(t.Context(), `"red fox"`)
	if err != nil || !maps.Equal(scores, again) {
		t.Fatal(again, err)
	}
	if Decode(&util.BinaryDecoder{Data: enc.Buf[8:]}, x.columns, x.options, 10, func(uint32) bool { return true }) != nil {
		t.Fatal("accepted unversioned payload")
	}
}

// Compare the index to an exhaustive scan of all short binary texts. A
// qualifying start counts once even when several endings are possible.
func TestBM25PositionDifferential(t *testing.T) {
	x := New([]string{"body"}, Options{"simple", []float64{1}})
	var docs []string
	for n := 1; n <= 7; n++ {
		for bits := 0; bits < 1<<n; bits++ {
			b := make([]byte, n)
			for i := range b {
				b[i] = 'a' + byte((bits>>i)&1)
			}
			x.Add(uint32(len(docs)), "", map[string]any{"body": strings.Join(strings.Split(string(b), ""), " ")})
			docs = append(docs, string(b))
		}
	}
	for gap := range uint32(4) {
		for _, probe := range []term{{text: "a b a", gap: gap}, {text: "a b", gap: gap, unordered: true}, {text: "a a", gap: gap, unordered: true}} {
			got, err := x.positional(t.Context(), probe, nil)
			if err != nil {
				t.Fatal(err)
			}
			for i, s := range docs {
				want := 0
				for j := range len(s) {
					for k := j + 1; k < len(s); k++ {
						if probe.unordered {
							if k-j-1 <= int(gap) && ((s[j] == probe.text[0] && s[k] == probe.text[2]) || (s[k] == probe.text[0] && s[j] == probe.text[2])) {
								want++
								break
							}
						} else if s[j] == 'a' && s[k] == 'a' && k-j-2 <= int(gap) && strings.Contains(s[j+1:k], "b") {
							want++
							break
						}
					}
				}
				if got[uint32(i)].tf != float64(want) {
					t.Fatalf("%s %+v got %v want %d", s, probe, got[uint32(i)], want)
				}
			}
		}
	}
}
