package libravdb

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func FuzzCypherListSlices(f *testing.F) {
	if _, ok := any(&parser.QueryDoc{}).(cypherExpressionSource); !ok {
		f.Skip("requires the lexer with native Cypher collection expressions")
	}
	db := seedMultiPathMatch(f, 1000)
	f.Add([]byte{1, 2, 3, 4}, int8(-3), int8(4))
	f.Add([]byte{}, int8(0), int8(-1))
	f.Add([]byte{0, 255, 128, 3}, int8(-4), int8(-1))
	f.Fuzz(func(t *testing.T, input []byte, start, end int8) {
		if len(input) > 24 {
			input = input[:24]
		}
		literals := make([]string, len(input))
		for i, value := range input {
			literals[i] = strconv.Itoa(int(value))
		}
		query := fmt.Sprintf("UNWIND [x IN [%s][%d..%d] WHERE x %% 2 = 0 | x + 1] AS x RETURN x ORDER BY x", strings.Join(literals, ","), start, end)
		result, err := db.Query(context.Background(), query)
		if err != nil {
			t.Fatal(err)
		}
		clamp := func(index int) int {
			if index < 0 {
				index += len(input)
			}
			return max(0, min(index, len(input)))
		}
		lo, hi := clamp(int(start)), clamp(int(end))
		want := make([]int64, 0, len(input))
		for i := lo; i < hi; i++ {
			if input[i]%2 == 0 {
				want = append(want, int64(input[i])+1)
			}
		}
		slices.Sort(want)
		got := make([]int64, 0, len(result.Results))
		for _, row := range result.Results {
			value, ok := row.Metadata["x"].(int64)
			if !ok {
				t.Fatalf("unexpected result: %#v", row.Metadata)
			}
			got = append(got, value)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}
	})
}
