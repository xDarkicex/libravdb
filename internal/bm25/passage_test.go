package bm25

import (
	"testing"
	"unicode/utf8"
)

func TestPassage(t *testing.T) {
	for _, tc := range []struct {
		text, q string
		width   int
		want    string
	}{
		{"red RED fox red", "\"red fox\"", 0, "red [RED] [fox] red"},
		{"red ten fox red", "red NEAR/1 fox", 0, "[red] ten [fox] [red]"},
		{"red ten fox red", "\"red fox\"~1", 0, "[red] ten [fox] red"},
		{"a a a", "\"a a\"", 0, "[a] [a] [a]"},
		{"a b c", "(a AND NOT b) OR c", 0, "a b [c]"},
		{"a b c", "a AND missing", 0, "a b c"},
		{"a b c", "NOT NOT a", 0, "[a] b c"},
		{"auth_token HTTPAuthHandler", "auth* OR http", 0, "[auth_token] [HTTPAuthHandler]"},
		{"HTTPAuthHandler", "\"http auth\"", 0, "HTTPAuthHandler"},
		{"😀é文 café", "CAFÉ", 4, "…[café]"},
		{"a 0123456789 b a end", "a OR b", 3, "…[b] [a]…"},
		{"hello 😀", "absent", 3, "hel…"},
		{"x elephant", "elephant", 3, "…[ele]…"},
		{"", "word", 2, ""},
	} {
		m, err := CompileMatcher(tc.q)
		if err != nil {
			t.Fatal(err)
		}
		text := []rune(tc.text)
		got := Render(text, m.Find(text, true, nil), tc.width, "[", "]")
		if !utf8.ValidString(got) || got != tc.want {
			t.Errorf("%q / %q: got %q want %q", tc.text, tc.q, got, tc.want)
		}
	}
}

func TestPassageTokenizer(t *testing.T) {
	m, err := CompileMatcher("auth")
	if err != nil {
		t.Fatal(err)
	}
	if got := m.Find([]rune("HTTPAuthHandler"), false, nil); len(got) != 0 {
		t.Fatal(got)
	}
}
