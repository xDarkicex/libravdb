package libravdb

import "testing"

func TestFuzzySearch(t *testing.T) {
	db := scalarFixture(t)
	q := "SELECT id,TRIGRAM_SIMILARITY(name,$q) AS score FROM symbols WHERE TRIGRAM_SIMILARITY(name,$q)>=$min ORDER BY score DESC,id"
	params := QueryParams{"q": "logn", "min": 0.3}
	check := func(want, index string) {
		r, err := db.QueryWithParams(t.Context(), q, params)
		if got := pageIDs(t, r, err); got != want {
			t.Fatalf("got %s want %s", got, want)
		}
		if p := analyzeSQL(t, db, q, params); p.Index != index {
			t.Fatalf("%+v", p)
		}
	}
	check("b", "")
	exec(t, db, "CREATE INDEX grams ON symbols(TRIGRAM(name))")
	check("b", "grams")
	exec(t, db, "INSERT INTO symbols (id,name) VALUES ('e','LOGN')")
	check("eb", "grams")
	exec(t, db, "UPDATE symbols SET name='xyz' WHERE id='b'")
	check("e", "grams")
	params["min"] = 0.0
	check("eabc", "")
	for pred, want := range map[string]string{"FUZZY_MATCH(name,'logn')": "e", "LEVENSHTEIN(name,'Éte')=1": "c", "TRIGRAM_SIMILARITY(name,'ÉTÉ')=1": "c", "FUZZY_MATCH(name,'a') IS NULL": "d"} {
		r, err := db.Query(t.Context(), "SELECT id FROM symbols WHERE "+pred)
		if got := pageIDs(t, r, err); got != want {
			t.Fatalf("%s got %s", pred, got)
		}
	}
	if _, err := db.Query(t.Context(), "SELECT FUZZY_MATCH(name,'a',2) FROM symbols"); err == nil {
		t.Fatal("accepted threshold")
	}
}

func TestFuzzyScores(t *testing.T) {
	if sqlValueEqual(0.30000001, 0.3) || sqlValueEqual(float64(1<<53), int64(1<<53+1)) || !sqlValueEqual(int64(1), 1.0) {
		t.Fatal("score equality lost precision")
	}
	if trigramSimilarity("logn", "Login") != 3.0/8 || trigramSimilarity("", "") != 0 {
		t.Fatal("unexpected score")
	}
	for pair, want := range map[[2]string]int64{{"kitten", "sitting"}: 3, {"猫", "犬"}: 1, {"abcd", ""}: 4, {"ab", "ba"}: 2} {
		if got, err := editDistance(pair[0], pair[1]); err != nil || got != want {
			t.Fatalf("%v %d %v", pair, got, err)
		}
	}
}
