package libravdb

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
)

const bmSchema = "CREATE GRAPH TABLE nodes (id TEXT PRIMARY KEY, name TEXT, qualified_name TEXT, docstring TEXT, signature TEXT, kind TEXT, language TEXT)"
const bmCreate = "CREATE INDEX symbols ON nodes USING BM25 (name, qualified_name, docstring, signature) WITH (tokenizer = 'identifier', weights = '[20,5,1,2]')"
const bmSearch = "SELECT id, name, bm25('symbols', $q) AS score FROM nodes"
const bmOrder = " ORDER BY score DESC"
const bmRows = `INSERT INTO nodes (id,name,qualified_name,docstring,signature,kind,language) VALUES
('a','HTTPAuthService',NULL,NULL,NULL,'class','go'),
('b','Other',NULL,'Auth',NULL,'func','go'),
('c','user_login',NULL,NULL,NULL,'func','ts'),
('d',NULL,'auth',NULL,NULL,'func','go'),
('e',NULL,NULL,NULL,'Auth','func','go')`

func bmOpen(t testing.TB, path string) *Database {
	t.Helper()
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	})
	return db
}
func bmQuery(t testing.TB, db *Database, sql, q string) *SearchResults {
	t.Helper()
	r, err := db.QueryWithParams(context.Background(), sql, QueryParams{"q": q})
	if err != nil {
		t.Fatalf("%s: %v", sql, err)
	}
	return r
}
func bmCheck(t testing.TB, r *SearchResults, ids ...string) {
	t.Helper()
	var got []string
	for _, row := range r.Results {
		got = append(got, row.ID)
		if row.Score <= 0 || row.Metadata["score"] == nil {
			t.Fatalf("bad rank %+v", row)
		}
	}
	if !slices.Equal(got, ids) || r.Total != len(ids) {
		t.Fatalf("got %v total %d, want %v", got, r.Total, ids)
	}
}

func TestBM25Ranking(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/text.db")
	for _, sql := range []string{bmSchema, bmRows, bmCreate} {
		exec(t, db, sql)
	}
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "auth"), "a", "d", "e", "b")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "httpauthservice"), "a")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "LOGIN"), "c")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, `"aut"* OR "log"*`), "c", "a", "d", "e", "b")
	bmCheck(t, bmQuery(t, db, bmSearch+" WHERE kind IN ('func') AND language IN ('go')"+bmOrder+" LIMIT 2 OFFSET 1", "aut:* | log:*"), "e", "b")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder+" LIMIT 0", "auth"))
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, ""))
}
func TestBM25Persistence(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/text.db"
	db := bmOpen(t, path)
	for _, sql := range []string{bmSchema, bmCreate, bmRows} {
		exec(t, db, sql)
	}
	search := func(d *Database, q string) *SearchResults { return bmQuery(t, d, bmSearch+bmOrder, q) }
	original := search(db, "auth")
	bmCheck(t, original, "a", "d", "e", "b")
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	bmCheck(t, search(db, "auth"), "a", "d", "e", "b")
	exec(t, db, "UPDATE nodes SET name='RefreshToken' WHERE id='a'")
	exec(t, db, "DELETE FROM nodes WHERE id='d'")
	bmCheck(t, search(db, "auth"), "e", "b")
	bmCheck(t, search(db, "token"), "a")
	snapshot := bmQuery(t, db, bmSearch+fmt.Sprintf(" AS OF LSN %d", lsn)+bmOrder, "auth")
	bmCheck(t, snapshot, "a", "d", "e", "b")
	for i, row := range original.Results {
		if row.Score != snapshot.Results[i].Score {
			t.Fatal("future corpus leaked")
		}
	}
	peer := bmOpen(t, path)
	bmCheck(t, search(peer, "auth"), "e", "b")
	exec(t, db, "INSERT INTO nodes (id,name) VALUES ('z','Auth')")
	bmCheck(t, search(peer, "auth"), "z", "e", "b")
	if err := peer.Close(); err != nil {
		t.Fatal(err)
	}
	if err := db.Vacuum(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	bmCheck(t, search(db, "auth"), "z", "e", "b")
	exec(t, db, "DROP INDEX symbols")
	if _, err := db.QueryWithParams(ctx, bmSearch, QueryParams{"q": "auth"}); err == nil {
		t.Fatal("used dropped index")
	}
	exec(t, db, bmCreate)
	bmCheck(t, search(db, "auth"), "z", "e", "b")
}

func TestBM25EpochAndDDL(t *testing.T) {
	ctx := context.Background()
	db := bmOpen(t, t.TempDir()+"/bm.db")
	for _, q := range []string{bmSchema, bmRows, "CREATE INDEX plain ON nodes USING BM25 (name)", bmCreate,
		"CREATE INDEX IF NOT EXISTS symbols ON nodes USING BM25 (name,qualified_name,docstring,signature) WITH (weights='[20,5,1,2]',tokenizer='identifier')",
		"CREATE INDEX IF NOT EXISTS symbols ON nodes USING BM25 (name)", "CREATE INDEX exact_name ON nodes (name)", "DROP INDEX exact_name"} {
		exec(t, db, q)
	}
	bmCheck(t, bmQuery(t, db, "SELECT *,bm25('plain','auth') AS score FROM nodes", ""))
	star := bmQuery(t, db, "SELECT *,bm25('plain','http*') AS score FROM nodes", "")
	bmCheck(t, star, "a")
	if star.Results[0].Metadata["name"] != "HTTPAuthService" {
		t.Fatal(star.Results[0].Metadata)
	}
	for _, bad := range []string{
		"CREATE INDEX bad ON nodes USING BM25 (name) WITH (weights='[-1]')",
		"CREATE INDEX bad ON nodes USING BM25 (name) WITH (weights='[0]')",
		"CREATE INDEX bad ON nodes USING BM25 (name) WITH (weights='[1,2]')",
		"CREATE INDEX bad ON nodes USING BM25 (name) WITH (tokenizer='bad')",
		"CREATE INDEX bad ON nodes USING BM25 (name,name)",
		"CREATE INDEX bad ON nodes USING BM25 (missing)",
		"CREATE INDEX symbols ON nodes USING BM25 (name)",
		"ALTER TABLE nodes DROP COLUMN name",
		"SELECT bm25('symbols',$missing) FROM nodes",
		"SELECT bm25('unknown','foo') FROM nodes",
	} {
		if _, err := db.Query(ctx, bad); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for _, finish := range []string{"ROLLBACK", "COMMIT"} {
		if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			t.Fatal(err)
		}
		if err := s.UpsertRowsJSON("nodes", []byte(`[{"id":"a","name":"NewClass"},{"id":"n","name":"AuthToken"}]`)); err != nil {
			t.Fatal(err)
		}
		if err := s.Exec("DELETE FROM nodes WHERE id='b'"); err != nil {
			t.Fatal(err)
		}
		r, err := s.QueryWithParams(bmSearch+bmOrder, QueryParams{"q": "auth"})
		if err != nil {
			t.Fatal(err)
		}
		bmCheck(t, r, "n", "d", "e")
		bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "auth"), "a", "d", "e", "b")
		if err := s.Exec(finish); err != nil {
			t.Fatal(err)
		}
	}
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "auth"), "n", "d", "e")
	exec(t, db, "DROP INDEX plain")
	bmCheck(t, bmQuery(t, db, bmSearch+bmOrder, "token"), "n")
}

func TestBM25TableReopen(t *testing.T) {
	path := t.TempDir() + "/docs.db"
	db := bmOpen(t, path)
	for _, q := range []string{"CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT, body TEXT, n INT)", "INSERT INTO docs (id,title,body) VALUES ('a','other','AuthKey'),('b','AuthKey','other')", "CREATE INDEX titles ON docs USING BM25 (title,body) WITH (weights='[3,1]',tokenizer='identifier')"} {
		exec(t, db, q)
	}
	for _, q := range []string{"CREATE INDEX invalid ON docs USING BM25 (n)", "CREATE INDEX invalid ON docs USING BM25 (title,body) WITH (weights='[null,1]')"} {
		if _, err := db.Query(t.Context(), q); err == nil {
			t.Fatal(q)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	bmCheck(t, bmQuery(t, db, "SELECT id,bm25('titles',$q) AS score FROM docs", "auth"), "b", "a")
	bmCheck(t, bmQuery(t, db, "SELECT id,bm25('titles',$q) AS score FROM docs ORDER BY score ASC", "key"), "a", "b")
}

func TestBM25VectorFusion(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/rrf.db")
	for _, q := range []string{
		"CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT, embedding VECTOR(2))",
		"CREATE INDEX titles ON docs USING BM25 (title)",
		"INSERT INTO docs (id,title,embedding) VALUES ('a','other','[1,0]'),('b','needle','[0,1]')",
	} {
		exec(t, db, q)
	}
	r, err := db.QueryWithParams(context.Background(), "SELECT id,RRF(VECTOR_DISTANCE(embedding,$v),BM25('titles',$q)) AS rank FROM docs ORDER BY rank DESC", QueryParams{"v": []float32{1, 0}, "q": "needle"})
	if err != nil || r.Total != 2 || r.Results[0].ID != "b" {
		t.Fatalf("fusion %+v %v", r, err)
	}
}

func TestBM25ConcurrentPrefix(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/concurrent.db")
	for _, q := range []string{bmSchema, bmCreate, bmRows} {
		exec(t, db, q)
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 30 {
				r, err := db.QueryWithParams(context.Background(), bmSearch+bmOrder, QueryParams{"q": "auth*"})
				if err != nil || r.Total < 4 || r.Total > 5 {
					t.Errorf("bad concurrent read %+v %v", r, err)
					return
				}
			}
		})
	}
	for range 5 {
		exec(t, db, "INSERT INTO nodes (id,name) VALUES ('live','AuthHandler')")
		exec(t, db, "DELETE FROM nodes WHERE id='live'")
	}
	wg.Wait()
}

func TestBM25InvalidCollectionOptions(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/opts.db")
	_, err := db.CreateCollection(t.Context(), "docs", func(cfg *CollectionConfig) error {
		cfg.SQLIndexes = []SQLIndexDefinition{{Name: "invalid", Columns: []string{"title"}, BM25: &BM25Options{Tokenizer: "simple"}}}
		return nil
	})
	if err == nil {
		t.Fatal("accepted a missing weight")
	}
}
