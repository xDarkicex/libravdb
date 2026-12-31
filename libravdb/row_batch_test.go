package libravdb

import (
	"context"
	"fmt"
	"os"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

func TestUpsertRowsJSONMatchesSQL(t *testing.T) {
	s := edgeSession(t)
	ctx := context.Background()
	for _, table := range []string{"via_sql", "via_batch"} {
		edgeSQL(t, s, "CREATE GRAPH TABLE "+table+" (id TEXT PRIMARY KEY, title TEXT NOT NULL, keep TEXT, data JSONB)")
		edgeSQL(t, s, "INSERT INTO "+table+" (id,title,keep) VALUES ('x','old','retained')")
	}
	data := []byte(`[{"id":"x","title":"first","data":null},{"id":"y","title":"","data":[1,true,null]},{"data":{"nested":[1,"a\\b"]},"title":"last","id":"x"}]`)
	if s.UpsertRowsJSON("via_batch", data) == nil {
		t.Fatal("accepted batch outside epoch")
	}
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	if err := s.UpsertRowsJSON("via_batch", data); err != nil {
		t.Fatal(err)
	}
	if _, err := s.QueryWithParams(`INSERT INTO via_sql (id,title,data) VALUES ('x','first',NULL),('y','','[1,true,null]'),('x','last',$obj) ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, data = EXCLUDED.data`, QueryParams{"obj": `{"nested":[1,"a\\b"]}`}); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	a, _ := s.db.GetCollection("via_sql")
	b, _ := s.db.GetCollection("via_batch")
	for _, id := range []string{"x", "y"} {
		expected, err := a.Get(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		actual, err := b.Get(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(expected.Metadata, actual.Metadata) || actual.Version != expected.Version {
			t.Fatalf("%s got %#v want %#v", id, actual, expected)
		}
	}
	for _, bad := range []string{`[{"id":"x","title":"ok"},{"id":"y","title":null}]`, `[{"id":"x","title":"a","title":"b"}]`, `[{"id":"x","unknown":"a"}]`, `[{"id":"x","title":"a"},{"id":"y"}]`, `[{"id":"x","title":"a"},`} {
		edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
		if err := s.UpsertRowsJSON("via_batch", []byte(bad)); err == nil {
			t.Fatalf("accepted %s", bad)
		}
		edgeSQL(t, s, "ROLLBACK")
		x, err := b.Get(ctx, "x")
		if err != nil || x.Metadata["title"] != "last" || x.Metadata["keep"] != "retained" {
			t.Fatalf("rollback: %#v %v", x, err)
		}
	}
}

func TestUpsertRowsJSONLargeDocument(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE objects (id TEXT PRIMARY KEY, data JSONB)")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	input := fmt.Sprintf(`[{"id":"x","data":[%s1]}]`, strings.Repeat("0,", 5000))
	if err := s.UpsertRowsJSON("objects", []byte(input)); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	c, _ := s.db.GetCollection("objects")
	r, err := c.Get(context.Background(), "x")
	if err != nil || len(r.Metadata["data"].([]interface{})) != 5001 {
		t.Fatal("large array lost", err)
	}
}

// Copy the live file after the update to exercise recovery without a clean
// shutdown checkpoint replacing the committed WAL image.
func TestUpsertRowsJSONWALIdentity(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/live.db"
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	edgeSQL(t, s, "CREATE GRAPH TABLE nodes (id TEXT PRIMARY KEY, title TEXT)")
	edgeSQL(t, s, "CREATE EDGE TYPE LINKED")
	for i := 0; i < 2; i++ {
		edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
		input := fmt.Sprintf(`[{"id":"a","title":"first"},{"id":"b","title":"v%d"}]`, i)
		if err := s.UpsertRowsJSON("nodes", []byte(input)); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			if err := s.AddOutgoingEdges("nodes", "a", "LINKED", "nodes", []string{"b"}); err != nil {
				t.Fatal(err)
			}
		}
		edgeSQL(t, s, "COMMIT")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".copy", data, 0600); err != nil {
		t.Fatal(err)
	}
	recovered, err := Open(WithStoragePath(path+".copy"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer recovered.Close()
	result, err := recovered.Query(ctx, "MATCH (a:nodes)-[:LINKED]->(b:nodes) RETURN b.title AS title")
	if err != nil || len(result.Results) != 1 || result.Results[0].Metadata["title"] != "v1" {
		t.Fatalf("recovered edge: %#v %v", result, err)
	}
}

func TestUpsertRowsJSONBorrowedBuffer(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE borrowed (id TEXT PRIMARY KEY, title TEXT, data JSONB)")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	data := []byte(`[{"id":"first","title":"a\nb","data":{"nested":["saved",null]}}]`)
	if err := s.UpsertRowsJSON("borrowed", data); err != nil {
		t.Fatal(err)
	}
	clear(data)
	if err := s.UpsertRowsJSON("borrowed", []byte(`[{"id":"second","title":"clean","data":{"new":[]}}]`)); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	c, err := s.db.GetCollection("borrowed")
	if err != nil {
		t.Fatal(err)
	}
	row, err := c.Get(context.Background(), "first")
	if err != nil || row.Metadata["title"] != "a\nb" || row.Metadata["data"].(map[string]any)["nested"].([]any)[0] != "saved" {
		t.Fatalf("%#v %v", row, err)
	}
}

func TestSQLJSONOwnedProjection(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE TABLE isolated (id TEXT PRIMARY KEY, payload JSONB, unused JSONB)")
	edgeSQL(t, s, `INSERT INTO isolated (id,payload,unused) VALUES ('x','{"items":["original"]}','{"other":1}')`)
	c, err := s.db.GetCollection("isolated")
	if err != nil {
		t.Fatal(err)
	}
	rows, owned, err := c.liveVirtualRecords(context.Background(), map[string]struct{}{"payload": {}})
	if err != nil || !owned || len(rows) != 1 || len(rows[0].Metadata) != 1 {
		t.Fatalf("projection: %#v %v %v", rows, owned, err)
	}
	items := rows[0].Metadata["payload"].(map[string]any)["items"].([]any)
	items[0] = "caller"
	check := func() any {
		result := edgeSQL(t, s, `SELECT payload FROM isolated WHERE payload ? 'items'`)
		return result.Results[0].Metadata["payload"].(map[string]any)["items"].([]any)[0]
	}
	if check() != "original" {
		t.Fatal("mutation escaped into storage")
	}
	edgeSQL(t, s, `UPDATE isolated SET payload = '{"items":["changed"]}' WHERE id='x'`)
	if check() != "changed" || items[0] != "caller" {
		t.Fatal("retained projection changed")
	}
}

func TestUpsertRowsJSONPartialReplayAcrossBlocks(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE items (id TEXT PRIMARY KEY, title TEXT, keep TEXT)")
	const count = 4100
	for pass := range 2 {
		rows := make([]string, count)
		for i := range rows {
			if pass == 0 {
				rows[i] = fmt.Sprintf(`{"id":"r%d","title":"old","keep":"k%d"}`, i, i)
			} else {
				rows[i] = fmt.Sprintf(`{"id":"r%d","title":"new%d"}`, i, i)
			}
		}
		edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
		if err := s.UpsertRowsJSON("items", []byte("["+strings.Join(rows, ",")+"]")); err != nil {
			t.Fatal(err)
		}
		edgeSQL(t, s, "COMMIT")
	}
	col, err := s.db.GetCollection("items")
	if err != nil {
		t.Fatal(err)
	}
	for i := range count {
		row, err := col.Get(context.Background(), fmt.Sprintf("r%d", i))
		if err != nil {
			t.Fatal(err)
		}
		if row.Version != 2 || row.Metadata["keep"] != fmt.Sprintf("k%d", i) || row.Metadata["title"] != fmt.Sprintf("new%d", i) {
			t.Fatalf("bad replay at %d: %#v", i, row)
		}
	}

	ops := make([]txMutation, 1024)
	for i := range ops {
		ops[i] = txMutation{collection: "items", id: fmt.Sprintf("r%d", i), kind: txMutationUpdate, metadata: map[string]any{"title": "pending"}, expectedVersion: 2, hasExpectedVersion: true}
	}
	flat := bulkMetadataUpdates(col, "items", ops)
	if flat == nil {
		t.Fatal("unique update batch missed bulk path")
		return
	}
	state := txCommitState{collections: map[string]*txCollectionState{"items": {collection: col, flat: flat}}}
	if err := state.validateCAS(); err != nil {
		t.Fatal(err)
	}
	flat.entries[400].expectedVersion = 1
	if state.validateCAS() == nil {
		t.Fatal("bulk update accepted stale version")
	}
	ops[400].id = ops[401].id
	if bulkMetadataUpdates(col, "items", ops) != nil {
		t.Fatal("duplicate ID lost mutation order")
	}
}

func TestUpsertRowsJSONPacked(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/packed.db"
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	edgeSQL(t, s, "CREATE GRAPH TABLE nodes (id TEXT PRIMARY KEY, title TEXT NOT NULL, val INTEGER)")
	edgeSQL(t, s, "CREATE EDGE TYPE LINKED")
	var b strings.Builder
	b.WriteByte('[')
	for i := range 1024 {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, `{"id":"a%d","val":%d,"title":"hello\n%d"}`, i, i, i)
	}
	b.WriteByte(']')
	for attempt := range 2 {
		edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
		buf := []byte(b.String())
		if err := s.UpsertRowsJSON("nodes", buf); err != nil {
			t.Fatal(err)
		}
		clear(buf)
		tx := s.epoch.record.(*transaction)
		if len(tx.ops) != 1024 || tx.ops[0].packed == nil || tx.ops[0].metadata != nil {
			t.Fatal("expected packed batch")
		}
		runtime.GC()
		rows, err := s.epoch.ListRecords(ctx, "nodes")
		if err != nil || len(rows) != 1024 || rows[0].Metadata["title"] != "hello\n0" {
			t.Fatalf("overlay %d %v", len(rows), err)
		}
		rows[0].Metadata["title"] = "bad"
		if attempt == 0 {
			edgeSQL(t, s, "ROLLBACK")
			continue
		}
		if err := s.AddOutgoingEdges("nodes", "a0", "LINKED", "nodes", []string{"a999"}); err != nil {
			t.Fatal(err)
		}
		edgeSQL(t, s, "COMMIT")
	}
	runtime.GC()
	check := func(db *Database) {
		t.Helper()
		c, err := db.GetCollection("nodes")
		if err != nil {
			t.Fatal(err)
		}
		for _, i := range []int{0, 77, 999, 1023} {
			row, err := c.Get(ctx, fmt.Sprint("a", i))
			if err != nil || row.Metadata["title"] != fmt.Sprint("hello\n", i) || row.Metadata["val"] != fmt.Sprint(i) {
				t.Fatalf("row %d %#v %v", i, row, err)
			}
		}
	}
	check(db)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path+".copy", data, 0600); err != nil {
		t.Fatal(err)
	}
	recovered, err := Open(WithStoragePath(path+".copy"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer recovered.Close()
	check(recovered)
	result, err := recovered.Query(ctx, "MATCH (a:nodes)-[:LINKED]->(b:nodes) RETURN b.title AS title")
	if err != nil || len(result.Results) != 1 || result.Results[0].Metadata["title"] != "hello\n999" {
		t.Fatalf("edge %#v %v", result, err)
	}
}

func TestUpsertRowsJSONScratchReuse(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE batches (id TEXT PRIMARY KEY, title TEXT NOT NULL)")
	c, err := s.db.GetCollection("batches")
	if err != nil {
		t.Fatal(err)
	}
	for j, n := range []int{2049, 1024, 1025, 4096, 1024} {
		var b strings.Builder
		b.WriteByte('[')
		for i := range n {
			if i > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, `{"id":"k%d-%d","title":"record%d"}`, j, n-i, i)
		}
		b.WriteByte(']')
		edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
		data := []byte(b.String())
		if err = s.UpsertRowsJSON("batches", data); err != nil {
			t.Fatal(err)
		}
		clear(data)
		if j == 2 {
			edgeSQL(t, s, "ROLLBACK")
			continue
		}
		edgeSQL(t, s, "COMMIT")
		if len(s.batchScratch.nodes) != 0 || len(s.batchScratch.seen) != 0 || cap(s.batchScratch.mutations) < n {
			t.Fatal("bad recycled buffers")
		}
		for _, op := range s.batchScratch.mutations[:n] {
			if op.id != "" || op.packed != nil {
				t.Fatal("retained row")
			}
		}
	}
	runtime.GC()
	for j, n := range []int{2049, 1024, 1025, 4096, 1024} {
		for _, i := range []int{0, 1, n / 2, n - 1} {
			row, err := c.Get(t.Context(), fmt.Sprintf("k%d-%d", j, n-i))
			if j == 2 {
				if err == nil {
					t.Fatal("rollback visible")
				}
				continue
			}
			if err != nil || row.Metadata["title"] != fmt.Sprintf("record%d", i) {
				t.Fatalf("batch %d row %d: %#v %v", j, i, row, err)
			}
		}
	}
}

func TestUpsertRowsJSONIndexedRun(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE docs_run (id TEXT PRIMARY KEY, title TEXT NOT NULL)")
	edgeSQL(t, s, "CREATE INDEX docs_run_title ON docs_run (title)")
	edgeSQL(t, s, "INSERT INTO docs_run (id,title) VALUES ('seed','one')")
	var b strings.Builder
	b.WriteByte('[')
	for i := range 1024 {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, `{"title":"row%d","id":"doc%d"}`, i, i)
	}
	b.WriteByte(']')
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	if err := s.UpsertRowsJSON("docs_run", []byte(b.String())); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	check := func(title string, want int) {
		t.Helper()
		rows, err := s.QueryWithParams("SELECT id FROM docs_run WHERE title=$title", QueryParams{"title": title})
		if err != nil || len(rows.Results) != want {
			t.Fatalf("title %q: %#v %v", title, rows, err)
		}
	}
	check("one", 1)
	check("row91", 1)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	edgeSQL(t, s, "UPDATE docs_run SET title='one' WHERE id='doc91'")
	edgeSQL(t, s, "DELETE FROM docs_run WHERE id='doc51'")
	edgeSQL(t, s, "COMMIT")
	check("row91", 0)
	check("row51", 0)
	check("one", 2)
	check("row1000", 1)
}
