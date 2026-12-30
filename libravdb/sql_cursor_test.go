package libravdb

import (
	"context"
	"errors"
	"io"
	"reflect"
	"testing"
)

func TestSQLCursorBatches(t *testing.T) {
	db, _ := hybridCorpus(t, 89, 4)
	ctx := t.Context()
	p := QueryParams{"kind": "doc"}
	for _, suffix := range []string{" LIMIT 19 OFFSET 2", " ORDER BY id DESC LIMIT 19 OFFSET 2", " LIMIT 0", " OFFSET 200"} {
		sql := "SELECT id,title FROM articles WHERE kind=$kind" + suffix
		want, err := db.QueryWithParams(ctx, sql, p)
		if err != nil {
			t.Fatal(err)
		}
		cur, err := db.QueryCursor(ctx, sql, p, 5)
		if err != nil {
			t.Fatal(err)
		}
		var got []*SearchResult
		for {
			page, err := cur.Next()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			if page.Total != len(page.Results) || page.Total > 5 || !reflect.DeepEqual(page.Columns, want.Columns) {
				t.Fatalf("page %+v", page)
			}
			got = append(got, page.Results...)
			if len(got) == 5 && suffix == " LIMIT 19 OFFSET 2" && (cur.scan == nil || cur.buffer != nil) {
				t.Fatal("live scan was buffered")
			}
		}
		if len(got) != want.Total || len(got) > 0 && !reflect.DeepEqual(got, want.Results) {
			t.Fatalf("%s got %d want %d", sql, len(got), want.Total)
		}
		if _, err := cur.Next(); err != io.EOF {
			t.Fatal(err)
		}
		_ = cur.Close()
	}
}

func TestSQLCursorLifecycle(t *testing.T) {
	db := bmOpen(t, t.TempDir()+"/cursor.db")
	exec(t, db, "CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT)")
	exec(t, db, "INSERT INTO docs (id,title) VALUES ('a','one'),('b','two'),('c','three')")
	const sql = "SELECT id,title FROM docs"
	for _, q := range []string{"DELETE FROM docs", sql + "; DELETE FROM docs", sql + "; " + sql} {
		if c, err := db.QueryCursor(t.Context(), q, nil, 1); err == nil {
			_ = c.Close()
			t.Fatalf("accepted %s", q)
		}
	}
	for _, n := range []int{0, -1, 65537} {
		if _, err := db.QueryCursor(t.Context(), sql, nil, n); err == nil {
			t.Fatal(n)
		}
	}
	open := func(ctx context.Context) *SQLCursor {
		c, err := db.QueryCursor(ctx, sql, nil, 1)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	c := open(t.Context())
	first, err := c.Next()
	if err != nil || first.Total != 1 || c.scan == nil {
		t.Fatalf("%v %v", first, err)
	}
	exec(t, db, "INSERT INTO docs (id,title) VALUES ('d','four')")
	for range 2 {
		if _, err = c.Next(); err != nil {
			t.Fatal(err)
		}
	}
	if _, err = c.Next(); err != io.EOF {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	c = open(ctx)
	cancel()
	if _, err = c.Next(); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	c = open(t.Context())
	if _, err = c.Next(); err != nil {
		t.Fatal(err)
	}
	c.Cancel()
	if _, err = c.Next(); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	_ = c.Close()
	_ = c.Close()
	c = open(t.Context())
	if err = db.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err = c.Next(); !errors.Is(err, ErrDatabaseClosed) {
		t.Fatal(err)
	}
}

// Pause inside the storage loop, after the pre-fetch cancellation check.
type cursorGate struct {
	context.Context
	checks  int
	entered chan struct{}
}

func (g *cursorGate) Err() error {
	g.checks++
	if g.checks == 3 {
		close(g.entered)
		<-g.Done()
	}
	return g.Context.Err()
}

func TestSQLCursorCancelDuringRead(t *testing.T) {
	db, _ := hybridCorpus(t, 100, 4)
	c, err := db.QueryCursor(t.Context(), "SELECT id FROM articles", nil, 8)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err = c.Next(); err != nil {
		t.Fatal(err)
	}
	g := &cursorGate{Context: c.ctx, entered: make(chan struct{})}
	c.ctx = g
	done := make(chan error, 1)
	go func() { _, err := c.Next(); done <- err }()
	select {
	case <-g.entered:
		c.Cancel()
	case err := <-done:
		t.Fatalf("fetch returned before cancellation: %v", err)
	}
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := c.Next(); err != io.EOF {
		t.Fatal(err)
	}
}
