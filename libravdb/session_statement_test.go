package libravdb

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

const sessionInsert = "INSERT INTO docs (id,name) VALUES ($id,$name)"

func statementSession(t testing.TB) (*Database, *SQLSession) {
	t.Helper()
	db := bmOpen(t, t.TempDir()+"/epoch.db")
	s, err := db.NewSQLSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	if err = s.Exec("CREATE TABLE docs (id TEXT PRIMARY KEY, name TEXT)"); err != nil {
		t.Fatal(err)
	}
	return db, s
}

func epochPrepare(t testing.TB, s *SQLSession, sql string) *SessionStatement {
	t.Helper()
	h, err := s.Prepare(sql)
	if err != nil {
		t.Fatalf("%s: %v", sql, err)
	}
	return h
}

func TestSessionStatement(t *testing.T) {
	db, s := statementSession(t)
	if _, err := s.Prepare(sessionInsert); !errors.Is(err, ErrNoActiveEpoch) {
		t.Fatal(err)
	}
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	for _, sql := range []string{"", "SELECT * FROM (", "COMMIT", "ROLLBACK", "SAVEPOINT a", "DROP TABLE docs", "SELECT id FROM docs; DELETE FROM docs", "PREPARE other AS SELECT id FROM docs"} {
		if h, err := s.Prepare(sql); err == nil {
			t.Fatalf("accepted %q: %v", sql, h)
		}
	}
	put := epochPrepare(t, s, sessionInsert)
	read := epochPrepare(t, s, "SELECT name FROM docs WHERE id=$1")
	if _, err := put.Execute(QueryParams{"id": "a", "name": "one"}); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "SAVEPOINT keep")
	if _, err := put.Execute(QueryParams{"id": "b", "name": "two"}); err != nil {
		t.Fatal(err)
	}
	check := func(id, name string) {
		t.Helper()
		r, err := read.Execute(QueryParams{"1": id})
		if err != nil || name == "" && r.Total != 0 || name != "" && (r.Total != 1 || r.Results[0].Metadata["name"] != name) {
			t.Fatalf("%s: %+v %v", id, r, err)
		}
	}
	db.ResetSQLStats()
	check("a", "one")
	check("b", "two")
	if db.SQLStats().PlanCacheHits != 1 {
		t.Fatal(db.SQLStats())
	}
	if _, err := read.Execute(nil); err == nil {
		t.Fatal("missing binding reused")
	}
	check("b", "two")
	if r, err := db.Query(t.Context(), "SELECT id FROM docs"); err != nil || r.Total != 0 {
		t.Fatal("staged data leaked", r, err)
	}
	edgeSQL(t, s, "ROLLBACK TO SAVEPOINT keep")
	check("b", "")
	check("a", "one")
	update := epochPrepare(t, s, "UPDATE docs SET name=$name WHERE id=$id")
	if _, err := update.Execute(QueryParams{"id": "a", "name": "new"}); err != nil {
		t.Fatal(err)
	}
	check("a", "new")
	edgeSQL(t, s, "COMMIT")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	for _, h := range []*SessionStatement{put, read, update} {
		if !h.Closed() {
			t.Fatal("handle survived commit")
		}
		if _, err := h.Execute(nil); !errors.Is(err, ErrStatementExpired) {
			t.Fatal(err)
		}
		_ = h.Close()
	}
	del := epochPrepare(t, s, "DELETE FROM docs WHERE id=$id")
	if _, err := del.Execute(QueryParams{"id": "a"}); err != nil {
		t.Fatal(err)
	}
	if r := edgeSQL(t, s, "SELECT id FROM docs"); r.Total != 0 {
		t.Fatal(r)
	}
	edgeSQL(t, s, "ROLLBACK")
	if !del.Closed() {
		t.Fatal("handle survived rollback")
	}
	if r := edgeSQL(t, s, "SELECT name FROM docs"); r.Total != 1 || r.Results[0].Metadata["name"] != "new" {
		t.Fatal(r)
	}
}

func TestSessionStatementClose(t *testing.T) {
	_, s := statementSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	h := epochPrepare(t, s, sessionInsert)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := h.ExecuteContext(ctx, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := h.Execute(QueryParams{"id": "a"}); err == nil {
		t.Fatal("missing INSERT value accepted")
	}
	s.config.StatementTimeout = time.Second
	expired, stop := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
	defer stop()
	if _, err := h.ExecuteContext(expired, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	s.config.StatementTimeout = 0
	_ = h.Close()
	_ = h.Close()
	if _, err := h.Execute(nil); !errors.Is(err, ErrStatementExpired) {
		t.Fatal(err)
	}
	h = epochPrepare(t, s, sessionInsert)
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if !h.Closed() {
		t.Fatal("handle survived session close")
	}
	if _, err := s.Prepare(sessionInsert); !errors.Is(err, ErrSessionClosed) {
		t.Fatal(err)
	}
}

func TestSessionStatementFailedCommit(t *testing.T) {
	_, s := statementSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	h := epochPrepare(t, s, sessionInsert)
	if _, err := h.Execute(QueryParams{"id": "a", "name": "one"}); err != nil {
		t.Fatal(err)
	}
	singlefile.SetTestCommitFailpoint(func() error { return errors.New("forced failure") })
	defer singlefile.ClearTestCommitFailpoint()
	err := s.Exec("COMMIT")
	singlefile.ClearTestCommitFailpoint()
	if err == nil || !h.Closed() {
		t.Fatalf("failed commit: %v", err)
	}
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	if r := edgeSQL(t, s, "SELECT id FROM docs"); r.Total != 0 {
		t.Fatal(r)
	}
	edgeSQL(t, s, "ROLLBACK")
}

func TestSessionStatementConcurrent(t *testing.T) {
	_, s := statementSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	put := epochPrepare(t, s, sessionInsert)
	var wg sync.WaitGroup
	for i := range 24 {
		wg.Go(func() {
			id := fmt.Sprint(i)
			if _, err := put.Execute(QueryParams{"id": id, "name": id}); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if r := edgeSQL(t, s, "SELECT id FROM docs"); r.Total != 24 {
		t.Fatal(r)
	}
	for i := range 20 {
		wg.Go(func() {
			_, err := put.Execute(QueryParams{"id": fmt.Sprint(100 + i), "name": "race"})
			if err != nil && !errors.Is(err, ErrStatementExpired) {
				t.Error(err)
			}
		})
	}
	wg.Go(func() { _ = put.Close() })
	edgeSQL(t, s, "ROLLBACK")
	wg.Wait()
	if r := edgeSQL(t, s, "SELECT id FROM docs"); r.Total != 0 {
		t.Fatal(r)
	}
}

func TestSessionStatementGraph(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	h := epochPrepare(t, s, edgeInsert+"('batch_a','x','BATCH_REL','batch_b',$dst,'{}')")
	for _, id := range []string{"y", "z"} {
		if _, err := h.Execute(QueryParams{"dst": id}); err != nil {
			t.Fatal(err)
		}
	}
	if r := edgeSQL(t, s, edgeMatch); r.Total != 2 {
		t.Fatal(r)
	}
	edgeSQL(t, s, "ROLLBACK")
	if r := edgeSQL(t, s, edgeMatch); r.Total != 0 {
		t.Fatal(r)
	}
}

func TestSessionStatementInsertBindings(t *testing.T) {
	db, s := statementSession(t)
	edgeSQL(t, s, "CREATE TABLE vecs (id TEXT PRIMARY KEY, title TEXT, embedding VECTOR(2))")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	put := epochPrepare(t, s, "INSERT INTO vecs (id,title,embedding) VALUES ($id,$title,$v)")
	db.ResetSQLStats()
	for i, title := range []any{"abc", nil, "xyz"} {
		params := QueryParams{"id": fmt.Sprint(i), "title": title, "v": []float32{1, float32(i)}}
		if _, err := put.Execute(params); err != nil {
			t.Fatal(err)
		}
	}
	if got := db.SQLStats().PlanCacheHits; got != 2 {
		t.Fatalf("insert hits %d", got)
	}
	edgeSQL(t, s, "COMMIT")
	col, err := db.GetCollection("vecs")
	if err != nil {
		t.Fatal(err)
	}
	for i, title := range []any{"abc", nil, "xyz"} {
		rec, err := col.Get(t.Context(), fmt.Sprint(i))
		if err != nil || len(rec.Vector) != 2 || rec.Vector[1] != float32(i) || rec.Metadata["title"] != title {
			t.Fatalf("row %d: %+v %v", i, rec, err)
		}
	}
}

func BenchmarkSessionStatement(b *testing.B) {
	const rows = 32
	params := make([]QueryParams, rows)
	var data strings.Builder
	data.WriteByte('[')
	for i := range params {
		id := fmt.Sprint(i)
		params[i] = QueryParams{"id": id, "name": "doc"}
		if i > 0 {
			data.WriteByte(',')
		}
		fmt.Fprintf(&data, `{"id":"%s","name":"doc"}`, id)
	}
	data.WriteByte(']')
	payload := []byte(data.String())
	for _, mode := range []string{"Session", "Prepared", "Batch"} {
		b.Run(mode, func(b *testing.B) {
			_, s := statementSession(b)
			b.ReportAllocs()
			for b.Loop() {
				if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
					b.Fatal(err)
				}
				switch mode {
				case "Session":
					for _, p := range params {
						if _, err := s.QueryWithParams(sessionInsert, p); err != nil {
							b.Fatal(err)
						}
					}
				case "Prepared":
					h := epochPrepare(b, s, sessionInsert)
					for _, p := range params {
						if _, err := h.Execute(p); err != nil {
							b.Fatal(err)
						}
					}
				case "Batch":
					if err := s.UpsertRowsJSON("docs", payload); err != nil {
						b.Fatal(err)
					}
				}
				if err := s.Exec("ROLLBACK"); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
