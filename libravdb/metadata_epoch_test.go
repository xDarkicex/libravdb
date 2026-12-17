package libravdb

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
)

func TestMetadataEpochHistoryIsolation(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/epoch.db"
	open := func(path string) *Database {
		db, err := Open(WithStoragePath(path), WithMetrics(false), WithDurability(DurabilitySynchronous))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { db.Close() })
		return db
	}
	db := open(path)
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	edgeSQL(t, s, "CREATE GRAPH TABLE items (id TEXT PRIMARY KEY, title TEXT, keep TEXT)")
	rows := make([]string, 4096)
	var lsns []uint64
	for pass := range 3 {
		for i := range rows {
			id := fmt.Sprintf("long-prefix-%04d", i*73%len(rows))
			rows[i] = fmt.Sprintf(`{"id":"%s","title":"old","keep":"v"}`, id)
			if pass == 2 {
				rows[i] = fmt.Sprintf(`{"id":"%s","title":"new"}`, id)
			}
		}
		edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
		if err := s.UpsertRowsJSON("items", []byte("["+strings.Join(rows, ",")+"]")); err != nil {
			t.Fatal(err)
		}
		edgeSQL(t, s, "COMMIT")
		lsn, err := db.LatestCommitLSN(ctx)
		if err != nil {
			t.Fatal(err)
		}
		lsns = append(lsns, lsn)
	}
	verify := func(db *Database) {
		c, err := db.GetCollection("items")
		if err != nil {
			t.Fatal(err)
		}
		const id = "long-prefix-0000"
		for i, lsn := range lsns {
			r, err := c.GetAtLSN(ctx, id, lsn)
			if err != nil || r == nil {
				t.Fatalf("version %d: %v", i, err)
				return
			}
			want := "old"
			if i == 2 {
				want = "new"
			}
			if r.Version != uint64(i+1) || r.Metadata["title"] != want || r.Metadata["keep"] != "v" {
				t.Fatalf("bad snapshot %d: %#v", i, r)
			}
			r.Metadata["title"] = "mutated"
		}
		if err := c.ListVisibleAtLSN(ctx, lsns[1], func(r *Record) bool { r.Metadata["keep"] = "mutated"; return r.ID != id }); err != nil {
			t.Fatal(err)
		}
		for _, lsn := range lsns[:2] {
			r, err := c.GetAtLSN(ctx, id, lsn)
			if err != nil || r == nil || r.Metadata["title"] != "old" || r.Metadata["keep"] != "v" {
				t.Fatalf("aliased historical metadata: %#v %v", r, err)
			}
		}
	}
	verify(db)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".copy", data, 0600); err != nil {
		t.Fatal(err)
	}
	verify(open(path + ".copy"))
}
