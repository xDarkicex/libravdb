package libravdb

import (
	"context"
	"testing"
)

func TestSQLIDConjunction(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:sql_id_conjunction"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, sql := range []string{
		"CREATE TABLE docs (id TEXT PRIMARY KEY, workspace TEXT)",
		"INSERT INTO docs (id, workspace) VALUES ('a', 'one')",
		"INSERT INTO docs (id, workspace) VALUES ('b', 'two')",
		"INSERT INTO docs (id, workspace) VALUES ('01', 'one')",
	} {
		if _, err := db.Query(ctx, sql); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		name, id, workspace string
		want                int
	}{
		{"match", "a", "one", 1},
		{"wrong workspace", "a", "two", 0},
		{"missing id", "missing", "one", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db.ResetSQLStats()
			rows, err := db.QueryWithParams(ctx, "SELECT id, workspace FROM docs WHERE id = $id AND workspace = $ws", QueryParams{"id": tc.id, "ws": tc.workspace})
			if err != nil {
				t.Fatal(err)
			}
			if rows.Total != tc.want {
				t.Fatalf("rows = %d, want %d", rows.Total, tc.want)
			}
			if stats := db.SQLStats(); stats.RowsExamined != 1 {
				t.Fatalf("rows examined = %d, want 1", stats.RowsExamined)
			}
		})
	}
	t.Run("numeric comparison retains scan semantics", func(t *testing.T) {
		rows, err := db.Query(ctx, "SELECT id FROM docs WHERE id = 1 AND workspace = 'one'")
		if err != nil {
			t.Fatal(err)
		}
		if rows.Total != 1 || rows.Results[0].ID != "01" {
			t.Fatalf("rows = %#v, want ID 01", rows.Results)
		}
	})
	t.Run("epoch sees staged record", func(t *testing.T) {
		session, err := db.NewSQLSession(ctx)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := session.Close(); err != nil {
				t.Error(err)
			}
		})
		if err := session.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			t.Fatal(err)
		}
		if err := session.Exec("INSERT INTO docs (id, workspace) VALUES ('staged', 'one')"); err != nil {
			t.Fatal(err)
		}
		rows, err := session.QueryWithParams("SELECT id FROM docs WHERE id = $id AND workspace = $ws", QueryParams{"id": "staged", "ws": "one"})
		if err != nil {
			t.Fatal(err)
		}
		if rows.Total != 1 || rows.Results[0].ID != "staged" {
			t.Fatalf("rows = %#v, want staged record", rows.Results)
		}
		if err := session.Exec("ROLLBACK"); err != nil {
			t.Fatal(err)
		}
	})
}
