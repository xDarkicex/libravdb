package libravdb

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

// TestArbitraryPK verifies that non-id PRIMARY KEY columns derive the
// internal record key from the declared PK value.
func TestArbitraryPK(t *testing.T) {
	t.Run("single non-id PK via SQL", func(t *testing.T) {
		db := openTempDB(t, "arb_pk_single")
		defer db.Close()

		// Declare email as the PRIMARY KEY — no explicit id column.
		_, err := db.Query(context.Background(),
			"CREATE TABLE users (email TEXT PRIMARY KEY, name TEXT)")
		if err != nil {
			t.Fatalf("CREATE TABLE: %v", err)
		}

		// Insert via SQL using only the declared PK column.
		_, err = db.Query(context.Background(),
			"INSERT INTO users (email, name) VALUES ('alice@example.com', 'Alice')")
		if err != nil {
			t.Fatalf("INSERT: %v", err)
		}

		// Verify the record exists.
		coll := getColl(t, db, "users")
		records, err := coll.ListAll(context.Background())
		if err != nil {
			t.Fatalf("ListAll: %v", err)
		}
		if len(records) != 1 {
			t.Fatalf("expected 1 record, got %d", len(records))
		}
		if records[0].Metadata["name"] != "Alice" {
			t.Errorf("name: want Alice, got %v", records[0].Metadata["name"])
		}
	})

	t.Run("single non-id PK via SQL INSERT", func(t *testing.T) {
		db := openTempDB(t, "arb_pk_sql2")
		defer db.Close()

		_, err := db.Query(context.Background(),
			"CREATE TABLE users (email TEXT PRIMARY KEY, name TEXT)")
		if err != nil {
			t.Fatalf("CREATE TABLE: %v", err)
		}

		// Insert via SQL — key derived from email by the executor.
		_, err = db.Query(context.Background(),
			"INSERT INTO users (email, name) VALUES ('bob@example.com', 'Bob')")
		if err != nil {
			t.Fatalf("INSERT: %v", err)
		}

		// Verify the record exists and has the right metadata.
		records, err := getColl(t, db, "users").ListAll(context.Background())
		if err != nil {
			t.Fatalf("ListAll: %v", err)
		}
		if len(records) != 1 {
			t.Fatalf("expected 1 record, got %d", len(records))
		}
		if records[0].Metadata["name"] != "Bob" {
			t.Errorf("name: want Bob, got %v", records[0].Metadata["name"])
		}
	})

	t.Run("table-level PK via SQL", func(t *testing.T) {
		db := openTempDB(t, "arb_pk_table")
		defer db.Close()

		_, err := db.Query(context.Background(),
			"CREATE TABLE items (sku TEXT, quantity INT, PRIMARY KEY (sku))")
		if err != nil {
			t.Fatalf("CREATE TABLE: %v", err)
		}

		_, err = db.Query(context.Background(),
			"INSERT INTO items (sku, quantity) VALUES ('SKU-001', '42')")
		if err != nil {
			t.Fatalf("INSERT: %v", err)
		}

		records, err := getColl(t, db, "items").ListAll(context.Background())
		if err != nil {
			t.Fatalf("ListAll: %v", err)
		}
		if len(records) != 1 {
			t.Fatalf("expected 1 record, got %d", len(records))
		}
	})
}

// TestEncodeCompositePrimaryKey verifies key encoding format.
func TestEncodeCompositePrimaryKey(t *testing.T) {
	tests := []struct {
		name    string
		columns []string
		values  map[string]string
		want    string
		wantErr bool
	}{
		{
			name:    "single column",
			columns: []string{"email"},
			values:  map[string]string{"email": "alice@ex.com"},
			// Format: <nameLen>:<name><valueLen>:<value>|
			want: "__pk:5:email12:alice@ex.com|",
		},
		{
			name:    "missing value",
			columns: []string{"email"},
			values:  map[string]string{},
			wantErr: true,
		},
		{
			name:    "composite sorted",
			columns: []string{"last_name", "first_name"},
			values:  map[string]string{"first_name": "Alice", "last_name": "Smith"},
			want:    "__pk:10:first_name5:Alice|9:last_name5:Smith|",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := encodeCompositePrimaryKey(tt.columns, tt.values)
			if tt.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tt.want {
				t.Errorf("got  %q\nwant %q", got, tt.want)
			}
		})
	}
}

func TestArbitraryPKSurvivesReopenAndSecondaryDDL(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "pk_reopen.lvdb")

	// Session 1: create tables with column-level non-id PK, table-level PK,
	// composite PK, and SERIAL PK, and verify PrimaryKeyColumns immediately.
	db, err := Open(WithStoragePath(dbPath))
	if err != nil {
		t.Fatalf("Open(1): %v", err)
	}
	ddls := []string{
		"CREATE TABLE handle_aliases (handle TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT)",
		"CREATE TABLE project_aliases (slug TEXT, target_slug TEXT, PRIMARY KEY (slug))",
		"CREATE TABLE tag_pairs (a TEXT, b TEXT, label TEXT, PRIMARY KEY (a, b))",
		"CREATE TABLE serial_items (id SERIAL PRIMARY KEY, title TEXT)",
	}
	for _, ddl := range ddls {
		if _, err := db.Query(ctx, ddl); err != nil {
			t.Fatalf("DDL %q: %v", ddl, err)
		}
	}
	if got := getColl(t, db, "handle_aliases").Config().PrimaryKeyColumns; len(got) != 1 || got[0] != "handle" {
		t.Fatalf("handle_aliases PrimaryKeyColumns after CREATE = %v, want [handle]", got)
	}
	if _, err := db.Query(ctx, "INSERT INTO handle_aliases (handle, user_id, created_at) VALUES ('old1', 'u1', 't1')"); err != nil {
		t.Fatalf("session 1 INSERT handle_aliases: %v", err)
	}
	if _, err := db.Query(ctx, "INSERT INTO project_aliases (slug, target_slug) VALUES ('p-old', 'p-new')"); err != nil {
		t.Fatalf("session 1 INSERT project_aliases: %v", err)
	}
	if _, err := db.Query(ctx, "INSERT INTO tag_pairs (a, b, label) VALUES ('k1', 'k2', 'first')"); err != nil {
		t.Fatalf("session 1 INSERT tag_pairs: %v", err)
	}
	if _, err := db.Query(ctx, "INSERT INTO serial_items (title) VALUES ('one')"); err != nil {
		t.Fatalf("session 1 INSERT serial_items: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close(1): %v", err)
	}

	// Session 2: reopen, run secondary DDL (CREATE INDEX + ALTER TABLE ADD COLUMN)
	// that republishes the SQL catalog, then verify INSERT/SELECT still work.
	db, err = Open(WithStoragePath(dbPath))
	if err != nil {
		t.Fatalf("Open(2): %v", err)
	}
	if got := getColl(t, db, "handle_aliases").Config().PrimaryKeyColumns; len(got) != 1 || got[0] != "handle" {
		t.Fatalf("handle_aliases PrimaryKeyColumns after reopen = %v, want [handle]", got)
	}
	secondaryDDLs := []string{
		"CREATE INDEX handle_aliases_user_idx ON handle_aliases (user_id)",
		"ALTER TABLE handle_aliases ADD COLUMN note TEXT",
		"CREATE INDEX project_aliases_target_idx ON project_aliases (target_slug)",
		"CREATE INDEX tag_pairs_label_idx ON tag_pairs (label)",
		"CREATE INDEX serial_items_title_idx ON serial_items (title)",
	}
	for _, ddl := range secondaryDDLs {
		if _, err := db.Query(ctx, ddl); err != nil {
			t.Fatalf("secondary DDL %q: %v", ddl, err)
		}
	}
	if _, err := db.Query(ctx, "INSERT INTO handle_aliases (handle, user_id, created_at, note) VALUES ('old2', 'u2', 't2', 'after-ddl')"); err != nil {
		t.Fatalf("session 2 INSERT handle_aliases after CREATE INDEX/ALTER TABLE: %v", err)
	}
	if _, err := db.Query(ctx, "INSERT INTO project_aliases (slug, target_slug) VALUES ('p-old2', 'p-new2')"); err != nil {
		t.Fatalf("session 2 INSERT project_aliases after CREATE INDEX: %v", err)
	}
	if _, err := db.Query(ctx, "INSERT INTO tag_pairs (a, b, label) VALUES ('k1', 'k3', 'second')"); err != nil {
		t.Fatalf("session 2 INSERT tag_pairs after CREATE INDEX: %v", err)
	}
	if _, err := db.Query(ctx, "INSERT INTO serial_items (title) VALUES ('two')"); err != nil {
		t.Fatalf("session 2 INSERT serial_items after CREATE INDEX: %v", err)
	}
	// Missing declared PK column should report PK error, not "INSERT requires an 'id' column".
	if _, err := db.Query(ctx, "INSERT INTO handle_aliases (user_id, created_at) VALUES ('u3', 't3')"); err == nil {
		t.Fatal("expected error when omitting declared PK column 'handle'")
	} else if strings.Contains(err.Error(), "requires an 'id' column") {
		t.Fatalf("expected declared PK error, got misleading id error: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close(2): %v", err)
	}

	// Session 3: reopen once more after secondary DDL and confirm rows + writes survive.
	db, err = Open(WithStoragePath(dbPath))
	if err != nil {
		t.Fatalf("Open(3): %v", err)
	}
	defer db.Close()
	if _, err := db.Query(ctx, "INSERT INTO handle_aliases (handle, user_id, created_at, note) VALUES ('old3', 'u3', 't3', 'third')"); err != nil {
		t.Fatalf("session 3 INSERT handle_aliases: %v", err)
	}
	res, err := db.Query(ctx, "SELECT handle, user_id FROM handle_aliases ORDER BY handle")
	if err != nil {
		t.Fatalf("session 3 SELECT handle_aliases: %v", err)
	}
	if len(res.Results) != 3 {
		t.Fatalf("session 3 handle_aliases count = %d, want 3", len(res.Results))
	}
	serialRes, err := db.Query(ctx, "SELECT id, title FROM serial_items ORDER BY id")
	if err != nil {
		t.Fatalf("session 3 SELECT serial_items: %v", err)
	}
	if len(serialRes.Results) != 2 {
		t.Fatalf("session 3 serial_items count = %d, want 2", len(serialRes.Results))
	}
}

func TestArbitraryPKValidationRejectsInvalidDeclarations(t *testing.T) {
	ctx := context.Background()
	db := openTempDB(t, "arb_pk_invalid")
	defer db.Close()

	invalid := []struct {
		name string
		ddl  string
	}{
		{name: "vector column PK", ddl: "CREATE TABLE bad_vec (emb VECTOR(2) PRIMARY KEY, label TEXT)"},
		{name: "two column-level PKs", ddl: "CREATE TABLE bad_two (a TEXT PRIMARY KEY, b TEXT PRIMARY KEY)"},
		{name: "column-level and table-level PK", ddl: "CREATE TABLE bad_mix (a TEXT PRIMARY KEY, b TEXT, PRIMARY KEY (b))"},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := db.Query(ctx, tc.ddl); err == nil {
				t.Fatalf("expected error for %q, got nil", tc.ddl)
			}
		})
	}
}
