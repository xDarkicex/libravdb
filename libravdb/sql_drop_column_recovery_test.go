package libravdb

import (
	"context"
	"fmt"
	"os"
	osexec "os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestDropColumnSurvivesProcessExit(t *testing.T) {
	if path := os.Getenv("LIBRAVDB_TEST_DROP_COLUMN_PATH"); path != "" {
		db := openDropColumnTestDB(t, path)
		runDropColumnSQL(t, db, "ALTER TABLE posting_probe DROP COLUMN workspace_id")
		runDropColumnSQL(t, db, "ALTER TABLE posting_probe DROP COLUMN index_key")
		runDropColumnSQL(t, db, "INSERT INTO posting_probe (id, seq) VALUES ('child', 2)")
		// Leave the successful DDL and insert in the WAL. Close would
		// checkpoint the catalog and hide a recovery regression.
		os.Exit(0)
	}

	path := testDBPath(t)
	seed := openDropColumnTestDB(t, path)
	runDropColumnSQL(t, seed, "CREATE TABLE posting_probe (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, index_key TEXT NOT NULL, seq INT NOT NULL)")
	runDropColumnSQL(t, seed, "INSERT INTO posting_probe (id, workspace_id, index_key, seq) VALUES ('original', 'ws', 'all', 1)")
	closeDropColumnTestDB(t, seed)

	process := osexec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestDropColumnSurvivesProcessExit$")
	process.Env = append(os.Environ(), "LIBRAVDB_TEST_DROP_COLUMN_PATH="+path)
	if output, err := process.CombinedOutput(); err != nil {
		t.Fatalf("DDL subprocess: %v\n%s", err, output)
	}

	db := openDropColumnTestDB(t, path)
	assertDropColumnRecovered(t, db)
	runDropColumnSQL(t, db, "INSERT INTO posting_probe (id, seq) VALUES ('reopened', 3)")
	if _, err := db.Query(context.Background(), "INSERT INTO posting_probe (id) VALUES ('invalid')"); err == nil {
		t.Error("reopen lost the remaining NOT NULL constraint")
	}
	closeDropColumnTestDB(t, db)

	checkpointed := openDropColumnTestDB(t, path)
	defer closeDropColumnTestDB(t, checkpointed)
	assertDropColumnRecovered(t, checkpointed)
	runDropColumnSQL(t, checkpointed, "INSERT INTO posting_probe (id, seq) VALUES ('checkpointed', 4)")
}

func TestDropColumnLargeCatalogSurvivesBackupAndVacuum(t *testing.T) {
	path := testDBPath(t)
	db := openDropColumnTestDB(t, path)
	var ddl strings.Builder
	ddl.WriteString("CREATE TABLE wide_catalog (id TEXT PRIMARY KEY, obsolete TEXT NOT NULL")
	for i := range 120 {
		fmt.Fprintf(&ddl, ", retained_column_%03d TEXT", i)
	}
	ddl.WriteByte(')')
	runDropColumnSQL(t, db, ddl.String())
	runDropColumnSQL(t, db, "ALTER TABLE wide_catalog DROP COLUMN obsolete")
	if len(db.catalog.Data()) <= 4096 {
		t.Error("test must exceed the legacy catalog page")
	}
	backup := filepath.Join(t.TempDir(), "backup.libravdb")
	if err := db.Backup(t.Context(), backup); err != nil {
		t.Fatalf("backup: %v", err)
	}
	if err := db.Vacuum(t.Context()); err != nil {
		t.Fatalf("vacuum: %v", err)
	}
	closeDropColumnTestDB(t, db)

	for _, file := range []string{path, backup} {
		reopened := openDropColumnTestDB(t, file)
		runDropColumnSQL(t, reopened, "INSERT INTO wide_catalog (id, retained_column_119) VALUES ('new', 'kept')")
		closeDropColumnTestDB(t, reopened)
	}
}

func TestDropColumnStaleHandleCannotRestoreOldCatalog(t *testing.T) {
	path := testDBPath(t)
	writer := openDropColumnTestDB(t, path)
	runDropColumnSQL(t, writer, "CREATE TABLE posting_probe (id TEXT PRIMARY KEY, obsolete TEXT NOT NULL)")
	closeDropColumnTestDB(t, writer)

	writer = openDropColumnTestDB(t, path)
	stale := openDropColumnTestDB(t, path)
	runDropColumnSQL(t, writer, "ALTER TABLE posting_probe DROP COLUMN obsolete")
	if _, err := stale.Query(t.Context(), "CREATE TABLE unrelated (id TEXT PRIMARY KEY)"); err == nil {
		t.Error("stale schema handle unexpectedly accepted DDL")
	}
	closeDropColumnTestDB(t, stale)
	closeDropColumnTestDB(t, writer)

	reopened := openDropColumnTestDB(t, path)
	defer closeDropColumnTestDB(t, reopened)
	runDropColumnSQL(t, reopened, "INSERT INTO posting_probe (id) VALUES ('kept')")
	runDropColumnSQL(t, reopened, "CREATE TABLE unrelated (id TEXT PRIMARY KEY)")
}

func TestDropColumnRemovesColumnCheckImmediately(t *testing.T) {
	db := openDropColumnTestDB(t, testDBPath(t))
	defer closeDropColumnTestDB(t, db)
	runDropColumnSQL(t, db, "CREATE TABLE posting_probe (id TEXT PRIMARY KEY, obsolete TEXT CHECK (obsolete IS NOT NULL))")
	runDropColumnSQL(t, db, "ALTER TABLE posting_probe DROP COLUMN obsolete")
	runDropColumnSQL(t, db, "INSERT INTO posting_probe (id) VALUES ('kept')")
}

func assertDropColumnRecovered(t *testing.T, db *Database) {
	t.Helper()
	col, err := db.GetCollection("posting_probe")
	if err != nil {
		t.Fatalf("load replayed collection: %v", err)
	}
	for _, name := range []string{"workspace_id", "index_key"} {
		if _, present := col.Config().MetadataSchema[name]; present {
			t.Errorf("recovery restored dropped column %q", name)
		}
	}
	for _, id := range []string{"original", "child"} {
		row, err := col.Get(context.Background(), id)
		if err != nil || row.ID != id {
			t.Errorf("recover record %q: %v", id, err)
		}
	}
}

func openDropColumnTestDB(t *testing.T, path string) *Database {
	t.Helper()
	db, err := Open(WithStoragePath(path))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	return db
}

func closeDropColumnTestDB(t *testing.T, db *Database) {
	t.Helper()
	if err := db.Close(); err != nil {
		t.Errorf("close: %v", err)
	}
}

func runDropColumnSQL(t *testing.T, db *Database, sql string) {
	t.Helper()
	if _, err := db.Query(t.Context(), sql); err != nil {
		t.Fatalf("%s: %v", sql, err)
	}
}
