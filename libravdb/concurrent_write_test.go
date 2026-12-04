package libravdb

import (
	"context"
	"fmt"
	"os"
	osexec "os/exec"
	"path/filepath"
	"sync"
	"testing"
)

// concurrentHelperEnv names the environment variable that turns a test process
// into a writer.
const concurrentHelperEnv = "LIBRAVDB_CONCURRENT_HELPER"

// concurrentRecords is how many records each writer inserts.
const concurrentRecords = 250

// TestConcurrentProcessesKeepEveryRecord checks that two processes writing the
// same store both keep their records.
//
// Without the commit lock, the two processes' frames interleave at the same
// file offset, and one process's compaction renames the file out from under the
// other. Measured on the unfixed engine: 400 of 800 records survived, and the
// compaction failed with a rename error.
func TestConcurrentProcessesKeepEveryRecord(t *testing.T) {
	if os.Getenv(concurrentHelperEnv) == "write" {
		concurrentHelper(t)
		return
	}

	dir := filepath.Join(t.TempDir(), "concurrent.libravdb")
	if fixed := os.Getenv("LIBRAVDB_CONCURRENT_DIR"); fixed != "" {
		dir = filepath.Join(fixed, "concurrent.libravdb")
	}
	ctx := context.Background()

	db, err := Open(WithStoragePath(dir))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := db.CreateCollection(ctx, "nodes", WithMetadataOnly()); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	var wg sync.WaitGroup
	for _, who := range []string{"A", "B"} {
		wg.Add(1)
		go func(who string) {
			defer wg.Done()
			cmd := osexec.Command(os.Args[0], "-test.run=^TestConcurrentProcessesKeepEveryRecord$", "-test.timeout=30s")
			cmd.Env = append(os.Environ(),
				concurrentHelperEnv+"=write",
				"LIBRAVDB_CONCURRENT_PATH="+dir,
				"LIBRAVDB_CONCURRENT_WHO="+who)
			out, err := cmd.CombinedOutput()
			t.Logf("writer %s: err=%v out=%q", who, err, string(out))
			if err != nil {
				t.Errorf("writer %s: %v\n%s", who, err, out)
			}
		}(who)
	}
	wg.Wait()

	db, err = Open(WithStoragePath(dir))
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer func() { _ = db.Close() }()
	col, err := db.GetCollection("nodes")
	if err != nil {
		t.Fatalf("GetCollection: %v", err)
	}
	records, err := col.ListAll(ctx)
	if err != nil {
		t.Fatalf("ListAll: %v", err)
	}
	if len(records) != 2*concurrentRecords {
		seen := map[string]int{}
		for _, r := range records {
			seen[r.ID[:1]]++
		}
		t.Errorf("records = %d, want %d — a writer lost its records (A=%d B=%d)",
			len(records), 2*concurrentRecords, seen["A"], seen["B"])
	}
}

// concurrentHelper is one writer process.
func concurrentHelper(t *testing.T) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(os.Getenv("LIBRAVDB_CONCURRENT_PATH")))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = db.Close() }()
	col, err := db.GetCollection("nodes")
	if err != nil {
		t.Fatalf("GetCollection: %v", err)
	}
	who := os.Getenv("LIBRAVDB_CONCURRENT_WHO")
	for i := range concurrentRecords {
		if i == concurrentRecords/2 {
			if err := db.Vacuum(ctx); err != nil {
				t.Fatalf("mid-write vacuum: %v", err)
			}
		}
		id := fmt.Sprintf("%s-%06d", who, i)
		if err := col.Insert(ctx, id, nil, map[string]interface{}{"k": "v"}); err != nil {
			t.Fatalf("insert %s: %v", id, err)
		}
	}
}

func TestLiveIndexFollowsRemoteVacuum(t *testing.T) {
	for _, tc := range []struct {
		name   string
		option CollectionOption
	}{
		{"flat", WithFlat()}, {"hnsw", WithHNSW(16, 100, 50)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			path := filepath.Join(t.TempDir(), "live.db")
			a, err := Open(WithStoragePath(path), WithMetrics(false))
			if err != nil {
				t.Fatal(err)
			}
			defer a.Close()
			ca, err := a.CreateCollection(ctx, "rows", WithDimension(2), tc.option)
			if err != nil {
				t.Fatal(err)
			}
			if err := ca.Insert(ctx, "original", []float32{1, 0}, nil); err != nil {
				t.Fatal(err)
			}
			b, err := Open(WithStoragePath(path), WithMetrics(false))
			if err != nil {
				t.Fatal(err)
			}
			defer b.Close()
			cb, err := b.GetCollection("rows")
			if err != nil {
				t.Fatal(err)
			}
			if err := ca.Insert(ctx, "remote", []float32{0, 1}, nil); err != nil {
				t.Fatal(err)
			}
			if err := a.Vacuum(ctx); err != nil {
				t.Fatal(err)
			}
			// The next write refreshes b's storage and its existing live vector index.
			if err := cb.Insert(ctx, "local", []float32{1, 1}, nil); err != nil {
				t.Fatal(err)
			}
			results, err := cb.Search(ctx, []float32{0, 1}, 3)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, result := range results.Results {
				if result.ID == "remote" {
					found = true
				}
			}
			if !found {
				t.Fatalf("remote record missing from live index after vacuum: %v", results.Results)
			}
		})
	}
}

const concurrentEpochHelperEnv = "LIBRAVDB_CONCURRENT_EPOCH_HELPER"
const concurrentEpochRows = 20

// TestConcurrentProcessesEpochTxNoDeadlock verifies that multiple OS processes
// committing SQL BEGIN EPOCH TRANSACTION writes concurrently against the same
// collection do not self-deadlock when CommitTxDurable refreshes WAL frames
// from another process while holding the collection transaction lock.
func TestConcurrentProcessesEpochTxNoDeadlock(t *testing.T) {
	if os.Getenv(concurrentEpochHelperEnv) == "write" {
		concurrentEpochHelper(t)
		return
	}

	dir := filepath.Join(t.TempDir(), "epoch_concurrent.libravdb")
	ctx := context.Background()
	db, err := Open(WithStoragePath(dir), WithMetrics(false))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := db.Query(ctx, `CREATE TABLE items (id TEXT PRIMARY KEY, writer TEXT, seq INT)`); err != nil {
		_ = db.Close()
		t.Fatalf("CREATE TABLE: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	writers := []string{"P1", "P2", "P3"}
	runConcurrentEpochWriters(t, dir, writers)
	verifyConcurrentEpochRows(t, dir, len(writers)*concurrentEpochRows)
}

func runConcurrentEpochWriters(t *testing.T, dir string, writers []string) {
	t.Helper()
	var wg sync.WaitGroup
	errs := make(chan error, len(writers))
	for _, who := range writers {
		wg.Add(1)
		go func(who string) {
			defer wg.Done()
			cmd := osexec.Command(os.Args[0], "-test.run=^TestConcurrentProcessesEpochTxNoDeadlock$", "-test.timeout=30s")
			cmd.Env = append(os.Environ(),
				concurrentEpochHelperEnv+"=write",
				"LIBRAVDB_CONCURRENT_PATH="+dir,
				"LIBRAVDB_CONCURRENT_WHO="+who,
			)
			out, err := cmd.CombinedOutput()
			if err != nil {
				errs <- fmt.Errorf("writer %s: %v\n%s", who, err, string(out))
			}
		}(who)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

func verifyConcurrentEpochRows(t *testing.T, dir string, want int) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(dir), WithMetrics(false))
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer func() { _ = db.Close() }()
	res, err := db.Query(ctx, `SELECT id, writer, seq FROM items`)
	if err != nil {
		t.Fatalf("SELECT items: %v", err)
	}
	if len(res.Results) != want {
		t.Fatalf("got %d rows, want %d", len(res.Results), want)
	}
}

func concurrentEpochHelper(t *testing.T) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(os.Getenv("LIBRAVDB_CONCURRENT_PATH")), WithMetrics(false))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = db.Close() }()
	who := os.Getenv("LIBRAVDB_CONCURRENT_WHO")
	for i := range concurrentEpochRows {
		if err := commitOneEpochItem(ctx, db, who, i); err != nil {
			t.Fatalf("commit %s-%d: %v", who, i, err)
		}
	}
}

func commitOneEpochItem(ctx context.Context, db *Database, who string, seq int) error {
	sess, err := db.NewSQLSession(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = sess.Close() }()
	if err := sess.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
		return err
	}
	err = sess.ExecWithParams(
		`INSERT INTO items (id, writer, seq) VALUES ($id, $writer, $seq)`,
		QueryParams{"id": fmt.Sprintf("%s-%04d", who, seq), "writer": who, "seq": seq},
	)
	if err != nil {
		_ = sess.Exec("ROLLBACK")
		return err
	}
	return sess.Exec("COMMIT")
}
