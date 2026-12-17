package libravdb

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func TestAnchorSnapshotParity(t *testing.T) {
	db := expansionDB(t)
	ctx := t.Context()
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"u0", "u19", "u127", "missing"} {
		for h := 0; h <= 4; h++ {
			for _, filter := range []bool{false, true} {
				sql := expansionQuery(h, filter)
				params := QueryParams{"id": id}
				got, err := db.QueryWithParams(ctx, sql, params)
				if err != nil {
					t.Fatal(err)
				}
				want, err := db.QueryAtLSN(ctx, lsn, sql, params, nil)
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(got.Results, want.Results) || !reflect.DeepEqual(got.Columns, want.Columns) {
					t.Fatalf("%s id=%s differs from pinned scan", sql, id)
				}
			}
		}
	}
	// A missing anchor still pays the old collection work charge.
	db.config.cypherMultiPathWork = 127
	if r, err := db.QueryWithParams(ctx, expansionQuery(2, false), QueryParams{"id": "missing"}); err == nil || r != nil {
		t.Fatalf("missing anchor skipped work limit: %v", err)
	}
}

func TestAnchorInvalidationAndOverlay(t *testing.T) {
	db := expansionDB(t)
	ctx := t.Context()
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	reader := db.storage.(graphPointReader)
	_, node, n, ok := reader.CurrentGraphRecord("User", "u1", 0, lsn)
	if !ok || node == 0 || n != 128 {
		t.Fatal("missing anchor")
	}
	if r, _, _, ok := reader.CurrentGraphRecord("User", "", node, lsn); !ok || r.ID != "u1" {
		t.Fatal("wrong reverse lookup")
	}
	query := func(ctx context.Context, id string) int {
		r, err := db.QueryWithParams(ctx, expansionQuery(0, false), QueryParams{"id": id})
		if err != nil {
			t.Fatal(err)
		}
		return len(r.Results)
	}
	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := epoch.Rollback(ctx); err != nil {
			t.Errorf("rollback epoch: %v", err)
		}
	}()
	if err := epoch.Insert(ctx, "User", "new", nil, map[string]any{"age": int64(42)}); err != nil {
		t.Fatal(err)
	}
	if query(epoch.Context(ctx), "new") != 1 || query(ctx, "new") != 0 {
		t.Fatal("staged row escaped or was hidden")
	}
	if _, err := db.Query(ctx, "INSERT INTO User (id,age) VALUES ('other',24)"); err != nil {
		t.Fatal(err)
	}
	if _, _, _, ok := reader.CurrentGraphRecord("User", "", node, lsn); ok {
		t.Fatal("live reverse lookup accepted old snapshot")
	}
	if query(epoch.Context(ctx), "other") != 0 {
		t.Fatal("read past pinned epoch")
	}
}

func TestAnchorSelfLoop(t *testing.T) {
	db := expansionDB(t)
	ctx := t.Context()
	// u127 -> u127 is the sixth outgoing edge. Traversing it twice
	// must not manufacture an extra two-hop endpoint.
	sql := expansionQuery(2, false)
	r, err := db.QueryWithParams(ctx, sql, QueryParams{"id": "u127"})
	if err != nil {
		t.Fatal(err)
	}
	checkScale(t, r, 128, 127, 2, false)
	for _, row := range r.Results {
		if row.Metadata["id"] == "u127" {
			t.Fatal("relationship reused")
		}
	}
	sql = strings.Split(sql, " RETURN")[0] + " RETURN count(*) AS total"
	result, err := db.QueryWithParams(ctx, sql, QueryParams{"id": "u127"})
	if err != nil || len(result.Results) != 1 || fmt.Sprint(result.Results[0].Metadata["total"]) != "35" {
		t.Fatalf("bad trail count %v %v", result, err)
	}
}

// Simulate the live directory becoming unusable mid-traversal. Returning
// an incomplete result, retrying at a newer epoch, or looping is incorrect.
type invalidatingGraphReader struct {
	*singlefile.Engine
	calls      int
	invalidate func()
}

func (r *invalidatingGraphReader) CurrentGraphRecord(name, id string, node, lsn uint64) (storage.TemporalRecord, uint64, uint64, bool) {
	r.calls++
	if r.calls == 4 {
		r.invalidate()
	}
	return r.Engine.CurrentGraphRecord(name, id, node, lsn)
}
func TestAnchorRetryPinsOriginalSnapshot(t *testing.T) {
	db := expansionDB(t)
	ctx := t.Context()
	query := func() *SearchResults {
		r, err := db.QueryWithParams(ctx, expansionQuery(1, false), QueryParams{"id": "u0"})
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	before := query()
	original := db.storage
	reader := &invalidatingGraphReader{Engine: original.(*singlefile.Engine), invalidate: func() {
		if _, err := db.Query(ctx, "INSERT INTO GRAPH_EDGES VALUES ('u0','Friend','u100')"); err != nil {
			t.Fatal(err)
		}
	}}
	db.storage = reader
	defer func() { db.storage = original }()
	retried := query()
	if reader.calls != 4 || !reflect.DeepEqual(before.Results, retried.Results) {
		t.Fatalf("lookup count %d; before %d, after %d", reader.calls, len(before.Results), len(retried.Results))
	}
	if got := query(); len(got.Results) != 7 {
		t.Fatalf("new snapshot returned %d", len(got.Results))
	}
}
