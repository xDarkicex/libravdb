package flat

import (
	"context"
	"fmt"
	"testing"

	"github.com/xDarkicex/libravdb/internal/record"
	"github.com/xDarkicex/libravdb/internal/util"
)

func TestCoreUsesImmutableOffHeapDeltas(t *testing.T) {
	ctx := context.Background()
	core, err := NewCore(&Config{Dimension: 2, Metric: util.L2Distance})
	if err != nil {
		t.Fatal(err)
	}
	defer core.Close()
	id := []byte("r")
	firstVector := []float32{1, 0}
	delta, err := core.NewDelta(16<<10, 2, 512)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = delta.StagePut(record.MutationInsert, record.RecordRef{}, record.RecordBuilder{
		ID:      record.BorrowBytes(id),
		Vector:  record.BorrowVector(firstVector),
		Ordinal: 5,
		Version: 1,
	}, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := core.CommitDelta(delta); err != nil {
		t.Fatal(err)
	}

	previous, found := core.CurrentRecord(record.BorrowBytes(id))
	if !found || previous.Vector().At(0) != 1 {
		t.Fatalf("initial record found=%v value=%v", found, previous.Vector().At(0))
	}
	secondVector := []float32{0, 1}
	update, err := core.NewDelta(16<<10, 2, 512)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = update.StagePut(record.MutationUpdate, previous, record.RecordBuilder{
		ID:      record.BorrowBytes(id),
		Vector:  record.BorrowVector(secondVector),
		Ordinal: previous.Ordinal(),
		Version: 2,
	}, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := core.CommitDelta(update); err != nil {
		t.Fatal(err)
	}
	set, err := core.SearchBorrowed(ctx, record.BorrowVector([]float32{0, 1}), 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	if set.Len() != 1 {
		t.Fatalf("visible results = %d, want 1", set.Len())
	}
	got, _ := set.At(0)
	if got.Version() != 2 || got.Vector().At(1) != 1 {
		t.Fatalf("result = version %d vector=%v", got.Version(), got.Vector().Float32s())
	}

	deleteDelta, err := core.NewDelta(16<<10, 2, 512)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = deleteDelta.StageDelete(got, record.BorrowBytes(id), 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := core.CommitDelta(deleteDelta); err != nil {
		t.Fatal(err)
	}
	deleted, err := core.SearchBorrowed(ctx, record.BorrowVector([]float32{0, 1}), 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer deleted.Close()
	if deleted.Len() != 0 {
		t.Fatalf("deleted record remained visible: %d results", deleted.Len())
	}
}

func mustCommitCoreRecord(t *testing.T, core *Core, id string, x float32, ordinal uint32, version uint64) {
	t.Helper()
	delta, err := core.NewDelta(16<<10, 2, 512)
	if err != nil {
		t.Fatal(err)
	}
	before, _ := core.CurrentRecord(record.BorrowBytes([]byte(id)))
	if _, _, err := delta.StagePut(record.MutationUpsert, before, record.RecordBuilder{
		ID:      record.BorrowBytes([]byte(id)),
		Vector:  record.BorrowVector([]float32{x, 0}),
		Ordinal: ordinal,
		Version: version,
	}, 0, false); err != nil {
		_ = delta.Close()
		t.Fatal(err)
	}
	if err := core.CommitDelta(delta); err != nil {
		t.Fatal(err)
	}
}

func assertTopSearchMatch(t *testing.T, core *Core, queryX float32, wantID string, wantX float32) {
	t.Helper()
	set, err := core.SearchBorrowed(context.Background(), record.BorrowVector([]float32{queryX, 0}), 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	if set.Len() != 1 {
		t.Fatalf("SearchBorrowed len = %d, want 1", set.Len())
	}
	top, _ := set.At(0)
	if string(top.ID().Bytes()) != wantID || top.Vector().At(0) != wantX {
		t.Fatalf("top search hit = %q (%v), want %q (%v)", top.ID().Bytes(), top.Vector().At(0), wantID, wantX)
	}
}

func TestCoreAutoCompactsAndPreservesActiveSnapshots(t *testing.T) {
	core, err := NewCore(&Config{Dimension: 2, Metric: util.L2Distance})
	if err != nil {
		t.Fatal(err)
	}
	defer core.Close()

	mustCommitCoreRecord(t, core, "pin", 1, 1, 1)
	pinned := core.Snapshot()
	defer pinned.Release()

	for i := 2; i <= 500; i++ {
		mustCommitCoreRecord(t, core, fmt.Sprintf("v-%04d", i), float32(i), uint32(i), 1)
	}
	mustCommitCoreRecord(t, core, "pin", 999, 1, 2)

	cur := core.Snapshot()
	defer cur.Release()
	if cur.Depth() > 32 {
		t.Fatalf("post-compaction generation depth = %d, want <= 32", cur.Depth())
	}
	if got := core.Size(); got != 500 {
		t.Fatalf("Size() = %d, want 500", got)
	}
	oldPin, found := pinned.Lookup(record.BorrowBytes([]byte("pin")))
	if !found || oldPin.Vector().At(0) != 1 {
		t.Fatalf("pinned snapshot lost original value: found=%v val=%v", found, oldPin.Vector().At(0))
	}
	assertTopSearchMatch(t, core, 999, "pin", 999)
}
