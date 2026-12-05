package libravdb

import (
	"context"
	"path/filepath"
	"testing"
)

func TestGraphKindCollisionProbe(t *testing.T) {
	ctx := context.Background()
	a, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "a.db")), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "b.db")), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if _, err = a.Query(ctx, "CREATE EDGE TYPE COLLISION_PROBE_A"); err != nil {
		t.Fatal(err)
	}
	if _, err = b.Query(ctx, "CREATE EDGE TYPE COLLISION_PROBE_B"); err != nil {
		t.Fatal(err)
	}
	if _, err = b.Query(ctx, "CREATE EDGE TYPE COLLISION_PROBE_A"); err == nil {
		t.Fatal("distinct edge names share the same numeric kind in one database")
	}
}
