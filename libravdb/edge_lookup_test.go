package libravdb

import "testing"

func TestGraphEdgeArenaLookup(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	const n = 16384
	tables := make([]string, n)
	src, dst, kinds := make([]string, n), make([]string, n), make([]string, n)
	for i := range tables {
		tables[i] = "batch_a"
		src[i], dst[i], kinds[i] = "x", "shared", "BATCH_REL"
		if i%2 == 1 {
			src[i], dst[i] = dst[i], src[i]
		}
	}
	b := GraphEdgeBatch{SourceTables: tables, TargetTables: tables, Sources: src, Targets: dst, Kinds: kinds}
	dst[n-1] = "absent"
	if err := s.AddGraphEdges(b); err == nil || s.epoch.edgeScratch.cache != nil {
		t.Fatal("failed batch retained cache or accepted missing ID")
	}
	dst[n-1] = "x"
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	if s.epoch.edgeScratch.cache != nil {
		t.Fatal("arena retained after publication")
	}
	tx, err := s.epoch.GraphTxn("batch_a")
	if err != nil {
		t.Fatal(err)
	}
	adds, _, _ := tx.StagedOps()
	if len(adds) != n || adds[0].Src == adds[0].Tgt {
		t.Fatal("lost staged endpoints")
	}
	for i, r := range adds {
		if r.Src != adds[i%2].Src || r.Tgt != adds[i%2].Tgt || r.Src != adds[1-i%2].Tgt {
			t.Fatalf("wrong endpoint at %d", i)
		}
	}
	edgeSQL(t, s, "ROLLBACK")
}
