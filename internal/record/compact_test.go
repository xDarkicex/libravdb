package record

import (
	"fmt"
	"testing"
)

func mustPutGen(t *testing.T, parent *Generation, id string, val float32, ordinal uint32, version uint64) *Generation {
	t.Helper()
	delta, err := NewDelta(DeltaConfig{
		ArenaBytes:   16 << 10,
		MaxMutations: 2,
		IDCapacity:   8,
		IDKeyBytes:   256,
	})
	if err != nil {
		t.Fatalf("NewDelta: %v", err)
	}
	idBytes := []byte(id)
	var before RecordRef
	if parent != nil {
		if existing, ok := parent.Lookup(bytesView(idBytes)); ok && !existing.Tombstone() {
			before = existing
		}
	}
	if _, _, err := delta.StagePut(MutationUpsert, before, RecordBuilder{
		ID:      bytesView(idBytes),
		Vector:  vectorView([]float32{val}),
		Ordinal: ordinal,
		Version: version,
	}, 0, false); err != nil {
		_ = delta.Close()
		t.Fatalf("StagePut(%s): %v", id, err)
	}
	gen, err := NewGeneration(parent, delta)
	if err != nil {
		_ = delta.Close()
		t.Fatalf("NewGeneration(%s): %v", id, err)
	}
	return gen
}

func mustDeleteGen(t *testing.T, parent *Generation, id string) *Generation {
	t.Helper()
	idBytes := []byte(id)
	before, ok := parent.Lookup(bytesView(idBytes))
	if !ok || before.Tombstone() {
		t.Fatalf("delete target %q not found", id)
	}
	delta, err := NewDelta(DeltaConfig{
		ArenaBytes:   16 << 10,
		MaxMutations: 2,
		IDCapacity:   8,
		IDKeyBytes:   256,
	})
	if err != nil {
		t.Fatalf("NewDelta: %v", err)
	}
	if _, _, err := delta.StageDelete(before, bytesView(idBytes), 0, false); err != nil {
		_ = delta.Close()
		t.Fatalf("StageDelete(%s): %v", id, err)
	}
	gen, err := NewGeneration(parent, delta)
	if err != nil {
		_ = delta.Close()
		t.Fatalf("NewGeneration delete(%s): %v", id, err)
	}
	return gen
}

func TestCompactPrefixPartialPreservesTombstonesAndOrdinalReuse(t *testing.T) {
	// Anchor holds ("a", ord=5) and ("keep", ord=9).
	g0 := mustPutGen(t, nil, "a", 1, 5, 1)
	anchor := mustPutGen(t, g0, "keep", 9, 9, 1)
	g0.Release()
	defer anchor.Release()

	// Prefix deletes "a" (ord=5), then reuses ord=5 for "b", and updates "keep".
	g1 := mustDeleteGen(t, anchor, "a")
	g2 := mustPutGen(t, g1, "b", 2, 5, 1)
	g1.Release()
	g3 := mustPutGen(t, g2, "keep", 99, 9, 2)
	g2.Release()

	compacted, err := CompactPrefix(g3, anchor)
	g3.Release()
	if err != nil {
		t.Fatalf("CompactPrefix: %v", err)
	}
	defer compacted.Release()

	if compacted.Parent() != anchor {
		t.Fatalf("compacted parent = %p, want anchor %p", compacted.Parent(), anchor)
	}
	if got := compacted.Depth(); got != anchor.Depth()+1 {
		t.Fatalf("compacted depth = %d, want %d", got, anchor.Depth()+1)
	}
	assertRecordLookup(t, compacted, "a", true, 0)
	assertRecordLookup(t, compacted, "b", false, 2)
	assertRecordLookup(t, compacted, "keep", false, 99)

	// Anchor's original "a" at ord=5 must NOT be visible in compacted; "b" must own ord=5.
	oldA, _ := anchor.Lookup(bytesView([]byte("a")))
	if compacted.Visible(oldA) {
		t.Fatal("deleted anchor record unexpectedly visible after partial compaction")
	}
	gotOrd5 := compacted.ByOrdinal(5)
	if string(gotOrd5.ID().Bytes()) != "b" || !compacted.Visible(gotOrd5) {
		t.Fatalf("ByOrdinal(5) = %q visible=%v, want live \"b\"", gotOrd5.ID().Bytes(), compacted.Visible(gotOrd5))
	}
}

func TestCompactPrefixFullRootDropsTombstones(t *testing.T) {
	g1 := mustPutGen(t, nil, "x", 1, 1, 1)
	g2 := mustPutGen(t, g1, "y", 2, 2, 1)
	g1.Release()
	g3 := mustDeleteGen(t, g2, "x")
	g2.Release()

	compacted, err := CompactPrefix(g3, nil)
	g3.Release()
	if err != nil {
		t.Fatalf("CompactPrefix root: %v", err)
	}
	defer compacted.Release()

	if compacted.Parent() != nil || compacted.Depth() != 1 {
		t.Fatalf("root compaction parent=%p depth=%d, want nil/1", compacted.Parent(), compacted.Depth())
	}
	if compacted.SegmentLen() != 1 {
		t.Fatalf("segment len = %d, want 1 (tombstone dropped)", compacted.SegmentLen())
	}
	if _, found := compacted.Lookup(bytesView([]byte("x"))); found {
		t.Fatal("dropped tombstone for \"x\" still present after root compaction")
	}
	assertRecordLookup(t, compacted, "y", false, 2)
}

func TestCompactPrefixAllDeletedReturnsEmptyRoot(t *testing.T) {
	g1 := mustPutGen(t, nil, "only", 1, 1, 1)
	g2 := mustDeleteGen(t, g1, "only")
	g1.Release()

	compacted, err := CompactPrefix(g2, nil)
	g2.Release()
	if err != nil {
		t.Fatalf("CompactPrefix all deleted: %v", err)
	}
	defer compacted.Release()

	if compacted.Parent() != nil || compacted.Depth() != 1 || compacted.SegmentLen() != 0 {
		t.Fatalf("empty root parent=%p depth=%d seg=%d", compacted.Parent(), compacted.Depth(), compacted.SegmentLen())
	}
}

func TestSelectCompactionAnchorBoundsChainDepth(t *testing.T) {
	var cur *Generation
	var maxDepth uint32
	for i := 0; i < 2000; i++ {
		next := mustPutGen(t, cur, fmt.Sprintf("k-%05d", i), float32(i), uint32(i+1), 1)
		if cur != nil {
			cur.Release()
		}
		cur = next
		if anchor, ok := SelectCompactionAnchor(cur); ok {
			compacted, err := CompactPrefix(cur, anchor)
			if err != nil {
				t.Fatalf("CompactPrefix at %d: %v", i, err)
			}
			cur.Release()
			cur = compacted
		}
		if cur.Depth() > maxDepth {
			maxDepth = cur.Depth()
		}
	}
	defer cur.Release()

	if maxDepth > 32 {
		t.Fatalf("max generation depth = %d, want <= 32", maxDepth)
	}
	for _, idx := range []int{0, 17, 500, 1999} {
		assertRecordLookup(t, cur, fmt.Sprintf("k-%05d", idx), false, float32(idx))
	}
}

func TestGenerationReleaseIterativeDeepChain(t *testing.T) {
	// Build an uncompacted chain of 2000 generations and release iteratively
	// without triggering deep recursion.
	var cur *Generation
	for i := 0; i < 2000; i++ {
		next := mustPutGen(t, cur, fmt.Sprintf("d-%05d", i), float32(i), uint32(i+1), 1)
		if cur != nil {
			cur.Release()
		}
		cur = next
	}
	if cur.Depth() != 2000 {
		t.Fatalf("depth = %d, want 2000", cur.Depth())
	}
	cur.Release()
}

func assertRecordLookup(t *testing.T, gen *Generation, id string, wantTombstone bool, wantVal float32) {
	t.Helper()
	ref, found := gen.Lookup(bytesView([]byte(id)))
	if !found {
		t.Fatalf("Lookup(%q) not found", id)
	}
	if ref.Tombstone() != wantTombstone {
		t.Fatalf("Lookup(%q) tombstone=%v, want %v", id, ref.Tombstone(), wantTombstone)
	}
	if !wantTombstone && ref.Vector().At(0) != wantVal {
		t.Fatalf("Lookup(%q) val=%v, want %v", id, ref.Vector().At(0), wantVal)
	}
}
