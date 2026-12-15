package graph

import (
	"bytes"
	"path/filepath"
	"testing"
	"unsafe"
)

func TestAppendCursorRetireRefillAndSegment(t *testing.T) {
	if unsafe.Sizeof(EdgeTablePage{}) != 4032 || unsafe.Sizeof(EdgeTableHeader{}) != 32 {
		t.Fatal("page layout changed")
	}
	newStore := func() *graphStore {
		g, err := NewGraph(testConfig())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { g.Close() })
		return g.(*graphStore)
	}
	g := newStore()
	add := func(id int, props []byte) {
		if err := g.AddEdgeWithStampAndProperties(nil, 1, uint64(id+2), 1, 1, 1, props); err != nil {
			t.Fatal(err)
		}
	}
	// Place the next length prefix two bytes before the page boundary.
	first := bytes.Repeat([]byte{1}, EdgePropertyPageDataSize-6)
	large := bytes.Repeat([]byte{1}, EdgePropertyPageDataSize*2)
	add(0, first)
	add(1, large)
	for i := 2; i <= 2*EdgePageCapacity; i++ {
		add(i, nil)
	}
	for i := 2 * EdgePageCapacity; i >= EdgePageCapacity; i-- {
		if err := g.RemoveEdge(nil, 1, uint64(i+2), 1); err != nil {
			t.Fatal(err)
		}
	}
	const n = 111990
	for i := EdgePageCapacity; i < n; i++ {
		add(i, nil)
	}
	verify := func(s *graphStore) {
		views, err := s.NeighborsWithProperties(1)
		if err != nil || len(views) != n {
			t.Fatalf("degree %d: %v", len(views), err)
		}
		for i, v := range views {
			if v.Edge.Target != uint64(i+2) {
				t.Fatalf("edge %d target %d", i, v.Edge.Target)
			}
		}
		if !bytes.Equal(views[0].Properties, first) || !bytes.Equal(views[1].Properties, large) {
			t.Fatal("property span changed")
		}
	}
	verify(g)
	dir := t.TempDir()
	src, dst := filepath.Join(dir, "src"), filepath.Join(dir, "dst")
	if err := g.FlushToSegment(src); err != nil {
		t.Fatal(err)
	}
	if err := CompactSegment(src, dst); err != nil {
		t.Fatal(err)
	}
	loaded := newStore()
	if err := loaded.LoadFromSegment(dst); err != nil {
		t.Fatal(err)
	}
	verify(loaded)
}
