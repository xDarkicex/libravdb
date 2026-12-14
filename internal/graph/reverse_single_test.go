package graph

import "testing"

func TestReverseSingletonPromotion(t *testing.T) {
	graph, err := NewGraph(DefaultGraphConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	g := graph.(*graphStore)
	if err := g.AddEdgeWithStamp(nil, 1, 99, 2, 4, 123); err != nil {
		t.Fatal(err)
	}
	if e, ok := g.reverse.single(99); !ok || e.Target != 1 || e.GetStamp() != 123 || g.reverse.locator.Lookup(99) != nil {
		t.Fatal("expected inline singleton")
	}
	checkPromoted(t, g)
}

func checkPromoted(t *testing.T, g *graphStore) {
	t.Helper()
	if err := g.AddEdgeWithStamp(nil, 2, 99, 3, 5, 124); err != nil {
		t.Fatal(err)
	}
	if _, ok := g.reverse.single(99); ok || g.reverse.locator.Lookup(99) == nil {
		t.Fatal("not promoted")
	}
	checkInboundCount(t, g, 2)
	if err := g.DropNodeEdges(nil, 99); err != nil {
		t.Fatal(err)
	}
	checkInboundCount(t, g, 0)
}
func checkInboundCount(t *testing.T, g *graphStore, n int) {
	t.Helper()
	edges, err := g.InboundNeighbors(99)
	if err != nil || len(edges) != n {
		t.Fatal(edges, err)
	}
}
