package graph

import "testing"

func TestLaterBandShorterArrival(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	// Vertex 7 is first reached at step two in band 1 via 2, then at
	// step one via 5. Only the later arrival has enough hops to reach 8.
	for _, pair := range [][2]uint64{{1, 2}, {1, 3}, {3, 4}, {4, 5}, {2, 6}, {6, 7}, {5, 7}, {7, 8}} {
		kind := uint8(1)
		if pair[0] == 2 || pair[0] >= 5 {
			kind = 2
		}
		if err := g.AddEdge(&Txn{ID: 1}, pair[0], pair[1], 1, kind); err != nil {
			t.Fatal(err)
		}
	}
	edges := []EdgePlan{{Dir: 1, Min: 1, Max: 3, KindSet: NewKindSet(1)}, {Dir: 1, Min: 1, Max: 2, KindSet: NewKindSet(2)}}
	found := false
	err = g.BFSPattern(1, edges, 5, func(id uint64, band, step int) bool {
		if id == 8 && band == 1 && step == 2 {
			found = true
		}
		return true
	}, newHeapBitset(), newHeapFrontierBuf())
	if err != nil || !found {
		t.Fatal("missing later-band witness", err)
	}
}
