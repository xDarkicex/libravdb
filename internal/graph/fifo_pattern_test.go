package graph

import "testing"

func TestFIFOPatternFixedPrefix(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 1
	g, err := NewGraph(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	b, err := g.GetBitset()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutBitset(b)
	f, err := g.GetFrontierBuf()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutFrontierBuf(f)

	// The first arrival at 5 in the last band is too early. The two-hop
	// arrival qualifies and the three-hop arrival adds no new capability.
	for _, e := range [][3]uint64{{1, 2, 1}, {2, 5, 2}, {2, 3, 2}, {3, 5, 2}, {3, 4, 2}, {4, 5, 2}, {5, 6, 2}, {6, 7, 2}} {
		if err := g.AddEdge(&Txn{ID: 1}, e[0], e[1], 1, uint8(e[2])); err != nil {
			t.Fatal(err)
		}
	}
	plan := []EdgePlan{{Min: 0, Max: 0}, {Min: 1, Max: 1, Dir: 1, KindSet: NewKindSet(1)}, {Min: 2, Max: 3, Dir: 1, KindSet: NewKindSet(2)}}
	var visits [4]int
	found := false
	err = g.BFSPattern(1, plan, 4, func(id uint64, band, step int) bool {
		if band == 2 {
			if id == 5 {
				visits[step]++
			}
			if id == 7 && step == 3 {
				found = true
			}
		}
		return true
	}, b, f)
	if err != nil || visits != [4]int{0, 1, 1, 0} || !found {
		t.Fatal(err, visits, found)
	}
	if b.states.root != nil || g.Stats().BitsetPoolSegments != 1 {
		t.Fatal("unnecessary sparse state")
	}

	// With a variable prefix the same vertex can arrive later with fewer
	// local steps. A reused bitset must forget its prior FIFO bound.
	plan[0].Max = 1
	b.BeginFIFOPattern(plan)
	if b.PatternKey(5, 2, 2) == b.PatternKey(5, 2, 3) {
		t.Fatal("collapsed later-band steps")
	}
	if b.Dominated(5, 2, 3) || b.Dominated(5, 2, 2) || !b.Dominated(5, 2, 3) || b.Err() != nil {
		t.Fatal("shorter arrival lost", b.Err())
	}
}
