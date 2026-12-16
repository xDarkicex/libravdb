package graph

import (
	"github.com/xDarkicex/libravdb/internal/storage"
	"math/rand"
	"runtime"
	"testing"
)

func BenchmarkCentralityTimeline(b *testing.B) {
	fixture := func() *graphStore {
		g := &graphStore{}
		// Node 1 has constant degree one. Node 2 gains and loses a fan-in.
		g.RecordEdgeAddLSN(0, 1, 1, 1, nil, 1)
		for i := uint64(1); i <= 4096; i++ {
			g.RecordEdgeAddLSN(i, 2, 1, 1, nil, i+1)
		}
		for i := uint64(1); i <= 4096; i++ {
			g.RecordEdgeRemoveLSN(i, 2, 1, 4097+i)
		}
		return g
	}

	for _, shape := range []string{"FanIn", "Spread"} {
		b.Run("Index"+shape, func(b *testing.B) {
			g := fixture()
			if shape == "Spread" {
				g = &graphStore{}
				for i := uint64(1); i <= 4096; i++ {
					g.RecordEdgeAddLSN(0, i, 1, 1, nil, i*10000)
				}
			}
			g.CentralityAtLSN(1, 2)
			for b.Loop() {
				t := g.buildDegreeTimeline()
				if t.maximum.latest() != 1 {
					b.Fatal("peak")
				}
			}
			var before, after runtime.MemStats
			var keep [24]*degreeTimeline
			runtime.GC()
			runtime.ReadMemStats(&before)
			for i := range keep {
				keep[i] = g.buildDegreeTimeline()
			}
			runtime.GC()
			runtime.ReadMemStats(&after)
			runtime.KeepAlive(keep)
			runtime.KeepAlive(g)
			b.ReportMetric(float64(int64(after.HeapAlloc)-int64(before.HeapAlloc))/float64(len(keep)), "retained-B/index")
		})
	}
	for _, name := range []string{"Cold", "Build", "Near", "Far", "Random", "Writes"} {
		b.Run(name, func(b *testing.B) {
			g := fixture()
			var i uint64
			if name != "Cold" && name != "Build" {
				g.CentralityAtLSN(1, 2)
				g.CentralityAtLSN(1, 3)
			}
			for b.Loop() {
				i++
				lsn := uint64(4097)
				switch name {
				case "Cold":
					g.centrality = temporalCentrality{}
				case "Build":
					g.centrality = temporalCentrality{}
					g.CentralityAtLSN(1, 2)
				case "Near":
					lsn += i % 2
				case "Far":
					lsn = 3 + (i%2)*4094
				case "Random":
					lsn = 1 + (i*7919)%8193
				case "Writes":
					lsn = 8193 + i
					if i%2 == 1 {
						g.RecordEdgeAddLSN(1, 2, 1, 1, nil, lsn)
					} else {
						g.RecordEdgeRemoveLSN(1, 2, 1, lsn)
					}
				}
				degree := int(lsn) - 1
				if lsn > 4097 {
					degree = 8193 - int(lsn)
				}
				if got := g.CentralityAtLSN(1, lsn); got != 1/float64(max(1, degree)) {
					b.Fatalf("LSN %d got %v", lsn, got)
				}
			}
		})
	}
}

func TestCentralityTimelineAgainstScan(t *testing.T) {
	g := &graphStore{}
	check := func(lsn uint64) {
		t.Helper()
		var inbound [13]int
		peak := 0
		for key, s := range g.temporalEdges {
			for _, v := range s.Versions {
				if v.BeginLSN <= lsn && (v.EndLSN == 0 || lsn < v.EndLSN) {
					inbound[key.Tgt]++
					peak = max(peak, inbound[key.Tgt])
					break
				}
			}
		}
		for node, n := range inbound {
			want := float64(n) / float64(max(1, peak))
			if got := g.CentralityAtLSN(uint64(node), lsn); got != want {
				t.Fatalf("LSN %d node %d got %v want %v (degrees %v)", lsn, node, got, want, inbound)
			}
		}
	}
	// Build historical gaps, same-commit replacements and parallel kinds
	// before the first read. Then exercise incremental updates at the same LSN.
	r := rand.New(rand.NewSource(123))
	for lsn := uint64(1); lsn <= 100; lsn++ {
		for j := 0; j < 10; j++ {
			src, tgt, kind := uint64(r.Intn(12)), uint64(r.Intn(12)), uint8(1+r.Intn(2))
			switch r.Intn(6) {
			case 0:
				g.RecordEdgeRemoveLSN(src, tgt, kind, lsn)
			case 1:
				g.recordEdgeCommitLSN(lsn, nil, nil, []storage.GraphNodeDropOp{{NodeID: src}})
			case 2:
				op := []storage.GraphEdgeOp{{Src: src, Tgt: tgt, Kind: kind}}
				g.recordEdgeCommitLSN(lsn, op, op, nil)
			default:
				g.RecordEdgeAddLSN(src, tgt, 1, kind, nil, lsn)
			}
			if lsn > 50 {
				check(lsn)
				check(uint64(r.Intn(int(lsn))))
			}
		}
		if lsn == 50 {
			check(0)
			check(50)
			check(49)
		}
	}
	for lsn := uint64(0); lsn < 102; lsn++ {
		check(lsn)
	}
	// Replay for a different key may arrive behind the timeline.
	g.RecordEdgeAddLSN(99, 12, 1, 1, nil, 7)
	check(100)
	check(6)
	check(7)
	check(^uint64(0))
}

func TestCentralityTimelineMaxTies(t *testing.T) {
	g := &graphStore{}
	g.CentralityAtLSN(0, 0)
	g.CentralityAtLSN(0, 1)
	for i := uint64(1); i <= 4; i++ {
		g.RecordEdgeAddLSN(i, 1, 1, 1, nil, i)
		g.RecordEdgeAddLSN(i, 2, 1, 1, nil, i)
	}
	g.RecordEdgeAddLSN(1, 3, 1, 1, nil, 4)
	g.RecordEdgeRemoveLSN(1, 1, 1, 5)
	g.RecordEdgeRemoveLSN(1, 2, 1, 6)
	g.RecordEdgeAddLSN(1, 2, 2, 1, nil, 6)
	g.RecordEdgeRemoveLSN(2, 2, 1, 7)
	for _, tc := range []struct {
		lsn  uint64
		want float64
	}{{4, .25}, {5, .25}, {6, .25}, {7, 1.0 / 3}, {0, 0}, {7, 1.0 / 3}} {
		if got := g.CentralityAtLSN(3, tc.lsn); got != tc.want {
			t.Fatalf("%d got %v want %v", tc.lsn, got, tc.want)
		}
	}
}

func BenchmarkCentralityTwoScans(b *testing.B) {
	g := &graphStore{}
	g.RecordEdgeAddLSN(0, 1, 1, 1, nil, 1)
	for i := uint64(1); i <= 4096; i++ {
		g.RecordEdgeAddLSN(i, 2, 1, 1, nil, i+1)
	}
	for i := uint64(1); i <= 4096; i++ {
		g.RecordEdgeRemoveLSN(i, 2, 1, 4097+i)
	}
	for b.Loop() {
		counts := make(map[uint64]int)
		for _, lsn := range []uint64{2, 4097} {
			clear(counts)
			peak := 0
			for k, s := range g.temporalEdges {
				if _, ok := visibleEdgeVersion(s, lsn); ok {
					counts[k.Tgt]++
					peak = max(peak, counts[k.Tgt])
				}
			}
			if peak != int(lsn-1) || counts[1] != 1 {
				b.Fatal(peak)
			}
		}
	}
}

func TestCentralityDenseWidths(t *testing.T) {
	for _, keys := range []int{32767, 32768} {
		g := &graphStore{}
		// The final target has one edge. All the others point to node 2.
		start := ^uint64(0) - 20
		for i := 1; i < keys; i++ {
			g.RecordEdgeAddLSN(uint64(i), 2, 1, 1, nil, start)
		}
		g.RecordEdgeAddLSN(0, 1, 1, 1, nil, start)
		g.RecordEdgeRemoveLSN(1, 2, 1, start+2)
		check := func(lsn uint64, n int) {
			t.Helper()
			if got := g.CentralityAtLSN(1, lsn); got != 1/float64(n) {
				t.Fatalf("keys %d LSN %d: %v want 1/%d", keys, lsn, got, n)
			}
		}
		check(start, keys-1)
		check(start+1, keys-1)
		if _, small := g.centrality.timeline.dense.(*denseDegrees[int16]); small != (keys == 32767) {
			t.Fatal("counter width")
		}
		check(start+2, keys-2)
		g.RecordEdgeAddLSN(1, 2, 2, 1, nil, start+2)
		check(start+2, keys-1)
		g.RecordEdgeRemoveLSN(2, 2, 1, start+3)
		check(start+3, keys-2)
		check(start+1, keys-1)
		if g.CentralityAtLSN(2, start-1) != 0 {
			t.Fatal("before start")
		}
	}
}

func TestCentralityDenseHistoryAgainstScan(t *testing.T) {
	g := &graphStore{}
	for i := uint64(0); i < 200; i++ {
		id := i % 4
		g.RecordEdgeAddLSN(i, id, 1, 1, nil, 10+i%7)
		g.RecordEdgeRemoveLSN(i, id, 1, 20+i%5)
		g.RecordEdgeAddLSN(i, id, 1, 1, nil, 30+i%3)
		g.RecordEdgeAddLSN(i, id, 2, 1, nil, 30+i%3)
	}
	check := func() {
		for lsn := uint64(0); lsn <= 40; lsn++ {
			var counts [6]int
			peak := 0
			for k, s := range g.temporalEdges {
				for _, v := range s.Versions {
					if v.BeginLSN <= lsn && (v.EndLSN == 0 || lsn < v.EndLSN) {
						counts[k.Tgt]++
						peak = max(peak, counts[k.Tgt])
					}
				}
			}
			for id, n := range counts {
				if got := g.CentralityAtLSN(uint64(id), lsn); got != float64(n)/float64(max(peak, 1)) {
					t.Fatalf("%d node %d got %v counts %v", lsn, id, got, counts)
				}
			}
		}
	}
	check()
	if g.centrality.timeline == nil || g.centrality.timeline.dense == nil {
		t.Fatal("expected dense index")
	}
	g.RecordEdgeAddLSN(501, 4, 1, 2, nil, 35)
	g.recordEdgeCommitLSN(36, nil, nil, []storage.GraphNodeDropOp{{NodeID: 2}})
	check()
	g.RecordEdgeAddLSN(500, 5, 1, 2, nil, 18)
	check()
}

func TestCentralitySparseSingleInsert(t *testing.T) {
	g := &graphStore{}
	for i := uint64(1); i <= 100; i++ {
		g.RecordEdgeAddLSN(0, i, 1, 1, nil, i<<50)
	}
	if g.CentralityAtLSN(1, 0) != 0 || g.CentralityAtLSN(100, 1<<50) != 0 || g.CentralityAtLSN(1, 1<<50) != 1 {
		t.Fatal("sparse boundary")
	}
	g.RecordEdgeAddLSN(999, 2, 1, 1, nil, 101<<50)
	if g.CentralityAtLSN(1, 101<<50) != 0.5 || g.CentralityAtLSN(1, 100<<50) != 1 {
		t.Fatal("shared initial history overwritten")
	}
	g.RecordEdgeRemoveLSN(999, 2, 1, 102<<50)
	if g.CentralityAtLSN(1, 102<<50) != 1 {
		t.Fatal("peak after remove")
	}
}

func TestCentralitySingleSnapshotAllocation(t *testing.T) {
	g := &graphStore{}
	// Include a self-loop and sources that are also targets.
	for i := uint64(0); i < 128; i++ {
		g.RecordEdgeAddLSN(i, i%8, 1, 1, nil, 10)
	}
	g.RecordEdgeRemoveLSN(0, 0, 1, 12)
	allocs := testing.AllocsPerRun(100, func() {
		g.centrality = temporalCentrality{}
		if g.CentralityAtLSN(0, 12) != 15.0/16 || g.CentralityAtLSN(1, 12) != 1 || g.CentralityAtLSN(100, 12) != 0 {
			t.Fatal("incorrect first snapshot")
		}
	})
	if allocs != 0 || g.centrality.timeline != nil {
		t.Fatalf("first snapshot allocated %v times or built a timeline", allocs)
	}
	g.RecordEdgeAddLSN(0, 0, 2, 1, nil, 12)
	if g.CentralityAtLSN(0, 12) != 1 || g.centrality.timeline != nil {
		t.Fatal("same-LSN update")
	}
	if g.CentralityAtLSN(0, 9) != 0 || g.centrality.timeline == nil || g.centrality.timeline.dense == nil {
		t.Fatal("backward promotion")
	}
	if g.CentralityAtLSN(0, 10) != 1 || g.CentralityAtLSN(0, 12) != 1 {
		t.Fatal("scores after promotion")
	}
}

func TestCentralitySingleSnapshotOverflow(t *testing.T) {
	g := &graphStore{}
	for i := uint64(1); i <= 8; i++ {
		g.RecordEdgeAddLSN(0, i, 1, 1, nil, 1)
	}
	if g.CentralityAtLSN(1, 2) != 1 {
		t.Fatal("first snapshot")
	}
	g.RecordEdgeAddLSN(0, 9, 1, 1, nil, 2)
	g.RecordEdgeAddLSN(1, 9, 1, 1, nil, 2)
	if g.CentralityAtLSN(1, 2) != 0.5 || g.CentralityAtLSN(9, 2) != 1 || g.centrality.timeline != nil {
		t.Fatal("ninth target")
	}
	if g.CentralityAtLSN(9, 1) != 0 || g.CentralityAtLSN(1, 1) != 1 || g.CentralityAtLSN(1, 2) != 0.5 {
		t.Fatal("sparse promotion")
	}
}
