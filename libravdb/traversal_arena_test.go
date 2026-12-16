package libravdb

import (
	"github.com/xDarkicex/libravdb/internal/graph"
	"reflect"
	"testing"
)

func BenchmarkTraversalArena(b *testing.B) {
	for _, mode := range []string{"Deep", "Wide", "Cycle"} {
		b.Run(mode, func(b *testing.B) {
			adj := make([][]graph.EdgeView, 257)
			for i := 1; i <= 256; i++ {
				from, to := i-1, i
				if mode == "Wide" {
					from = 0
				}
				if mode == "Cycle" {
					from %= 8
					to %= 8
					if i > 8 {
						break
					}
				}
				adj[from] = append(adj[from], graph.EdgeView{Edge: graph.Edge{Target: uint64(to)}})
			}
			minDepth := 256
			if mode != "Deep" {
				minDepth = 1
			}
			for b.Loop() {
				p, e := collectGraphJoinPaths(0, []EdgePlan{{Min: minDepth, Max: 256}}, 256, func(n uint64, _ int8) ([]graph.EdgeView, error) { return adj[n], nil })
				if e != nil || len(p) == 0 {
					b.Fatal(e)
				}
			}
		})
	}
}
func referenceGraphPaths(start uint64, edges []EdgePlan, maxHops int, neighbors graphPathNeighborFunc) (map[uint64]referencePath, error) {
	paths := make(map[uint64]referencePath)
	if len(edges) == 0 {
		return paths, nil
	}
	if maxHops <= 0 {
		maxHops = 1 << 20
	}
	queue := []referencePath{{node: start, nodes: []uint64{start}}}
	// BFS keeps the first path per (node, band, step). Mark it when
	// queued so converging paths never allocate duplicate histories.
	visited := map[[3]uint64]struct{}{{start, 0, 0}: {}}
	lastBand := len(edges) - 1
	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]
		if current.band < 0 || current.band >= len(edges) {
			continue
		}
		band := edges[current.band]

		if current.band == lastBand && current.step >= band.Min &&
			(current.node != start || current.band != 0 || current.step != 0 || band.Min <= 0) {
			if _, exists := paths[current.node]; !exists {
				paths[current.node] = current
			}
		}

		if current.step < band.Max && len(current.edges) < maxHops {
			neighborViews, err := neighbors(current.node, band.Dir)
			if err != nil {
				return nil, err
			}
			for _, view := range neighborViews {
				if !band.MatchesWithProperties(view.Edge, view.Properties) {
					continue
				}
				key := [3]uint64{view.Edge.Target, uint64(current.band), uint64(current.step + 1)}
				if _, seen := visited[key]; seen {
					continue
				}
				visited[key] = struct{}{}
				nodes := make([]uint64, len(current.nodes)+1)
				copy(nodes, current.nodes)
				nodes[len(current.nodes)] = view.Edge.Target
				pathEdges := make([]graph.EdgeView, len(current.edges)+1)
				copy(pathEdges, current.edges)
				pathEdges[len(current.edges)] = view
				next := referencePath{
					node:  view.Edge.Target,
					band:  current.band,
					step:  current.step + 1,
					nodes: nodes,
					edges: pathEdges,
				}
				queue = append(queue, next)
			}
		}

		// A path band may transition without consuming another edge once its
		// minimum has been satisfied. This mirrors graph.BFSPattern and is
		// required for patterns such as [*1..3]-[:NEXT]->(end).
		if current.band < lastBand && current.step >= band.Min {
			nextKey := [3]uint64{current.node, uint64(current.band + 1), 0}
			if _, seen := visited[nextKey]; !seen {
				visited[nextKey] = struct{}{}
				next := current
				next.band++
				next.step = 0
				queue = append(queue, next)
			}
		}
	}
	return paths, nil
}

type referencePath struct {
	node       uint64
	band, step int
	nodes      []uint64
	edges      []graph.EdgeView
}

func TestTraversalArenaParity(t *testing.T) {
	for mask := 0; mask < 512; mask++ {
		var adj [3][]graph.EdgeView
		for i := 0; i < 9; i++ {
			if mask&(1<<i) != 0 {
				adj[i/3] = append(adj[i/3], graph.EdgeView{Edge: graph.Edge{Target: uint64(i % 3), Weight: float32(i + 1)}, Properties: []byte{byte(i)}})
			}
		}
		neighbors := func(n uint64, _ int8) ([]graph.EdgeView, error) { return adj[n], nil }
		for _, bands := range [][]EdgePlan{{{Min: 0, Max: 4}}, {{Min: 1, Max: 2}, {Min: 0, Max: 2}}, {{Min: 2, Max: 3}, {Min: 1, Max: 3}}} {
			for limit := 1; limit <= 5; limit++ {
				want, _ := referenceGraphPaths(0, bands, limit, neighbors)
				got, err := collectGraphJoinPaths(0, bands, limit, neighbors)
				if err != nil || len(got) != len(want) {
					t.Fatalf("mask %d limit %d: %v", mask, limit, err)
				}
				for id, p := range want {
					s, ok := got[id]
					if !ok {
						t.Fatal(id)
					}
					h := s.unpack()
					if !reflect.DeepEqual(p.nodes, h.nodes) || len(p.edges) != len(h.edges) || len(p.edges) > 0 && !reflect.DeepEqual(p.edges, h.edges) {
						t.Fatalf("mask %d limit %d terminal %d", mask, limit, id)
					}
				}
			}
		}
	}
}
