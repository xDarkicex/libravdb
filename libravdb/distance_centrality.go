package libravdb

import (
	"context"
	"fmt"
	"math/bits"
)

// DistanceCentrality describes outgoing, unweighted shortest paths.
// Harmonic is the sum of reciprocal distances. Closeness is adjusted
// for disconnected vertices using the Wasserman-Faust correction.
type DistanceCentrality struct {
	Reachable           int
	DistanceSum         uint64
	Harmonic, Closeness float64
}

func (s *DistanceCentrality) add(d int) {
	if d > 0 {
		s.Reachable++
		s.DistanceSum += uint64(d)
		s.Harmonic += 1 / float64(d)
	}
}
func (g *packedGraph) centrality(ctx context.Context) ([]DistanceCentrality, error) {
	scores := make([]DistanceCentrality, len(g.out))
	// Full-array scans per level are disproportionately expensive on
	// small graphs and long sparse chains. Use a queue for those cases.
	edges := 0
	for _, row := range g.out {
		edges += len(row)
	}
	if len(scores) < 128 || edges <= 4*len(scores) {
		if err := g.queueDistances(ctx, scores); err != nil {
			return nil, err
		}
	} else if err := g.packedDistances(ctx, scores); err != nil {
		return nil, err
	}
	for i, s := range scores {
		if s.Reachable != 0 {
			r := float64(s.Reachable)
			scores[i].Closeness = r * r / (float64(len(scores)-1) * float64(s.DistanceSum))
		}
	}
	return scores, nil
}

func (g *packedGraph) queueDistances(ctx context.Context, scores []DistanceCentrality) error {
	dist := make([]int, len(scores))
	queue := make([]int, 0, len(scores))
	for s := range scores {
		if err := ctx.Err(); err != nil {
			return err
		}
		clear(dist)
		dist[s] = 1
		queue = append(queue[:0], s)
		for head := 0; head < len(queue); head++ {
			i := queue[head]
			for _, j := range g.out[i] {
				if dist[j] == 0 {
					dist[j] = dist[i] + 1
					scores[s].add(dist[i])
					queue = append(queue, j)
				}
			}
		}
	}
	return nil
}
func (g *packedGraph) packedDistances(ctx context.Context, scores []DistanceCentrality) error {
	for start := 0; start < len(scores); start += 64 {
		_, err := g.walk(ctx, start, min(start+64, len(scores)), 0, len(scores)-1, func(d, _ int, mask uint64) {
			for mask != 0 {
				scores[start+bits.TrailingZeros64(mask)].add(d)
				mask &= mask - 1
			}
		})
		if err != nil {
			return err
		}
	}
	return nil
}

// DistanceCentralityAtLSN computes exact scores on the induced graph of
// records visible in collection at lsn, counting all outgoing edge kinds.
// Unreachable vertices contribute zero. Isolates receive zero for both scores.
func (db *Database) DistanceCentralityAtLSN(ctx context.Context, collection string, lsn uint64) (map[string]DistanceCentrality, error) {
	snap, err := db.SnapshotAtLSN(ctx, lsn)
	if err != nil {
		return nil, err
	}
	defer snap.Close()
	c, err := db.GetCollection(collection)
	if err != nil {
		return nil, err
	}
	graph, ok := c.GetGraph().(temporalGraphNeighbor)
	if !ok {
		return nil, fmt.Errorf("historical graph unavailable for %s", collection)
	}
	repo, ok := db.storage.(interface {
		GraphNodeIDForRecordVersion(string, string, uint32, uint64) (uint64, error)
	})
	if !ok {
		return nil, ErrHistoricalGraphIdentity
	}
	type key struct {
		id  string
		ord uint32
	}
	var keys []key
	filter := graphTraversalFilter(ctx)
	if err = c.ListVisibleAtLSN(ctx, lsn, func(r *Record) bool {
		if filter == nil || filter(c.name, r) {
			keys = append(keys, key{r.ID, r.Ordinal})
		}
		return true
	}); err != nil {
		return nil, err
	}
	g := packedGraph{out: make([][]int, len(keys)), ids: make([]uint64, len(keys)), measured: len(keys) < 1024}
	idx := make(map[uint64]int, len(keys))
	for i, k := range keys {
		name := c.name
		if c.shards != nil {
			name = c.getShard(k.id).name
		}
		id, e := repo.GraphNodeIDForRecordVersion(name, k.id, k.ord, lsn)
		if e != nil {
			return nil, fmt.Errorf("%w for %s: %w", ErrHistoricalGraphIdentity, k.id, e)
		}
		idx[id] = i
		g.ids[i] = id
	}
	for i, id := range g.ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		edges, e := graph.NeighborsAtLSNWithProperties(id, lsn)
		if e != nil {
			return nil, e
		}
		for _, edge := range edges {
			if j, ok := idx[edge.Edge.Target]; ok {
				g.out[i] = append(g.out[i], j)
			}
		}
	}
	scores, err := g.centrality(ctx)
	if err != nil {
		return nil, err
	}
	out := make(map[string]DistanceCentrality, len(keys))
	for i, k := range keys {
		out[k.id] = scores[i]
	}
	return out, nil
}
