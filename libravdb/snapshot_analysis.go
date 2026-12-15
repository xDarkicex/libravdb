package libravdb

import (
	"context"
	"fmt"
	"sort"
)

type snapshotLinks struct {
	out, weak map[string][]string
	degree    map[string]int
}

func analyzeSnapshots(ctx context.Context, rows []virtualSQLRow, args []any, b *mixedGraphRead) ([]virtualSQLRow, error) {
	var ids []string
	for _, a := range args {
		id, _ := a.(string)
		if id == "" {
			return nil, fmt.Errorf("expected text vertex IDs")
		}
		ids = append(ids, id)
	}
	groups := map[int64]*snapshotLinks{}
	var points []int64
	for _, r := range rows {
		if err := b.charge(ctx, 1); err != nil {
			return nil, err
		}
		var point int64
		if v, ok := r.lookup("", "snapshot_lsn"); ok {
			n, ok := toInt64(v)
			if !ok || n < 0 {
				return nil, fmt.Errorf("invalid snapshot_lsn")
			}
			point = n
		}
		a, _ := r.lookup("", "src")
		d, _ := r.lookup("", "dst")
		src, _ := a.(string)
		dst, _ := d.(string)
		if src == "" || dst == "" {
			return nil, fmt.Errorf("expected src and dst IDs")
		}
		g := groups[point]
		if g == nil {
			g = &snapshotLinks{make(map[string][]string), make(map[string][]string), make(map[string]int)}
			groups[point] = g
			points = append(points, point)
		}
		if len(ids) == 3 && src == ids[1] && dst == ids[2] {
			continue
		}
		g.out[src] = append(g.out[src], dst)
		g.weak[src] = append(g.weak[src], dst)
		g.weak[dst] = append(g.weak[dst], src)
		g.degree[dst]++
	}
	sort.Slice(points, func(i, j int) bool { return points[i] < points[j] })
	var out []virtualSQLRow
	for _, lsn := range points {
		g := groups[lsn]
		if len(ids) > 0 {
			origin := ids[0]
			queue := []string{origin}
			hops := map[string]int64{origin: 0}
			for i := 0; i < len(queue); i++ {
				src := queue[i]
				if err := b.charge(ctx, len(g.out[src])+1); err != nil {
					return nil, err
				}
				for _, dst := range g.out[src] {
					if _, ok := hops[dst]; ok {
						continue
					}
					hops[dst] = hops[src] + 1
					queue = append(queue, dst)
					out = append(out, virtualSQLRow{ID: dst, Values: map[string]any{"target": dst, "hops": hops[dst], "snapshot_lsn": lsn}})
				}
			}
		} else {
			metrics, err := g.metrics(ctx, b, lsn)
			if err != nil {
				return nil, err
			}
			out = append(out, metrics...)
		}
	}
	return out, nil
}

// Use the smallest vertex ID as a deterministic weak component label.
// PageRank redistributes dangling mass uniformly at every iteration.
func (g *snapshotLinks) metrics(ctx context.Context, b *mixedGraphRead, lsn int64) ([]virtualSQLRow, error) {
	nodes := make([]string, 0, len(g.weak))
	for id := range g.weak {
		nodes = append(nodes, id)
	}
	sort.Strings(nodes)
	component := map[string]string{}
	for _, id := range nodes {
		if _, ok := component[id]; ok {
			continue
		}
		component[id] = id
		q := []string{id}
		for i := 0; i < len(q); i++ {
			if err := b.charge(ctx, len(g.weak[q[i]])+1); err != nil {
				return nil, err
			}
			for _, v := range g.weak[q[i]] {
				if _, ok := component[v]; !ok {
					component[v] = id
					q = append(q, v)
				}
			}
		}
	}
	n := float64(len(nodes))
	rank, next := make(map[string]float64, len(nodes)), make(map[string]float64, len(nodes))
	for _, id := range nodes {
		rank[id] = 1 / n
	}
	const damping = 0.85
	for iter := 0; iter < 30; iter++ {
		clear(next)
		var dangling float64
		for _, id := range nodes {
			edges := g.out[id]
			if err := b.charge(ctx, len(edges)+1); err != nil {
				return nil, err
			}
			if len(edges) == 0 {
				dangling += rank[id]
				continue
			}
			share := damping * rank[id] / float64(len(edges))
			for _, v := range edges {
				next[v] += share
			}
		}
		for _, id := range nodes {
			next[id] += (1 - damping + damping*dangling) / n
		}
		rank, next = next, rank
	}
	var out []virtualSQLRow
	for _, id := range nodes {
		out = append(out, virtualSQLRow{ID: id, Values: map[string]any{"snapshot_lsn": lsn, "vertex_id": id, "component": component[id], "in_degree": int64(g.degree[id]), "out_degree": int64(len(g.out[id])), "pagerank": rank[id]}})
	}
	return out, nil
}
