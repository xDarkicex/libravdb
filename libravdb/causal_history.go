package libravdb

import (
	"context"
	"fmt"
	"maps"
	"math"
)

// Nodes are append-only. Index zero is the implicit origin. Breadth-first
// insertion makes the arena double as a queue and fixes parent indices.
type lineageNode struct {
	parent, hops int
	id           string
	trace        any
}

func indexedLineage(ctx context.Context, adj map[string][]temporalEvent, origin string, depth int64, budget *mixedGraphRead, projection temporalReadProjection) ([]virtualSQLRow, error) {
	nodes := []lineageNode{{id: origin}}
	var out []virtualSQLRow
	for i := 0; i < len(nodes); i++ {
		p := nodes[i]
		if int64(p.hops) >= depth {
			continue
		}
		for _, e := range adj[p.id] {
			h := p.hops + 1
			cost := h + 1
			if projection.compact {
				cost = 1
			}
			if err := budget.charge(ctx, cost); err != nil {
				return nil, err
			}
			nodes = append(nodes, lineageNode{i, h, e.dst, e.trace})
			if projection.compact {
				out = append(out, virtualSQLRow{ID: e.dst, Values: map[string]any{
					"origin": origin, "node_index": int64(len(nodes) - 1), "parent_index": int64(i), "target": e.dst, "hops": int64(h), "provenance": e.trace,
				}})
				continue
			}
			if e.dst != *projection.target {
				continue
			}
			ids := make([]string, h+1)
			trace := make([]any, h)
			for k := len(nodes) - 1; k != 0; k = nodes[k].parent {
				node := nodes[k]
				ids[node.hops] = node.id
				trace[node.hops-1] = node.trace
			}
			ids[0] = origin
			values := maps.Clone(e.row.Values)
			if values == nil {
				values = make(map[string]any)
			}
			values["origin"], values["target"], values["hops"] = origin, e.dst, int64(h)
			values["path_ids"], values["path_provenance"] = ids, trace
			out = append(out, virtualSQLRow{ID: e.dst, Values: values})
		}
	}
	return out, nil
}

// causalDAG consumes distinct declared dependencies, independent of time.
// Only predecessors reachable from this origin contribute to indegrees.
func causalDAG(ctx context.Context, rows []virtualSQLRow, origin string, b *mixedGraphRead) ([]virtualSQLRow, error) {
	adj := make(map[string][]string)
	seen := make(map[[2]string]bool)
	for _, r := range rows {
		if err := b.charge(ctx, 1); err != nil {
			return nil, err
		}
		if kind, _ := r.lookup("", "change_kind"); kind == "removed" {
			continue
		}
		v, ok := r.lookup("", "cause_id")
		w, _ := r.lookup("", "event_id")
		dst, _ := w.(string)
		if !ok || dst == "" {
			return nil, fmt.Errorf("expected cause_id and event_id")
		}
		if v == nil || v == "" {
			continue
		}
		src, ok := v.(string)
		if !ok {
			return nil, fmt.Errorf("expected text cause_id")
		}
		key := [2]string{src, dst}
		if seen[key] {
			return nil, fmt.Errorf("duplicate dependency %q -> %q", src, dst)
		}
		seen[key] = true
		adj[src] = append(adj[src], dst)
	}
	type state struct {
		degree                  int
		paths, minHops, maxHops int64
	}
	root := &state{paths: 1}
	nodes := map[string]*state{origin: root}
	queue := []string{origin}
	for i := 0; i < len(queue); i++ {
		for _, dst := range adj[queue[i]] {
			if err := b.charge(ctx, 1); err != nil {
				return nil, err
			}
			if nodes[dst] == nil {
				nodes[dst] = &state{minHops: math.MaxInt64}
				queue = append(queue, dst)
			}
			nodes[dst].degree++
		}
	}
	if root.degree > 0 {
		return nil, fmt.Errorf("cycle in reachable causal DAG")
	}
	queue = queue[:1]
	for i := 0; i < len(queue); i++ {
		src := queue[i]
		p := nodes[src]
		for _, dst := range adj[src] {
			if err := b.charge(ctx, 1); err != nil {
				return nil, err
			}
			q := nodes[dst]
			var err error
			q.paths, err = addWalkCount(q.paths, p.paths)
			if err != nil {
				return nil, err
			}
			q.minHops = min(q.minHops, p.minHops+1)
			q.maxHops = max(q.maxHops, p.maxHops+1)
			q.degree--
			if q.degree == 0 {
				queue = append(queue, dst)
			}
		}
	}
	if len(queue) != len(nodes) {
		return nil, fmt.Errorf("cycle in reachable causal DAG")
	}
	out := make([]virtualSQLRow, 0, len(queue)-1)
	for _, id := range queue[1:] {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		p := nodes[id]
		out = append(out, virtualSQLRow{ID: id, Values: map[string]any{"origin": origin, "target": id, "min_hops": p.minHops, "max_hops": p.maxHops, "path_count": p.paths}})
	}
	return out, nil
}
