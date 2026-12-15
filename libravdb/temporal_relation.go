package libravdb

import (
	"context"
	"fmt"
	"maps"
	"math"
	"sort"
	"time"
)

// A time axis uses either integer ticks (including commit LSNs) or instants.
// Keeping integers out of float comparisons preserves adjacent 64-bit ticks.
type temporalAxis struct{ unit string }

func (a *temporalAxis) tick(v any) (int64, error) {
	unit := "ticks"
	var tick int64
	switch x := v.(type) {
	case time.Time:
		unit = "timestamp"
		tick = x.UnixNano()
		if !time.Unix(0, tick).Equal(x) {
			return 0, fmt.Errorf("timestamp outside nanosecond range")
		}
	case string:
		if n, ok := toInt64(x); ok {
			return a.tick(n)
		}
		instant, err := time.Parse(time.RFC3339Nano, x)
		if err != nil {
			return 0, fmt.Errorf("expected RFC3339 timestamp: %w", err)
		}
		return a.tick(instant)
	case float64:
		if x != math.Trunc(x) || math.Abs(x) > 1<<53 {
			return 0, fmt.Errorf("expected exact integer time")
		}
		tick = int64(x)
	default:
		n, ok := cypherInteger(v)
		if !ok {
			return 0, fmt.Errorf("expected integer or timestamp, got %T", v)
		}
		tick = n
	}
	if a.unit != "" && a.unit != unit {
		return 0, fmt.Errorf("cannot mix timestamps with integer time")
	}
	a.unit = unit
	return tick, nil
}

func (db *Database) temporalRelation(ctx context.Context, name string, args []any) ([]virtualSQLRow, error) {
	arity := len(args)
	valid := arity == 2
	switch name {
	case "TEMPORAL_PATHS", "CAUSAL_LINEAGE":
		valid = valid || arity == 3
	case "TEMPORAL_ROUTES", "EVENT_PATTERN":
		valid = arity == 3
	case "GRAPH_REACH":
		valid = valid || arity == 4
	case "GRAPH_METRICS":
		valid = arity == 1
	}
	if !valid {
		return nil, fmt.Errorf("invalid %s arguments", name)
	}
	source, ok := args[0].(string)
	if !ok {
		return nil, fmt.Errorf("%s expects a CTE name", name)
	}
	rows, ok := virtualCTEsFromContext(ctx)[virtualCTEName(source)]
	if !ok {
		return nil, fmt.Errorf("unknown temporal CTE %q", source)
	}
	if name == "VALID_AT" {
		return validAtRows(ctx, rows, args[1])
	}
	if name == "TEMPORAL_STATS" || name == "IMPACT_AT" {
		return summarizeObservations(ctx, rows, args[1], name == "IMPACT_AT")
	}
	budget := mixedGraphReadFrom(ctx)
	if budget == nil {
		if db.config.cypherMultiPathWork <= 0 {
			return nil, fmt.Errorf("%s requires WithCypherMultiPathMatch", name)
		}
		budget = &mixedGraphRead{work: db.config.cypherMultiPathWork}
	}
	switch name {
	case "EVENT_PATTERN":
		return matchEventPattern(ctx, rows, args[1], args[2], budget)
	case "GRAPH_REACH", "GRAPH_METRICS":
		return analyzeSnapshots(ctx, rows, args[1:], budget)
	}
	origin, ok := args[1].(string)
	if !ok || origin == "" {
		return nil, fmt.Errorf("%s requires a nonempty origin ID", name)
	}
	depth := int64(len(rows))
	if name == "TEMPORAL_ROUTES" {
		return temporalRoutes(ctx, rows, origin, args[2], budget)
	}
	if len(args) == 3 {
		depth, ok = cypherInteger(args[2])
		if !ok || depth < 1 {
			return nil, fmt.Errorf("expected positive maximum depth")
		}
	}
	return walkTemporalEvents(ctx, rows, origin, depth, name == "CAUSAL_LINEAGE", budget)
}

func validAtRows(ctx context.Context, rows []virtualSQLRow, at any) ([]virtualSQLRow, error) {
	var axis temporalAxis
	point, err := axis.tick(at)
	if err != nil {
		return nil, err
	}
	var out []virtualSQLRow
	for _, r := range rows {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		start, ok := r.lookup("", "valid_from")
		if !ok {
			return nil, fmt.Errorf("VALID_AT requires valid_from")
		}
		lo, err := axis.tick(start)
		if err != nil {
			return nil, err
		}
		end, _ := r.lookup("", "valid_until")
		if end != nil {
			hi, err := axis.tick(end)
			if err != nil {
				return nil, err
			}
			if hi <= lo {
				return nil, fmt.Errorf("valid_until must follow valid_from")
			}
			if point >= hi {
				continue
			}
		}
		if point >= lo {
			out = append(out, r)
		}
	}
	return out, nil
}

type temporalEvent struct {
	row       virtualSQLRow
	dst       string
	tick      int64
	trace     any
	embedding []float32
}

// Temporal walks follow strictly increasing event time. Explicit lineage
// follows cause IDs independently of arrival order (including late data).
func walkTemporalEvents(ctx context.Context, rows []virtualSQLRow, origin string, depth int64, lineage bool, budget *mixedGraphRead) ([]virtualSQLRow, error) {
	adjacency := make(map[string][]temporalEvent)
	var axis temporalAxis
	from, to := "src", "dst"
	if lineage {
		from, to = "cause_id", "event_id"
	}
	parents := make(map[string]string)
	for _, r := range rows {
		if err := budget.charge(ctx, 1); err != nil {
			return nil, err
		}
		if kind, _ := r.lookup("", "change_kind"); kind == "removed" {
			continue
		}
		v, hasSource := r.lookup("", from)
		w, _ := r.lookup("", to)
		src, _ := v.(string)
		dst, _ := w.(string)
		if dst == "" || !hasSource {
			return nil, fmt.Errorf("expected %s and %s IDs", from, to)
		}
		e := temporalEvent{row: r, dst: dst}
		if lineage {
			if _, exists := parents[dst]; exists {
				return nil, fmt.Errorf("duplicate event_id %q", dst)
			}
			parents[dst] = src
			e.trace, _ = r.lookup("", "provenance")
			if v == nil || v == "" {
				continue
			}
		} else {
			instant, ok := r.lookup("", "event_time")
			if !ok {
				instant, _ = r.lookup("", "snapshot_lsn")
			}
			tick, err := axis.tick(instant)
			if err != nil {
				return nil, err
			}
			e.tick = tick
			e.trace = instant
			if v, exists := r.lookup("", "embedding"); exists && v != nil {
				e.embedding = vectorOperand(v)
				if !finiteVector(e.embedding) {
					return nil, fmt.Errorf("invalid event embedding")
				}
			}
		}
		if src == "" {
			return nil, fmt.Errorf("expected nonempty %s", from)
		}
		adjacency[src] = append(adjacency[src], e)
	}
	if lineage {
		// Each event has one parent. A reachable cycle must include the
		// origin, even when the output depth stops before its closing edge.
		for id := parents[origin]; id != ""; {
			if err := budget.charge(ctx, 1); err != nil {
				return nil, err
			}
			if id == origin {
				return nil, fmt.Errorf("cycle in causal lineage at %q", origin)
			}
			// A cycle upstream of the origin is not reachable from it.
			parent := parents[id]
			delete(parents, id)
			id = parent
		}
	} else {
		for _, edges := range adjacency {
			sort.SliceStable(edges, func(i, j int) bool { return edges[i].tick < edges[j].tick })
		}
	}
	type path struct {
		ids      []string
		last     int64
		trace    []any
		previous []float32
		drift    float64
		missing  bool
	}
	queue := []path{{ids: []string{origin}}}
	var out []virtualSQLRow
	for len(queue) > 0 {
		p := queue[0]
		queue = queue[1:]
		edges := adjacency[p.ids[len(p.ids)-1]]
		if !lineage && len(p.ids) > 1 {
			edges = edges[sort.Search(len(edges), func(i int) bool { return edges[i].tick > p.last }):]
		}
		for _, e := range edges {
			if err := budget.charge(ctx, len(p.ids)+1); err != nil {
				return nil, err
			}

			ids := make([]string, len(p.ids)+1)
			copy(ids, p.ids)
			ids[len(p.ids)] = e.dst
			values := maps.Clone(e.row.Values)
			values["origin"] = origin
			values["target"] = e.dst
			values["hops"] = int64(len(p.ids))
			values["path_ids"] = ids
			trace := make([]any, len(p.trace)+1)
			copy(trace, p.trace)
			trace[len(p.trace)] = e.trace
			next := path{ids: ids, last: e.tick, trace: trace, previous: e.embedding, drift: p.drift, missing: p.missing || e.embedding == nil}
			if !lineage {
				values["vector_drift"] = nil
			}
			if !lineage && !next.missing {
				if p.previous != nil {
					if len(p.previous) != len(e.embedding) {
						return nil, fmt.Errorf("event vector dimension mismatch")
					}
					for j, x := range p.previous {
						d := float64(x) - float64(e.embedding[j])
						next.drift += d * d
					}
				}
				values["vector_drift"] = next.drift
			}
			if lineage {
				values["path_provenance"] = trace
			} else {
				values["path_times"] = trace
			}
			out = append(out, virtualSQLRow{ID: e.dst, Values: values})
			if int64(len(p.ids)) < depth {
				queue = append(queue, next)
			}
		}
	}
	return out, nil
}
