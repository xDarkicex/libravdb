package libravdb

import (
	"context"
	"fmt"
	"maps"
	"sort"
	"strings"
)

type timedLink struct {
	src, dst, kind string
	at             int64
	raw            any
}

func timedLinks(ctx context.Context, rows []virtualSQLRow, b *mixedGraphRead, typed bool) ([]timedLink, error) {
	var axis temporalAxis
	links := make([]timedLink, 0, len(rows))
	for _, r := range rows {
		if err := b.charge(ctx, 1); err != nil {
			return nil, err
		}
		if v, _ := r.lookup("", "change_kind"); v == "removed" {
			continue
		}
		text := func(name string) string { v, _ := r.lookup("", name); s, _ := v.(string); return s }
		when, ok := r.lookup("", "event_time")
		if !ok {
			when, _ = r.lookup("", "snapshot_lsn")
		}
		t, err := axis.tick(when)
		if err != nil {
			return nil, err
		}
		l := timedLink{text("src"), text("dst"), text("event_kind"), t, when}
		if l.src == "" || l.dst == "" || typed && l.kind == "" {
			return nil, fmt.Errorf("missing event endpoint or kind")
		}
		links = append(links, l)
	}
	sort.SliceStable(links, func(i, j int) bool { return links[i].at < links[j].at })
	return links, nil
}

// Each step binds two variables to the endpoints of a typed event.
// Subsequent steps can refer to either endpoint of any earlier step.
func matchEventPattern(ctx context.Context, rows []virtualSQLRow, spec, window any, b *mixedGraphRead) ([]virtualSQLRow, error) {
	pattern, _ := spec.(string)
	limit, ok := cypherInteger(window)
	if !ok || limit < 0 {
		return nil, fmt.Errorf("expected nonnegative event window")
	}
	var steps [][]string
	names := map[string]bool{}
	for _, raw := range strings.Split(pattern, ",") {
		step := strings.Split(strings.TrimSpace(raw), ":")
		if len(step) != 3 || step[0] == "" || step[1] == "" || step[2] == "" {
			return nil, fmt.Errorf("expected source:kind:target")
		}
		step[0], step[2] = strings.ToLower(step[0]), strings.ToLower(step[2])
		if len(steps) > 0 && !names[step[0]] && !names[step[2]] {
			return nil, fmt.Errorf("disconnected event pattern")
		}
		for _, i := range []int{0, 2} {
			if step[i] == "started_at" || step[i] == "ended_at" || step[i] == "duration" {
				return nil, fmt.Errorf("reserved pattern variable %q", step[i])
			}
			names[step[i]] = true
		}
		steps = append(steps, step)
	}
	links, err := timedLinks(ctx, rows, b, true)
	if err != nil {
		return nil, err
	}
	type partial struct {
		vars        map[string]any
		start, last int64
		step        int
	}
	// Index pending extensions by the next required kind. If there are
	// no possible matches, avoid allocating any intermediate bindings.
	if !planEventPattern(links, steps, limit) {
		return nil, nil
	}
	active := make(map[string][]partial)
	var out []virtualSQLRow
	for _, l := range links {
		// Only extend matches from earlier events. Retain live prefixes
		// so alternative continuations are also reported.
		prev := active[l.kind]
		delete(active, l.kind)
		for i := -1; i < len(prev); i++ {
			if err := b.charge(ctx, 1); err != nil {
				return nil, err
			}
			p := partial{start: l.at}
			if i >= 0 {
				p = prev[i]
				if uint64(l.at)-uint64(p.start) > uint64(limit) {
					continue
				}
				active[l.kind] = append(active[l.kind], p)
				if p.last >= l.at {
					continue
				}
			}
			s := steps[p.step]
			if s[1] != l.kind || s[0] == s[2] && l.src != l.dst {
				continue
			}
			if v, ok := p.vars[s[0]]; ok && v != l.src {
				continue
			}
			if v, ok := p.vars[s[2]]; ok && v != l.dst {
				continue
			}
			if err := b.charge(ctx, len(p.vars)+2); err != nil {
				return nil, err
			}
			vals := maps.Clone(p.vars)
			if vals == nil {
				vals = map[string]any{"started_at": l.raw}
			}
			vals[s[0]], vals[s[2]] = l.src, l.dst
			if p.step+1 == len(steps) {
				vals["ended_at"], vals["duration"] = l.raw, l.at-p.start
				out = append(out, virtualSQLRow{Values: vals})
			} else {
				kind := steps[p.step+1][1]
				active[kind] = append(active[kind], partial{vals, p.start, l.at, p.step + 1})
			}
		}
	}
	return out, nil
}

type timeRoute struct {
	edge  timedLink
	prev  *timeRoute
	start int64
	hops  int
}

// Scan one timestamp at a time. An earlier arrival dominates for earliest
// routes. For fastest routes keep the latest departure for future extensions
// separately from the shortest duration already reported for each target.
func temporalRoutes(ctx context.Context, rows []virtualSQLRow, origin string, mode any, b *mixedGraphRead) ([]virtualSQLRow, error) {
	if mode != "earliest" && mode != "fastest" {
		return nil, fmt.Errorf("route mode must be earliest or fastest")
	}
	links, err := timedLinks(ctx, rows, b, false)
	if err != nil {
		return nil, err
	}
	frontier, best := map[string]*timeRoute{}, map[string]*timeRoute{}
	var targets []string
	for i := 0; i < len(links); {
		j := i
		var batch []*timeRoute
		for j < len(links) && links[j].at == links[i].at {
			if err := b.charge(ctx, 1); err != nil {
				return nil, err
			}
			l := links[j]
			j++
			if l.dst == origin {
				continue
			}
			route := &timeRoute{edge: l, start: l.at, hops: 1}
			if l.src != origin {
				prev := frontier[l.src]
				if prev == nil {
					continue
				}
				route.start, route.hops, route.prev = prev.start, prev.hops+1, prev
			}
			batch = append(batch, route)
		}
		for _, r := range batch {
			id := r.edge.dst
			old := best[id]
			if old == nil {
				targets = append(targets, id)
			}
			if old == nil || mode == "fastest" && uint64(r.edge.at)-uint64(r.start) < uint64(old.edge.at)-uint64(old.start) {
				best[id] = r
			}
			if f := frontier[id]; f == nil || mode == "fastest" && r.start > f.start {
				frontier[id] = r
			}
		}
		i = j
	}
	var out []virtualSQLRow
	for _, id := range targets {
		r := best[id]
		if err := b.charge(ctx, r.hops+1); err != nil {
			return nil, err
		}
		duration, err := elapsedTicks(r.start, r.edge.at)
		if err != nil {
			return nil, err
		}
		ids := make([]string, r.hops+1)
		ids[0] = origin
		times := make([]any, r.hops)
		for p := r; p != nil; p = p.prev {
			ids[p.hops] = p.edge.dst
			times[p.hops-1] = p.edge.raw
		}
		out = append(out, virtualSQLRow{ID: id, Values: map[string]any{"target": id, "hops": int64(r.hops), "path_ids": ids, "path_times": times, "started_at": times[0], "ended_at": r.edge.raw, "duration": duration}})
	}
	return out, nil
}
