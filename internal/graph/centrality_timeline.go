package graph

import (
	"cmp"
	"slices"
	"sort"
)

type degreePoint struct {
	lsn    uint64
	degree int
}

type degreeHistory []degreePoint

func (h degreeHistory) latest() int {
	if len(h) == 0 {
		return 0
	}
	return h[len(h)-1].degree
}

func (h degreeHistory) at(lsn uint64) int {
	if len(h) == 0 || h[len(h)-1].lsn <= lsn {
		return h.latest()
	}
	i := sort.Search(len(h), func(i int) bool { return h[i].lsn > lsn })
	return h[:i].latest()
}

// All changes at a commit boundary are visible together.
func (h degreeHistory) record(lsn uint64, n int) degreeHistory {
	if i := len(h) - 1; i >= 0 && h[i].lsn == lsn {
		h = h[:i]
	}
	if h.latest() == n {
		return h
	}
	return append(h, degreePoint{lsn, n})
}

type degreeEvent struct {
	lsn, target uint64
	delta       int
}

// Protected by temporalMu. Population[d] counts targets of positive degree d
// at the end of the timeline. One edge changes the maximum by at most one.
type degreeTimeline struct {
	dense interface {
		score(node, lsn uint64) float64
	}
	denseEnd   uint64
	targets    map[uint64]degreeHistory
	maximum    degreeHistory
	population []int
	last       uint64
}

func (t *degreeTimeline) apply(e degreeEvent) {
	h := t.targets[e.target]
	old := h.latest()
	next := old + e.delta
	if old > 0 {
		t.population[old]--
	}
	if next >= len(t.population) {
		t.population = append(t.population, 0)
	}
	if next > 0 {
		t.population[next]++
	}
	t.targets[e.target] = h.record(e.lsn, next)
	peak := t.maximum.latest()
	if next > peak {
		peak = next
	} else if old == peak && t.population[old] == 0 {
		peak--
	}
	t.maximum = t.maximum.record(e.lsn, peak)
	t.last = e.lsn
}

func (g *graphStore) buildDegreeTimeline() *degreeTimeline {
	edges := g.temporalEdges
	if t := g.degreeLayout.build(g); t != nil {
		return t
	}
	events := make([]degreeEvent, 0, len(edges))
	for key, s := range edges {
		for i, v := range s.Versions {
			// Adjacent versions change properties or weight but not degree.
			if i == 0 || s.Versions[i-1].EndLSN != v.BeginLSN {
				events = append(events, degreeEvent{v.BeginLSN, key.Tgt, 1})
			}
			if v.EndLSN != 0 && (i+1 == len(s.Versions) || s.Versions[i+1].BeginLSN != v.EndLSN) {
				events = append(events, degreeEvent{v.EndLSN, key.Tgt, -1})
			}
		}
	}
	counts := make(map[uint64]int)
	for _, e := range events {
		counts[e.target]++
	}
	// If each target changes only once, every event is its first insertion.
	// The maximum becomes one at the first event and never decreases.
	if len(events) > 0 && len(counts) == len(events) {
		points := make(degreeHistory, len(events))
		t := &degreeTimeline{targets: make(map[uint64]degreeHistory, len(events)), population: []int{0, len(events)}}
		first := events[0].lsn
		for i, e := range events {
			if e.lsn < first {
				first = e.lsn
			}
			t.last = max(t.last, e.lsn)
			points[i] = degreePoint{e.lsn, 1}
			t.targets[e.target] = points[i : i+1 : i+1]
		}
		t.maximum = degreeHistory{{first, 1}}
		return t
	}
	slices.SortFunc(events, func(a, b degreeEvent) int {
		if c := cmp.Compare(a.lsn, b.lsn); c != 0 {
			return c
		}
		return cmp.Compare(b.delta, a.delta)
	})
	// Bound preallocation by actual commit boundaries. A batch of thousands
	// of changes for one target can still produce only one history point.
	commits := 0
	for i, e := range events {
		if i == 0 || events[i-1].lsn != e.lsn {
			commits++
		}
	}
	// Share one allocation for the initial per-target histories. Full slice
	// expressions keep appends from spilling into the next target's range.
	total, largest := 0, 0
	for _, n := range counts {
		total += min(n, commits)
		largest = max(largest, n)
	}
	points := make(degreeHistory, total)
	t := &degreeTimeline{
		targets:    make(map[uint64]degreeHistory, len(counts)),
		population: make([]int, 1, min(largest, len(edges))+1),
	}
	// Many independent targets often share a small, stable maximum.
	if len(counts) < 16 {
		t.maximum = make(degreeHistory, 0, commits)
	}
	for id, n := range counts {
		size := min(n, commits)
		t.targets[id] = points[:0:size]
		points = points[size:]
	}
	for _, e := range events {
		t.apply(e)
	}
	return t
}

// Dense histories store one inbound count per target and LSN, plus the
// maximum at each LSN. The ordinary timeline handles writes at or after end.
type denseDegrees[T int16 | int32] struct {
	start   uint64
	targets map[uint64][]T
	maximum []T
}

func (d *denseDegrees[T]) score(node, lsn uint64) float64 {
	if lsn < d.start {
		return 0
	}
	i := lsn - d.start
	row := d.targets[node]
	if row == nil || d.maximum[i] == 0 {
		return 0
	}
	return float64(row[i]) / float64(d.maximum[i])
}

// Track only small target sets. Once full, use the sparse index.
type degreeShape struct {
	ids        [8]uint64
	n          int
	start, end uint64
}

func (p *degreeShape) observe(id, lsn uint64) {
	if p.n == 0 || lsn < p.start {
		p.start = lsn
	}
	p.end = max(p.end, lsn)
	if !slices.Contains(p.ids[:p.n], id) {
		if p.n == len(p.ids) {
			p.n = -1
			return
		}
		p.ids[p.n] = id
		p.n++
	}
}

// Use a difference array for a small set of targets in a dense range.
// Bound the entire allocation by edge count, never by an unchecked LSN.
func (p *degreeShape) build(g *graphStore) *degreeTimeline {
	edges := g.temporalEdges
	n, start, end := p.n, p.start, p.end
	if n <= 0 || len(edges) < 64 || len(edges) > 1<<30 || len(edges) > int(^uint(0)>>1)/8 || end-start >= uint64(8*len(edges)/(n+1)) {
		return nil
	}
	// Each key contributes at most one net transition at any boundary,
	// so both signed differences and prefix counts fit the chosen width.
	if len(edges) <= 32767 {
		return denseTimeline[int16](p, &g.temporalHeads)
	}
	return denseTimeline[int32](p, &g.temporalHeads)
}

func denseTimeline[T int16 | int32](p *degreeShape, heads *temporalAdjacency) *degreeTimeline {
	n, start, end := p.n, p.start, p.end
	width := int(end-start) + 1
	data := make([]T, width*(n+1))
	d := &denseDegrees[T]{start: start, targets: make(map[uint64][]T, n), maximum: data[:width]}
	for i, id := range p.ids[:n] {
		d.targets[id] = data[(i+1)*width : (i+2)*width]
	}
	// Each stored key contributes exactly once, at its target, even when
	// the kind supports undirected traversal or the edge is a self-loop.
	for id, row := range d.targets {
		for s := heads.head(id); s != nil; s = s.nextAt(id) {
			if s.key.Tgt != id {
				continue
			}
			for _, v := range s.Versions {
				row[v.BeginLSN-start]++
				if v.EndLSN != 0 {
					row[v.EndLSN-start]--
				}
			}
		}
	}
	t := &degreeTimeline{dense: d, denseEnd: end, last: end, targets: make(map[uint64]degreeHistory, n)}
	for id, row := range d.targets {
		var count T
		for i, delta := range row {
			count += delta
			row[i] = count
			d.maximum[i] = max(d.maximum[i], count)
		}
		if count > 0 {
			t.targets[id] = degreeHistory{{end, int(count)}}
		}
	}
	peak := int(d.maximum[width-1])
	t.population = make([]int, peak+1)
	for _, h := range t.targets {
		t.population[h.latest()]++
	}
	t.maximum = degreeHistory{{end, peak}}
	return t
}
