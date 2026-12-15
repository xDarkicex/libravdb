package libravdb

import (
	"container/heap"
	"context"
	"fmt"
	"math"
	"sort"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// TemporalVectorIndex is an immutable, caller-owned index over a retained
// interval. It can be shared by concurrent queries and does not follow writes.
type TemporalVectorIndex struct {
	db          *Database
	first, last uint64
	dimensions  int
	root        *versionTree
}

type versionPoint struct {
	id          string
	from, until uint64
	vector      []float32
}

type versionTree struct {
	minStart, maxEnd uint64
	axis             int
	split, leftMax   float32
	left, right      *versionTree
	points           []versionPoint
}

// TemporalNeighbor reports squared L2 distance and the clipped visibility
// interval. UntilLSN is exclusive; zero means visible at the upper bound.
type TemporalNeighbor struct {
	ID                string
	FromLSN, UntilLSN uint64
	Distance          float64
}

func finiteVector(v []float32) bool {
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return false
		}
	}
	return len(v) > 0
}

// BuildTemporalVectorIndex copies the visible vectors of one unsharded
// collection. It retains no storage pin after construction.
func (db *Database) BuildTemporalVectorIndex(ctx context.Context, collection string, first, last uint64) (*TemporalVectorIndex, error) {
	if first == 0 || first > last {
		return nil, fmt.Errorf("invalid index interval")
	}
	c, err := db.GetCollection(collection)
	if err != nil {
		return nil, err
	}
	if c.shards != nil {
		return nil, fmt.Errorf("temporal vector index requires an unsharded collection")
	}
	a, err := db.SnapshotAtLSN(ctx, first)
	if err != nil {
		return nil, err
	}
	defer a.Close()
	z, err := db.SnapshotAtLSN(ctx, last)
	if err != nil {
		return nil, err
	}
	defer z.Close()
	reader, ok := db.storage.(storage.TemporalRangeReader)
	if !ok {
		return nil, fmt.Errorf("version history unavailable")
	}
	idx := &TemporalVectorIndex{db: db, first: first, last: last, dimensions: c.Config().Dimension}
	var points []versionPoint
	var invalid error
	err = reader.ListVersionsBetween(c.name, first, last, func(v *storage.TemporalVersion) bool {
		if ctx.Err() != nil {
			return false
		}
		if len(v.Vector) == 0 {
			return true
		}
		if len(v.Vector) != idx.dimensions || !finiteVector(v.Vector) {
			invalid = fmt.Errorf("invalid vector for %q", v.ID)
			return false
		}
		end := v.EndLSN
		if end > last {
			end = 0
		}
		from := max(first, v.BeginLSN)
		if end == 0 || end > from {
			points = append(points, versionPoint{v.ID, from, end, cloneVector(v.Vector)})
		}
		return true
	})
	if err != nil {
		return nil, err
	}
	if invalid != nil {
		return nil, invalid
	}
	idx.root = buildVersionTree(ctx, points, 0)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return idx, nil
}

// Small candidate sets use a flat scan. Wider vectors split by version
// start for temporal locality; low-dimensional sets use spatial partitions.
func buildVersionTree(ctx context.Context, points []versionPoint, depth int) *versionTree {
	if len(points) == 0 || ctx.Err() != nil {
		return nil
	}
	n := &versionTree{minStart: math.MaxUint64, axis: -1}
	for _, p := range points {
		n.minStart = min(n.minStart, p.from)
		if p.until == 0 {
			n.maxEnd = math.MaxUint64
		} else {
			n.maxEnd = max(n.maxEnd, p.until)
		}
	}
	n.axis = planVectorPartition(points, depth)
	// Identical lifetimes cannot be separated by time. Use a balanced
	// spatial partition without sorting wide records at every level.
	if n.axis == timePartition && len(points[0].vector) > 32 {
		if mid, same := n.splitUniformVersions(points, depth); same {
			if mid == 0 {
				n.points = points
				return n
			}
			n.left = buildVersionTree(ctx, points[:mid], depth+1)
			n.right = buildVersionTree(ctx, points[mid:], depth+1)
			return n
		}
	}
	if n.axis == flatPartition {
		n.points = points
		return n
	}
	mid := len(points) / 2
	if n.axis >= 0 {
		sort.Slice(points, func(i, j int) bool { return points[i].vector[n.axis] < points[j].vector[n.axis] })
		n.split = points[mid].vector[n.axis]
		n.leftMax = points[mid-1].vector[n.axis]
	} else {
		sort.Slice(points, func(i, j int) bool { return points[i].from < points[j].from })
	}
	n.left = buildVersionTree(ctx, points[:mid], depth+1)
	n.right = buildVersionTree(ctx, points[mid:], depth+1)
	return n
}

// Return a flat leaf for an uninformative or very skewed split.
func (n *versionTree) splitUniformVersions(points []versionPoint, depth int) (int, bool) {
	first := points[0]
	axis := depth % len(first.vector)
	lo, hi := first.vector[axis], first.vector[axis]
	for _, p := range points[1:] {
		if p.from != first.from || p.until != first.until {
			return 0, false
		}
		x := p.vector[axis]
		if x < lo {
			lo = x
		} else if x > hi {
			hi = x
		}
	}
	// Below 256 wide vectors the extra spatial partition costs more to
	// build than it saves on clustered scans.
	if len(points) <= 256 || lo == hi {
		return 0, true
	}
	pivot := (float64(lo) + float64(hi)) / 2
	mid := 0
	for i, p := range points {
		x := p.vector[axis]
		if float64(x) <= pivot {
			if x > lo {
				lo = x
			}
			points[mid], points[i] = points[i], points[mid]
			mid++
		} else {
			if x < hi {
				hi = x
			}
		}
	}
	if min(mid, len(points)-mid) < len(points)/8 {
		return 0, true
	}
	n.axis, n.leftMax, n.split = axis, lo, hi
	return mid, true
}

type neighborHeap []TemporalNeighbor

func (h neighborHeap) Len() int { return len(h) }
func (h neighborHeap) Less(i, j int) bool {
	return worseNeighbor(h[i], h[j])
}

func worseNeighbor(a, b TemporalNeighbor) bool {
	if a.Distance != b.Distance {
		return a.Distance > b.Distance
	}
	if a.ID != b.ID {
		return a.ID > b.ID
	}
	return a.FromLSN > b.FromLSN
}
func (h neighborHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *neighborHeap) Push(v any)   { *h = append(*h, v.(TemporalNeighbor)) }
func (h *neighborHeap) Pop() any     { a := *h; v := a[len(a)-1]; *h = a[:len(a)-1]; return v }

// Nearest returns exact top-k neighbors at a retained commit.
func (idx *TemporalVectorIndex) Nearest(ctx context.Context, at uint64, q []float32, k int) ([]TemporalNeighbor, error) {
	if at < idx.first || at > idx.last || k <= 0 {
		return nil, fmt.Errorf("invalid snapshot or k")
	}
	pin, err := idx.db.SnapshotAtLSN(ctx, at)
	if err != nil {
		return nil, err
	}
	defer pin.Close()
	return idx.search(ctx, at, q, k, math.Inf(1))
}

// Neighborhood returns all version intervals within a squared L2 threshold.
func (idx *TemporalVectorIndex) Neighborhood(ctx context.Context, q []float32, maxSquaredDistance float64) ([]TemporalNeighbor, error) {
	if maxSquaredDistance < 0 || math.IsNaN(maxSquaredDistance) {
		return nil, fmt.Errorf("invalid radius")
	}
	return idx.search(ctx, 0, q, 0, maxSquaredDistance)
}

func (idx *TemporalVectorIndex) search(ctx context.Context, at uint64, q []float32, k int, limit float64) ([]TemporalNeighbor, error) {
	if len(q) != idx.dimensions || !finiteVector(q) {
		return nil, fmt.Errorf("invalid query vector")
	}
	hits, err := idx.collectNeighbors(ctx, at, q, k, limit, nil)
	if err != nil {
		return nil, err
	}
	sort.Sort(sort.Reverse(hits))
	return hits, nil
}

// collectNeighbors keeps an unsorted radius result or a bounded max-heap.
// Clustering reuses its radius buffer and only sorts the final component.
func (idx *TemporalVectorIndex) collectNeighbors(ctx context.Context, at uint64, q []float32, k int, limit float64, hits neighborHeap) (neighborHeap, error) {
	var visit func(*versionTree)
	visit = func(n *versionTree) {
		if n == nil || ctx.Err() != nil || at != 0 && (at < n.minStart || at >= n.maxEnd) {
			return
		}
		if n.points == nil {
			a, b := n.left, n.right
			var delta float64
			if n.axis >= 0 {
				// The far subtree is separated from q by at least one
				// coordinate gap. Its square is a lower bound on squared L2.
				x := q[n.axis]
				if x > n.leftMax {
					a, b = b, a
					delta = float64(x) - float64(n.leftMax)
				} else {
					delta = float64(n.split) - float64(x)
				}
			}
			visit(a)
			if delta*delta <= limit {
				visit(b)
			}
			return
		}
		for i, p := range n.points {
			if i&255 == 0 && i != 0 && ctx.Err() != nil {
				return
			}
			if at != 0 && (p.from > at || p.until != 0 && p.until <= at) {
				continue
			}
			var dist float64
			for j, x := range p.vector {
				d := float64(x) - float64(q[j])
				dist += d * d
				if dist > limit {
					break
				}
			}
			if dist > limit {
				continue
			}
			hit := TemporalNeighbor{p.id, p.from, p.until, dist}
			if k == 0 {
				hits = append(hits, hit)
				continue
			}
			if len(hits) < k {
				hits = append(hits, hit)
				if len(hits) == k {
					heap.Init(&hits)
				}
			} else if worseNeighbor(hits[0], hit) {
				// A distance tie can still improve the ID or interval tie break.
				hits[0] = hit
				heap.Fix(&hits, 0)
			}
			if len(hits) == k {
				limit = hits[0].Distance
			}
		}
	}
	visit(idx.root)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return hits, nil
}

// ClustersAt groups visible records by connected components of the
// squared-L2 radius graph. A chain of nearby vectors can connect endpoints
// farther apart than the threshold. IDs and clusters are sorted by ID.
func (idx *TemporalVectorIndex) ClustersAt(ctx context.Context, at uint64, maxSquaredDistance float64) ([][]string, error) {
	if at < idx.first || at > idx.last || math.IsNaN(maxSquaredDistance) || maxSquaredDistance < 0 {
		return nil, fmt.Errorf("invalid snapshot or radius")
	}
	pin, err := idx.db.SnapshotAtLSN(ctx, at)
	if err != nil {
		return nil, err
	}
	defer pin.Close()
	records := map[string][]float32{}
	var visible func(*versionTree)
	visible = func(n *versionTree) {
		if n == nil || ctx.Err() != nil || at < n.minStart || at >= n.maxEnd {
			return
		}
		for i, p := range n.points {
			if i&255 == 0 && i != 0 && ctx.Err() != nil {
				return
			}
			if at >= p.from && (p.until == 0 || at < p.until) {
				records[p.id] = p.vector
			}
		}
		visible(n.left)
		visible(n.right)
	}
	visible(idx.root)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(records))
	for id := range records {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	assigned := make(map[string]bool, len(ids))
	var groups [][]string
	var hits neighborHeap
	for _, seed := range ids {
		if assigned[seed] {
			continue
		}
		assigned[seed] = true
		group := []string{seed}
		for i := 0; i < len(group) && len(assigned) < len(ids); i++ {
			hits, err = idx.collectNeighbors(ctx, at, records[group[i]], 0, maxSquaredDistance, hits[:0])
			if err != nil {
				return nil, err
			}
			for _, h := range hits {
				if !assigned[h.ID] {
					assigned[h.ID] = true
					group = append(group, h.ID)
				}
			}
		}
		sort.Strings(group)
		groups = append(groups, group)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return groups, nil
}
