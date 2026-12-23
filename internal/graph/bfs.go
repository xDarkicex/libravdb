package graph

import (
	"sync/atomic"
	"unsafe"

	apexjson "github.com/xDarkicex/apexJSON/v2"
)

// VisitAction is invoked for each node during traversal.
// band is the edge band index (0..len(edges)-1), step is the hop count
// within that band. Return false to stop traversal early.
// Callers can check band == numBands-1 to identify final-band matches.
type VisitAction func(nodeID uint64, band int, step int) bool

// EdgePlan describes a single edge in a path pattern: its direction,
// how many consecutive hops it applies, and the minimum hop requirement.
// A MATCH path (a)-[e1]->{1,3}(b)-[e2]->(c) produces two EdgePlans:
// {Dir:1, Min:1, Max:3, KindSet:{1}}, {Dir:1, Min:1, Max:1, KindSet:{2}}.
type EdgePlan struct {
	Dir       int8          // 1=outbound, -1=inbound, 0=both
	_         [7]byte       // align following fields to 8-byte boundary
	KindSet   KindSet       // edge kind filter; zero value means no filtering
	Weight    WeightFilter  // optional edge-weight predicate
	Predicate EdgePredicate // optional full edge-property boolean predicate
	Min       int           // minimum hops (0 for ->*, 1 for ->+ or default)
	Max       int           // maximum hops (repeat count: 1 for default, large for ->+/->*)
}

// Matches applies the legacy fast-path filters and, when present, the full
// edge-property predicate. The filters are conjunctive: a bracket edge type
// remains an additional constraint when the property predicate contains OR.
func (p EdgePlan) Matches(edge Edge) bool {
	return p.MatchesWithProperties(edge, nil)
}

func (p EdgePlan) MatchesWithProperties(edge Edge, properties []byte) bool {
	if p.KindSet != (KindSet{}) && !p.KindSet.Has(edge.GetKind()) {
		return false
	}
	if !p.Weight.Matches(edge.Weight) {
		return false
	}
	return p.Predicate.MatchesWithProperties(edge, properties)
}

// BFS performs a lock-free breadth-first search starting from 'start'.
// It uses caller-provided off-heap bitset and frontier buffers to ensure
// zero heap allocations on the hot path.  Single-band (no pattern), so
// band is always 0 and step equals depth.
func (g *graphStore) BFS(start uint64, maxDepth int, visit VisitAction, bitset *Bitset, frontier *FrontierBuf) error {
	if g == nil {
		return ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	if maxDepth <= 0 {
		maxDepth = 1 << 20
	}
	bitset.Clear()
	frontier.Clear()

	if frontier.PushEntry(NodeDepth{NodeID: start}) {
		bitset.Set(start)
	}
	g.metrics.bfsCalls.Add(1)

	for !frontier.Empty() {
		if bitset.Err() != nil {
			return bitset.Err()
		}
		if frontier.Err() != nil {
			return frontier.Err()
		}
		node, band, step := frontier.Pop()

		// Do not hold the lifecycle read lock while invoking user code. A visit
		// callback may perform another graph read or trigger shutdown; either
		// operation must be able to make progress without an RWMutex upgrade
		// deadlock.
		g.lifecycleMu.RUnlock()
		if !visit(node, band, step) {
			g.lifecycleMu.RLock()
			return nil
		}
		g.lifecycleMu.RLock()
		if !g.graphAvailableUnlocked() {
			return ErrGraphClosed
		}
		g.metrics.bfsNodesVisited.Add(1)
		if err := g.loadAdjacency(node, false); err != nil {
			return err
		}
		if err := g.loadAdjacency(node, true); err != nil {
			return err
		}

		if step >= maxDepth {
			continue
		}

		shard := node % uint64(g.cfg.PageShards)
	retry:
		oldTail := frontier.tail
		guard, err := g.enterHyaline(g.pagePools[0], int(shard))
		if err != nil {
			return err
		}

		page := g.index.Lookup(node)
		if page != nil {
			gen := g.enumerateTargets(page, 0, step, bitset, frontier, KindSet{}, WeightFilter{}, EdgePredicate{}, nil, 1, false)

			if atomic.LoadUint32(&page.Header.Generation) != gen {
				if err := guard.leave(); err != nil {
					return err
				}
				frontier.rollback(oldTail, bitset)
				goto retry
			}
		}
		if err := guard.leave(); err != nil {
			return err
		}

		// Plain BFS has no edge-kind filter, so only the reverse-index entries
		// belonging to explicitly undirected kinds are supplemental neighbors.
		if !g.hasUndirectedKinds() {
			continue
		}
		reversePage, reverseGuard, err := g.reverseTraversalPage(int(shard), node, 0, step, bitset, frontier, KindSet{}, WeightFilter{}, EdgePredicate{}, nil, 1, true)
		if err != nil {
			return err
		}
		if reversePage != nil {
			reverseGen := g.enumerateTargets(reversePage, 0, step, bitset, frontier, KindSet{}, WeightFilter{}, EdgePredicate{}, nil, 1, true)
			if atomic.LoadUint32(&reversePage.Header.Generation) != reverseGen {
				if err := reverseGuard.leave(); err != nil {
					return err
				}
				frontier.rollback(oldTail, bitset)
				goto retry
			}
		}
		if err := reverseGuard.leave(); err != nil {
			return err
		}
	}

	return bitset.Err()
}

// BFSPattern performs a band-stateful breadth-first search over a
// multi-edge path pattern. Each edge band has its own direction, kind
// filter, and min/max hop bounds.  Frontier entries carry (node, band,
// step) so variable-length bands chain correctly — a node at step
// edges[b].Max in band b transitions to band b+1 at step 0.
//
// Deduplicate only when the remaining hop constraints permit it.
func (g *graphStore) BFSPattern(start uint64, edges []EdgePlan, maxDepth int, visit VisitAction, bitset *Bitset, frontier *FrontierBuf) error {
	if g == nil {
		return ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	numBands := len(edges)
	if numBands == 0 {
		return nil
	}
	lastBand := numBands - 1
	var propertyDecoder *apexjson.Decoder
	for _, edge := range edges {
		if edge.Predicate.needsArbitraryProperties() {
			var err error
			propertyDecoder, err = getGraphDecoder()
			if err != nil {
				return err
			}
			defer putGraphDecoder(propertyDecoder)
			break
		}
	}

	bitset.BeginFIFOPattern(edges)
	frontier.Clear()

	// Seed: start vertex at band 0, step 0.
	key := bitset.PatternKey(start, 0, 0)
	if frontier.PushEntry(NodeDepth{NodeID: start}) {
		bitset.Set(key)
	}
	g.metrics.bfsCalls.Add(1)

	for !frontier.Empty() {
		if bitset.Err() != nil {
			return bitset.Err()
		}
		if frontier.Err() != nil {
			return frontier.Err()
		}
		node, band, step := frontier.Pop()
		if bitset.Dominated(node, band, step) {
			continue
		}
		if bitset.Err() != nil {
			return bitset.Err()
		}

		// See BFS: callbacks run without the lifecycle lock so nested reads and
		// an attaching/closing owner cannot deadlock each other.
		g.lifecycleMu.RUnlock()
		if !visit(node, band, step) {
			g.lifecycleMu.RLock()
			return nil
		}
		g.lifecycleMu.RLock()
		if !g.graphAvailableUnlocked() {
			return ErrGraphClosed
		}
		g.metrics.bfsNodesVisited.Add(1)
		// Within-band expansion: step < Max means we can take another hop
		// in the current band.
		if step < edges[band].Max {
			dir := edges[band].Dir
			ks := edges[band].KindSet
			predicate := edges[band].Predicate
			shard := node % uint64(g.cfg.PageShards)

			// Forward direction (outbound). For a directed query, the
			// supplemental outbound scan is limited to undirected kinds so a
			// kind's metadata can expose the reverse relationship without
			// changing directed edge semantics.
			if dir >= 0 || (dir < 0 && g.hasUndirectedKinds()) {
				if err := g.loadAdjacency(node, false); err != nil {
					return err
				}
				guard, err := g.enterHyaline(g.pagePools[0], int(shard))
				if err != nil {
					return err
				}
				oldTail := frontier.tail
				page := g.index.Lookup(node)
				if page != nil {
					gen := g.enumerateTargets(page, band, step, bitset, frontier, ks, edges[band].Weight, predicate, propertyDecoder, numBands, dir < 0)
					if atomic.LoadUint32(&page.Header.Generation) != gen {
						frontier.rollback(oldTail, bitset)
					}
				}
				if err := guard.leave(); err != nil {
					return err
				}
			}

			// Reverse direction (inbound), with the same undirected-only
			// supplemental scan for an outbound arrow.
			if dir <= 0 || (dir > 0 && g.hasUndirectedKinds()) {
				if err := g.loadAdjacency(node, true); err != nil {
					return err
				}
				page, guard, err := g.reverseTraversalPage(int(shard), node, band, step, bitset, frontier, ks, edges[band].Weight, predicate, propertyDecoder, numBands, dir > 0)
				if err != nil {
					return err
				}
				oldTail := frontier.tail
				if page != nil {
					gen := g.enumerateTargets(page, band, step, bitset, frontier, ks, edges[band].Weight, predicate, propertyDecoder, numBands, dir > 0)
					if atomic.LoadUint32(&page.Header.Generation) != gen {
						frontier.rollback(oldTail, bitset)
					}
				}
				if err := guard.leave(); err != nil {
					return err
				}
			}
		}

		// Band transition: if step >= Min (node satisfies the minimum-hop
		// requirement for this band) and there is a next band, push the
		// node itself as the entry point of band+1 at step 0.  The next
		// iteration will expand it with band+1's direction/kind filter.
		if band < lastBand && step >= edges[band].Min {
			nextKey := bitset.PatternKey(node, band+1, 0)
			if !bitset.Test(nextKey) {
				if frontier.PushEntry(NodeDepth{NodeID: node, Band: int32(band + 1)}) {
					bitset.Set(nextKey)
				}
			}
		}
	}

	return bitset.Err()
}

// enumerateTargets walks a node's edge page chain and pushes unvisited targets
// into the frontier. Targets are pushed at (band, step+1) — same band, one
// step deeper.  The caller must hold HyalineEnter on the appropriate pool.
// Returns the generation snapshot taken at entry; the caller compares with a
// re-read to detect concurrent writes.
func (g *graphStore) enumerateTargets(page *EdgeTablePage, band int, step int, bitset *Bitset, frontier *FrontierBuf, kindFilter KindSet, weightFilter WeightFilter, predicate EdgePredicate, propertyDecoder *apexjson.Decoder, numBands int, onlyUndirected bool) uint32 {
	gen := atomic.LoadUint32(&page.Header.Generation)
	totalCount := page.Header.Count

	currPage := page
	remaining := totalCount
	nextStep := step + 1
	filterActive := kindFilter != (KindSet{})

	for currPage != nil && remaining > 0 {
		pageCount := remaining
		if pageCount > EdgePageCapacity {
			pageCount = EdgePageCapacity
		}

		if pageCount <= EdgePageInlineCapacity {
			for i := uint32(0); i < pageCount; i++ {
				if !g.matchesTraversalEdge(currPage.Inline[i], onlyUndirected, filterActive, kindFilter, weightFilter, predicate, propertyDecoder) {
					continue
				}
				target := currPage.Inline[i].Target
				key := bitset.PatternKey(target, band, nextStep)
				if !bitset.Test(key) {
					if frontier.PushEntry(NodeDepth{NodeID: target, Band: int32(band), Step: int32(nextStep)}) {
						bitset.Set(key)
					}
				}
			}
		} else {
			for i := uint32(0); i < EdgePageInlineCapacity; i++ {
				if !g.matchesTraversalEdge(currPage.Inline[i], onlyUndirected, filterActive, kindFilter, weightFilter, predicate, propertyDecoder) {
					continue
				}
				target := currPage.Inline[i].Target
				key := bitset.PatternKey(target, band, nextStep)
				if !bitset.Test(key) {
					if frontier.PushEntry(NodeDepth{NodeID: target, Band: int32(band), Step: int32(nextStep)}) {
						bitset.Set(key)
					}
				}
			}
			extra := unsafe.Slice((*Edge)(unsafe.Pointer(&currPage.Padding[0])), EdgePageOverflowCapacity)
			extraCount := pageCount - EdgePageInlineCapacity
			for i := uint32(0); i < extraCount; i++ {
				if !g.matchesTraversalEdge(extra[i], onlyUndirected, filterActive, kindFilter, weightFilter, predicate, propertyDecoder) {
					continue
				}
				target := extra[i].Target
				key := bitset.PatternKey(target, band, nextStep)
				if !bitset.Test(key) {
					if frontier.PushEntry(NodeDepth{NodeID: target, Band: int32(band), Step: int32(nextStep)}) {
						bitset.Set(key)
					}
				}
			}
		}

		remaining -= pageCount
		if currPage.Header.Overflow != 0 {
			currPage = g.pageReg.Get(currPage.Header.Overflow)
			g.metrics.chainedPageReads.Add(1)
		} else {
			currPage = nil
		}
	}

	return gen
}

func (g *graphStore) matchesTraversalEdge(edge Edge, onlyUndirected, filterActive bool, kindFilter KindSet, weightFilter WeightFilter, predicate EdgePredicate, propertyDecoder *apexjson.Decoder) bool {
	if onlyUndirected && !g.isUndirectedKind(edge.GetKind()) {
		return false
	}
	return g.matchesEdgeFilters(edge, filterActive, kindFilter, weightFilter, predicate, propertyDecoder)
}

func (g *graphStore) matchesEdgeFilters(edge Edge, filterActive bool, kindFilter KindSet, weightFilter WeightFilter, predicate EdgePredicate, propertyDecoder *apexjson.Decoder) bool {
	if filterActive && !kindFilter.Has(edge.GetKind()) {
		return false
	}
	if !weightFilter.Matches(edge.Weight) {
		return false
	}
	properties, err := g.propertyBytes(edge.PropertyRef)
	if err != nil {
		return false
	}
	return predicate.MatchesWithPropertiesDecoder(edge, properties, propertyDecoder)
}

// Acquire the singleton shard before entering Hyaline. A writer promoting
// an edge can take the page-pool lock while holding this shard. A singleton
// is already a value copy, so it needs no guard during traversal.
func (g *graphStore) reverseTraversalPage(shard int, node uint64, band, step int, bitset *Bitset, frontier *FrontierBuf, kind KindSet, weight WeightFilter, predicate EdgePredicate, decoder *apexjson.Decoder, bands int, undirected bool) (*EdgeTablePage, graphHyalineGuard, error) {
	edge, ok := g.reverse.single(node)
	if !ok {
		guard, err := g.enterHyaline(g.reverse.pool, shard)
		if err != nil {
			return nil, guard, err
		}
		return g.reverse.locator.Lookup(node), guard, nil
	}
	if g.matchesTraversalEdge(edge, undirected, kind != (KindSet{}), kind, weight, predicate, decoder) {
		key := bitset.PatternKey(edge.Target, band, step+1)
		if !bitset.Test(key) && frontier.PushEntry(NodeDepth{NodeID: edge.Target, Band: int32(band), Step: int32(step + 1)}) {
			bitset.Set(key)
		}
	}
	return nil, graphHyalineGuard{}, nil
}
