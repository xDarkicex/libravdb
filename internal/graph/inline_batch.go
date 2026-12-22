package graph

import "unsafe"

// EndpointDecision must remain pointer-free. The primary frontier slot
// is leased exclusively as a decision table, never concurrently as a queue.
type EndpointDecision struct {
	Member            uint64
	Node              uint64
	Work              int
	Counted, Rejected bool
}

func (t *Txn) LeaseDecisions(n int) ([]EndpointDecision, *FrontierBuf) {
	if n <= 0 || n > (frontierSlotSize-scratchSlotHeaderSize)/int(unsafe.Sizeof(EndpointDecision{})) {
		return nil, nil
	}
	f, err := t.store.GetFrontierBuf()
	if err != nil {
		return nil, nil
	}
	rows := unsafe.Slice((*EndpointDecision)(unsafe.Pointer(&f.slot[scratchSlotHeaderSize])), n)
	clear(rows)
	return rows, f
}

func (t *Txn) ReleaseDecisions(f *FrontierBuf) { t.store.PutFrontierBuf(f) }

// InlineBatch holds one row per input target in source order. It only
// contains copied edge values, never page or property pointers.
type InlineBatch struct {
	Rows   [EdgePageInlineCapacity][EdgePageInlineCapacity]Edge
	Counts [EdgePageInlineCapacity]uint8
}

// TryInlineBatch copies the next hop for a short frontier under one
// reclamation guard. A false result requires the regular overlay reader.
// Validation is conservative: any historical-only edge, payload, staged
// mutation or direction ambiguity sends the whole batch to that reader.
func (t *Txn) TryInlineBatch(frontier []EdgeView, dst *InlineBatch) (bool, error) {
	if len(frontier) == 0 || len(frontier) > len(dst.Rows) || t.isClosed() || t.epochLSN == 0 || len(t.adds)+len(t.removes)+len(t.nodeDrops) > 0 {
		return false, nil
	}
	g := t.store
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return false, ErrGraphClosed
	}
	if len(g.checkpoint.disk) > 0 || len(g.checkpoint.batches) > 0 || g.hasUndirectedKinds() {
		return false, nil
	}
	var revisions packedRevisions
	hits := g.cachedRows(frontier, dst, t.epochLSN, &revisions)
	if hits == uint8((1<<len(frontier))-1) {
		return true, nil
	}
	guard, err := g.enterHyaline(g.pagePools[0], int(frontier[0].Edge.Target%uint64(g.cfg.PageShards)))
	if err != nil {
		return false, err
	}
	for i, v := range frontier {
		if hits&(1<<i) != 0 {
			continue
		}
		page := g.index.Lookup(v.Edge.Target)
		if page == nil || !tryLockPage(&page.Header.Mutex) {
			return false, guard.leave()
		}
		n := page.Header.Count
		if n > EdgePageInlineCapacity {
			unlockPage(&page.Header.Mutex)
			return false, guard.leave()
		}
		copy(dst.Rows[i][:n], page.Inline[:n])
		dst.Counts[i] = uint8(n)
		unlockPage(&page.Header.Mutex)
	}
	if err := guard.leave(); err != nil {
		return false, err
	}
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	for i, v := range frontier {
		r := g.packed.row(v.Edge.Target, false)
		if r == nil || r.revision != revisions[i] {
			return false, nil
		}
		if hits&(1<<i) != 0 {
			continue
		}
		node := v.Edge.Target
		edges := dst.Rows[i][:dst.Counts[i]]
		for _, edge := range edges {
			if edge.PropertyRef != 0 {
				return false, nil
			}
		}
		// Check every temporal key once, including keys absent from live pages.
		// Avoid an unbounded walk through a high-degree inbound hub.
		steps := 0
		latest := true
		for s := g.temporalHeads.head(node); s != nil; s = s.nextAt(node) {
			steps++
			if steps > 32 {
				return false, nil
			}
			if s.key.Src != node {
				continue
			}
			// Reuse across commits only when no already-recorded boundary
			// could change visibility or weight after this snapshot.
			if n := len(s.Versions); n > 0 {
				last := s.Versions[n-1]
				if last.BeginLSN > t.epochLSN || last.EndLSN > t.epochLSN {
					latest = false
				}
			}
			ver, visible := visibleEdgeVersion(s, t.epochLSN)
			found := false
			for j := range edges {
				if edges[j].Target == s.key.Tgt && edges[j].GetKind() == s.key.Kind {
					if !visible || len(ver.Properties) != 0 {
						return false, nil
					}
					edges[j].Weight = ver.Weight
					found = true
					break
				}
			}
			if visible != found {
				return false, nil
			}
		}
		r.node, r.snapshot, r.latest, r.count = node, t.epochLSN, latest, uint8(len(edges))
		r.pending = false
		for j, e := range edges {
			r.targets[j], r.weights[j], r.stamps[j] = e.Target, e.Weight, e.Stamp
		}
	}
	return true, nil
}
