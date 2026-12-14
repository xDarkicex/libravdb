package hnsw

import "context"

// CopyTopologyFrom copies a quiescent index into a private, empty candidate.
// The collection write lock covers the entire operation. No pointers to
// source-owned slots or vectors may survive publication. On a mismatch the
// caller discards the entire candidate and builds from authoritative rows.
func (h *Index) CopyTopologyFrom(ctx context.Context, src *Index, validate func(string, uint32, []float32) bool) bool {
	if h.provider == nil || h.Size() != 0 || src.quantizer != nil || src.config.RepairEnabled {
		return false
	}
	if h.config.M != src.config.M || h.config.Dimension != src.config.Dimension {
		return false
	}
	return h.copyTopologyNodes(ctx, src, validate)
}

func (h *Index) copyTopologyNodes(ctx context.Context, src *Index, validate func(string, uint32, []float32) bool) bool {
	for i := 0; i < src.nodes.Len(); i++ {
		node := src.nodes.Get(uint32(i))
		if node == nil {
			continue
		}
		if ctx.Err() != nil || !h.copyTopologyNode(ctx, src, node, validate) {
			return false
		}
	}
	ep := src.getEntryPoint()
	if ep == nil || h.Size() != src.Size() {
		return false
	}
	h.setEntryPoint(h.nodes.Get(ep.Ordinal))
	return h.getEntryPoint() != nil
}

func (h *Index) copyTopologyNode(ctx context.Context, src *Index, node *Node, validate func(string, uint32, []float32) bool) bool {
	id := src.ordinalToID.Get(node.Ordinal)
	vec, err := src.getNodeVectorLocal(node)
	if err != nil || !validate(id, node.Ordinal, vec) {
		return false
	}
	_, err = h.insertSingleMetadata(ctx, &VectorEntry{ID: id, Ordinal: node.Ordinal, Vector: vec})
	if err != nil {
		return false
	}
	dst := h.nodes.Get(node.Ordinal)
	if dst == nil || dst.Level != node.Level {
		return false
	}
	for level := 0; level <= node.Level; level++ {
		links := src.getNodeLinks(node, level)
		back := src.getNodeBacklinks(node, level)
		dst.LinkCounts[level] = uint32(len(links))
		dst.BacklinkCounts[level] = uint32(len(back))
		if copy(h.getNodeLinks(dst, level), links) != len(links) || copy(h.getNodeBacklinks(dst, level), back) != len(back) {
			return false
		}
	}
	return true
}
