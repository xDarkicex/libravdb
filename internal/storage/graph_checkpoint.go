package storage

const (
	GraphAdd byte = iota
	GraphRemove
	GraphDrop
	GraphLabel
)

// GraphRow retains the original commit boundary for temporal traversal.
type GraphRow struct {
	Src, Tgt, LSN uint64
	Data          []byte
	Weight        float32
	Kind, Op      byte
}

type GraphCheckpointTarget interface{ RestoreGraphRows([]GraphRow) error }

func RestoreGraphRows(t GraphRecoveryTarget, rows []GraphRow) error {
	if dest, ok := t.(GraphCheckpointTarget); ok {
		return dest.RestoreGraphRows(rows)
	}
	for _, r := range rows {
		if err := r.Apply(t); err != nil {
			return err
		}
	}
	return nil
}

func (r GraphRow) Apply(t GraphRecoveryTarget) error {
	switch r.Op {
	case GraphRemove:
		return t.ReplayEdgeRemove(r.Src, r.Tgt, r.Kind, r.LSN)
	case GraphDrop:
		return t.ReplayNodeEdgeDrop(r.Src, r.LSN)
	case GraphLabel:
		return t.ReplayVertexLabel(r.Src, string(r.Data), r.LSN)
	default:
		return t.ReplayEdgeAdd(r.Src, r.Tgt, r.Weight, r.Kind, r.Data, r.LSN)
	}
}

// GraphPages supplies immutable adjacency lists in commit order. Positions
// are shared by the inbound and outbound copies of an edge.
type GraphPages interface {
	EdgeCount() uint32
	VisitEdges(node uint64, reverse, all bool, visit func(uint32, GraphRow) error) error
}

type GraphPageTarget interface{ AttachGraphPages(GraphPages) error }
