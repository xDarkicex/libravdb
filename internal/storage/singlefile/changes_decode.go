package singlefile

import (
	"fmt"
	"slices"
	"strings"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func decodeChangeMutation(frame walRecord) (changeMutation, error) {
	m := changeMutation{LSN: frame.Header.LSN}
	switch frame.Header.RecordType {
	case recordTypeRecordPut, recordTypeRecordDelete:
		return decodeChangeRecord(frame)
	case recordTypeGraphEdgeAdd:
		p, err := decodeGraphEdgeAddPayload(frame.Payload)
		m.Collection, m.Source, m.Target, m.Kind, m.Operation = strings.Clone(p.Collection), p.Src, p.Tgt, p.Kind, "edge_add"
		return m, err
	case recordTypeGraphEdgeRemove:
		p, err := decodeGraphEdgeRemovePayload(frame.Payload)
		m.Collection, m.Source, m.Target, m.Kind, m.Operation = strings.Clone(p.Collection), p.Src, p.Tgt, p.Kind, "edge_remove"
		return m, err
	case recordTypeGraphNodeDrop:
		p, err := decodeGraphNodeDropPayload(frame.Payload)
		m.Collection, m.Source, m.Operation = strings.Clone(p.Collection), p.NodeID, "node_drop"
		return m, err
	case recordTypeGraphVertexLabel:
		p, err := decodeGraphVertexLabelPayload(frame.Payload)
		m.Source, m.ID, m.Operation = p.NodeID, strings.Clone(p.Label), "vertex_label"
		return m, err
	default:
		return decodeChangeCatalog(frame)
	}
}
func decodeChangeRecord(frame walRecord) (changeMutation, error) {
	m := changeMutation{LSN: frame.Header.LSN, Operation: "record_put"}
	dec := &util.BinaryDecoder{Data: frame.Payload}
	version, err := dec.ReadByte()
	if err != nil {
		return m, err
	}
	repeat := version == repeatPutVersion && frame.Header.RecordType == recordTypeRecordPut
	if !repeat && (version < 1 || version > codecVersion) {
		return m, fmt.Errorf("unsupported change payload %d", version)
	}
	collection, err := readOwnedString(dec)
	if err != nil {
		return m, err
	}
	id, err := readOwnedString(dec)
	// readOwnedString returns owned strings, so they outlive the pooled WAL payload.
	m.Collection, m.ID = collection, id
	if frame.Header.RecordType == recordTypeRecordDelete {
		m.Operation = "record_delete"
	}
	return m, err
}
func decodeChangeCatalog(frame walRecord) (changeMutation, error) {
	m := changeMutation{LSN: frame.Header.LSN}
	switch frame.Header.RecordType {
	case recordTypeCollectionCreate, recordTypeCollectionConfig:
		p, err := decodeCollectionCreatePayloadBinary(frame.Payload)
		m.Collection, m.Operation = strings.Clone(p.Name), "collection_create"
		if frame.Header.RecordType == recordTypeCollectionConfig {
			m.Operation = "collection_config"
		}
		return m, err
	case recordTypeCollectionDelete:
		p, err := decodeCollectionDeletePayloadBinary(frame.Payload)
		m.Collection, m.Operation = strings.Clone(p.Name), "collection_delete"
		return m, err
	case recordTypeCollectionStats:
		p, err := decodeCollectionStatsPayloadBinary(frame.Payload)
		m.Collection, m.Operation = strings.Clone(p.Name), "collection_stats"
		return m, err
	case recordTypeEdgeKindCreate:
		p, err := decodeEdgeKindCreatePayload(frame.Payload)
		m.ID, m.Kind, m.Operation = strings.Clone(p.Name), p.Kind, "edge_kind"
		return m, err
	default:
		return m, nil
	}
}
func appendChange(rows *storage.ChangeRows, slab changeColumns, commit changeCommit, offset uint32) {
	m := slab.at(commit.RowStart + uint64(offset))
	rows.BeforeLSNs = append(rows.BeforeLSNs, commit.BeforeLSN)
	rows.CommitLSNs = append(rows.CommitLSNs, commit.LSN)
	rows.MutationLSNs = append(rows.MutationLSNs, m.LSN)
	rows.Positions = append(rows.Positions, offset)
	rows.TransactionSizes = append(rows.TransactionSizes, commit.RowCount)
	rows.Operations = append(rows.Operations, m.Operation)
	rows.Collections = append(rows.Collections, m.Collection)
	rows.RecordIDs = append(rows.RecordIDs, m.ID)
	rows.Sources = append(rows.Sources, m.Source)
	rows.Targets = append(rows.Targets, m.Target)
	rows.EdgeKinds = append(rows.EdgeKinds, m.Kind)
}

// A recovered feed has an exact-size flat prefix. Grow past large prefixes
// in fixed blocks so a single commit never copies the entire retained feed.
// Only the pointer directory grows. Published cells are never rewritten.
const changeBlockRows = 256
const changeFlatLimit = 4096

type changeBlock struct {
	LSNs, Sources, Targets       [changeBlockRows]uint64
	Collections, IDs, Operations [changeBlockRows]string
	Kinds                        [changeBlockRows]uint8
}

// Only references are retained; hot scalar columns stay separate from strings.
type changeColumns struct {
	LSNs, Sources, Targets       []uint64
	Collections, IDs, Operations []string
	Kinds                        []uint8
	blocks                       []*changeBlock
	tail                         int
}

func (rows *changeColumns) count() int { return len(rows.Operations) + rows.tail }

func (rows *changeColumns) append(m changeMutation) {
	rows.LSNs = append(rows.LSNs, m.LSN)
	rows.Sources = append(rows.Sources, m.Source)
	rows.Targets = append(rows.Targets, m.Target)
	rows.Collections = append(rows.Collections, m.Collection)
	rows.IDs = append(rows.IDs, m.ID)
	rows.Operations = append(rows.Operations, m.Operation)
	rows.Kinds = append(rows.Kinds, m.Kind)
}

func (rows *changeColumns) appendMutations(mutations []changeMutation) {
	n := len(rows.Operations)
	if rows.tail != 0 || n >= changeFlatLimit && len(mutations) > cap(rows.Operations)-n {
		for _, m := range mutations {
			i := rows.tail % changeBlockRows
			if i == 0 {
				rows.blocks = append(rows.blocks, new(changeBlock))
			}
			b := rows.blocks[rows.tail/changeBlockRows]
			b.LSNs[i], b.Sources[i], b.Targets[i] = m.LSN, m.Source, m.Target
			b.Collections[i], b.IDs[i], b.Operations[i], b.Kinds[i] = m.Collection, m.ID, m.Operation, m.Kind
			rows.tail++
		}
		return
	}
	rows.LSNs = slices.Grow(rows.LSNs, len(mutations))
	rows.Sources = slices.Grow(rows.Sources, len(mutations))
	rows.Targets = slices.Grow(rows.Targets, len(mutations))
	rows.Collections = slices.Grow(rows.Collections, len(mutations))
	rows.IDs = slices.Grow(rows.IDs, len(mutations))
	rows.Operations = slices.Grow(rows.Operations, len(mutations))
	rows.Kinds = slices.Grow(rows.Kinds, len(mutations))

	for _, m := range mutations {
		rows.append(m)
	}
}

// snapshot returns a capacity-capped view of the immutable [0:n] prefix of
// rows. Callers holding e.mu.Lock() assign this view to both e.state.ChangeRows
// and the captured snapshot so subsequent appends allocate fresh backing arrays
// without copying retained columns or racing with concurrent snapshot encoding.
func (rows changeColumns) snapshot() changeColumns {
	n := len(rows.Operations)
	if n == 0 {
		return changeColumns{}
	}
	return changeColumns{
		LSNs:        rows.LSNs[:n:n],
		Sources:     rows.Sources[:n:n],
		Targets:     rows.Targets[:n:n],
		Collections: rows.Collections[:n:n],
		IDs:         rows.IDs[:n:n],
		Operations:  rows.Operations[:n:n],
		Kinds:       rows.Kinds[:n:n],
		blocks:      rows.blocks[:len(rows.blocks):len(rows.blocks)],
		tail:        rows.tail,
	}
}
func (rows *changeColumns) at(i uint64) changeMutation {
	if i >= uint64(len(rows.Operations)) {
		i -= uint64(len(rows.Operations))
		if i >= uint64(rows.tail) {
			panic("change row outside published range")
		}
		b := rows.blocks[i/changeBlockRows]
		j := i % changeBlockRows
		return changeMutation{LSN: b.LSNs[j], Source: b.Sources[j], Target: b.Targets[j], Collection: b.Collections[j], ID: b.IDs[j], Operation: b.Operations[j], Kind: b.Kinds[j]}
	}
	return changeMutation{LSN: rows.LSNs[i], Source: rows.Sources[i], Target: rows.Targets[i], Collection: rows.Collections[i], ID: rows.IDs[i], Operation: rows.Operations[i], Kind: rows.Kinds[i]}
}

func allocateChangeRows(capacity int) storage.ChangeRows {
	return storage.ChangeRows{
		BeforeLSNs: make([]uint64, 0, capacity), CommitLSNs: make([]uint64, 0, capacity), MutationLSNs: make([]uint64, 0, capacity),
		Positions: make([]uint32, 0, capacity), TransactionSizes: make([]uint32, 0, capacity),
		Operations: make([]string, 0, capacity), Collections: make([]string, 0, capacity), RecordIDs: make([]string, 0, capacity),
		Sources: make([]uint64, 0, capacity), Targets: make([]uint64, 0, capacity), EdgeKinds: make([]uint8, 0, capacity),
	}
}
func allocateChangeColumns(capacity int) changeColumns {
	return changeColumns{
		LSNs: make([]uint64, 0, capacity), Sources: make([]uint64, 0, capacity), Targets: make([]uint64, 0, capacity),
		Collections: make([]string, 0, capacity), IDs: make([]string, 0, capacity), Operations: make([]string, 0, capacity), Kinds: make([]uint8, 0, capacity),
	}
}
