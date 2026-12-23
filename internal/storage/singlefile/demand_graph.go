package singlefile

import (
	"bytes"
	"compress/flate"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
	"os"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// Adjacent deltas merge like a binary carry. A sealed block is immutable.
// Keep operation order and commit boundaries for historical traversal.
const graphMergeLimit = 64 << 10

func (r *pagedRun) packGraph() []byte {
	var raw []byte
	for _, g := range r.Graph {
		raw = binary.LittleEndian.AppendUint16(raw, g.Header.RecordType)
		raw = binary.LittleEndian.AppendUint64(raw, g.Header.LSN)
		raw = binary.LittleEndian.AppendUint64(raw, g.Commit)
		raw = binary.LittleEndian.AppendUint32(raw, uint32(len(g.Payload)))
		raw = append(raw, g.Payload...)
	}
	r.Graph = nil
	return raw
}
func (r *pagedRun) unpackGraph(raw []byte) bool {
	for len(raw) > 0 {
		if len(raw) < 22 {
			return false
		}
		n := int(binary.LittleEndian.Uint32(raw[18:]))
		if n < 0 || n > len(raw)-22 {
			return false
		}
		hdr := walFrameHeader{RecordType: binary.LittleEndian.Uint16(raw), LSN: binary.LittleEndian.Uint64(raw[2:])}
		commit := binary.LittleEndian.Uint64(raw[10:])
		if commit > r.LSN {
			return false
		}
		r.Graph = append(r.Graph, runGraph{hdr, raw[22 : 22+n : 22+n], commit})
		raw = raw[22+n:]
	}
	return true
}

func graphBlock(p runExtent, raw []byte) ([]byte, error) {
	if crc32.Checksum(raw, castagnoli) != p.Span.CRC {
		return nil, ErrPageCorrupt
	}
	if p.Decoded == 0 {
		return bytes.Clone(raw), nil
	}
	if p.Decoded > graphMergeLimit {
		return nil, ErrPageCorrupt
	}
	dec := flate.NewReader(bytes.NewReader(raw))
	defer dec.Close()
	data, err := io.ReadAll(io.LimitReader(dec, int64(p.Decoded)+1))
	if err != nil || len(data) != int(p.Decoded) {
		return nil, ErrPageCorrupt
	}
	return data, nil
}

func (r *pagedRun) mergeGraph(prev *runDirectory) error {
	raw := r.packGraph()
	level := uint8(0)
	for len(raw) > 0 && len(r.GraphPages) > 0 {
		n := len(r.GraphPages) - 1
		p := r.GraphPages[n]
		if !p.Packed || p.Level != level || len(raw)+int(max(p.Decoded, p.Span.Size)) > graphMergeLimit {
			break
		}
		block, err := graphBlock(p, prev.region(p))
		if err != nil {
			return err
		}
		raw = append(block, raw...)
		r.alloc.retire(p.Owner, p.Base, p.Span)
		r.GraphPages = r.GraphPages[:n]
		level++
	}
	if len(raw) > 0 {
		var decoded uint32
		if len(raw) >= 512 && len(raw) <= graphMergeLimit {
			var b bytes.Buffer
			w, err := flate.NewWriter(&b, flate.BestSpeed)
			if err != nil {
				return err
			}
			if _, err = w.Write(raw); err != nil {
				return err
			}
			if err = w.Close(); err != nil {
				return err
			}
			if b.Len() < len(raw) {
				decoded = uint32(len(raw))
				raw = b.Bytes()
			}
		}
		r.graphData = raw
		r.GraphPages = append(r.GraphPages, runExtent{Decoded: decoded, Packed: true, Level: level, Span: extent{Size: uint32(len(raw)), CRC: crc32.Checksum(raw, castagnoli)}})
	}
	return nil
}

// Only a prefix of independent, new sources pointing into the immutable
// base is eligible. Stop at the first operation that could introduce an
// incoming edge, a second edge, a shared owner or an existing source.
func (e *Engine) restoreClosedEdges(name string, t storage.GraphRecoveryTarget) {
	dst, ok := t.(interface {
		RestoreClosedEdge(storage.GraphRow, uint64) bool
	})
	if !ok || e.demand == nil || len(e.deferredGraphFrames) != e.demand.initialGraphFrames {
		return
	}
	floor := e.demand.NextNode
	next := floor
	n := 0
	for len(e.deferredGraphFrames) >= 2 {
		a, b := e.deferredGraphFrames[0], e.deferredGraphFrames[1]
		if a.record.Header.RecordType != recordTypeGraphEdgeAdd || isEdgeBlock(a.record) || b.record.Header.RecordType != recordTypeGraphNodeDrop || b.commitLSN <= a.commitLSN {
			break
		}
		owner, row, err := graphRow(a.record)
		if err != nil || owner != name || row.Src < next || row.Tgt >= floor || row.Src == ^uint64(0) {
			break
		}
		drop, err := decodeGraphNodeDropPayload(b.record.Payload)
		if err != nil || drop.Collection != name || drop.NodeID != row.Src {
			break
		}
		row.LSN = a.commitLSN
		if !dst.RestoreClosedEdge(row, b.commitLSN) {
			break
		}
		next = row.Src + 1
		e.deferredGraphFrames = e.deferredGraphFrames[2:]
		n++
	}
	if n > 0 && traceEnabled() {
		fmt.Fprintf(os.Stderr, "singlefile: closed_edges=%d\n", n)
	}
}
