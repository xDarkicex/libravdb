package singlefile

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// Keep the edge-add record type so checkpoint filtering and compaction
// preserve the frame and old decoders reject the unknown payload version.
const (
	edgeBlockV1    byte = 0x81
	commonFanout   byte = 1
	withProperties byte = 2
	maxBlockRows        = 4096
	maxBlockBytes       = 8 << 20
)

type edgeRun struct {
	buffers *checkpointBuffers
	adds    []storage.GraphEdgeOp
	ops     []storage.TxOperation
}

func (r edgeRun) at(i int) storage.GraphEdgeOp {
	if r.ops == nil {
		return r.adds[i]
	}
	op := &r.ops[i]
	return storage.GraphEdgeOp{Collection: op.Collection, Src: op.EdgeSrc, Tgt: op.EdgeTgt, Weight: op.EdgeWeight, Kind: op.EdgeKind, Properties: op.EdgeProperties}
}

// Stop at every collection or operation boundary. Never reorder mutations
// to improve compression. A single large payload uses the scalar codec.
func (r edgeRun) measure() (int, int, byte) {
	first := r.at(0)
	size := 0
	flags := commonFanout
	n := 0
	for ; n < min(maxBlockRows, len(r.adds)+len(r.ops)); n++ {
		if r.ops != nil && r.ops[n].Type != storage.TxOperationGraphEdgeAdd {
			break
		}
		row := r.at(n)
		if row.Collection != first.Collection || len(row.Properties) > maxBlockBytes-size {
			break
		}
		size += len(row.Properties)
		if row.Src != first.Src || row.Kind != first.Kind || math.Float32bits(row.Weight) != math.Float32bits(first.Weight) {
			flags = 0
		}
	}
	if size > 0 {
		flags |= withProperties
	}
	return max(1, n), size, flags
}

// Each physical frame reserves one logical LSN per edge for change feeds.
func (e *Engine) edgeFrame(r edgeRun, lsn, txID, prev uint64) (walRecord, int) {
	n, size, flags := r.measure()
	first := r.at(0)
	var payload encodedPayload
	if n == 1 || len(first.Collection) > util.MaxStringLen {
		n = 1
		payload = encodeGraphEdgeAddPayload(graphEdgeAddPayload{Collection: first.Collection, Src: first.Src, Tgt: first.Tgt, Weight: first.Weight, Kind: first.Kind, Properties: first.Properties})
	} else {
		e.lastLSN.Add(uint64(n - 1))
		payload = r.encode(n, size, flags)
	}
	return newFrame(recordTypeGraphEdgeAdd, lsn, txID, prev, payload), n
}

// Header: version, flags, count, length-prefixed collection. Columns:
// targets, sources, weights, kinds, optional property end offsets and slab.
// Homogeneous fanout stores only one source, weight and kind.
func (r edgeRun) encode(n, size int, flags byte) encodedPayload {
	name := r.at(0).Collection
	width := n
	if flags&commonFanout != 0 {
		width = 1
	}
	total := 10 + len(name) + 8*n + 13*width + size
	if size != 0 {
		total += 4 * n
	}
	var enc *util.BinaryEncoder
	if r.buffers != nil && total >= 64<<10 {
		enc = &util.BinaryEncoder{Buf: r.buffers.reserve(total)}
	} else {
		enc = util.AcquireBinaryEncoder(total)
	}
	enc.AppendByte(edgeBlockV1)
	enc.AppendByte(flags)
	enc.WriteUint32(uint32(n))
	enc.WriteString(name)
	start := len(enc.Buf)
	enc.Buf = enc.Buf[:total]
	c := splitEdgeColumns(enc.Buf[start:], n, width, flags)
	off := 0
	for i := 0; i < n; i++ {
		row := r.at(i)
		binary.LittleEndian.PutUint64(c.targets[8*i:], row.Tgt)
		if i < width {
			binary.LittleEndian.PutUint64(c.sources[8*i:], row.Src)
			binary.LittleEndian.PutUint32(c.weights[4*i:], math.Float32bits(row.Weight))
			c.kinds[i] = row.Kind
		}
		if size != 0 {
			off += copy(c.props[off:], row.Properties)
			binary.LittleEndian.PutUint32(c.ends[4*i:], uint32(off))
		}
	}
	if r.buffers != nil && total >= 64<<10 {
		return encodedPayload{bytes: enc.Buf}
	}
	return detachPayload(enc)
}

type edgeColumns struct {
	name                                          string
	n                                             int
	targets, sources, weights, kinds, ends, props []byte
}

func splitEdgeColumns(buf []byte, n, width int, flags byte) edgeColumns {
	c := edgeColumns{n: n, targets: buf[:8*n]}
	buf = buf[8*n:]
	c.sources = buf[:8*width]
	c.weights = buf[8*width : 12*width]
	c.kinds = buf[12*width : 13*width]
	if flags&withProperties != 0 {
		buf = buf[13*width:]
		c.ends, c.props = buf[:4*n], buf[4*n:]
	}
	return c
}

func isEdgeBlock(f walRecord) bool {
	return f.Header.RecordType == recordTypeGraphEdgeAdd && len(f.Payload) > 0 && f.Payload[0] == edgeBlockV1
}

func decodeEdgeBlock(buf []byte) (edgeColumns, error) {
	var zero edgeColumns
	if len(buf) < 10 || buf[0] != edgeBlockV1 || buf[1] & ^(commonFanout|withProperties) != 0 {
		return zero, fmt.Errorf("invalid edge block header")
	}
	flags := buf[1]
	n := int(binary.LittleEndian.Uint32(buf[2:]))
	length := int(binary.LittleEndian.Uint32(buf[6:]))
	if n < 2 || n > maxBlockRows || length < 0 || length > util.MaxStringLen || length > len(buf)-10 {
		return zero, fmt.Errorf("invalid edge block dimensions")
	}
	width := n
	if flags&commonFanout != 0 {
		width = 1
	}
	need := 8*n + 13*width
	if flags&withProperties != 0 {
		need += 4 * n
	}
	data := buf[10+length:]
	if len(data) < need || len(data)-need > maxBlockBytes || flags&withProperties == 0 && len(data) != need {
		return zero, fmt.Errorf("invalid edge column lengths")
	}
	c := splitEdgeColumns(data, n, width, flags)
	c.name = string(buf[10 : 10+length])
	var prev uint32
	for i := 0; i < len(c.ends); i += 4 {
		end := binary.LittleEndian.Uint32(c.ends[i:])
		if end < prev || end > uint32(len(c.props)) {
			return zero, fmt.Errorf("invalid edge property offset")
		}
		prev = end
	}
	if int(prev) != len(c.props) {
		return zero, fmt.Errorf("trailing edge properties")
	}
	return c, nil
}

func (c edgeColumns) row(i int) storage.GraphEdgeOp {
	j := i
	if len(c.kinds) == 1 {
		j = 0
	}
	row := storage.GraphEdgeOp{Collection: c.name, Src: binary.LittleEndian.Uint64(c.sources[8*j:]), Tgt: binary.LittleEndian.Uint64(c.targets[8*i:]), Weight: math.Float32frombits(binary.LittleEndian.Uint32(c.weights[4*j:])), Kind: c.kinds[j]}
	if c.ends != nil {
		var start uint32
		if i > 0 {
			start = binary.LittleEndian.Uint32(c.ends[4*i-4:])
		}
		end := binary.LittleEndian.Uint32(c.ends[4*i:])
		if end > start {
			row.Properties = c.props[start:end:end]
		}
	}
	return row
}

func (c edgeColumns) replay(target storage.GraphRecoveryTarget, commit uint64) error {
	for i := 0; i < c.n; i++ {
		row := c.row(i)
		if err := target.ReplayEdgeAdd(row.Src, row.Tgt, row.Weight, row.Kind, row.Properties, commit); err != nil {
			return fmt.Errorf("replay edge block row %d: %w", i, err)
		}
	}
	return nil
}
