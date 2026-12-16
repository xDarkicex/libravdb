package singlefile

import (
	"bytes"
	"fmt"
	"math"
	"sync"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// Only RecordPut uses v4. Its normal identity prefix is followed by the
// exact prior version and update LSN instead of vector and metadata. Older
// readers reject the version rather than silently skipping an update.
const repeatPutVersion byte = 4

// Repeated rows must have the same encoded values. Be conservative for
// less common types. In particular, Go equality loses the sign of zero.
func sameFields(a, b map[string]any) bool {
	if len(a) != len(b) || (a == nil) != (b == nil) {
		return false
	}
	for k, x := range a {
		y, ok := b[k]
		if !ok || !sameField(x, y) {
			return false
		}
	}
	return true
}

func sameField(x, y any) bool {
	switch v := x.(type) {
	case nil, bool, string, int, int64, uint64, util.JSONNull:
		return x == y
	case float64:
		w, ok := y.(float64)
		return ok && math.Float64bits(v) == math.Float64bits(w)
	case float32:
		w, ok := y.(float32)
		return ok && math.Float32bits(v) == math.Float32bits(w)
	case []byte:
		w, ok := y.([]byte)
		return ok && (v == nil) == (w == nil) && bytes.Equal(v, w)
	case map[string]any:
		w, ok := y.(map[string]any)
		return ok && sameFields(v, w)
	case []any:
		w, ok := y.([]any)
		if !ok || len(v) != len(w) || (v == nil) != (w == nil) {
			return false
		}
		for i := range v {
			if !sameField(v[i], w[i]) {
				return false
			}
		}
		return true
	}
	return false
}

// The epoch emits one sorted run per collection. A repeated key or a
// delete could change the base earlier in this transaction, so fall back
// to full puts unless we can prove uniqueness.
func sortedPutPrefix(ops []storage.TxOperation) int {
	seen := make(map[string]bool)
	n := 0
	for i := range ops {
		op := &ops[i]
		if op.Type != storage.TxOperationPut {
			if op.Type == storage.TxOperationDelete {
				return 0
			}
			continue
		}
		if i != n {
			return 0
		}
		if i == 0 || ops[i-1].Collection != op.Collection {
			if seen[op.Collection] {
				return 0
			}
			seen[op.Collection] = true
		} else if ops[i-1].ID >= op.ID {
			return 0
		}
		n++
	}
	return n
}

// Compare under the refreshed commit lock, while the caller assigns LSNs
// and constructs frames. All workers join before publication or unlock.
func (e *Engine) comparePuts(ops []storage.TxOperation, wg *sync.WaitGroup) []*recordValue {
	n := sortedPutPrefix(ops)
	if n == 0 {
		return nil
	}
	refs := make([]*recordValue, n)
	workers := putWorkers(n)
	for i := range workers {
		wg.Go(func() {
			for j := i * n / workers; j < (i+1)*n/workers; j++ {
				refs[j] = e.repeatBase(&ops[j])
			}
		})
	}
	return refs
}

func (e *Engine) repeatBase(op *storage.TxOperation) *recordValue {
	if op.GraphNodeID == 0 || len(op.Vector) != 0 || len(op.Metadata) == 0 || len(op.ID) > util.MaxStringLen || len(op.Collection) > util.MaxStringLen {
		return nil
	}
	col := e.state.Collections[op.Collection]
	if col == nil || col.Deleted || col.Config.Dimension != 0 {
		return nil
	}
	r := col.Records[op.ID]
	if r == nil || r.Deleted || r.UpdatedLSN == 0 || r.Version == 0 || r.Ordinal != op.Ordinal || r.GraphNodeID != op.GraphNodeID || len(r.Vector) != 0 {
		return nil
	}
	if !sameFields(r.Metadata, op.Metadata) {
		return nil
	}
	return r
}

func repeatPutSize(op *storage.TxOperation) int {
	return 1 + 4 + len(op.Collection) + 4 + len(op.ID) + 4 + 8 + 8 + 8
}

func writeRepeatPut(enc *util.BinaryEncoder, op *storage.TxOperation, r *recordValue) {
	enc.AppendByte(repeatPutVersion)
	enc.WriteString(op.Collection)
	enc.WriteString(op.ID)
	enc.WriteUint32(r.Ordinal)
	enc.WriteUint64(r.GraphNodeID)
	enc.WriteUint64(r.Version)
	enc.WriteUint64(r.UpdatedLSN)
}

func (e *Engine) replayPut(data []byte) (recordPutPayload, error) {
	if len(data) == 0 || data[0] != repeatPutVersion {
		return decodeRecordPutPayloadBinary(data)
	}
	dec := util.BinaryDecoder{Data: data, Off: 1}
	var p recordPutPayload
	var err error
	if p.Collection, err = dec.ReadString(); err != nil {
		return p, err
	}
	if p.ID, err = dec.ReadString(); err != nil {
		return p, err
	}
	if p.Ordinal, err = dec.ReadUint32(); err != nil {
		return p, err
	}
	if p.GraphNodeID, err = dec.ReadUint64(); err != nil {
		return p, err
	}
	version, err := dec.ReadUint64()
	if err != nil {
		return p, err
	}
	lsn, err := dec.ReadUint64()
	if err != nil {
		return p, err
	}
	col := e.state.Collections[p.Collection]
	if dec.Off != len(data) || version == 0 || lsn == 0 || col == nil || col.Deleted || col.Config.Dimension != 0 {
		return p, fmt.Errorf("invalid repeat put for %s/%s", p.Collection, p.ID)
	}
	r := col.Records[p.ID]
	if r == nil || r.Deleted || r.Version != version || r.UpdatedLSN != lsn || r.Ordinal != p.Ordinal || r.GraphNodeID != p.GraphNodeID || len(r.Vector) != 0 {
		return p, fmt.Errorf("repeat put base mismatch for %s/%s", p.Collection, p.ID)
	}
	p.Metadata = r.Metadata
	return p, nil
}
