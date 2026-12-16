package singlefile

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/xDarkicex/libravdb/internal/index"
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
	case string:
		w, ok := y.(string)
		return ok && v == w
	case nil, bool, int, int64, uint64, util.JSONNull:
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
	writeRepeatTrailer(enc, r)
}
func writeRepeatTrailer(enc *util.BinaryEncoder, r *recordValue) {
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

// MergeMetadataRows fills private headers for a batch of metadata updates.
// The caller owns the input fields. Only omitted fields need cloning.
// Return false to use normal transaction validation for missing records.
func (c *Collection) MergeMetadataRows(rows []index.VectorEntry) bool {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return false
	}
	col := c.engine.state.Collections[c.name]
	if col == nil || col.Deleted || col.Config.Dimension != 0 {
		return false
	}
	n := putWorkers(len(rows))
	var wg sync.WaitGroup
	failed := make([]bool, n)
	for i := range n {
		wg.Go(func() {
			for j := i * len(rows) / n; j < (i+1)*len(rows)/n; j++ {
				row := &rows[j]
				r := col.Records[row.ID]
				if r == nil || r.Deleted || len(r.Vector) != 0 {
					failed[i] = true
					return
				}
				row.Version, row.Ordinal = r.Version, r.Ordinal
				var merged map[string]any
				for k, v := range r.Metadata {
					if _, ok := row.Metadata[k]; ok {
						continue
					}
					if merged == nil {
						merged = make(map[string]any, len(r.Metadata))
						for field, value := range row.Metadata {
							merged[field] = value
						}
					}
					merged[k] = cloneMetadataValue(v)
				}
				if merged != nil {
					row.Metadata = merged
				}
			}
		})
	}
	wg.Wait()
	for _, bad := range failed {
		if bad {
			return false
		}
	}
	return true
}

// RepeatCheck overlaps exact comparisons with B-tree delta preparation.
// The caller keeps the operations and their nested values immutable until
// Commit completes, or until Wait returns on abort. A refreshed or replaced state invalidates the
// hint. Commit then compares again under the normal write lock.
type RepeatCheck struct {
	engine  *Engine
	ops     []storage.TxOperation
	state   *persistedState
	lsn     uint64
	offset  int64
	refs    []*recordValue
	workers sync.WaitGroup
}

// StartRepeatCheck begins a check for a private epoch operation slice.
func (e *Engine) StartRepeatCheck(ops []storage.TxOperation) *RepeatCheck {
	p := &RepeatCheck{engine: e, ops: ops}
	p.workers.Go(func() {
		e.mu.RLock()
		defer e.mu.RUnlock()
		if e.closed.Load() {
			return
		}
		p.state, p.lsn, p.offset = e.state, e.lastLSN.Load(), e.walAppliedOffset
		var wg sync.WaitGroup
		p.refs = e.comparePuts(ops, &wg)
		wg.Wait()
	})
	return p
}

// Wait joins comparison workers, including on failed index preparation.
func (p *RepeatCheck) Wait() { p.workers.Wait() }

// Commit transfers the checked slice under CommitOwnedTxDurable's contract.
func (p *RepeatCheck) Commit(ctx context.Context, ops []storage.TxOperation) (storage.CommitReceipt, error) {
	p.Wait()
	var receipt storage.CommitReceipt
	err := p.engine.commitTx(ctx, ops, &receipt, true, p)
	return receipt, err
}

func (p *RepeatCheck) matches(e *Engine, ops []storage.TxOperation) bool {
	return p != nil && p.engine == e && p.state == e.state && p.lsn == e.lastLSN.Load() && p.offset == e.walAppliedOffset && len(ops) > 0 && len(ops) == len(p.ops) && &ops[0] == &p.ops[0]
}
