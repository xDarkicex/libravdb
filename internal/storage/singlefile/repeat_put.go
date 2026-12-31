package singlefile

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"reflect"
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
func (e *Engine) comparePuts(ops []storage.TxOperation, wg *sync.WaitGroup, check *RepeatCheck) []*recordValue {
	n := sortedPutPrefix(ops)
	if n == 0 {
		return nil
	}
	var refs []*recordValue
	// Keep at most one idle pointer array per engine (512 KiB on amd64).
	// Concurrent checks each own their array until commit or abort.
	if check != nil && n <= 65536 {
		buf := e.repeatScratch.Swap(nil)
		if buf == nil {
			buf = new([]*recordValue)
		}
		if cap(*buf) < n {
			*buf = make([]*recordValue, n)
		}
		check.buffer = buf
		refs = (*buf)[:n]
	} else {
		refs = make([]*recordValue, n)
	}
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
	r := col.record(op.ID, &recordValue{})
	if r == nil || r.Deleted || r.UpdatedLSN == 0 || r.Version == 0 || r.Ordinal != op.Ordinal || r.GraphNodeID != op.GraphNodeID || len(r.readVector()) != 0 {
		return nil
	}
	// A matching merge can hand back the immutable base itself. Check
	// identity against the refreshed record, never a cached version number.
	if reflect.ValueOf(r.readMetadata()).UnsafePointer() != reflect.ValueOf(op.Metadata).UnsafePointer() && !sameFields(r.readMetadata(), op.Metadata) {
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
	r := col.record(p.ID, &recordValue{})
	if r == nil || r.Deleted || r.Version != version || r.UpdatedLSN != lsn || r.Ordinal != p.Ordinal || r.GraphNodeID != p.GraphNodeID || len(r.readVector()) != 0 {
		return p, fmt.Errorf("repeat put base mismatch for %s/%s", p.Collection, p.ID)
	}
	p.Metadata = r.readMetadata()
	return p, nil
}

// A small map holds eight entries. Count added keys only when the
// union could outgrow it. Copy single-field patches in one pass.
func copyUpdateFields(base, patch map[string]any) map[string]any {
	size := len(base)
	if len(patch) == 1 {
		for k, v := range patch {
			if _, ok := base[k]; !ok {
				size++
			}
			m := make(map[string]any, size)
			m[k] = v
			return m
		}
	}
	if size+len(patch) > 8 {
		for k := range patch {
			if _, ok := base[k]; !ok {
				size++
			}
		}
	}
	m := make(map[string]any, size)
	for k, v := range patch {
		m[k] = v
	}
	return m
}

// unchangedPatch checks presence separately from nil. Do not share mutable
// containers or skip the existing clone semantics for retained nested fields.
func unchangedPatch(base, patch map[string]any) bool {
	if len(patch) > len(base) {
		return false
	}
	matched := 0
	for k, v := range base {
		switch v.(type) {
		case nil, string, bool, int, int64, uint64, float32, float64, util.JSONNull:
		default:
			return false
		}
		if value, ok := patch[k]; ok {
			if !sameField(v, value) {
				return false
			}
			matched++
		}
	}
	return matched == len(patch)
}

// MergeMetadataRows fills private headers for the B-tree transaction path.
// The caller must treat the resulting metadata as immutable. A matching
// scalar patch can reference the same map as a historical record version.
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
				r := col.record(row.ID, &recordValue{})
				if r == nil || r.Deleted || len(r.readVector()) != 0 {
					failed[i] = true
					return
				}
				row.Version, row.Ordinal = r.Version, r.Ordinal
				if unchangedPatch(r.readMetadata(), row.Metadata) {
					row.Metadata = r.readMetadata()
					continue
				}
				var merged map[string]any
				for k, v := range r.readMetadata() {
					if _, ok := row.Metadata[k]; ok {
						continue
					}
					if merged == nil {
						merged = copyUpdateFields(r.readMetadata(), row.Metadata)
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
	buffer  *[]*recordValue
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
		p.refs = e.comparePuts(ops, &wg, p)
		wg.Wait()
	})
	return p
}

// Wait joins comparison workers, including on failed index preparation.
func (p *RepeatCheck) Wait() { p.workers.Wait() }

// Release returns scratch after commit or abort. The owner must finish all
// uses of the check before calling Release.
func (p *RepeatCheck) Release() {
	p.Wait()
	if p.buffer != nil {
		clear(p.refs)
		p.engine.repeatScratch.CompareAndSwap(nil, p.buffer)
		p.buffer, p.refs, p.ops = nil, nil, nil
	}
}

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
