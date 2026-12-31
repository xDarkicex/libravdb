package singlefile

import (
	"math"
	"runtime"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
	"github.com/xDarkicex/memory"
)

// One immutable arena per homogeneous transaction. Snapshots can outlive the
// engine, so the last block (not the writer) owns the lifetime of the data.
type putChanges struct {
	collection string
	first      uint64
	offsets    []uint32
	ids        []byte
}

func packLivePuts(frames []walRecord, ops []storage.TxOperation) *putChanges {
	n := len(ops)
	if n < 1024 || len(frames) != n+2 || frames[0].Header.RecordType != recordTypeTxBegin || frames[n+1].Header.RecordType != recordTypeTxCommit {
		return nil
	}
	name := ops[0].Collection
	first := frames[1].Header.LSN
	if len(name) > util.MaxStringLen {
		return nil
	}
	var size uint64
	for i := range ops {
		op, h := &ops[i], frames[i+1].Header
		if op.Type != storage.TxOperationPut || op.Collection != name || len(op.ID) > util.MaxStringLen || h.RecordType != recordTypeRecordPut || h.LSN != first+uint64(i) {
			return nil
		}
		size += uint64(len(op.ID))
		if size > math.MaxUint32 || size > math.MaxInt {
			return nil
		}
	}
	if size == 0 {
		return nil
	}
	a, err := memory.NewArena(size+4*uint64(n+1)+128, 64)
	if err != nil {
		return nil
	}
	offsets, err := memory.ArenaSliceUninitialized[uint32](a, n+1)
	if err != nil {
		_ = a.Free()
		return nil
	}
	ids, err := memory.ArenaSliceUninitialized[byte](a, int(size))
	if err != nil {
		_ = a.Free()
		return nil
	}
	offsets = append(offsets, 0)
	for i := range ops {
		ids = append(ids, ops[i].ID...)
		offsets = append(offsets, uint32(len(ids)))
	}
	p := &putChanges{collection: name, first: first, offsets: offsets, ids: ids}
	runtime.AddCleanup(p, func(a *memory.Arena) { _ = a.Free() }, a)
	return p
}

func (p *putChanges) count() int {
	if p == nil {
		return 0
	}
	return len(p.offsets) - 1
}

func (p *putChanges) at(i int) changeMutation {
	// Returned IDs may outlive the snapshot, including through public pages.
	m := changeMutation{Collection: p.collection, LSN: p.first + uint64(i), Operation: "record_put", ID: string(p.ids[p.offsets[i]:p.offsets[i+1]])}
	runtime.KeepAlive(p)
	return m
}

// A partial block remains writable, so copy only the two boundary fragments.
func (rows *changeColumns) appendPuts(p *putChanges) {
	for i := 0; i < p.count(); {
		if rows.tail%changeBlockRows == 0 && p.count()-i >= changeBlockRows {
			rows.blocks = append(rows.blocks, &changeBlock{run: p, start: i})
			rows.tail += changeBlockRows
			i += changeBlockRows
		} else {
			rows.appendMutations([]changeMutation{p.at(i)})
			i++
		}
	}
}

// Write the same reference as encodeChangeReference without materializing
// an owned string for every row during a checkpoint.
func (p *putChanges) encode(enc *util.BinaryEncoder, i int) {
	enc.WriteUint64(p.first + uint64(i))
	enc.AppendByte(changeOperationCode("record_put"))
	enc.WriteString(p.collection)
	enc.WriteBytes(p.ids[p.offsets[i]:p.offsets[i+1]])
	enc.AppendByte(0)
	runtime.KeepAlive(p)
}

func (p *putChanges) blockSize(start int) int {
	size := int(p.offsets[start+changeBlockRows]-p.offsets[start]) + changeBlockRows*len(p.collection)
	runtime.KeepAlive(p)
	return size
}
