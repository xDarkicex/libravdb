package singlefile

import (
	"encoding/binary"
	"fmt"
	"runtime"
	"sync"

	"github.com/xDarkicex/libravdb/internal/util"
)

// A checkpoint owns its validated chunk. Snapshot copies can share these
// immutable slices and their caches. Mutations replace the entire payload.
type snapshotPayload struct {
	region                     *pageRegion
	vectorBytes, metadataBytes []byte
	vectorOnce, metadataOnce   sync.Once
	vector                     []float32
	metadata                   map[string]any
}

func (r *recordValue) readVector() []float32 {
	p := r.payloadForRead()
	if p == nil || p.vectorBytes == nil {
		return r.Vector
	}
	p.vectorOnce.Do(func() {
		d := util.BinaryDecoder{Data: p.vectorBytes}
		// The length and byte span were checked before publication.
		p.vector, _ = d.ReadVector()
	})
	runtime.KeepAlive(p)
	return p.vector
}

func (r *recordValue) readMetadata() map[string]any {
	p := r.payloadForRead()
	if p == nil || p.metadataBytes == nil {
		return r.Metadata
	}
	p.metadataOnce.Do(func() {
		d := util.BinaryDecoder{Data: p.metadataBytes}
		// SkipMetadata validated the full immutable value during recovery.
		p.metadata, _ = d.ReadMetadata()
	})
	runtime.KeepAlive(p)
	return p.metadata
}

func (r *recordValue) encodedSize() int {
	if r.payloadSize != 0 {
		return int(r.payloadSize)
	}
	if r.pages != nil {
		size := len(r.pageSlot())
		runtime.KeepAlive(r.pages)
		return size
	}
	v, m := 4+4*len(r.Vector), 0
	if p := r.pending; p != nil {
		if p.vectorBytes != nil {
			v = len(p.vectorBytes)
		}
		m = len(p.metadataBytes)
	}
	if m == 0 {
		m = util.EstimateMetadataSize(r.Metadata)
	}
	return v + m
}

func (r *recordValue) writePayload(enc *util.BinaryEncoder) error {
	if r.pages != nil {
		enc.Buf = append(enc.Buf, r.pageSlot()...)
		runtime.KeepAlive(r.pages)
		return nil
	}
	p := r.pending
	if p != nil && p.vectorBytes != nil {
		enc.Buf = append(enc.Buf, p.vectorBytes...)
	} else {
		enc.WriteVector(r.Vector)
	}
	if p != nil && p.metadataBytes != nil {
		enc.Buf = append(enc.Buf, p.metadataBytes...)
		runtime.KeepAlive(p)
		return nil
	}
	return enc.WriteMetadata(r.Metadata)
}

// The numeric graph fast path needs at most 11 vector elements and four
// metadata fields. Larger rows make that collection ineligible immediately.
func wideField(d *util.BinaryDecoder, limit uint32) bool {
	return len(d.Data)-d.Off >= 4 && binary.LittleEndian.Uint32(d.Data[d.Off:]) > limit
}

func (r *recordValue) deferVector(d *util.BinaryDecoder) error {
	start := d.Off
	n, err := d.ReadUint32()
	if err != nil {
		return err
	}
	length := uint64(n) * 4
	if length > util.MaxVectorSize || length > uint64(len(d.Data)-d.Off) {
		return fmt.Errorf("invalid snapshot vector length %d", n)
	}
	d.Off += int(length)
	r.pending = &snapshotPayload{vectorBytes: d.Data[start:d.Off:d.Off]}
	return nil
}

func (r *recordValue) loadPayload(d *util.BinaryDecoder, labels *labelCache, lazy bool) error {
	var err error
	if lazy && wideField(d, 11) {
		err = r.deferVector(d)
	} else {
		r.Vector, err = d.ReadVector()
	}
	if err != nil {
		return err
	}
	if lazy && wideField(d, 4) {
		return r.deferMetadata(d)
	}
	metadata, err := d.ReadMetadata()
	if err != nil {
		return err
	}
	r.Metadata, r.labelSlot = labels.intern(metadata)
	return nil
}

func (r *recordValue) deferMetadata(d *util.BinaryDecoder) error {
	start := d.Off
	if err := d.SkipMetadata(); err != nil {
		return err
	}
	if r.pending == nil {
		r.pending = new(snapshotPayload)
	}
	r.pending.metadataBytes = d.Data[start:d.Off:d.Off]
	return nil
}
