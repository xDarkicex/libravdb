package singlefile

import (
	"fmt"
	"runtime"

	"github.com/xDarkicex/libravdb/internal/util"
)

// A validated snapshot prefix is immutable. WAL appends use the existing
// mutable columns after it. Each offset points to one complete reference.
type changePages struct {
	commits int
	region  *pageRegion
	data    []byte
	slots   []changeSlot
}
type changeSlot struct{ start, end uint32 }

func (p *changePages) row(i uint64) changeMutation {
	defer runtime.KeepAlive(p)
	slot := p.slots[i]
	d := util.BinaryDecoder{Data: p.data[slot.start:slot.end]}
	var m changeMutation
	m.LSN, _ = d.ReadUint64()
	code, _ := d.ReadByte()
	m.Operation = changeOperations[code]
	m.Collection, _ = readOwnedString(&d)
	m.ID, _ = readOwnedString(&d)
	_ = decodeChangeScalars(&d, &m)
	return m
}

func (p *changePages) copyRows(enc *util.BinaryEncoder, first uint64, n uint32) bool {
	if p == nil || n == 0 || first+uint64(n) > uint64(len(p.slots)) {
		return false
	}
	defer runtime.KeepAlive(p)
	last := first + uint64(n) - 1
	// Copy only contiguous references, excluding interleaved commit headers.
	from, to := p.slots[first].start, p.slots[last].end
	for i := first; i < last; i++ {
		if p.slots[i].end != p.slots[i+1].start {
			return false
		}
	}
	enc.Buf = append(enc.Buf, p.data[from:to]...)
	return true
}

func decodePageChanges(state *persistedState, d *util.BinaryDecoder, pages *pageReader) error {
	if pages == nil {
		return decodeChanges(state, d)
	}
	start, err := d.ReadUint64()
	if err != nil {
		return err
	}
	count, err := d.ReadUint32()
	if err != nil || uint64(count) > uint64(len(d.Data)-d.Off)/32 {
		return fmt.Errorf("invalid page transaction count")
	}
	state.ChangeStartLSN, state.ChangeFeedVersion = start, 1
	state.ChangeCommits = make([]changeCommit, 0, count)
	base := d.Off
	p := &changePages{region: pages.region, commits: int(count), slots: make([]changeSlot, 0, min((len(d.Data)-base)/80, 4<<20))}
	for range count {
		c, err := p.indexCommit(d, start, base)
		if err != nil {
			return err
		}
		state.ChangeCommits = append(state.ChangeCommits, c)
		start = c.LSN
	}
	p.data = d.Data[base:d.Off:d.Off]
	state.ChangeRows.frozen = p
	return nil
}

func (p *changePages) indexCommit(d *util.BinaryDecoder, prev uint64, base int) (changeCommit, error) {
	c := changeCommit{BeforeLSN: prev, RowStart: uint64(len(p.slots))}
	lsn, err := d.ReadUint64()
	if err != nil || lsn <= prev {
		return c, fmt.Errorf("invalid change transaction order")
	}
	c.LSN = lsn
	if err := readChangeNonce(d, &c.Nonce); err != nil {
		return c, err
	}
	c.RowCount, err = readChangeRowCount(d, c.RowStart)
	if err != nil {
		return c, err
	}
	for range c.RowCount {
		start := d.Off - base
		if err := scanChangeReference(d, nil); err != nil {
			return c, err
		}
		p.slots = append(p.slots, changeSlot{uint32(start), uint32(d.Off - base)})
	}
	return c, nil
}

func (rows *changeColumns) prefixCount() int {
	if rows.frozen == nil {
		return 0
	}
	return len(rows.frozen.slots)
}
