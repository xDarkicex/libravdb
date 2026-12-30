package bm25

import (
	"encoding/binary"
	"maps"
	"math"
	"slices"

	"github.com/xDarkicex/libravdb/internal/util"
)

// Demand-paged recovery stores only the payload extent and LSN, so the
// positional format marker lives inside the checksummed payload.
const positionalFormat uint64 = 0x424d3235504f5301 // BM25POS, version 1

// Encode stores lengths once and delta-codes ascending document ordinals.
// Frequencies retain the full precision of the configured field weights.
func (x *Index) Encode(enc *util.BinaryEncoder) {
	enc.WriteUint64(positionalFormat)
	enc.WriteUint32(uint32(len(x.lengths)))
	for _, ord := range slices.Sorted(maps.Keys(x.lengths)) {
		enc.WriteUint32(ord)
		enc.WriteUint32(x.lengths[ord])
	}
	enc.WriteUint32(uint32(len(x.terms)))
	for _, word := range x.dictionary() {
		enc.WriteString(word)
		p := x.terms[word]
		enc.WriteUint32(uint32(len(p)))
		var prev uint32
		for _, ord := range slices.Sorted(maps.Keys(p)) {
			enc.Buf = binary.AppendUvarint(enc.Buf, uint64(ord-prev))
			hit := p[ord]
			enc.Buf = binary.AppendUvarint(enc.Buf, uint64(len(hit.positions)))
			var last uint64
			for _, pos := range hit.positions {
				enc.Buf = binary.AppendUvarint(enc.Buf, pos-last)
				last = pos
			}
			enc.WriteFloat64(hit.tf)
			prev = ord
		}
	}
}

// Decode rejects corrupt derived images. The caller can rebuild from rows.
func Decode(d *util.BinaryDecoder, columns []string, options Options, live uint64, valid func(uint32) bool) *Index {
	format, err := d.ReadUint64()
	if err != nil || format != positionalFormat {
		return nil
	}
	count, err := d.ReadUint32()
	if err != nil || uint64(count) != live || uint64(count) > uint64(len(d.Data)-d.Off)/8 {
		return nil
	}
	x := New(columns, options)
	for range count {
		ord, err := d.ReadUint32()
		if err != nil || !valid(ord) {
			return nil
		}
		if _, ok := x.lengths[ord]; ok {
			return nil
		}
		length, err := d.ReadUint32()
		if err != nil {
			return nil
		}
		x.total += uint64(length)
		x.lengths[ord] = length
	}
	terms, err := d.ReadUint32()
	if err != nil {
		return nil
	}
	for range terms {
		word, err := d.ReadString()
		if err != nil || word == "" || len(x.sorted) > 0 && word <= x.sorted[len(x.sorted)-1] {
			return nil
		}
		n, err := d.ReadUint32()
		if err != nil || n == 0 || n > count || uint64(n) > uint64(len(d.Data)-d.Off)/9 {
			return nil
		}
		p := make(posting, n)
		var ord uint32
		for j := range n {
			delta, used := binary.Uvarint(d.Data[d.Off:])
			if used <= 0 || delta > uint64(math.MaxUint32-ord) || j > 0 && delta == 0 {
				return nil
			}
			d.Off += used
			ord += uint32(delta)
			if x.lengths[ord] == 0 {
				return nil
			}
			positions := decodePositions(d, x.lengths[ord], options.Weights)
			if positions == nil {
				return nil
			}
			tf, err := d.ReadFloat64()
			if err != nil || tf <= 0 || math.IsNaN(tf) || math.IsInf(tf, 0) {
				return nil
			}
			p[ord] = occurrence{tf: tf, positions: positions}
		}
		x.sorted = append(x.sorted, word)
		x.terms[word] = p
	}
	if d.Off != len(d.Data) {
		return nil
	}
	// The image already stores the prefix dictionary in lexical order.
	x.once.Do(func() {})
	return x
}

func decodePositions(d *util.BinaryDecoder, length uint32, weights []float64) []uint64 {
	n, used := binary.Uvarint(d.Data[d.Off:])
	if used <= 0 || n == 0 || n > uint64(length) || n > uint64(len(d.Data)-d.Off-used) {
		return nil
	}
	d.Off += used
	positions := make([]uint64, n)
	var pos uint64
	for i := range positions {
		delta, used := binary.Uvarint(d.Data[d.Off:])
		if used <= 0 || delta > math.MaxUint64-pos || i > 0 && delta == 0 {
			return nil
		}
		d.Off += used
		pos += delta
		field := pos >> 32
		if field >= uint64(len(weights)) || weights[field] == 0 || uint32(pos) >= length {
			return nil
		}
		positions[i] = pos
	}
	return positions
}
