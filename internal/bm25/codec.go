package bm25

import (
	"encoding/binary"
	"maps"
	"math"
	"slices"

	"github.com/xDarkicex/libravdb/internal/util"
)

// Encode stores lengths once and delta-codes ascending document ordinals.
// Frequencies retain the full precision of the configured field weights.
func (x *Index) Encode(enc *util.BinaryEncoder) {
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
			enc.WriteFloat64(p[ord])
			prev = ord
		}
	}
}

// Decode rejects corrupt derived images. The caller can rebuild from rows.
func Decode(d *util.BinaryDecoder, columns []string, options Options, live uint64, valid func(uint32) bool) *Index {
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
			tf, err := d.ReadFloat64()
			if err != nil || tf <= 0 || math.IsNaN(tf) || math.IsInf(tf, 0) {
				return nil
			}
			p[ord] = tf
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
