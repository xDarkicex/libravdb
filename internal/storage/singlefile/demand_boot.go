package singlefile

import (
	"bytes"
	"encoding/binary"
	"encoding/gob"
	"hash/crc32"
	"os"
)

// The first lossless promotion can install an optional accelerator at the
// start of retained history. Legacy replay skips it like other directories.
// Fixed-width extents avoid decoding one gob struct per payload page.
const bootMagic = "LVBOOT01"

func (d *demandView) bootChunk() []byte {
	if len(d.Payload) < 1024 {
		return nil
	}
	root := d.demandRoot
	root.Payload = nil
	var buf bytes.Buffer
	buf.WriteString(bootMagic)
	le := binary.LittleEndian
	buf.Write(le.AppendUint32(nil, d.meta.IndexChecksum))
	buf.Write(le.AppendUint32(nil, uint32(len(d.Payload))))
	for _, s := range d.Payload {
		var b [12]byte
		le.PutUint32(b[:], s.Off)
		le.PutUint32(b[4:], s.Size)
		le.PutUint32(b[8:], s.CRC)
		buf.Write(b[:])
	}
	if gob.NewEncoder(&buf).Encode(root) != nil || buf.Len() > 8<<20 {
		return nil
	}
	h := make([]byte, 16)
	le.PutUint32(h, chunkMagic)
	le.PutUint16(h[4:], directoryChunk)
	le.PutUint16(h[6:], formatVersion)
	le.PutUint32(h[8:], uint32(buf.Len()))
	le.PutUint32(h[12:], crc32.Checksum(buf.Bytes(), castagnoli))
	return append(h, buf.Bytes()...)
}

func (d *demandView) readBoot(f *os.File, hint [40]byte) bool {
	le := binary.LittleEndian
	start := int64(le.Uint64(hint[8:]))
	if d.seal.Base != d.meta.LastAppliedLSN || start < d.end() || start > d.seal.Offset-32 || le.Uint32(hint[36:]) != crc32.Checksum(hint[:36], castagnoli) {
		return false
	}
	var hdr [32]byte
	if _, err := f.ReadAt(hdr[:], start); err != nil {
		return false
	}
	h := decodeChunkHeader(hdr[:])
	if h.Magic != chunkMagic || h.Kind != directoryChunk || h.PayloadLen < 16 || h.PayloadLen > 8<<20 || int64(h.PayloadLen) > d.seal.Offset-start-16 || string(hdr[16:24]) != bootMagic {
		return false
	}
	raw := make([]byte, h.PayloadLen)
	if _, err := f.ReadAt(raw, start+16); err != nil || crc32.Checksum(raw, castagnoli) != h.Checksum || le.Uint32(raw[8:]) != d.meta.IndexChecksum {
		return false
	}
	n := int(le.Uint32(raw[12:]))
	if n < 1 || n > (len(raw)-16)/12 {
		return false
	}
	var r demandRoot
	if gob.NewDecoder(bytes.NewReader(raw[16+12*n:])).Decode(&r) != nil || r.GraphBytes != uint64(start-d.end()) || r.LSN != d.meta.LastAppliedLSN {
		return false
	}
	r.Payload = make([]extent, n)
	for i := range r.Payload {
		b := raw[16+i*12:]
		r.Payload[i] = extent{le.Uint32(b), le.Uint32(b[4:]), le.Uint32(b[8:])}
	}
	d.demandRoot = r
	return true
}
