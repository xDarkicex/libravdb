package singlefile

import (
	"encoding/binary"
	"fmt"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// A v5 repeat stores the common ID prefix length, suffix and unchanged
// v4 identity trailer. The preceding repeat in the same transaction
// supplies the collection and prefix. Periodic v4 anchors bound runs.
const prefixPutVersion byte = 5
const repeatTrailerSize = 4 + 8 + 8 + 8

func repeatPrefix(ops []storage.TxOperation, puts []pendingPut, i int) int {
	if i%64 == 0 || puts[i-1].repeat == nil || puts[i-1].frame+1 != puts[i].frame {
		return 0
	}
	prev, op := &ops[puts[i-1].op], &ops[puts[i].op]
	if prev.Collection != op.Collection {
		return 0
	}
	n := 0
	for n < min(len(prev.ID), len(op.ID)) && prev.ID[n] == op.ID[n] {
		n++
	}
	return n
}

// Restore a v4 payload only after both frame and chunk checksums have
// passed. The change feed and record replay then use identical IDs.
func expandRepeatPrefixes(frames []walRecord) error {
	var prev, block []byte
	for i := range frames {
		f := &frames[i]
		data := f.Payload
		if f.Header.RecordType != recordTypeRecordPut || len(data) == 0 {
			prev = nil
			continue
		}
		switch data[0] {
		case repeatPutVersion:
			prev = data
		case prefixPutVersion:
			if len(prev) < 9+repeatTrailerSize || len(data) < 5+repeatTrailerSize {
				return fmt.Errorf("repeat prefix without valid anchor")
			}
			nameLen := int(binary.LittleEndian.Uint32(prev[1:5]))
			if nameLen < 0 || nameLen > util.MaxStringLen || nameLen > len(prev)-9-repeatTrailerSize {
				return fmt.Errorf("invalid repeat collection length")
			}
			offset := 9 + nameLen
			priorLen := int(binary.LittleEndian.Uint32(prev[offset-4 : offset]))
			prefix := int(binary.LittleEndian.Uint32(data[1:5]))
			suffix := len(data) - 5 - repeatTrailerSize
			if priorLen != len(prev)-offset-repeatTrailerSize || prefix <= 0 || prefix > priorLen || suffix > util.MaxStringLen-prefix {
				return fmt.Errorf("invalid repeat ID prefix")
			}
			// Payloads live only for this recovery transaction. Pack them
			// into bounded blocks with non-overlapping capacities.
			n := offset + prefix + suffix + repeatTrailerSize
			if len(block) < n {
				block = make([]byte, max(n, min(64<<10, 128*(len(frames)-i))))
			}
			full := block[:n:n]
			block = block[n:]
			copy(full, prev[:offset+prefix])
			binary.LittleEndian.PutUint32(full[offset-4:offset], uint32(prefix+suffix))
			copy(full[offset+prefix:], data[5:])
			f.Payload = full
			prev = full
		default:
			prev = nil
		}
	}
	return nil
}
