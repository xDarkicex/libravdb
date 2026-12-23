package singlefile

import (
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// Measure the whole physical tail, including packed prefixes and optional
// directories. Neither compression nor reopening resets this watermark.
const reclaimThreshold = 64 << 20

func (e *Engine) reclaimDueLocked() bool {
	return e.walTransactions > 0 && e.pagedBaseEnd > 0 && e.walSync && !e.catalogDirty && len(e.pendingCommunityChunk) == 0 && e.walAppliedOffset-e.pagedBaseEnd >= reclaimThreshold
}

// The writer has synced its WAL. Refresh under the publication lock before
// selecting a cutoff, so the replacement includes concurrent commits too.
func (e *Engine) reclaimLocked(retention time.Duration, pin uint64) error {
	before := e.walAppliedOffset
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()
	if retention > 0 {
		lsn, _, err := e.resolveTimestampLocked(time.Now().Add(-retention))
		if err != nil && !errors.Is(err, ErrRetentionExpired) {
			return err
		}
		if pin > 0 && lsn > pin {
			lsn = pin
		}
		if lsn > e.oldestRetainedLSN {
			e.pruneHistoryLocked(lsn)
		}
	}
	if err := e.compactSnapshotLocked(nil); err != nil {
		return err
	}
	if traceEnabled() {
		fmt.Fprintf(os.Stderr, "singlefile: reclaimed before=%d after=%d oldest=%d\n", before, e.walAppliedOffset, e.oldestRetainedLSN)
	}
	return nil
}

// pruneClosedGraph removes two whole graph transactions only when the
// first introduced a previously unseen source and the very next dropped
// it before the retention floor. Track both endpoints, including blocks,
// so the drop cannot be needed to hide an earlier incoming edge. The
// snapshot retains commit timestamps, identities and changefeed rows.
func pruneClosedGraph(raw []byte, floor uint64) ([]byte, error) {
	if floor == 0 {
		return raw, nil
	}
	out := raw[:0]
	var high, candidate uint64
	var owner string
	var rewind int
	for len(raw) > 0 {
		start := raw
		begin, rest, err := nextGraphFrame(raw)
		if err != nil {
			return nil, err
		}
		if begin.Header.RecordType != recordTypeTxBegin {
			return nil, ErrPageCorrupt
		}
		var name string
		var row storage.GraphRow
		prior := high
		ops := 0
		for {
			f, next, err := nextGraphFrame(rest)
			if err != nil {
				return nil, err
			}
			if f.Header.TxID != begin.Header.TxID {
				return nil, ErrPageCorrupt
			}
			rest = next
			if f.Header.RecordType == recordTypeTxCommit {
				if f.Header.LSN >= floor {
					return append(out, start...), nil
				}
				break
			}
			ops++
			if isEdgeBlock(f) {
				block, err := decodeEdgeBlock(f.Payload)
				if err != nil {
					return nil, err
				}
				for i := 0; i < block.n; i++ {
					op := block.row(i)
					high = max(high, op.Src, op.Tgt)
				}
				ops++ // Never elide an edge block, including a one-row block.
				continue
			}
			name, row, err = graphRow(f)
			if err != nil {
				return nil, err
			}
			high = max(high, row.Src, row.Tgt)
		}
		raw = rest
		if ops == 1 && candidate != 0 && row.Op == storage.GraphDrop && row.Src == candidate && owner == name {
			out = out[:rewind]
			candidate = 0
			continue
		}
		candidate = 0
		if ops == 1 && row.Op == storage.GraphAdd && row.Src > prior && row.Src != row.Tgt {
			candidate, owner, rewind = row.Src, name, len(out)
		}
		out = append(out, start[:len(start)-len(raw)]...)
	}
	return out, nil
}
