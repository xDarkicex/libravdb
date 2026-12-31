package singlefile

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"slices"
	"sort"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

type changeMutation struct {
	LSN        uint64
	Source     uint64
	Target     uint64
	Collection string
	ID         string
	Operation  string
	Kind       uint8
}

// changeCommit indexes a contiguous slice [RowStart : RowStart+RowCount] in
// persistedState.ChangeRows.
type changeCommit struct {
	BeforeLSN uint64
	Timestamp int64
	LSN       uint64
	Nonce     [16]byte
	RowStart  uint64
	RowCount  uint32
}

type stagedChangeCommit struct {
	Timestamp int64
	LSN       uint64
	Nonce     [16]byte
	Rows      []changeMutation
	runs      []changeRun
	edgeCount int
	puts      *putChanges
}

// prepareChanges runs before append releases pooled WAL payloads. Only small
// identifiers are retained; vectors and metadata never enter the feed.
func prepareChanges(frames []walRecord) (stagedChangeCommit, error) {
	return prepareLiveChanges(frames, nil, nil)
}

// prepareLiveChanges can reuse immutable identifiers already owned by the
// committing epoch. Recovery and callers with borrowed inputs decode the
// identifiers from the WAL and retain independent copies.
func prepareLiveChanges(frames []walRecord, ops []storage.TxOperation, puts []pendingPut) (stagedChangeCommit, error) {
	var result stagedChangeCommit
	if p := packLivePuts(frames, ops); p != nil {
		// Reuse the scalar commit decoder, including nonce validation.
		result.puts = p
		frames, ops, puts = frames[len(frames)-1:], nil, nil
	}
	var edges *edgeChanges
	if len(ops) > 0 {
		n := 0
		for i := range ops {
			if run := ops[i].EdgeBatch; run != nil && ops[i].Type == storage.TxOperationGraphEdgeBatch {
				n += len(*run)
			}
		}
		edges = newEdgeChanges(n)
		result.Rows = make([]changeMutation, 0, len(ops))
	}
	for i, frame := range frames {
		if len(puts) > 0 && i == puts[0].frame {
			op := &ops[puts[0].op]
			puts = puts[1:]
			// Preserve codec truncation semantics for overlong identifiers.
			if len(op.Collection) <= util.MaxStringLen && len(op.ID) <= util.MaxStringLen {
				result.Rows = append(result.Rows, changeMutation{LSN: frame.Header.LSN, Collection: op.Collection, ID: op.ID, Operation: "record_put"})
				continue
			}
		}
		if frame.Header.RecordType == recordTypeTxCommit {
			result.LSN = frame.Header.LSN
			payload, ok := decodeTxCommitPayload(frame.Payload)
			if !ok && len(frame.Payload) != 0 {
				return result, fmt.Errorf("invalid change commit payload")
			}
			result.Nonce = payload.Nonce
			result.Timestamp = payload.Timestamp
			continue
		}
		if isEdgeBlock(frame) {
			block, err := decodeEdgeBlock(frame.Payload)
			if err != nil {
				return result, err
			}
			if edges != nil && block.n <= cap(edges.src)-len(edges.src) {
				result.addRun(edges, block, frame.Header.LSN)
				continue
			}
			result.Rows = slices.Grow(result.Rows, block.n)
			for i := 0; i < block.n; i++ {
				row := block.row(i)
				result.Rows = append(result.Rows, changeMutation{LSN: frame.Header.LSN + uint64(i), Collection: block.name, Source: row.Src, Target: row.Tgt, Kind: row.Kind, Operation: "edge_add"})
			}
			continue
		}
		mutation, err := decodeChangeMutation(frame)
		if err != nil {
			return result, err
		}
		if mutation.Operation != "" {
			if result.Rows == nil {
				result.Rows = make([]changeMutation, 0, max(len(frames)-2, 1))
			}
			result.Rows = append(result.Rows, mutation)
		}
	}
	return result, nil
}

func (e *Engine) stageChanges(frames []walRecord, ops []storage.TxOperation, puts []pendingPut) error {
	commit, err := prepareLiveChanges(frames, ops, puts)
	if err != nil {
		return err
	}
	if commit.LSN != 0 {
		e.pendingChanges = append(e.pendingChanges, commit)
	}
	return nil
}

func findChangeCommitInsertPos(commits []changeCommit, lsn uint64) (int, bool) {
	n := len(commits)
	if n == 0 || lsn > commits[n-1].LSN {
		return n, false
	}
	pos := sort.Search(n, func(i int) bool { return commits[i].LSN >= lsn })
	if pos < n && commits[pos].LSN == lsn {
		return pos, true
	}
	return pos, false
}

func (e *Engine) publishChanges(staged stagedChangeCommit) {
	if staged.LSN <= e.state.ChangeStartLSN {
		return
	}
	commits := e.state.ChangeCommits
	pos, duplicate := findChangeCommitInsertPos(commits, staged.LSN)
	if duplicate {
		return
	}
	commit := changeCommit{
		BeforeLSN: e.state.ChangeStartLSN,
		Timestamp: staged.Timestamp,
		LSN:       staged.LSN,
		Nonce:     staged.Nonce,
		RowStart:  uint64(e.state.ChangeRows.count()),
		RowCount:  uint32(len(staged.Rows) + staged.edgeCount + staged.puts.count()),
	}
	if len(commits) > 0 {
		commit.BeforeLSN = commits[len(commits)-1].LSN
	}
	if commit.RowCount > 0 {
		e.state.ChangeRows.appendStaged(staged)
	}
	if pos == len(commits) {
		e.state.ChangeCommits = append(commits, commit)
		return
	}
	commits = append(commits, changeCommit{})
	copy(commits[pos+1:], commits[pos:])
	commits[pos] = commit
	e.state.ChangeCommits = commits
}

func (e *Engine) replayChanges(frames []walRecord) error {
	commit, err := prepareChanges(frames)
	if err != nil {
		return err
	}
	if commit.Nonce == [16]byte{} {
		if commit.LSN > e.state.ChangeStartLSN {
			e.state.ChangeStartLSN = commit.LSN
			e.state.ChangeCommits = nil
			e.state.ChangeRows = changeColumns{}
		}
		return nil
	}
	e.publishChanges(commit)
	return nil
}

func changeNonce() [16]byte {
	// rand.Read is guaranteed to fill the buffer or terminate the process.
	var nonce [16]byte
	_, _ = rand.Read(nonce[:])
	return nonce
}

type changePosition struct {
	File   uint64
	Start  uint64
	LSN    uint64
	Offset uint32
	Nonce  [16]byte
}

func encodeChangePosition(p changePosition) string {
	var buf [45]byte
	buf[0] = 1
	binary.LittleEndian.PutUint64(buf[1:9], p.File)
	binary.LittleEndian.PutUint64(buf[9:17], p.Start)
	binary.LittleEndian.PutUint64(buf[17:25], p.LSN)
	binary.LittleEndian.PutUint32(buf[25:29], p.Offset)
	copy(buf[29:], p.Nonce[:])
	return base64.RawURLEncoding.EncodeToString(buf[:])
}
func decodeChangePosition(encoded string) (changePosition, error) {
	var p changePosition
	buf, err := base64.RawURLEncoding.DecodeString(encoded)
	if err != nil || len(buf) != 45 || buf[0] != 1 {
		return p, storage.ErrChangeCursor
	}
	p.File = binary.LittleEndian.Uint64(buf[1:9])
	p.Start = binary.LittleEndian.Uint64(buf[9:17])
	p.LSN = binary.LittleEndian.Uint64(buf[17:25])
	p.Offset = binary.LittleEndian.Uint32(buf[25:29])
	copy(p.Nonce[:], buf[29:])
	return p, nil
}
func (e *Engine) changePosition(index int, offset uint32) changePosition {
	p := changePosition{File: e.fileID, Start: e.state.ChangeStartLSN, LSN: e.state.ChangeStartLSN}
	if index >= 0 {
		commit := e.state.ChangeCommits[index]
		p.LSN, p.Nonce, p.Offset = commit.LSN, commit.Nonce, offset
	}
	return p
}
func (e *Engine) validateChangePosition(p changePosition) (int, error) {
	if p.File != e.fileID || p.Start != e.state.ChangeStartLSN {
		return 0, storage.ErrChangeCursor
	}
	if isChangeStart(p) {
		return 0, nil
	}
	commits := e.state.ChangeCommits
	index := sort.Search(len(commits), func(i int) bool { return commits[i].LSN >= p.LSN })
	if index == len(commits) || commits[index].LSN != p.LSN {
		return 0, storage.ErrChangeCursor
	}
	commit := commits[index]
	if !validChangeOffset(commit, p) {
		return 0, storage.ErrChangeCursor
	}
	if p.Offset == commit.RowCount {
		return index + 1, nil
	}
	return index, nil
}

// ChangeCheckpoint returns the position after all currently committed mutations.
func (e *Engine) ChangeCheckpoint(ctx context.Context) (string, error) {
	if err := e.materialize(); err != nil {
		return "", err
	}

	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err := e.refreshIfBehind(); err != nil {
		return "", err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return "", fmt.Errorf("database is closed")
	}
	return encodeChangePosition(e.changeTail()), nil
}
func (e *Engine) changeTail() changePosition {
	index := len(e.state.ChangeCommits) - 1
	var offset uint32
	if index >= 0 {
		offset = e.state.ChangeCommits[index].RowCount
	}
	return e.changePosition(index, offset)
}

// ReadChanges returns at most limit mutation references. The empty cursor starts
// at StartLSN, which may be later than database creation after an upgrade.
func (e *Engine) ReadChanges(ctx context.Context, after string, limit int) (storage.ChangePage, error) {
	if err := e.materialize(); err != nil {
		return storage.ChangePage{}, err
	}

	var page storage.ChangePage
	if err := ctx.Err(); err != nil {
		return page, err
	}
	if limit < 1 || limit > 10000 {
		return page, fmt.Errorf("change limit must be 1..10000")
	}
	if err := e.refreshIfBehind(); err != nil {
		return page, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return page, fmt.Errorf("database is closed")
	}
	position := e.changePosition(-1, 0)
	var err error
	if after != "" {
		position, err = decodeChangePosition(after)
	}
	if err != nil {
		return page, err
	}
	index, err := e.validateChangePosition(position)
	if err != nil {
		return page, err
	}
	return e.changePage(ctx, position, index, limit)
}
func (e *Engine) changePage(ctx context.Context, position changePosition, index, limit int) (storage.ChangePage, error) {
	page := storage.ChangePage{TransactionComplete: true, StartLSN: e.state.ChangeStartLSN, Watermark: encodeChangePosition(e.changeTail())}
	offset := position.Offset
	if index < len(e.state.ChangeCommits) && e.state.ChangeCommits[index].LSN != position.LSN {
		offset = 0
	}
	for scanned := 0; index < len(e.state.ChangeCommits) && scanned < limit; scanned++ {
		if err := ctx.Err(); err != nil {
			return storage.ChangePage{}, err
		}
		commit := e.state.ChangeCommits[index]
		if commit.RowCount == 0 && commit.LSN > position.LSN {
			page.EmptyCommitLSNs = append(page.EmptyCommitLSNs, commit.LSN)
		}
		offset = appendChangeWindow(&page.Rows, e.state.ChangeRows, commit, offset, limit)
		position = e.changePosition(index, offset)
		if offset < commit.RowCount {
			page.TransactionComplete = false
			break
		}
		index++
		offset = 0
		if len(page.Rows.Operations) == limit {
			break
		}
	}
	page.Next = encodeChangePosition(position)
	page.More = page.Next != page.Watermark
	return page, nil
}
func appendChangeWindow(rows *storage.ChangeRows, slab changeColumns, commit changeCommit, offset uint32, limit int) uint32 {
	if rows.Operations == nil && offset < commit.RowCount {
		*rows = allocateChangeRows(min(limit, 256))
	}
	for offset < commit.RowCount && len(rows.Operations) < limit {
		appendChange(rows, slab, commit, offset)
		offset++
	}
	return offset
}

func validChangeOffset(commit changeCommit, p changePosition) bool {
	return commit.Nonce == p.Nonce && p.Offset <= commit.RowCount
}

func isChangeStart(p changePosition) bool {
	return p.LSN == p.Start && p.Offset == 0 && p.Nonce == [16]byte{}
}

// GraphCommitLSNs seeks directly into the retained commit index. It scans
// at most 512 commits under the read lock and returns an exclusive cursor
// for the next page. A zero kind requests every commit in (after, through].
func (e *Engine) GraphCommitLSNs(ctx context.Context, after, through uint64, kind uint8) ([]uint64, uint64, error) {
	if err := e.materialize(); err != nil {
		return nil, 0, err
	}

	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if err := e.refreshIfBehind(); err != nil {
		return nil, 0, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return nil, 0, fmt.Errorf("database is closed")
	}
	if after < e.state.ChangeStartLSN {
		return nil, 0, storage.ErrChangeCursor
	}
	commits := e.state.ChangeCommits
	start := sort.Search(len(commits), func(i int) bool { return commits[i].LSN > after })
	stop := sort.Search(len(commits), func(i int) bool { return commits[i].LSN > through })
	if start >= stop {
		return nil, through, nil
	}
	next := through
	if stop-start > 512 {
		stop = start + 512
		next = commits[stop-1].LSN
	}
	out := make([]uint64, 0, stop-start)
	rows := &e.state.ChangeRows
	for _, c := range commits[start:stop] {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		if kind != 0 {
			relevant := false
			for i := c.RowStart; i < c.RowStart+uint64(c.RowCount); i++ {
				if i&255 == 0 {
					if err := ctx.Err(); err != nil {
						return nil, 0, err
					}
				}
				m := rows.at(i)
				op, edgeKind := m.Operation, m.Kind
				if (op != "edge_add" && op != "edge_remove") || edgeKind == kind {
					relevant = true
					break
				}
			}
			if !relevant {
				continue
			}
		}
		out = append(out, c.LSN)
	}
	return out, next, ctx.Err()
}
