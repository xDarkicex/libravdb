package libravdb

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

var (
	ErrEpochClosed           = errors.New("epoch transaction is closed")
	ErrEpochSnapshotMismatch = errors.New("epoch snapshot mismatch: AS OF incompatible with pinned epoch snapshot")
	ErrSavepointExists       = errors.New("savepoint already exists")
	ErrSavepointNotFound     = errors.New("savepoint not found")
	ErrSavepointNotTop       = errors.New("savepoint is not the top-most savepoint")
	ErrSavepointOutsideEpoch = errors.New("savepoint is only valid inside an epoch transaction")
	ErrGraphWriteConflict    = storage.ErrGraphWriteConflict
)

type epochContextKey struct{}

// EpochTx is the transaction context for an agent scratchpad. Record/vector
// mutations and graph mutations are staged until Commit. Rollback discards
// every staged mutation without appending WAL frames.
//
// Read-your-writes semantics: graph reads within the epoch are served from
// a snapshot pinned at epochLSN (the committed state visible at BeginEpochTx
// time). Staged edge operations (adds/removes) are merged on top. Concurrent
// commits from other sessions at higher LSNs are invisible.
//
// The epoch owns a TemporalSnapshot handle from begin until Commit/Rollback,
// preventing compaction from evicting the base state while the epoch is active.
type EpochTx struct {
	edgeScratch      edgeScratch
	graphBuffer      *graph.TxnBuffer
	sessionCtx       sessionEpochContext
	sharedGraphOwner string

	db       *Database
	record   Tx
	graphs   map[string]*graph.Txn
	epochLSN uint64 // snapshot LSN captured at BeginEpochTx; 0 = live reads
	mu       sync.Mutex
	closed   bool

	// snapshot is the pinned temporal snapshot handle. It is held from
	// BeginEpochTx/BeginEpochTxAt until Commit/Rollback to prevent
	// retention/compaction from invalidating the epoch's base state.
	snapshot *TemporalSnapshot

	// Provisional node IDs for staged records, keyed by (collection, recordID).
	// Staged inserts are not yet committed to storage, so they have no durable
	// node ID mapping. The epoch assigns temporary node IDs so staged records
	// can be referenced by INSERT INTO GRAPH_EDGES within the same epoch.
	provisionalNodes map[string]uint64 // "collection\x00recordID" → provisional nodeID
	nextProvisional  uint64            // counter, starts high to avoid live collisions

	// Savepoint stack for agent hypothesis branching. Each savepoint records
	// the position in the append-only mutation logs so rollback can truncate.
	savepoints []epochSavepoint
	// Graph labels and relationship checks are staged with the record and
	// graph changes so a savepoint can discard them together.
	graphLabels        []epochGraphLabel
	graphEdgeChecks    []storage.TxOperation
	graphEdgeCheckKeys map[epochGraphEdgeKey]struct{}

	// generation increments on every mutation, invalidating epoch-local caches.
	generation uint64
}

// epochSavepoint marks a position in the epoch's mutation logs.
type epochSavepoint struct {
	name              string
	recordLogLen      int            // len(recordTx.ops) at savepoint
	graphDropLen      int            // len(recordTx.graphDrops) at savepoint
	graphOpLen        map[string]int // collection → len(txn.OrderedStagedOps()) at savepoint
	graphLabelLen     int
	graphEdgeCheckLen int
	provisionalNodes  map[string]uint64 // snapshot of provisionalNodes
	nextProvisional   uint64            // snapshot of nextProvisional
	generation        uint64
}

type epochGraphEdgeKey struct {
	collection string
	from, to   uint64
	kind       uint8
}

type epochGraphLabel struct {
	collection string
	recordID   string
	label      string
}

// SnapshotLSN returns the pinned snapshot LSN for this epoch. Zero means
// no snapshot was captured (e.g. storage does not support temporal resolution).
func (e *EpochTx) SnapshotLSN() uint64 { return e.epochLSN }

// releaseSnapshot releases the pinned temporal snapshot exactly once.
// Safe to call multiple times — subsequent calls are no-ops.
func (e *EpochTx) releaseSnapshot() {
	if e.snapshot != nil {
		e.snapshot.Close()
		e.snapshot = nil
	}
}

// BeginEpochTx starts an isolated agent scratchpad transaction pinned at the
// current committed state. Delegates to BeginEpochTxAt with time.Now().UTC().
func (db *Database) BeginEpochTx(ctx context.Context) (*EpochTx, error) {
	return db.BeginEpochTxAt(ctx, time.Now().UTC())
}

// BeginEpochTxAt starts an isolated agent scratchpad transaction pinned at the
// historical committed state as of the given timestamp. The epoch owns a
// TemporalSnapshot handle preventing compaction from evicting the base state
// while the epoch is active. If the requested timestamp predates retained
// history, ErrRetentionExpired is returned.
func (db *Database) BeginEpochTxAt(ctx context.Context, t time.Time) (*EpochTx, error) {
	tx, err := db.BeginTx(ctx)
	if err != nil {
		return nil, err
	}
	snap, err := db.SnapshotAt(ctx, t)
	if err != nil {
		rollbackErr := tx.Rollback(ctx)
		return nil, errors.Join(fmt.Errorf("resolve snapshot at %v: %w", t, err), rollbackErr)
	}
	return newEpochTx(db, tx, snap.LSN, snap), nil
}

// beginPinnedReadEpoch reuses the pin already held by QueryAtLSN.
func (db *Database) beginPinnedReadEpoch(ctx context.Context, lsn uint64) (*EpochTx, error) {
	tx, err := db.BeginTx(ctx)
	if err != nil {
		return nil, err
	}
	return newEpochTx(db, tx, lsn, nil), nil
}

func newEpochTx(db *Database, tx Tx, lsn uint64, snapshot *TemporalSnapshot) *EpochTx {
	return &EpochTx{
		db:               db,
		record:           tx,
		epochLSN:         lsn,
		snapshot:         snapshot,
		provisionalNodes: make(map[string]uint64),
		nextProvisional:  1 << 62, // high range to avoid collisions with live node IDs
	}
}

// Context returns a child context carrying this epoch. SQL execution methods
// use it to select staged overlays without changing the normal query API.

// Savepoint creates a named savepoint at the current mutation state.
// Duplicate names within the same epoch are rejected.
func (e *EpochTx) Savepoint(name string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrEpochClosed
	}
	for _, sp := range e.savepoints {
		if sp.name == name {
			return fmt.Errorf("%w: %q", ErrSavepointExists, name)
		}
	}
	recordTx, ok := e.record.(*transaction)
	if !ok {
		return fmt.Errorf("record transaction is not a *transaction")
	}
	recordTx.mu.Lock()
	recordLogLen := len(recordTx.ops)
	graphDropLen := len(recordTx.graphDrops)
	recordTx.mu.Unlock()
	sp := epochSavepoint{
		name:              name,
		recordLogLen:      recordLogLen,
		graphDropLen:      graphDropLen,
		graphOpLen:        make(map[string]int, len(e.graphs)),
		graphLabelLen:     len(e.graphLabels),
		graphEdgeCheckLen: len(e.graphEdgeChecks),
		provisionalNodes:  make(map[string]uint64, len(e.provisionalNodes)),
		nextProvisional:   e.nextProvisional,
		generation:        e.generation,
	}
	for colName, gtx := range e.graphs {
		sp.graphOpLen[colName] = gtx.StagedLen()
	}
	for k, v := range e.provisionalNodes {
		sp.provisionalNodes[k] = v
	}
	e.savepoints = append(e.savepoints, sp)
	return nil
}

// RollbackTo restores the epoch state to the named savepoint.
// Younger savepoints are discarded. The savepoint remains active.
func (e *EpochTx) RollbackTo(name string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrEpochClosed
	}
	idx := -1
	for i, sp := range e.savepoints {
		if sp.name == name {
			idx = i
			break
		}
	}
	if idx < 0 {
		return fmt.Errorf("%w: %q", ErrSavepointNotFound, name)
	}
	sp := e.savepoints[idx]

	recordTx, ok := e.record.(*transaction)
	if !ok {
		return fmt.Errorf("record transaction is not a *transaction")
	}

	recordTx.rewindTo(sp)
	if err := e.rewindGraphs(sp); err != nil {
		return err
	}
	e.restoreEpochState(sp)
	// Discard younger savepoints.
	e.savepoints = e.savepoints[:idx+1]
	return nil
}

func (recordTx *transaction) rewindTo(sp epochSavepoint) {
	// Truncate record mutation log.
	recordTx.mu.Lock()
	if len(recordTx.ops) > sp.recordLogLen {
		clear(recordTx.ops[sp.recordLogLen:])
		recordTx.ops = recordTx.ops[:sp.recordLogLen]
		if recordTx.indexedOps > sp.recordLogLen {
			recordTx.endpoints = nil
			recordTx.indexedOps = 0
		}
	}
	if len(recordTx.graphDrops) > sp.graphDropLen {
		recordTx.graphDrops = recordTx.graphDrops[:sp.graphDropLen]
	}
	recordTx.mu.Unlock()

}

func (e *EpochTx) rewindGraphs(sp epochSavepoint) error {
	// Rebuild graph transactions: replay surviving ordered operations
	// in original append order. Never replay grouped by kind — edge
	// add/remove sequences are semantically observable.
	for colName, gtx := range e.graphs {
		survivingLen := min(sp.graphOpLen[colName], gtx.StagedLen())

		// If no operations survive and no graph transaction existed at
		// the savepoint, remove the graph transaction entirely.
		if survivingLen == 0 && sp.graphOpLen[colName] == 0 {
			delete(e.graphs, colName)
			continue
		}

		surviving := gtx.OrderedStagedOps()[:survivingLen]

		col, cerr := e.db.GetCollection(colName)
		if cerr != nil {
			return cerr
		}
		g := col.GetGraph()
		if g == nil {
			continue
		}

		fresh := g.BeginTxn()
		fresh.SetEpochLSN(e.epochLSN)
		fresh.SetCollection(colName)

		if err := replayEpochGraph(fresh, surviving); err != nil {
			return err
		}
		fresh.SetCollection(colName)
		e.graphs[colName] = fresh
	}

	return nil
}

func replayEpochGraph(fresh *graph.Txn, surviving []graph.StagedGraphOp) error {
	for _, op := range surviving {
		fresh.SetCollection(op.Collection)
		switch op.Kind {
		case graph.StagedGraphEdgeAdd:
			if err := fresh.AddEdgeWithPropertiesJSON(op.Src, op.Tgt, op.Weight, op.EdgeKind, op.Properties); err != nil {
				return err
			}
		case graph.StagedGraphEdgeRemove:
			if err := fresh.RemoveEdge(op.Src, op.Tgt, op.EdgeKind); err != nil {
				return err
			}
		case graph.StagedGraphNodeDrop:
			if err := fresh.DropNodeEdges(op.NodeID); err != nil {
				return err
			}
		}
	}

	return nil
}

func (e *EpochTx) restoreEpochState(sp epochSavepoint) {
	// Restore provisional nodes.
	// Clone to avoid aliasing the savepoint's map.
	e.provisionalNodes = make(map[string]uint64, len(sp.provisionalNodes))
	for k, v := range sp.provisionalNodes {
		e.provisionalNodes[k] = v
	}
	e.nextProvisional = sp.nextProvisional
	if len(e.graphLabels) > sp.graphLabelLen {
		e.graphLabels = e.graphLabels[:sp.graphLabelLen]
		for _, check := range e.graphEdgeChecks[sp.graphEdgeCheckLen:] {
			delete(e.graphEdgeCheckKeys, epochGraphEdgeKey{check.Collection, check.EdgeSrc, check.EdgeTgt, check.EdgeKind})
		}
		clear(e.graphEdgeChecks[sp.graphEdgeCheckLen:])
		e.graphEdgeChecks = e.graphEdgeChecks[:sp.graphEdgeCheckLen]
	}
	e.generation++ // invalidates caches

}

// ReleaseSavepoint removes the named savepoint without changing any mutations.
// Only the top-most savepoint may be released.
func (e *EpochTx) ReleaseSavepoint(name string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrEpochClosed
	}
	if len(e.savepoints) == 0 {
		return fmt.Errorf("%w: %q", ErrSavepointNotFound, name)
	}
	top := e.savepoints[len(e.savepoints)-1]
	if top.name != name {
		return fmt.Errorf("%w: %q (top is %q)", ErrSavepointNotTop, name, top.name)
	}
	e.savepoints = e.savepoints[:len(e.savepoints)-1]
	return nil
}

func (e *EpochTx) Context(ctx context.Context) context.Context {
	return context.WithValue(ctx, epochContextKey{}, e)
}

func epochFromContext(ctx context.Context) *EpochTx {
	if ctx == nil {
		return nil
	}
	e, _ := ctx.Value(epochContextKey{}).(*EpochTx)
	return e
}

// RecordTx returns the staged record/vector transaction.
func (e *EpochTx) RecordTx() (Tx, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, ErrEpochClosed
	}
	return e.record, nil
}

// Insert stages a vector record in the epoch.
func (e *EpochTx) Insert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	epochCtx := e.Context(ctx)
	if err := tx.Insert(epochCtx, collection, id, vector, metadata); err != nil {
		return err
	}
	// Assign a provisional node ID only after staging succeeds so a failed
	// insert cannot leave an endpoint visible in GRAPH_NODES or graph lookup.
	e.mu.Lock()
	key := collection + "\x00" + id
	if _, exists := e.provisionalNodes[key]; !exists {
		e.provisionalNodes[key] = e.nextProvisional
		e.nextProvisional++
	}
	e.generation++
	e.mu.Unlock()
	return nil
}

// LookupNodeID resolves a record ID to a graph node ID within the epoch.
// Staged inserts get provisional IDs; committed records resolve via storage.
func (e *EpochTx) LookupNodeID(ctx context.Context, collection, id string) (uint64, error) {
	owner, err := e.db.GetCollection(collection)
	if err != nil {
		return 0, err
	}
	return e.lookupCollectionNode(ctx, owner, id)
}

// The batch resolver already owns the collection handle. Take one epoch
// snapshot for both provisional identity and record visibility.
func (e *EpochTx) lookupCollectionNode(ctx context.Context, col *Collection, id string) (uint64, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return 0, ErrEpochClosed
	}
	nid, staged := e.provisionalNodes[col.name+"\x00"+id]
	record, _ := e.record.(*transaction)
	lsn := e.epochLSN
	e.mu.Unlock()
	visible, err := col.visibleEndpoint(ctx, id, lsn, record)
	if err != nil {
		return 0, err
	}
	if !visible {
		return 0, fmt.Errorf("%w: %s", ErrRecordNotFound, id)
	}
	if staged {
		return nid, nil
	}
	return col.LookupNodeID(ctx, id)
}

// RegisterVertexLabel stages a label assignment in the same WAL transaction
// as the epoch's record and edge mutations.
func (e *EpochTx) RegisterVertexLabel(collection, recordID, label string) error {
	if collection == "" || recordID == "" || label == "" {
		return fmt.Errorf("graph vertex label requires collection, record ID, and label")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrEpochClosed
	}
	e.graphLabels = append(e.graphLabels, epochGraphLabel{collection: collection, recordID: recordID, label: label})
	e.generation++
	return nil
}

// ResolveNodeID maps a graph node ID back to a (collection, recordID) pair.
// Provisional IDs are resolved from the epoch's local mapping; committed IDs
// are resolved via the database's live reverse directory.
func (e *EpochTx) ResolveNodeID(ctx context.Context, nodeID uint64) (string, string, error) {
	e.mu.Lock()
	for compositeKey, nid := range e.provisionalNodes {
		if nid == nodeID {
			e.mu.Unlock()
			// compositeKey is "collection\x00recordID"
			parts := splitCompositeKey(compositeKey)
			if len(parts) == 2 {
				visible, err := e.recordVisible(ctx, parts[0], parts[1])
				if err != nil {
					return "", "", err
				}
				if !visible {
					return "", "", fmt.Errorf("%w: %d", ErrRecordNotFound, nodeID)
				}
				return parts[0], parts[1], nil
			}
			return "", compositeKey, nil
		}
	}
	e.mu.Unlock()
	collection, id, err := e.db.ResolveNodeID(ctx, nodeID)
	if err != nil {
		return "", "", err
	}
	if parent, _, shard := parseShardName(collection); shard {
		if _, err := e.db.GetCollection(parent); err == nil {
			collection = parent
		}
	}
	visible, err := e.recordVisible(ctx, collection, id)
	if err != nil {
		return "", "", err
	}
	if !visible {
		return "", "", fmt.Errorf("%w: %d", ErrRecordNotFound, nodeID)
	}
	return collection, id, nil
}

// Update stages a vector record update in the epoch.
func (e *EpochTx) Update(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	epochCtx := e.Context(ctx)
	if err := tx.Update(epochCtx, collection, id, vector, metadata); err != nil {
		return err
	}
	e.mu.Lock()
	e.generation++
	e.mu.Unlock()
	return nil
}

// UpdateIfVersion stages a vector record update in the epoch, conditional on
// the record's current version.
//
// The version is validated when the epoch commits, against the transaction's
// base snapshot, so an update that was computed from a stale read fails
// instead of overwriting a concurrent write.
func (e *EpochTx) UpdateIfVersion(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	epochCtx := e.Context(ctx)
	if err := tx.UpdateIfVersion(epochCtx, collection, id, vector, metadata, expectedVersion); err != nil {
		return err
	}
	e.mu.Lock()
	e.generation++
	e.mu.Unlock()
	return nil
}

// replaceProperties stages a complete property image with the same optimistic
// version checks and constraints as a delta update.
func (e *EpochTx) replaceProperties(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, version uint64) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	record, ok := tx.(*transaction)
	if !ok {
		return ErrTxEngineUnsupported
	}
	if err := record.stageUpdate(e.Context(ctx), collection, id, vector, metadata, version, version != 0, true); err != nil {
		return err
	}
	e.mu.Lock()
	e.generation++
	e.mu.Unlock()
	return nil
}

// Upsert stages an insert-or-replace mutation in the epoch overlay. SQL
// ON CONFLICT execution uses this only after it has resolved a non-conflicting
// proposed row; conflicting DO UPDATE paths use Update so unspecified columns
// retain their existing values.
func (e *EpochTx) Upsert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	return e.upsert(ctx, collection, id, vector, metadata, false)
}

func (e *EpochTx) upsert(ctx context.Context, collection, id string, vector []float32, metadata map[string]any, owned bool) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	_, durableNodeErr := e.db.GetNodeID(ctx, collection, id)
	epochCtx := e.Context(ctx)
	if native, ok := tx.(*transaction); owned && ok {
		err = native.stagePut(epochCtx, collection, id, vector, metadata, txMutationUpsert, true)
	} else {
		err = tx.Upsert(epochCtx, collection, id, vector, metadata)
	}
	if err != nil {
		return err
	}
	e.mu.Lock()
	key := collection + "\x00" + id
	if durableNodeErr != nil {
		if _, exists := e.provisionalNodes[key]; !exists {
			e.provisionalNodes[key] = e.nextProvisional
			e.nextProvisional++
		}
	}
	e.generation++
	e.mu.Unlock()
	return nil
}

// Rename stages a primary-key migration inside the epoch overlay.
func (e *EpochTx) Rename(ctx context.Context, collection, oldID, newID string, vector []float32, metadata map[string]interface{}) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	epochCtx := e.Context(ctx)
	if err := tx.Rename(epochCtx, collection, oldID, newID, vector, metadata); err != nil {
		return err
	}
	e.mu.Lock()
	oldKey := collection + "\x00" + oldID
	newKey := collection + "\x00" + newID
	if provisional, ok := e.provisionalNodes[oldKey]; ok {
		delete(e.provisionalNodes, oldKey)
		e.provisionalNodes[newKey] = provisional
	}
	e.mu.Unlock()
	e.generation++
	return nil
}

// Delete stages a vector record deletion in the epoch.
func (e *EpochTx) Delete(ctx context.Context, collection, id string) error {
	return e.delete(ctx, collection, id, 0)
}

func (e *EpochTx) delete(ctx context.Context, collection, id string, version uint64) error {
	tx, err := e.RecordTx()
	if err != nil {
		return err
	}
	// A provisional node has no live reverse-directory entry, so its staged
	// graph edges must be dropped in the epoch overlay explicitly. Committed
	// nodes are handled by transaction.delete's durable graph-drop operation.
	e.mu.Lock()
	key := collection + "\x00" + id
	provisionalID, provisional := e.provisionalNodes[key]
	e.mu.Unlock()
	epochCtx := e.Context(ctx)
	if version == 0 {
		err = tx.Delete(epochCtx, collection, id)
	} else {
		err = tx.DeleteIfVersion(epochCtx, collection, id, version)
	}
	if err != nil {
		return err
	}
	if provisional {
		if err := e.DropGraphNodeEdges(collection, provisionalID); err != nil {
			return err
		}
		e.mu.Lock()
		delete(e.provisionalNodes, key)
		e.mu.Unlock()
	}
	e.mu.Lock()
	e.generation++
	e.mu.Unlock()
	return nil
}

// recordVisible reports whether a record is visible in the current epoch
// branch without materializing the entire collection. It applies the pinned
// snapshot first, then the ordered record mutations with last-write-wins
// semantics. This is used to prevent stale GRAPH_NODES mappings from being
// returned after an epoch-local delete or snapshot exclusion.
func (e *EpochTx) recordVisible(ctx context.Context, collection, id string) (bool, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return false, ErrEpochClosed
	}
	recordTx, _ := e.record.(*transaction)
	snapshotLSN := e.epochLSN
	e.mu.Unlock()

	col, err := e.db.GetCollection(collection)
	if err != nil {
		return false, err
	}
	return col.visibleEndpoint(ctx, id, snapshotLSN, recordTx)
}

func (col *Collection) visibleEndpoint(ctx context.Context, id string, snapshotLSN uint64, recordTx *transaction) (bool, error) {
	// A staged mutation already determines visibility, including deletes
	// and both sides of a rename. Only unchanged keys need a snapshot read.
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if recordTx != nil {
		if visible, known := recordTx.stagedEndpoint(col.name, id); known {
			return visible, nil
		}
	}
	return col.endpointAt(ctx, id, snapshotLSN)
}

func (col *Collection) endpointAt(ctx context.Context, id string, lsn uint64) (bool, error) {
	if lsn == 0 {
		_, err := col.Get(ctx, id)
		if errors.Is(err, ErrRecordNotFound) {
			return false, nil
		}
		return err == nil, err
	}
	if reader, ok := col.db.storage.(interface {
		RecordVisibleAtLSN(string, string, uint64) (bool, error)
	}); ok {
		physical := col.name
		if col.shards != nil {
			physical = col.getShard(id).name
		}
		return reader.RecordVisibleAtLSN(physical, id, lsn)
	}
	rec, err := col.GetAtLSN(ctx, id, lsn)
	return rec != nil, err
}

// Replay each new mutation once, even when both endpoints of every edge
// are checked. Updates cannot create or remove an endpoint. A savepoint
// rollback invalidates the index if it discards already indexed mutations.
func (tx *transaction) stagedEndpoint(collection, id string) (bool, bool) {
	tx.mu.Lock()
	defer tx.mu.Unlock()
	if len(tx.ops) == 0 {
		return false, false
	}
	if tx.endpoints == nil {
		tx.endpoints = make(map[endpointKey]bool, len(tx.ops))
	}
	for ; tx.indexedOps < len(tx.ops); tx.indexedOps++ {
		op := &tx.ops[tx.indexedOps]
		key := endpointKey{op.collection, op.id}
		switch op.kind {
		case txMutationDelete:
			tx.endpoints[key] = false
		case txMutationRename:
			tx.endpoints[endpointKey{op.collection, op.oldID}] = false
			tx.endpoints[key] = true
		case txMutationInsert, txMutationUpsert:
			tx.endpoints[key] = true
		}
	}
	visible, ok := tx.endpoints[endpointKey{collection, id}]
	return visible, ok
}

// Query executes a SQL statement against this epoch context. Graph traversal
// and multimodal candidate generation can therefore observe staged edges.
func (e *EpochTx) Query(ctx context.Context, sql string, params QueryParams) (*SearchResults, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrEpochClosed
	}
	e.mu.Unlock()
	return e.db.queryWithContext(e.Context(ctx), sql, params)
}

// QueryWithSessionConfig executes SQL against the epoch snapshot with
// connection-local settings applied to query-local execution.
func (e *EpochTx) QueryWithSessionConfig(ctx context.Context, sql string, params QueryParams, config *SessionConfig) (*SearchResults, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrEpochClosed
	}
	e.mu.Unlock()
	return e.db.queryWithBoundParamsAndConfig(e.Context(ctx), sql, optimizer.NewParameterSet(params), params, config)
}

// QueryWithBoundParams executes SQL with values already decoded into the
// native typed parameter set. It is used by pgwire extended execution so no
// SQL text substitution or map/string normalization is required.
func (e *EpochTx) QueryWithBoundParams(ctx context.Context, sql string, params *optimizer.ParameterSet) (*SearchResults, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrEpochClosed
	}
	e.mu.Unlock()
	return e.db.queryWithBoundParams(e.Context(ctx), sql, params, nil)
}

// QueryWithBoundParamsAndSessionConfig preserves epoch visibility while
// applying the caller's connection-local execution settings.
func (e *EpochTx) QueryWithBoundParamsAndSessionConfig(ctx context.Context, sql string, params *optimizer.ParameterSet, config *SessionConfig) (*SearchResults, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrEpochClosed
	}
	e.mu.Unlock()
	return e.db.queryWithBoundParamsAndConfig(e.Context(ctx), sql, params, nil, config)
}

// ListRecords returns the collection view with staged record mutations
// overlaid on the committed state visible at the epoch's pinned snapshot LSN.
// When epochLSN > 0, the base view uses ListVisibleAtLSN instead of live ListAll
// so that records committed after the epoch began are excluded.
func (e *EpochTx) ListRecords(ctx context.Context, collection string) ([]Record, error) {
	return e.listRecords(ctx, collection, nil)
}

func (e *EpochTx) listRecords(ctx context.Context, collection string, charge func() error) ([]Record, error) {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrEpochClosed
	}
	recordTx, ok := e.record.(*transaction)
	snapshotLSN := e.epochLSN
	e.mu.Unlock()

	col, err := e.db.GetCollection(collection)
	if err != nil {
		return nil, err
	}

	// Charge the scan while reading the snapshot so a broad pattern cannot
	// buffer the entire collection after reaching its budget.
	var base []Record
	var budgetErr error
	if snapshotLSN > 0 {
		err = col.ListVisibleAtLSN(ctx, snapshotLSN, func(rec *Record) bool {
			if charge != nil {
				budgetErr = charge()
				if budgetErr != nil {
					return false
				}
			}
			base = append(base, *rec)
			return true
		})
	} else {
		base, err = col.ListAll(ctx)
		if charge != nil {
			for range base {
				if budgetErr = charge(); budgetErr != nil {
					break
				}
			}
		}
	}
	if budgetErr != nil {
		return nil, budgetErr
	}

	if err != nil {
		return nil, err
	}
	if !ok {
		return base, nil
	}
	recordTx.mu.Lock()
	ops := append([]txMutation(nil), recordTx.ops...)
	recordTx.mu.Unlock()
	// The snapshot already has one record per ID in iteration order.
	// Rebuilding it through an overlay is only needed for staged mutations.
	if len(ops) == 0 && len(base) != 0 {
		return base, nil
	}
	byID := make(map[string]Record, len(base)+len(ops))
	order := make([]string, 0, len(base)+len(ops))
	for _, rec := range base {
		byID[rec.ID] = rec
		order = append(order, rec.ID)
	}
	for _, op := range ops {
		if op.collection != collection {
			continue
		}
		switch op.kind {
		case txMutationDelete:
			delete(byID, op.id)
		case txMutationUpdate:
			if current, ok := byID[op.id]; ok {
				if op.vector != nil {
					current.Vector = cloneVector(op.vector)
				}
				current.Metadata = op.readMetadata(current.Metadata)
				byID[op.id] = current
			}
		case txMutationInsert, txMutationUpsert:
			if _, exists := byID[op.id]; !exists {
				order = append(order, op.id)
			}
			byID[op.id] = Record{ID: op.id, Vector: cloneVector(op.vector), Metadata: op.copyFields()}
		case txMutationRename:
			delete(byID, op.oldID)
			if _, exists := byID[op.id]; !exists {
				order = append(order, op.id)
			}
			byID[op.id] = Record{ID: op.id, Vector: cloneVector(op.vector), Metadata: op.copyFields()}
		}
	}
	out := make([]Record, 0, len(byID))
	for _, id := range order {
		if rec, exists := byID[id]; exists {
			out = append(out, rec)
		}
	}
	return out, nil
}

func (e *EpochTx) beginGraphTxn(g Graph, collection string) *graph.Txn {
	if e.graphBuffer != nil {
		storeGraph := g
		if bound, ok := g.(*collectionGraph); ok {
			storeGraph = bound.Graph
		}
		if store, ok := storeGraph.(interface {
			BeginBufferedTxn(string, *graph.TxnBuffer) *graph.Txn
		}); ok {
			return store.BeginBufferedTxn(collection, e.graphBuffer)
		}
	}
	return g.BeginTxn()
}

// GraphTxn returns the staged graph transaction for a collection.
func (e *EpochTx) GraphTxn(collection string) (*graph.Txn, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, ErrEpochClosed
	}
	if tx := e.graphs[collection]; tx != nil {
		return tx, nil
	}
	col, err := e.db.GetCollection(collection)
	if err != nil {
		return nil, err
	}
	g := col.GetGraph()
	if g == nil {
		return nil, errors.New("collection has no graph")
	}
	// SQL graph tables share the database graph. Keep one commit stream,
	// but route every operation to its source collection in the WAL.
	if _, shared := g.(*collectionGraph); shared {
		if primary := e.graphs[e.sharedGraphOwner]; primary != nil {
			return primary.ForCollection(collection), nil
		}
		e.sharedGraphOwner = collection
	}
	tx := e.beginGraphTxn(g, collection)
	if tx == nil {
		return nil, errors.New("graph unavailable")
	}
	tx.SetEpochLSN(e.epochLSN) // pin read snapshot
	tx.SetCollection(collection)
	if e.graphs == nil {
		e.graphs = make(map[string]*graph.Txn)
	}
	e.graphs[collection] = tx
	return tx, nil
}

// AddGraphEdge stages a directed edge add within the epoch. Increments generation.
func (e *EpochTx) AddGraphEdge(collection string, src, tgt uint64, weight float32, kind uint8) error {
	return e.AddGraphEdgeWithPropertiesJSON(collection, src, tgt, weight, kind, nil)
}

// GraphEdgeMutation describes one desired outgoing relationship using stable
// record IDs rather than internal graph node IDs.
type GraphEdgeMutation struct {
	TargetID string
	EdgeType string
	Weight   float32
}

// AddGraphEdgeByID stages a graph mutation using application record IDs. It
// resolves the IDs inside the epoch so staged inserts and ordinary committed
// records participate in the same atomic graph/record commit.
func (e *EpochTx) AddGraphEdgeByID(ctx context.Context, collection, sourceID, targetID, edgeType string, weight float32) error {
	kind := ResolveEdgeKind(edgeType)
	if kind == 0 {
		return fmt.Errorf("unknown edge kind %q", edgeType)
	}
	source, err := e.LookupNodeID(ctx, collection, sourceID)
	if err != nil {
		return err
	}
	target, err := e.LookupNodeID(ctx, collection, targetID)
	if err != nil {
		return err
	}
	return e.AddGraphEdge(collection, source, target, weight, kind)
}

// AddGraphEdgeWithPropertiesJSON stages an edge property envelope through the
// same ordered epoch operation log as ordinary graph edges.
func (e *EpochTx) AddGraphEdgeWithPropertiesJSON(collection string, src, tgt uint64, weight float32, kind uint8, properties []byte) error {
	gtx, err := e.GraphTxn(collection)
	if err != nil {
		return err
	}
	if err := gtx.AddEdgeWithPropertiesJSON(src, tgt, weight, kind, properties); err != nil {
		return err
	}
	e.generation++
	return nil
}

// RemoveGraphEdge stages a directed edge remove within the epoch. Increments generation.
func (e *EpochTx) RemoveGraphEdge(collection string, src, tgt uint64, kind uint8) error {
	gtx, err := e.GraphTxn(collection)
	if err != nil {
		return err
	}
	if err := gtx.RemoveEdge(src, tgt, kind); err != nil {
		return err
	}
	e.generation++
	return nil
}

// RemoveGraphEdgeByID stages an edge removal using stable record IDs.
func (e *EpochTx) RemoveGraphEdgeByID(ctx context.Context, collection, sourceID, targetID, edgeType string) error {
	kind := ResolveEdgeKind(edgeType)
	if kind == 0 {
		return fmt.Errorf("unknown edge kind %q", edgeType)
	}
	source, err := e.LookupNodeID(ctx, collection, sourceID)
	if err != nil {
		return err
	}
	target, err := e.LookupNodeID(ctx, collection, targetID)
	if err != nil {
		return err
	}
	return e.RemoveGraphEdge(collection, source, target, kind)
}

// ReplaceGraphEdgesByID atomically reconciles one source's outgoing edges of
// one type. Existing edges of that type are removed and the desired set is
// staged in their place; unrelated edge types remain untouched.
func (e *EpochTx) ReplaceGraphEdgesByID(ctx context.Context, collection, sourceID, edgeType string, desired []GraphEdgeMutation) error {
	kind := ResolveEdgeKind(edgeType)
	if kind == 0 {
		return fmt.Errorf("unknown edge kind %q", edgeType)
	}
	source, err := e.LookupNodeID(ctx, collection, sourceID)
	if err != nil {
		return err
	}
	gtx, err := e.GraphTxn(collection)
	if err != nil {
		return err
	}
	col, err := e.db.GetCollection(collection)
	if err != nil {
		return err
	}
	var existing []Edge
	if e.epochLSN != 0 {
		existing, err = col.GetGraph().NeighborsAtLSN(source, e.epochLSN)
	} else {
		existing, err = col.GetGraph().Neighbors(source)
	}
	if err != nil {
		return err
	}
	for _, edge := range existing {
		if edge.GetKind() == kind {
			if err := gtx.RemoveEdge(source, edge.Target, kind); err != nil {
				return err
			}
		}
	}
	for _, mutation := range desired {
		if mutation.EdgeType != "" && !strings.EqualFold(mutation.EdgeType, edgeType) {
			return fmt.Errorf("replacement edge type %q does not match %q", mutation.EdgeType, edgeType)
		}
		target, lookupErr := e.LookupNodeID(ctx, collection, mutation.TargetID)
		if lookupErr != nil {
			return lookupErr
		}
		if err := gtx.AddEdge(source, target, mutation.Weight, kind); err != nil {
			return err
		}
	}
	e.mu.Lock()
	e.generation++
	e.mu.Unlock()
	return nil
}

// DropGraphNodeEdges stages a node-edge drop within the epoch. Increments generation.
func (e *EpochTx) DropGraphNodeEdges(collection string, nodeID uint64) error {
	gtx, err := e.GraphTxn(collection)
	if err != nil {
		return err
	}
	if err := gtx.DropNodeEdges(nodeID); err != nil {
		return err
	}
	e.generation++
	return nil
}

// Rollback discards all staged records, vectors, and graph operations.
// The pinned snapshot is released.
func (e *EpochTx) Rollback(ctx context.Context) error {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return ErrEpochClosed
	}
	e.closed = true
	e.releaseSnapshot()
	// closed prevents subsequent graph creation or savepoint rewinds.
	graphs := e.graphs
	record := e.record
	e.mu.Unlock()
	for _, tx := range graphs {
		if err := tx.Rollback(); err != nil {
			return err
		}
	}
	return record.Rollback(ctx)
}

// Commit publishes staged records/vectors and graph mutations as one atomic
// WAL transaction. GraphNodeIDs are pre-assigned before frame construction,
// provisional edge endpoints are remapped to committed IDs, and everything
// is written through a single engine.CommitTx call.
func (e *EpochTx) Commit(ctx context.Context) error {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return ErrEpochClosed
	}
	e.closed = true
	// The epoch owns a TemporalSnapshot pin from begin until the transaction
	// ends. Take the handle here so every exit path below releases it: a
	// committed epoch that keeps its pin would block compaction for the life
	// of the process.
	snap := e.snapshot
	e.snapshot = nil
	if snap != nil {
		defer snap.Close()
	}
	graphs := make([]*graph.Txn, 0, len(e.graphs))
	for _, tx := range e.graphs {
		graphs = append(graphs, tx)
	}
	record := e.record
	recordTx, ok := record.(*transaction)
	if !ok {
		e.mu.Unlock()
		return fmt.Errorf("epoch record transaction is not a *transaction")
	}
	// Snapshot provisional nodes ("collection\x00recordID" → provisional nodeID).
	var provisionalCopy map[string]uint64
	if len(graphs) > 0 {
		provisionalCopy = make(map[string]uint64, len(e.provisionalNodes))
		for k, v := range e.provisionalNodes {
			provisionalCopy[k] = v
		}
	}
	recordTx.mu.Lock()
	recordGraphDrops := append([]txGraphDrop(nil), recordTx.graphDrops...)
	recordTx.mu.Unlock()
	labels := append([]epochGraphLabel(nil), e.graphLabels...)
	edgeChecks := append([]storage.TxOperation(nil), e.graphEdgeChecks...)
	e.mu.Unlock()

	// The record transaction reserves committed IDs using physical shard
	// names. The epoch exposes provisional IDs under logical collection names.
	routedProvisional := make(map[string]uint64, len(provisionalCopy))
	for key, id := range provisionalCopy {
		parts := splitCompositeKey(key)
		if len(parts) != 2 {
			continue
		}
		collection, err := e.db.GetCollection(parts[0])
		if err != nil {
			return err
		}
		if collection.shards != nil {
			physical := collection.getShard(parts[1]).name
			routedProvisional[physical+"\x00"+parts[1]] = id
		} else {
			routedProvisional[key] = id
		}
	}
	labelOps, err := e.stageGraphLabelOps(labels, recordTx.ops)
	if err != nil {
		return err
	}

	reserveGraphOps := func(records []storage.TxOperation, reservedIDs map[string]uint64) ([]storage.TxOperation, func(uint64) error) {
		// reservedIDs: "collection\x00recordID" → reserved GraphNodeID (pre-assigned by commitTxWithGraph).
		// Remap provisional edge endpoints to these committed IDs.
		if len(reservedIDs) > 0 && len(provisionalCopy) > 0 {
			// Build provisionalID → committedID mapping.
			remap := make(map[uint64]uint64)
			// provisionalCopy maps compositeKey → provisionalID.
			// reservedIDs maps compositeKey → committedID.
			for compositeKey, committedID := range reservedIDs {
				if provisionalID, ok := routedProvisional[compositeKey]; ok {
					remap[provisionalID] = committedID
				}
			}
			for _, gtx := range graphs {
				gtx.RemapNodeIDs(remap)
			}
		}
		extra := len(labelOps) + len(edgeChecks) + len(recordGraphDrops)
		graphOps := e.buildGraphOps(records, graphs, extra)
		graphOps = append(graphOps, labelOps...)
		graphOps = append(graphOps, edgeChecks...)
		for _, drop := range recordGraphDrops {
			graphOps = append(graphOps, storage.TxOperation{
				Type: storage.TxOperationGraphNodeDrop, Collection: drop.collection,
				EdgeSrc: drop.nodeID,
			})
		}
		return graphOps, func(commitLSN uint64) error {
			for _, gtx := range graphs {
				var err error
				if commitLSN != 0 {
					err = gtx.ApplyInMemoryAtLSN(commitLSN)
				} else {
					err = gtx.ApplyInMemory()
				}
				if err != nil {
					return err
				}
			}
			return e.db.applyGraphNodeDrops(recordGraphDrops, commitLSN)
		}
	}

	return e.db.commitTxWithGraph(ctx, recordTx.ops, reserveGraphOps, nil, nil, len(graphs) == 0 && len(recordTx.ops) > 0 && recordTx.ops[0].packed != nil)
}

func (e *EpochTx) expectCypherRelationship(collection string, from, to uint64, kind uint8) error {
	if from >= 1<<62 || to >= 1<<62 {
		return nil
	}
	col, err := e.db.GetCollection(collection)
	if err != nil {
		return err
	}
	g := col.GetGraph()
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrEpochClosed
	}
	key := epochGraphEdgeKey{collection, from, to, kind}
	if _, exists := e.graphEdgeCheckKeys[key]; exists {
		return nil
	}
	check := storage.TxOperation{Type: storage.TxOperationGraphEdgeCheck, Collection: collection, EdgeSrc: from, EdgeTgt: to, EdgeKind: kind}
	var views []graph.EdgeView
	if e.epochLSN > 0 {
		views, err = g.NeighborsAtLSNWithProperties(from, e.epochLSN)
	} else {
		views, err = g.NeighborsWithProperties(from)
	}
	if err != nil {
		return err
	}
	for _, view := range views {
		if view.Edge.Target == to && view.Edge.GetKind() == kind {
			check.GraphEdgeExpectedPresent, check.EdgeWeight = true, view.Edge.Weight
			check.EdgeProperties = view.Properties
			break
		}
	}
	if e.graphEdgeCheckKeys == nil {
		e.graphEdgeCheckKeys = make(map[epochGraphEdgeKey]struct{})
	}
	e.graphEdgeCheckKeys[key] = struct{}{}
	e.graphEdgeChecks = append(e.graphEdgeChecks, check)
	return nil
}

func (e *EpochTx) stageGraphLabelOps(labels []epochGraphLabel, records []txMutation) ([]storage.TxOperation, error) {
	if len(labels) == 0 {
		return nil, nil
	}
	type key struct{ collection, id string }
	deleted := make(map[key]bool)
	for _, record := range records {
		recordKey := key{record.collection, record.id}
		deleted[recordKey] = record.kind == txMutationDelete
		if record.kind == txMutationRename {
			deleted[key{record.collection, record.oldID}] = true
		}
	}
	seen := make(map[epochGraphLabel]struct{}, len(labels))
	ops := make([]storage.TxOperation, 0, len(labels))
	for _, label := range labels {
		if _, duplicate := seen[label]; duplicate || deleted[key{label.collection, label.recordID}] {
			continue
		}
		seen[label] = struct{}{}
		collection, err := e.db.GetCollection(label.collection)
		if err != nil {
			return nil, err
		}
		if _, ok := collection.GetGraph().(storage.GraphRecoveryTarget); !ok {
			return nil, fmt.Errorf("graph for %q cannot publish a durable vertex label", label.collection)
		}
		physical := label.collection
		if collection.shards != nil {
			physical = collection.getShard(label.recordID).name
		}
		ops = append(ops, storage.TxOperation{Type: storage.TxOperationGraphVertexLabel, Collection: physical,
			GraphCollection: label.collection, ID: label.recordID, VertexLabel: label.label})
	}
	return ops, nil
}

// The epoch owns its normalized property bytes through publication.
// Singlefile only reads them while encoding the log. Preserve isolation
// for other storage implementations that may mutate or retain their input.
func (e *EpochTx) walProperties(data []byte) []byte {
	if _, native := e.db.storage.(*singlefile.Engine); native {
		return data[:len(data):len(data)]
	}
	return append([]byte(nil), data...)
}

// buildGraphOps converts staged graph Txns to TxOperations with collection identity.
func (e *EpochTx) buildGraphOps(records []storage.TxOperation, graphs []*graph.Txn, extra int) []storage.TxOperation {
	_, native := e.db.storage.(*singlefile.Engine)
	batch := func(adds []storage.GraphEdgeOp) bool {
		if !native || len(adds) < 128 {
			return false
		}
		for i := 1; i < len(adds); i++ {
			if adds[i].Collection != adds[0].Collection {
				return false
			}
		}
		return true
	}
	n := extra
	for _, gtx := range graphs {
		adds, removes, drops := gtx.StagedOps()
		n += len(removes) + len(drops)
		if batch(adds) {
			n++
		} else {
			n += len(adds)
		}
	}
	// Build one record-first WAL slice, even for a small metadata prefix
	// followed by millions of edges.
	if n == 0 {
		return records
	}
	ops := make([]storage.TxOperation, len(records), len(records)+n)
	copy(ops, records)
	for _, gtx := range graphs {
		adds, removes, drops := gtx.StagedOps()
		for _, remove := range removes {
			ops = append(ops, storage.TxOperation{
				Type: storage.TxOperationGraphEdgeRemove, Collection: remove.Collection,
				EdgeSrc: remove.Src, EdgeTgt: remove.Tgt, EdgeKind: remove.Kind,
			})
		}
		if batch(adds) {
			// Keep the transaction's existing rows alive through the synchronous WAL write.
			run := adds
			ops = append(ops, storage.TxOperation{Type: storage.TxOperationGraphEdgeBatch, Collection: adds[0].Collection, EdgeBatch: &run})
		} else {
			for _, add := range adds {
				ops = append(ops, storage.TxOperation{
					Type: storage.TxOperationGraphEdgeAdd, Collection: add.Collection,
					EdgeSrc: add.Src, EdgeTgt: add.Tgt, EdgeWeight: add.Weight, EdgeKind: add.Kind, EdgeProperties: e.walProperties(add.Properties),
				})
			}
		}
		for _, drop := range drops {
			ops = append(ops, storage.TxOperation{
				Type: storage.TxOperationGraphNodeDrop, Collection: drop.Collection,
				EdgeSrc: drop.NodeID,
			})
		}
	}
	return ops
}

// splitCompositeKey splits a "collection\x00recordID" key into its parts.
func splitCompositeKey(key string) []string {
	for i := 0; i < len(key); i++ {
		if key[i] == 0 {
			return []string{key[:i], key[i+1:]}
		}
	}
	return []string{key}
}

// buildEpochGraphOps converts staged graph operations to TxOperations.
