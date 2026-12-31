package libravdb

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/index/btree"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
	"github.com/xDarkicex/memory"
)

// ctxKeySkipFKValidation is a context key that signals FK validation should be
// skipped. Used during cascade SET NULL / SET DEFAULT so the child row's FK
// check does not fail on a parent row that is being deleted in the same
// transaction.
type ctxKeySkipFKValidation struct{}

// transactionContextKey carries the private write transaction through schema
// validation. It never escapes the process and is used only to make staged
// parent rows visible to FK checks before WAL commit.
type transactionContextKey struct{}

func withTransactionContext(ctx context.Context, tx *transaction) context.Context {
	if ctx == context.Background() && tx != nil && tx.background.tx == tx {
		return &tx.background
	}
	return context.WithValue(ctx, transactionContextKey{}, tx)
}

func transactionFromContext(ctx context.Context) *transaction {
	if ctx == nil {
		return nil
	}
	tx, _ := ctx.Value(transactionContextKey{}).(*transaction)
	return tx
}

var (
	ErrTxClosed             = errors.New("transaction is closed")
	ErrTxValidation         = errors.New("transaction validation failed")
	ErrTxCommitFailed       = errors.New("transaction commit failed")
	ErrTxRollbackFailed     = errors.New("transaction rollback failed")
	ErrTxReceiptUnsupported = errors.New("exact transaction commit receipts unsupported")
	ErrTxEngineUnsupported  = errors.New("storage engine does not support transactions")
	ErrTxConflict           = errors.New("transaction conflict")
	ErrRecordNotFound       = storage.ErrRecordNotFound
	ErrVersionConflict      = errors.New("version conflict")
	// ErrForeignKeyCycle is returned when a cascading delete would revisit a
	// row already on the current cascade stack.  Failing the transaction is
	// safer than recursing indefinitely or partially publishing a cycle.
	ErrForeignKeyCycle = errors.New("foreign-key cascade cycle detected")
)

type cascadeContextKey struct{}

// cascadeState is shared by every recursive delete in one transaction.  The
// active set detects cycles, while planned prevents the same row from being
// staged twice when multiple foreign keys point at it.
type cascadeState struct {
	active  map[string]struct{}
	planned map[string]struct{}
}

func cascadeStateFromContext(ctx context.Context) *cascadeState {
	if ctx == nil {
		return nil
	}
	state, _ := ctx.Value(cascadeContextKey{}).(*cascadeState)
	return state
}

func withCascadeState(ctx context.Context, state *cascadeState) context.Context {
	return context.WithValue(ctx, cascadeContextKey{}, state)
}

// VersionConflictError reports an optimistic concurrency failure.
type VersionConflictError struct {
	Collection      string
	ID              string
	ExpectedVersion uint64
	ActualVersion   uint64
}

func (e *VersionConflictError) Error() string {
	return fmt.Sprintf("version conflict for %s/%s: expected version %d, actual version %d", e.Collection, e.ID, e.ExpectedVersion, e.ActualVersion)
}

func (e *VersionConflictError) Is(target error) bool {
	return target == ErrVersionConflict
}

// Tx exposes an explicit transactional batch write API.
type Tx interface {
	Insert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
	Update(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
	Delete(ctx context.Context, collection, id string) error
	UpdateIfVersion(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64) error
	DeleteIfVersion(ctx context.Context, collection, id string, expectedVersion uint64) error
	DeleteBatch(ctx context.Context, collection string, ids []string) error
	ListByMetadata(ctx context.Context, collection, field string, value interface{}) ([]Record, error)
	// InsertOwned is like Insert but takes ownership of vector and metadata slices/maps.
	// The caller must not read or write them after the call returns.
	InsertOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
	// UpdateOwned is like Update but takes ownership of vector and metadata slices/maps.
	// The caller must not read or write them after the call returns.
	UpdateOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
	Upsert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
	// Rename changes the physical record key while preserving the record
	// payload. It is used for updates to declared PRIMARY KEY columns.
	Rename(ctx context.Context, collection, oldID, newID string, vector []float32, metadata map[string]interface{}) error
	Commit(ctx context.Context) error
	Rollback(ctx context.Context) error
}

// CommitReceipt identifies the exact durable WAL transaction boundary for a
// successful commit. CommitLSN is zero only when no transaction was committed
// (for example, an empty transaction).
type CommitReceipt struct {
	CommitLSN uint64
}

// ReceiptTx is the optional receipt-capable extension returned by
// BeginTxWithReceipt. Tx remains unchanged so existing callers and alternate
// transaction implementations retain source compatibility.
type ReceiptTx interface {
	Tx
	CommitWithReceipt(ctx context.Context) (CommitReceipt, error)
}

type txMutationKind uint8

const (
	txMutationInsert txMutationKind = iota
	txMutationUpdate
	txMutationDelete
	txMutationUpsert
	txMutationRename
)

func (op txMutation) copyFields() map[string]any {
	if op.packed != nil {
		return op.packed.Fields()
	}
	return cloneMetadata(op.metadata)
}

func (op txMutation) fields() map[string]any {
	if op.packed != nil {
		return op.packed.Fields()
	}
	return op.metadata
}

type txMutation struct {
	packed             *singlefile.PackedRow
	metadata           map[string]interface{}
	collection         string
	id                 string
	oldID              string
	graphNodeID        uint64
	vector             []float32
	expectedVersion    uint64
	kind               txMutationKind
	hasExpectedVersion bool
	replaceMetadata    bool
}

func (op txMutation) updatedMetadata(base map[string]interface{}) map[string]interface{} {
	if op.replaceMetadata {
		return op.copyFields()
	}
	return mergeMetadata(base, op.metadata)
}

// Overlay records can escape through reads. Copy the staged fields here
// so a retained result can never mutate a later committed version.
func (op txMutation) readMetadata(base map[string]interface{}) map[string]interface{} {
	if !op.replaceMetadata {
		op.metadata = op.copyFields()
	}
	return op.updatedMetadata(base)
}

type endpointKey struct{ collection, id string }

// A transaction can reuse its own immutable Background wrapper. Contexts
// carrying cancellation, epoch state or other caller values stay per-call.
type txBackground struct {
	context.Context
	tx *transaction
}

func (c *txBackground) Value(key any) any {
	if _, ok := key.(transactionContextKey); ok {
		return c.tx
	}
	return c.Context.Value(key)
}

type transaction struct {
	overlayOps      map[endpointKey]int
	overlayRepeated map[endpointKey][]int
	overlayIndexed  int
	background      txBackground
	vectorTail      []float32
	// Lazily maintained only for epochs querying graph endpoints.
	endpoints  map[endpointKey]bool
	indexedOps int
	db         *Database
	ops        []txMutation
	graphDrops []txGraphDrop
	graphHooks []txGraphHook
	mu         sync.Mutex
	closed     bool
	committed  bool
}

// txGraphDrop is published in the same storage transaction as its record
// delete. The graph WAL frame is durable before the in-memory graph is
// updated, matching EpochTx's combined commit contract.
type txGraphDrop struct {
	collection string
	nodeID     uint64
	graph      Graph
}

// txGraphHook retains deprecated delete-hook graph mutations until the record
// transaction is durably committed.  Hooks therefore remain source-compatible
// without reintroducing the old record-first/graph-second commit split.
type txGraphHook struct {
	collection string
	txn        *graph.Txn
}

func (db *Database) applyGraphNodeDrops(drops []txGraphDrop, commitLSN uint64) error {
	for _, drop := range drops {
		g := drop.graph
		if g == nil {
			continue
		}
		gtx := g.BeginTxn()
		if err := gtx.DropNodeEdges(drop.nodeID); err != nil {
			_ = gtx.Rollback()
			return err
		}
		var err error
		if commitLSN != 0 {
			err = gtx.ApplyInMemoryAtLSN(commitLSN)
		} else {
			err = gtx.ApplyInMemory()
		}
		if err != nil {
			_ = gtx.Rollback()
			return err
		}
	}
	return nil
}

// BeginTx starts a new write transaction.
func (db *Database) BeginTx(ctx context.Context) (Tx, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	db.mu.RLock()
	defer db.mu.RUnlock()
	if db.closed {
		return nil, ErrDatabaseClosed
	}

	if db.metrics != nil {
		db.metrics.TxBegins.Add(1)
	}

	tx := &transaction{db: db}
	tx.background = txBackground{context.Background(), tx}
	return tx, nil
}

// BeginTxWithReceipt starts a transaction whose commit can return the exact
// durable WAL LSN. The transaction still exposes the complete legacy Tx API.
func (db *Database) BeginTxWithReceipt(ctx context.Context) (ReceiptTx, error) {
	tx, err := db.BeginTx(ctx)
	if err != nil {
		return nil, err
	}
	receiptTx, ok := tx.(ReceiptTx)
	if !ok {
		return nil, ErrTxReceiptUnsupported
	}
	return receiptTx, nil
}

// WithTx runs fn inside a write transaction and commits on success.
func (db *Database) WithTx(ctx context.Context, fn func(tx Tx) error) error {
	tx, err := db.BeginTx(ctx)
	if err != nil {
		return err
	}

	if err := fn(tx); err != nil {
		if rbErr := tx.Rollback(ctx); rbErr != nil {
			return fmt.Errorf("%w: callback error: %v, rollback error: %v", ErrTxRollbackFailed, err, rbErr)
		}
		return err
	}

	return tx.Commit(ctx)
}

// WithTxReceipt runs fn inside a write transaction and returns the exact
// durable commit LSN. Callback failures roll back and return no receipt.
func (db *Database) WithTxReceipt(ctx context.Context, fn func(tx ReceiptTx) error) (CommitReceipt, error) {
	var empty CommitReceipt
	tx, err := db.BeginTxWithReceipt(ctx)
	if err != nil {
		return empty, err
	}
	if err := fn(tx); err != nil {
		if rbErr := tx.Rollback(ctx); rbErr != nil {
			return empty, fmt.Errorf("%w: callback error: %v, rollback error: %v", ErrTxRollbackFailed, err, rbErr)
		}
		return empty, err
	}
	return tx.CommitWithReceipt(ctx)
}

func (tx *transaction) Insert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	return tx.stagePut(ctx, collection, id, vector, metadata, txMutationInsert, false)
}

func (tx *transaction) InsertOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	return tx.stagePut(ctx, collection, id, vector, metadata, txMutationInsert, true)
}

func (tx *transaction) Update(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	return tx.update(ctx, collection, id, vector, metadata, 0, false)
}

func (tx *transaction) UpdateOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	return tx.updateOwned(ctx, collection, id, vector, metadata, 0, false)
}

func (tx *transaction) Upsert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error {
	return tx.stagePut(ctx, collection, id, vector, metadata, txMutationUpsert, false)
}

func (tx *transaction) stagePut(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, kind txMutationKind, owned bool) error {
	coll, err := tx.stageCollection(ctx, collection, id, vector, true)
	if err != nil {
		return err
	}
	ctx = withTransactionContext(ctx, tx)
	if owned && kind == txMutationUpsert {
		// The row batch executor owns this scalar map and has already
		// detached every string from the caller's JSON buffer.
		coll.applyDefaults(metadata)
		metadata, err = coll.validatePut(ctx, id, metadata)
	} else {
		metadata, err = coll.preparePut(ctx, id, metadata)
	}
	if err != nil {
		return err
	}
	tx.mu.Lock()
	defer tx.mu.Unlock()
	if tx.closed {
		return ErrTxClosed
	}
	if !owned {
		vector = tx.copyPutVector(vector)
	}
	tx.ops = append(tx.ops, txMutation{kind: kind, collection: collection, id: id, vector: vector, metadata: metadata})
	return nil
}

// copyPutVector packs repeated writes into bounded flat blocks. The first
// write pays only for its own vector. Each view has exact capacity so an
// append cannot corrupt its neighbor. Caller holds tx.mu.
func (tx *transaction) copyPutVector(src []float32) []float32 {
	n := len(src)
	if n == 0 || len(tx.ops) == 0 || n > 2048 {
		return cloneVector(src)
	}
	if len(tx.vectorTail) < n {
		rows := min(4096/n, min(32, len(tx.ops)))
		tx.vectorTail = make([]float32, n*rows)
	}
	dst := tx.vectorTail[:n:n]
	copy(dst, src)
	tx.vectorTail = tx.vectorTail[n:]
	return dst
}

// Rename stages a primary-key/physical-key migration. The commit state turns
// this into a delete of oldID plus a put of newID in one WAL transaction.
func (tx *transaction) Rename(ctx context.Context, collection, oldID, newID string, vector []float32, metadata map[string]interface{}) error {
	ctx = withTransactionContext(ctx, tx)
	if oldID == "" || newID == "" {
		return fmt.Errorf("%w: primary-key values cannot be empty", ErrTxValidation)
	}
	if oldID == newID {
		return tx.Update(ctx, collection, oldID, vector, metadata)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := tx.validateStage(ctx, collection, newID, vector, false); err != nil {
		return err
	}
	coll, err := tx.db.GetCollection(collection)
	if err != nil {
		return err
	}
	old, err := tx.currentRecord(ctx, collection, oldID)
	if err != nil {
		return err
	}
	if _, err := tx.currentRecord(ctx, collection, newID); err == nil {
		return fmt.Errorf("%w: record %s already exists in collection %s", ErrTxConflict, newID, collection)
	}
	if vector == nil {
		vector = old.Vector
	}
	renameMetadata := cloneMetadata(old.Metadata)
	for key, value := range metadata {
		if renameMetadata == nil {
			renameMetadata = make(map[string]interface{})
		}
		renameMetadata[key] = cloneMetadataValue(value)
	}
	if err := coll.validateNotNullConstraints(renameMetadata); err != nil {
		return err
	}
	if err := coll.validateCheckConstraints(renameMetadata); err != nil {
		return err
	}
	if err := coll.validateForeignKeys(ctx, newID, renameMetadata); err != nil {
		return err
	}
	if err := coll.validateUniqueConstraints(ctx, newID, renameMetadata); err != nil {
		return err
	}
	cascades, err := coll.collectUpdateCascades(ctx, oldID, newID, old.Metadata, renameMetadata)
	if err != nil {
		return err
	}
	graphNodeID, _ := tx.db.GetNodeID(ctx, collection, oldID)
	if err := tx.append(txMutation{kind: txMutationRename, collection: collection, id: newID, oldID: oldID, graphNodeID: graphNodeID, vector: cloneVector(vector), metadata: cloneMetadata(renameMetadata)}); err != nil {
		return err
	}
	for _, cascade := range cascades {
		if err := tx.appendCascadeUpdate(cascade); err != nil {
			return err
		}
	}
	return nil
}

func (tx *transaction) currentRecord(ctx context.Context, collection, id string) (Record, error) {
	col, err := tx.db.GetCollection(collection)
	if err != nil {
		return Record{}, err
	}
	rec, err := col.Get(ctx, id)
	if err != nil {
		if !isNotFoundError(err) && !errors.Is(err, ErrRecordNotFound) {
			return Record{}, err
		}
		rec = Record{}
	}
	rec = tx.overlayRecord(collection, id, rec)
	if rec.ID == "" {
		return Record{}, fmt.Errorf("%w: vector with ID %s not found", ErrRecordNotFound, id)
	}
	return rec, nil
}

func (tx *transaction) overlayRecord(collection, id string, rec Record) Record {
	// Keep the mutation slice stable without copying the whole transaction
	// on every point read. No storage calls are made while holding tx.mu.
	tx.mu.Lock()
	defer tx.mu.Unlock()
	return tx.overlayRecordLocked(collection, id, rec)
}

const overlayIndexThreshold = 64

// Most batch keys occur once. Store their log offset inline and allocate
// ordered lists only for keys touched by multiple mutations.
func (tx *transaction) indexOverlay(key endpointKey, i int) {
	first, ok := tx.overlayOps[key]
	if !ok {
		tx.overlayOps[key] = i
		return
	}
	if first >= 0 {
		if tx.overlayRepeated == nil {
			tx.overlayRepeated = make(map[endpointKey][]int)
		}
		tx.overlayRepeated[key] = []int{first, i}
		tx.overlayOps[key] = -1
		return
	}
	tx.overlayRepeated[key] = append(tx.overlayRepeated[key], i)
}

// Caller holds tx.mu.
func (tx *transaction) overlayRecordLocked(collection, id string, rec Record) Record {
	// Point reads during large upserts would otherwise rescan every earlier
	// mutation. Index the append-only log lazily, preserving per-key order.
	if len(tx.ops) >= overlayIndexThreshold {
		if tx.overlayOps == nil {
			tx.overlayOps = make(map[endpointKey]int, len(tx.ops))
		}
		for i := tx.overlayIndexed; i < len(tx.ops); i++ {
			op := &tx.ops[i]
			key := endpointKey{op.collection, op.id}
			tx.indexOverlay(key, i)
			if op.kind == txMutationRename && op.oldID != op.id {
				old := endpointKey{op.collection, op.oldID}
				tx.indexOverlay(old, i)
			}
		}
		tx.overlayIndexed = len(tx.ops)
		key := endpointKey{collection, id}
		first, found := tx.overlayOps[key]
		if !found {
			return rec
		}
		indices := []int{first}
		if first < 0 {
			indices = tx.overlayRepeated[key]
		}
		for _, i := range indices {
			op := &tx.ops[i]
			if op.kind == txMutationRename && op.oldID == id {
				rec = Record{}
			}
			if op.id == id {
				rec = op.applyRecord(rec)
			}
		}
		return rec
	}
	for i := range tx.ops {
		op := &tx.ops[i]
		if op.collection != collection {
			continue
		}
		if op.kind == txMutationRename && op.oldID == id {
			rec = Record{}
		}
		if op.id == id {
			rec = op.applyRecord(rec)
		}
	}
	return rec
}

// applyRecord applies the destination side of a staged mutation. Callers
// invalidate the old key of a rename before applying the new key.
func (op *txMutation) applyRecord(rec Record) Record {
	switch op.kind {
	case txMutationDelete:
		return Record{}
	case txMutationInsert, txMutationUpsert, txMutationRename:
		return Record{ID: op.id, Vector: cloneVector(op.vector), Metadata: op.copyFields()}
	case txMutationUpdate:
		if rec.ID == "" {
			return rec
		}
		if op.vector != nil {
			rec.Vector = cloneVector(op.vector)
		}
		rec.Metadata = op.readMetadata(rec.Metadata)
	}
	return rec
}

// visibleRecords reconstructs one collection's transaction-local relation:
// committed rows plus ordered staged mutations, with last-write-wins
// semantics. It is intentionally used by referential-integrity validation so
// a parent inserted earlier in the same transaction is a valid FK target and
// a parent deleted earlier is no longer one.
func (tx *transaction) visibleRecords(ctx context.Context, collection string) ([]Record, error) {
	col, err := tx.db.GetCollection(collection)
	if err != nil {
		return nil, err
	}
	base, err := col.ListAll(ctx)
	if err != nil {
		return nil, err
	}

	byID := make(map[string]Record, len(base))
	order := make([]string, 0, len(base))
	for _, rec := range base {
		byID[rec.ID] = rec
		order = append(order, rec.ID)
	}
	tx.mu.Lock()
	ops := append([]txMutation(nil), tx.ops...)
	tx.mu.Unlock()
	for _, op := range ops {
		if op.collection != collection {
			continue
		}
		switch op.kind {
		case txMutationDelete:
			delete(byID, op.id)
		case txMutationInsert, txMutationUpsert:
			if _, exists := byID[op.id]; !exists {
				order = append(order, op.id)
			}
			byID[op.id] = Record{ID: op.id, Vector: cloneVector(op.vector), Metadata: op.copyFields()}
		case txMutationUpdate:
			current, exists := byID[op.id]
			if !exists {
				continue
			}
			if op.vector != nil {
				current.Vector = cloneVector(op.vector)
			}
			current.Metadata = op.readMetadata(current.Metadata)
			byID[op.id] = current
		case txMutationRename:
			delete(byID, op.oldID)
			if _, exists := byID[op.id]; !exists {
				order = append(order, op.id)
			}
			byID[op.id] = Record{ID: op.id, Vector: cloneVector(op.vector), Metadata: op.copyFields()}
		}
	}

	visible := make([]Record, 0, len(byID))
	for _, id := range order {
		if rec, exists := byID[id]; exists {
			visible = append(visible, rec)
		}
	}
	return visible, nil
}

func (tx *transaction) UpdateIfVersion(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64) error {
	return tx.update(ctx, collection, id, vector, metadata, expectedVersion, true)
}

func (tx *transaction) update(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64, hasExpectedVersion bool) error {
	return tx.stageUpdate(ctx, collection, id, vector, metadata, expectedVersion, hasExpectedVersion, false)
}

func (tx *transaction) stageUpdate(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64, hasExpectedVersion, replaceMetadata bool) error {
	ctx = withTransactionContext(ctx, tx)
	if err := tx.validateStage(ctx, collection, id, vector, false); err != nil {
		return err
	}
	coll, err := tx.db.GetCollection(collection)
	if err != nil {
		return err
	}
	existing, err := tx.currentRecord(ctx, collection, id)
	if err != nil {
		return err
	}
	merged := txMutation{metadata: metadata, replaceMetadata: replaceMetadata}.updatedMetadata(existing.Metadata)

	if err := coll.validateNotNullConstraints(merged); err != nil {
		return err
	}
	if err := coll.validateCheckConstraints(merged); err != nil {
		return err
	}
	if err := coll.validateForeignKeys(ctx, id, merged); err != nil {
		return err
	}
	if err := coll.validateUniqueConstraints(ctx, id, merged); err != nil {
		return err
	}
	cascades, err := coll.collectUpdateCascades(ctx, id, id, existing.Metadata, merged)
	if err != nil {
		return err
	}
	// validateNotNullConstraints already canonicalized the effective JSON
	// values. Keep only supplied keys in the delta, so unrelated concurrent
	// fields survive the commit-time merge.
	var preparedDelta map[string]any
	if len(metadata) != 0 && len(merged) == len(metadata) {
		// The merge contains every supplied key. Equal sizes mean no
		// inherited fields can leak into the staged delta. The outer map
		// is private, but an ordinary merge borrows nested update values.
		preparedDelta = merged
		if !replaceMetadata {
			for k, v := range preparedDelta {
				switch v.(type) {
				case map[string]any, []any, []string, []byte:
					preparedDelta[k] = cloneMetadataValue(v)
				}
			}
		}
	} else {
		preparedDelta = cloneMetadata(metadata)
	}
	if len(preparedDelta) > 0 {
		if err := coll.reuseValidatedJSON(preparedDelta, merged, metadata); err != nil {
			return err
		}
	}
	if err := tx.append(txMutation{
		kind:               txMutationUpdate,
		collection:         collection,
		id:                 id,
		vector:             cloneVector(vector),
		metadata:           preparedDelta,
		replaceMetadata:    replaceMetadata,
		hasExpectedVersion: hasExpectedVersion,
		expectedVersion:    expectedVersion,
	}); err != nil {
		return err
	}
	for _, cascade := range cascades {
		if err := tx.appendCascadeUpdate(cascade); err != nil {
			return err
		}
	}
	return nil
}

// appendCascadeUpdate converts one referential-action update into a single
// transaction mutation. In particular, a composite ON UPDATE CASCADE is
// appended as one metadata image so no intermediate mixed tuple can become
// visible to later validation or commit preparation.
func (tx *transaction) appendCascadeUpdate(cascade cascadeOp) error {
	updateMeta := make(map[string]interface{})
	switch cascade.action {
	case catalog.OnDeleteSetNull, catalog.OnDeleteSetDefault:
		for col, val := range cascade.columnValues {
			if val.Null {
				updateMeta[col] = nil
			} else {
				updateMeta[col] = parseDefaultLiteral(val.Value)
			}
		}
	case catalog.OnDeleteCascade:
		if cascade.updateCascade {
			for col, val := range cascade.columnValues {
				if val.Null {
					updateMeta[col] = nil
				} else {
					if cascade.action == catalog.OnDeleteSetDefault {
						updateMeta[col] = parseDefaultLiteral(val.Value)
					} else {
						updateMeta[col] = val.Value
					}
				}
			}
		} else if cascade.sourceCol != "" {
			updateMeta[cascade.sourceCol] = cascade.newFKValue
		}
	}
	if len(updateMeta) == 0 {
		return nil
	}
	return tx.append(txMutation{
		kind: txMutationUpdate, collection: cascade.collectionName,
		id: cascade.recordID, metadata: updateMeta,
	})
}

func (tx *transaction) updateOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64, hasExpectedVersion bool) error {
	ctx = withTransactionContext(ctx, tx)
	if err := tx.validateStage(ctx, collection, id, vector, false); err != nil {
		return err
	}
	coll, err := tx.db.GetCollection(collection)
	if err != nil {
		return err
	}
	existing, err := tx.currentRecord(ctx, collection, id)
	if err != nil {
		return err
	}
	merged := cloneMetadata(existing.Metadata)
	for k, v := range metadata {
		if merged == nil {
			merged = make(map[string]interface{})
		}
		merged[k] = cloneMetadataValue(v)
	}
	if err := coll.validateNotNullConstraints(merged); err != nil {
		return err
	}
	if err := coll.validateCheckConstraints(merged); err != nil {
		return err
	}
	if err := coll.validateForeignKeys(ctx, id, merged); err != nil {
		return err
	}
	if err := coll.validateUniqueConstraints(ctx, id, merged); err != nil {
		return err
	}
	preparedDelta := cloneMetadata(metadata)
	if err := coll.validateJSONFields(preparedDelta); err != nil {
		return err
	}
	return tx.append(txMutation{
		kind:               txMutationUpdate,
		collection:         collection,
		id:                 id,
		vector:             vector,
		metadata:           preparedDelta,
		hasExpectedVersion: hasExpectedVersion,
		expectedVersion:    expectedVersion,
	})
}

func (tx *transaction) Delete(ctx context.Context, collection, id string) error {
	return tx.delete(ctx, collection, id, 0, false)
}

func (tx *transaction) DeleteIfVersion(ctx context.Context, collection, id string, expectedVersion uint64) error {
	return tx.delete(ctx, collection, id, expectedVersion, true)
}

func (tx *transaction) delete(ctx context.Context, collection, id string, expectedVersion uint64, hasExpectedVersion bool) error {
	ctx = withTransactionContext(ctx, tx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if collection == "" {
		return fmt.Errorf("%w: collection name cannot be empty", ErrTxValidation)
	}
	if id == "" {
		return fmt.Errorf("%w: vector ID cannot be empty", ErrTxValidation)
	}
	coll, err := tx.db.GetCollection(collection)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrCollectionNotFound, err)
	}
	state := cascadeStateFromContext(ctx)
	if state == nil {
		state = &cascadeState{
			active:  make(map[string]struct{}),
			planned: make(map[string]struct{}),
		}
		ctx = withCascadeState(ctx, state)
	}
	key := collection + "\x00" + id
	if _, active := state.active[key]; active {
		return fmt.Errorf("%w: %s", ErrForeignKeyCycle, key)
	}
	if _, planned := state.planned[key]; planned {
		return nil
	}
	state.active[key] = struct{}{}
	state.planned[key] = struct{}{}
	defer delete(state.active, key)

	// Enforce RESTRICT before staging and translate CASCADE references into
	// ordinary transaction mutations so the entire delete remains rollbackable.
	cascades, err := coll.checkDeleteFKReferences(ctx, id)
	if err != nil {
		return err
	}
	for _, cascade := range cascades {
		switch cascade.action {
		case catalog.OnDeleteSetNull, catalog.OnDeleteSetDefault:
			// SET NULL / SET DEFAULT: update child's FK columns in the
			// same transaction instead of deleting the child row.
			// Skip FK validation during this cascade update — the parent
			// being deleted would fail the child's FK check.
			updateMeta := make(map[string]interface{}, len(cascade.columnValues))
			for col, val := range cascade.columnValues {
				if val.Null {
					updateMeta[col] = nil
				} else {
					updateMeta[col] = val.Value
				}
			}
			cascadeCtx := context.WithValue(ctx, ctxKeySkipFKValidation{}, true)
			if err := tx.Update(cascadeCtx, cascade.collectionName, cascade.recordID, nil, updateMeta); err != nil {
				return err
			}
		default:
			// CASCADE (and any unset action): recursively delete child row.
			if err := tx.delete(ctx, cascade.collectionName, cascade.recordID, 0, false); err != nil {
				return err
			}
		}
	}
	if err := tx.append(txMutation{
		kind:               txMutationDelete,
		collection:         collection,
		id:                 id,
		hasExpectedVersion: hasExpectedVersion,
		expectedVersion:    expectedVersion,
	}); err != nil {
		return err
	}
	// Every live record has a database-scoped GraphNodeID. Record the graph
	// tombstone beside the record delete so SQL autocommit and explicit Tx
	// paths publish both operations in one WAL transaction.
	if nodeID, nodeErr := tx.db.GetNodeID(ctx, collection, id); nodeErr == nil && nodeID != 0 {
		graphStore := coll.GetGraph()
		coll.mu.RLock()
		deleteHooks := append([]DeleteHook(nil), coll.deleteHooks...)
		coll.mu.RUnlock()
		// Deprecated delete hooks are staged into the same combined graph WAL
		// transaction. They no longer receive a live graph transaction that can
		// publish ahead of the record delete.
		if len(deleteHooks) > 0 {
			var hookTxn *graph.Txn
			if graphStore != nil {
				hookTxn = graphStore.BeginTxn()
				hookTxn.SetCollection(collection)
			}
			if hookTxn == nil {
				hookTxn = &graph.Txn{}
			}
			for _, hook := range deleteHooks {
				if hook == nil {
					continue
				}
				if err := hook(hookTxn, nodeID); err != nil {
					_ = hookTxn.Rollback()
					return fmt.Errorf("delete hook failed: %w", err)
				}
			}
			tx.mu.Lock()
			if !tx.closed {
				tx.graphHooks = append(tx.graphHooks, txGraphHook{collection: collection, txn: hookTxn})
			}
			tx.mu.Unlock()
		}
		tx.mu.Lock()
		if !tx.closed {
			tx.graphDrops = append(tx.graphDrops, txGraphDrop{collection: collection, nodeID: nodeID, graph: graphStore})
		}
		tx.mu.Unlock()
	}
	return nil
}

func (tx *transaction) DeleteBatch(ctx context.Context, collection string, ids []string) error {
	for _, id := range ids {
		if err := tx.Delete(ctx, collection, id); err != nil {
			return err
		}
	}
	return nil
}

func (tx *transaction) ListByMetadata(ctx context.Context, collection, field string, value interface{}) ([]Record, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if collection == "" {
		return nil, fmt.Errorf("%w: collection name cannot be empty", ErrTxValidation)
	}
	if field == "" {
		return nil, fmt.Errorf("%w: metadata field cannot be empty", ErrTxValidation)
	}

	tx.mu.Lock()
	if tx.closed {
		tx.mu.Unlock()
		return nil, ErrTxClosed
	}
	ops := append([]txMutation(nil), tx.ops...)
	tx.mu.Unlock()

	coll, err := tx.db.GetCollection(collection)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCollectionNotFound, err)
	}
	entries, err := coll.getAllVectors(ctx)
	if err != nil {
		return nil, err
	}

	working := make(map[string]*index.VectorEntry, len(entries))
	for _, entry := range entries {
		working[entry.ID] = entry
	}
	for _, op := range ops {
		if op.collection != collection {
			continue
		}
		switch op.kind {
		case txMutationInsert:
			working[op.id] = &index.VectorEntry{
				ID:       op.id,
				Vector:   op.vector,
				Metadata: op.fields(),
			}
		case txMutationUpsert:
			working[op.id] = &index.VectorEntry{
				ID:       op.id,
				Vector:   op.vector,
				Metadata: op.fields(),
			}
		case txMutationUpdate:
			current := working[op.id]
			if current == nil {
				continue
			}
			updated := cloneUpdateHeader(current, op)
			if op.vector != nil {
				updated.Vector = cloneVector(op.vector)
			}
			updated.Metadata = op.updatedMetadata(current.Metadata)
			working[op.id] = updated
		case txMutationDelete:
			delete(working, op.id)
		}
	}

	ids := make([]string, 0, len(working))
	for id, entry := range working {
		if metadataEqual(entry.Metadata, field, value) {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)

	records := make([]Record, 0, len(ids))
	for _, id := range ids {
		entry := working[id]
		records = append(records, Record{
			ID:       entry.ID,
			Vector:   entry.Vector,                  // Iterate/cloneEntry already cloned
			Metadata: cloneMetadata(entry.Metadata), // Working entries can also reference staged writes.
			Version:  entry.Version,
		})
	}
	return records, nil
}

func (tx *transaction) Commit(ctx context.Context) error {
	return tx.commitWithReceipt(ctx, nil)
}

// CommitWithReceipt publishes the transaction through the same atomic record
// and graph WAL path as Commit, returning the exact durable commit LSN.
func (tx *transaction) CommitWithReceipt(ctx context.Context) (CommitReceipt, error) {
	var receipt CommitReceipt
	err := tx.commitWithReceipt(ctx, &receipt)
	return receipt, err
}

func (tx *transaction) commitWithReceipt(ctx context.Context, receipt *CommitReceipt) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	tx.mu.Lock()
	if tx.closed {
		tx.mu.Unlock()
		return ErrTxClosed
	}
	ops := append([]txMutation(nil), tx.ops...)
	graphDrops := append([]txGraphDrop(nil), tx.graphDrops...)
	graphHooks := append([]txGraphHook(nil), tx.graphHooks...)
	tx.closed = true
	tx.mu.Unlock()

	var start time.Time
	if tx.db.metrics != nil {
		start = time.Now()
	}
	graphOps := make([]storage.TxOperation, 0, len(graphDrops)+len(graphHooks))
	for _, hook := range graphHooks {
		if hook.txn == nil {
			continue
		}
		adds, removes, drops := hook.txn.StagedOps()
		for _, add := range adds {
			graphOps = append(graphOps, storage.TxOperation{
				Type: storage.TxOperationGraphEdgeAdd, Collection: hook.collection,
				EdgeSrc: add.Src, EdgeTgt: add.Tgt, EdgeWeight: add.Weight, EdgeKind: add.Kind, EdgeProperties: append([]byte(nil), add.Properties...),
			})
		}
		for _, remove := range removes {
			graphOps = append(graphOps, storage.TxOperation{
				Type: storage.TxOperationGraphEdgeRemove, Collection: hook.collection,
				EdgeSrc: remove.Src, EdgeTgt: remove.Tgt, EdgeKind: remove.Kind,
			})
		}
		for _, drop := range drops {
			graphOps = append(graphOps, storage.TxOperation{
				Type: storage.TxOperationGraphNodeDrop, Collection: hook.collection,
				EdgeSrc: drop.NodeID,
			})
		}
	}
	for _, drop := range graphDrops {
		graphOps = append(graphOps, storage.TxOperation{
			Type:       storage.TxOperationGraphNodeDrop,
			Collection: drop.collection,
			EdgeSrc:    drop.nodeID,
		})
	}
	var graphApplyFn func(uint64) error
	if len(graphDrops) > 0 || len(graphHooks) > 0 {
		graphApplyFn = func(commitLSN uint64) error {
			for _, hook := range graphHooks {
				if hook.txn == nil {
					continue
				}
				var err error
				if commitLSN != 0 {
					err = hook.txn.ApplyInMemoryAtLSN(commitLSN)
				} else {
					err = hook.txn.ApplyInMemory()
				}
				if err != nil {
					return err
				}
			}
			return tx.db.applyGraphNodeDrops(graphDrops, commitLSN)
		}
	}
	if err := tx.db.commitTxWithGraphReceipt(ctx, ops, nil, graphApplyFn, graphOps, receipt, false); err != nil {
		tx.mu.Lock()
		tx.closed = false
		tx.mu.Unlock()
		if tx.db.metrics != nil {
			if errors.Is(err, ErrVersionConflict) {
				tx.db.metrics.CASConflicts.Add(1)
				tx.db.metrics.CASAborts.Add(1)
			}
			if errors.Is(err, ErrTxValidation) || errors.Is(err, ErrTxConflict) || errors.Is(err, ErrCollectionNotFound) || errors.Is(err, ErrRecordNotFound) {
				tx.db.metrics.TxConflicts.Add(1)
			}
		}
		return fmt.Errorf("%w: %v", ErrTxCommitFailed, err)
	}

	tx.mu.Lock()
	tx.committed = true
	tx.mu.Unlock()

	if tx.db.metrics != nil {
		tx.db.metrics.TxCommits.Add(1)
		tx.db.metrics.TxCommitOps.Add(uint64(len(ops)))
		tx.db.metrics.TxCommitDuration.Add(uint64(time.Since(start)))
	}

	return nil
}

func (tx *transaction) Rollback(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	tx.mu.Lock()
	defer tx.mu.Unlock()
	if tx.closed {
		return ErrTxClosed
	}
	tx.closed = true
	tx.ops = nil
	tx.overlayOps = nil
	tx.overlayRepeated = nil
	tx.overlayIndexed = 0
	tx.vectorTail = nil
	tx.endpoints = nil
	tx.indexedOps = 0
	tx.graphDrops = nil
	for _, hook := range tx.graphHooks {
		if hook.txn != nil {
			_ = hook.txn.Rollback()
		}
	}
	tx.graphHooks = nil

	if tx.db.metrics != nil {
		tx.db.metrics.TxRollbacks.Add(1)
	}
	return nil
}

// StagedOps returns the accumulated record operations for combined atomic
// commit through the storage engine's transactional interface.
func (tx *transaction) StagedOps() []storage.TxOperation {
	tx.mu.Lock()
	ops := append([]txMutation(nil), tx.ops...)
	tx.mu.Unlock()

	out := make([]storage.TxOperation, 0, len(ops))
	for _, op := range ops {
		switch op.kind {
		case txMutationInsert, txMutationUpdate, txMutationUpsert:
			out = append(out, storage.TxOperation{
				Type:               storage.TxOperationPut,
				Collection:         op.collection,
				ID:                 op.id,
				Vector:             op.vector,
				Metadata:           op.copyFields(),
				HasExpectedVersion: op.hasExpectedVersion,
				ExpectedVersion:    op.expectedVersion,
			})
		case txMutationDelete:
			out = append(out, storage.TxOperation{
				Type:       storage.TxOperationDelete,
				Collection: op.collection,
				ID:         op.id,
			})
		case txMutationRename:
			out = append(out,
				storage.TxOperation{Type: storage.TxOperationDelete, Collection: op.collection, ID: op.oldID},
				storage.TxOperation{Type: storage.TxOperationPut, Collection: op.collection, ID: op.id, Vector: op.vector, Metadata: op.copyFields(), GraphNodeID: op.graphNodeID},
			)
		}
	}
	return out
}

func (tx *transaction) append(op txMutation) error {
	tx.mu.Lock()
	defer tx.mu.Unlock()
	if tx.closed {
		return ErrTxClosed
	}
	tx.ops = append(tx.ops, op)
	return nil
}

func (tx *transaction) validateStage(ctx context.Context, collection, id string, vector []float32, requireVector bool) error {
	_, err := tx.stageCollection(ctx, collection, id, vector, requireVector)
	return err
}

func (tx *transaction) stageCollection(ctx context.Context, collection, id string, vector []float32, requireVector bool) (*Collection, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if collection == "" {
		return nil, fmt.Errorf("%w: collection name cannot be empty", ErrTxValidation)
	}
	if id == "" {
		return nil, fmt.Errorf("%w: vector ID cannot be empty", ErrTxValidation)
	}
	coll, err := tx.db.GetCollection(collection)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCollectionNotFound, err)
	}
	if requireVector && len(vector) != coll.config.Dimension {
		return nil, fmt.Errorf("%w: vector dimension %d does not match collection dimension %d", ErrTxValidation, len(vector), coll.config.Dimension)
	}
	if !requireVector && vector != nil && len(vector) != coll.config.Dimension {
		return nil, fmt.Errorf("%w: vector dimension %d does not match collection dimension %d", ErrTxValidation, len(vector), coll.config.Dimension)
	}
	return coll, nil
}

// Epoch builders return the record prefix followed by remapped graph
// operations. The prepared record slice is still used for publication.
type epochWALBuilder func(records []storage.TxOperation, reservedIDs map[string]uint64) ([]storage.TxOperation, func(uint64) error)

// commitTxWithGraph commits record operations through the standard flow,
// appends graph TxOperations to the same WAL transaction, and calls
// graphApplyFn to publish graph topology in-memory only after durable success.
//
// If reserveGraphOps is non-nil, it is called after PrepareTx assigns ordinals
// and before CommitTx. It combines prepared records with graph operations
// whose provisional node IDs were remapped to committed IDs.
// This enables epoch transactions to pre-assign GraphNodeIDs before the
// combined WAL write, avoiding separate record-then-graph commits.
func (db *Database) commitTxWithGraph(ctx context.Context, ops []txMutation, reserveGraphOps epochWALBuilder, graphApplyFn func(uint64) error, initialGraphOps []storage.TxOperation, noRemap bool) error {
	return db.commitTxWithGraphReceipt(ctx, ops, reserveGraphOps, graphApplyFn, initialGraphOps, nil, noRemap)
}

func (db *Database) commitTxWithGraphReceipt(ctx context.Context, ops []txMutation, reserveGraphOps epochWALBuilder, graphApplyFn func(uint64) error, initialGraphOps []storage.TxOperation, receipt *CommitReceipt, noRemap bool) error {
	if len(ops) == 0 && reserveGraphOps == nil && len(initialGraphOps) == 0 {
		return nil
	}

	engine, ok := db.storage.(storage.TransactionalEngine)
	if !ok {
		return ErrTxEngineUnsupported
	}

	ops, err := db.routeTxMutations(ops)
	if err != nil {
		return err
	}
	collections, names, err := db.txCollections(ops)
	if err != nil {
		return err
	}

	releases := make([]func(), 0, len(names))
	locked := make([]*Collection, 0, len(names))
	defer func() {
		for i := len(locked) - 1; i >= 0; i-- {
			locked[i].unlockForTransaction()
		}
		for i := len(releases) - 1; i >= 0; i-- {
			releases[i]()
		}
	}()

	for _, name := range names {
		release, err := collections[name].acquireWrite(ctx)
		if err != nil {
			return err
		}
		releases = append(releases, release)
	}
	for _, name := range names {
		collection := collections[name]
		collection.lockForTransaction()
		if collection.closed {
			collection.unlockForTransaction()
			return ErrCollectionClosed
		}
		locked = append(locked, collection)
	}

	state, err := buildTransactionState(ctx, collections, names, ops)
	if err != nil {
		return err
	}
	defer state.close()
	if err := state.apply(ctx, ops); err != nil {
		return err
	}
	if err := state.validateCAS(); err != nil {
		return err
	}

	prepare := engine.PrepareTx
	if native, ok := engine.(*singlefile.Engine); ok {
		prepare = native.PrepareOwnedTx
	}
	preparedOps, err := prepare(ctx, state.storageOps())
	if err != nil {
		return err
	}
	state.applyPreparedOrdinals(preparedOps)

	// Build graph ops after record preparation. Reserve GraphNodeIDs for new
	// records, set them on prepared ops so CommitTx uses them, and pass the
	// reserved ID → recordID mapping to the callback for graph op remapping.
	combinedOps := preparedOps
	var innerGraphApplyFn func(uint64) error
	if reserveGraphOps != nil && noRemap {
		// No graph endpoints refer to provisional IDs. Reserve one range and
		// assign directly in the already unique, sorted record directory.
		count := 0
		for _, op := range preparedOps {
			if op.Type == storage.TxOperationPut && op.GraphNodeID == 0 {
				count++
			}
		}
		if count > 0 {
			next, err := engine.ReserveGraphNodeIDs(ctx, count)
			if err != nil {
				return fmt.Errorf("reserve graph node IDs: %w", err)
			}
			for i := range preparedOps {
				op := &preparedOps[i]
				if op.Type == storage.TxOperationPut && op.GraphNodeID == 0 {
					op.GraphNodeID = next
					next++
				}
			}
		}
		combinedOps, innerGraphApplyFn = reserveGraphOps(preparedOps, nil)
	} else if reserveGraphOps != nil {
		// Count new records that need GraphNodeID assignment.
		// Keyed by composite "collection\x00recordID" to avoid
		// collisions when two collections share a record ID.
		newRecords := make(map[string]int) // compositeKey → index in preparedOps
		for i, op := range preparedOps {
			if op.Type == storage.TxOperationPut && op.GraphNodeID == 0 {
				newRecords[op.Collection+"\x00"+op.ID] = i
			}
		}
		reservedIDs := make(map[string]uint64, len(newRecords)) // compositeKey → reserved nodeID
		if len(newRecords) > 0 {
			idBase, err := engine.ReserveGraphNodeIDs(ctx, len(newRecords))
			if err != nil {
				return fmt.Errorf("reserve graph node IDs: %w", err)
			}
			nextID := idBase
			for compositeKey, idx := range newRecords {
				preparedOps[idx].GraphNodeID = nextID
				reservedIDs[compositeKey] = nextID
				nextID++
			}
		}
		combinedOps, innerGraphApplyFn = reserveGraphOps(preparedOps, reservedIDs)
	}

	// A capped view prevents hooks from overwriting prepared storage.
	combinedOps = append(combinedOps[:len(combinedOps):len(combinedOps)], initialGraphOps...)
	var check *singlefile.RepeatCheck
	if native, ok := engine.(*singlefile.Engine); ok && reserveGraphOps != nil && len(initialGraphOps) == 0 && len(preparedOps) >= 4096 && preparedOps[0].Packed == nil {
		bulk := false
		for _, name := range names {
			if collections[name].config.IndexType != BTree {
				bulk = false
				break
			}
			flat := state.collections[name].flat
			bulk = bulk || (flat != nil && flat.bulk)
		}
		if bulk {
			check = native.StartRepeatCheck(combinedOps)
			defer check.Release()
		}
	}
	preparedDeltas, deltaCollections, err := state.prepareIndexDeltas(ctx, names)
	if check != nil {
		check.Wait()
	}
	if err != nil {
		return err
	}
	committedDeltas := false
	defer func() {
		if committedDeltas {
			return
		}
		for _, prepared := range preparedDeltas {
			_ = prepared.Abort()
		}
	}()

	rebuildNames := make([]string, 0, len(names))
	for _, name := range names {
		if !deltaCollections[name] {
			rebuildNames = append(rebuildNames, name)
		}
	}
	newIndexes, err := state.buildIndexes(ctx, rebuildNames, db.logger)
	if err != nil {
		closeIndexes(newIndexes)
		return err
	}
	defer closeIndexes(newIndexes)

	var commitLSN uint64
	needExactLSN := receipt != nil || innerGraphApplyFn != nil || graphApplyFn != nil
	if durableEngine, ok := engine.(storage.DurableTransactionalEngine); ok && needExactLSN {
		commit := durableEngine.CommitTxDurable
		// Epoch writes own their staged metadata. The native B-tree consumes
		// only IDs and fixed-width values. Other indexes may retain entries.
		if native, ok := engine.(*singlefile.Engine); ok && reserveGraphOps != nil && len(initialGraphOps) == 0 {
			transfer := true
			for _, name := range names {
				if collections[name].config.IndexType != BTree || !deltaCollections[name] {
					transfer = false
					break
				}
			}
			if transfer {
				commit = native.CommitOwnedTxDurable
				if check != nil {
					commit = check.Commit
				}
			}
		}
		durableReceipt, err := commit(ctx, combinedOps)
		if err != nil {
			if receipt != nil && durableReceipt.CommitLSN != 0 {
				receipt.CommitLSN = durableReceipt.CommitLSN
			}
			return err
		}
		commitLSN = durableReceipt.CommitLSN
		if receipt != nil {
			receipt.CommitLSN = commitLSN
		}
	} else {
		if receipt != nil {
			return ErrTxReceiptUnsupported
		}
		if err := engine.CommitTx(ctx, combinedOps); err != nil {
			return err
		}
	}
	// Storage is durable at this point. Invalidate metadata posting lists even
	// if a later index-publication step reports an error, otherwise a committed
	// UPDATE/DELETE could remain visible through stale equality postings.
	for _, name := range names {
		collection := collections[name]
		if parentName, _, isShard := parseShardName(name); isShard {
			if parent, err := db.GetCollection(parentName); err == nil {
				collection = parent
			}
		}
		collection.markMetadataIndexDirty()
	}

	hasCAS := false
	for _, op := range preparedOps {
		if op.HasExpectedVersion {
			hasCAS = true
			break
		}
	}
	if hasCAS && db.metrics != nil {
		db.metrics.CASSuccesses.Add(1)
	}
	if err := publishCommittedIndexes(ctx, engine, collections, names, preparedDeltas, newIndexes); err != nil {
		return err
	}
	committedDeltas = true

	// Publish graph topology in-memory after durable WAL success.
	if innerGraphApplyFn != nil {
		if err := innerGraphApplyFn(commitLSN); err != nil {
			return fmt.Errorf("apply graph mutations: %w", err)
		}
	}
	if graphApplyFn != nil {
		if err := graphApplyFn(commitLSN); err != nil {
			return fmt.Errorf("apply graph mutations: %w", err)
		}
	}

	return nil
}

func publishCommittedIndexes(ctx context.Context, engine storage.TransactionalEngine, collections map[string]*Collection, names []string, deltas map[string]index.PreparedMutation, rebuilt map[string]index.Index) error {
	var publishErr error
	for _, name := range names {
		replacement := rebuilt[name]
		delete(rebuilt, name)
		if err := publishCommittedIndex(ctx, engine, collections[name], deltas[name], replacement); err != nil {
			publishErr = errors.Join(publishErr, fmt.Errorf("publish index for durable transaction on %s: %w", name, err))
		}
	}
	return publishErr
}

func publishCommittedIndex(ctx context.Context, engine storage.TransactionalEngine, collection *Collection, delta index.PreparedMutation, rebuilt index.Index) error {
	file, singleFile := engine.(*singlefile.Engine)
	if delta != nil {
		err := delta.Commit()
		if !singleFile || collection.config.IndexType != BTree || !errors.Is(err, btree.ErrGenerationChanged) {
			return err
		}
		// Another process's WAL changes advanced the live B-tree. Rebuild
		// from authoritative committed rows rather than republishing stale
		// pages or retrying the already durable transaction.
		cleanupErr := delta.Abort()
		repairErr := rebuildCommittedBTree(ctx, file, collection)
		return errors.Join(cleanupErr, repairErr)
	}
	if rebuilt == nil {
		return nil
	}
	if singleFile && collection.config.IndexType == BTree {
		// Wide-key layouts were validated before the WAL write. A WAL
		// refresh may have added rows since that preflight rebuild.
		// The preflight index was never published. Cleanup cannot undo the
		// commit or the publication of the authoritative replacement.
		_ = rebuilt.Close()
		return rebuildCommittedBTree(ctx, file, collection)
	}
	replaceTransactionIndex(collection, rebuilt)
	return nil
}

func rebuildCommittedBTree(ctx context.Context, engine *singlefile.Engine, collection *Collection) error {
	return engine.WithCurrentBTreeEntries(collection.name, func(entries []*index.VectorEntry) error {
		sort.Slice(entries, func(i, j int) bool { return entries[i].ID < entries[j].ID })
		rebuilt, err := buildIndexForEntries(context.WithoutCancel(ctx), collection.config, nil, entries)
		if err != nil {
			return err
		}
		replaceTransactionIndex(collection, rebuilt)
		return nil
	})
}

func replaceTransactionIndex(collection *Collection, replacement index.Index) {
	old := collection.index
	collection.setIndex(replacement)
	if collection.transactionShard != nil {
		collection.transactionShard.index = replacement
	}
	// The replacement is already live. Preserve the transaction's success
	// if cleanup of the detached index fails.
	_ = old.Close()
}

func (c *Collection) lockForTransaction() {
	if c.transactionMu != nil {
		c.transactionMu.Lock()
		return
	}
	c.mu.Lock()
}

func (c *Collection) unlockForTransaction() {
	if c.transactionMu != nil {
		c.transactionMu.Unlock()
		return
	}
	c.mu.Unlock()
}

// routeTxMutations translates logical sharded collection names to the
// owning physical shard before constructing transaction state. Public
// callers continue to stage operations against the logical collection.
func (db *Database) routeTxMutations(ops []txMutation) ([]txMutation, error) {
	routed := ops
	copied := false
	for i := range routed {
		collection, err := db.GetCollection(routed[i].collection)
		if err != nil {
			return nil, err
		}
		if len(collection.shards) == 0 {
			continue
		}
		if routed[i].kind == txMutationRename {
			oldShard := shardForID(routed[i].oldID)
			newShard := shardForID(routed[i].id)
			if oldShard != newShard {
				return nil, fmt.Errorf("%w: primary-key rename across shards is not supported", ErrTxValidation)
			}
		}
		shardIndex := shardForID(routed[i].id)
		if shardIndex < 0 || shardIndex >= len(collection.shards) {
			return nil, fmt.Errorf("%w: shard %d unavailable for collection %s", ErrTxValidation, shardIndex, routed[i].collection)
		}
		if !copied {
			routed = append([]txMutation(nil), ops...)
			copied = true
		}
		routed[i].collection = collection.shards[shardIndex].name
	}
	return routed, nil
}

// prepareIndexDeltas builds unpublished generation candidates for indexes that
// support copy-on-write transaction publication. It deliberately inspects only
// touched IDs; Flat never receives the historical collection as a batch.
func (s *txCommitState) prepareIndexDeltas(ctx context.Context, names []string) (map[string]index.PreparedMutation, map[string]bool, error) {
	prepared := make(map[string]index.PreparedMutation, len(names))
	deltaCollections := make(map[string]bool, len(names))
	for _, name := range names {
		state := s.collections[name]
		if state == nil {
			continue
		}
		deltaIndex, ok := state.collection.index.(index.DeltaIndex)
		if !ok {
			continue
		}
		deltaCollections[name] = true
		var candidate index.PreparedMutation
		var err error
		if direct, ok := deltaIndex.(index.OrdinalInserter); ok && state.flat != nil && state.flat.inserts != nil {
			candidate, err = direct.PrepareOrdinalInserts(ctx, len(state.flat.directory), state.flat.insertAt)
		} else {
			puts, deletes := state.indexDeltaEntries()
			if len(puts) == 0 && len(deletes) == 0 {
				continue
			}
			candidate, err = deltaIndex.PrepareMutations(ctx, puts, deletes)
		}
		if errors.Is(err, btree.ErrDeltaNeedsRebuild) {
			// The old rebuild path accepts wider keys than some delta layouts.
			delete(deltaCollections, name)
			continue
		}
		if err != nil {
			return nil, nil, abortIndexDeltas(prepared, fmt.Errorf("prepare index delta for %s: %w", name, err))
		}
		prepared[name] = candidate
	}
	return prepared, deltaCollections, nil
}

func abortIndexDeltas(prepared map[string]index.PreparedMutation, cause error) error {
	for _, existing := range prepared {
		cause = errors.Join(cause, existing.Abort())
	}
	return cause
}

func (state *txCollectionState) indexDeltaEntries() ([]*index.VectorEntry, []string) {
	if state.flat == nil {
		return state.workingIndexDeltaEntries()
	}
	if state.flat.inserts != nil {
		return state.flat.insertEntries(), nil
	}
	state.flat.sortEntries()
	puts := make([]*index.VectorEntry, 0, len(state.flat.entries))
	var deletes []string
	for i := range state.flat.entries {
		entry := &state.flat.entries[i]
		switch {
		case entry.current != nil:
			puts = append(puts, entryForIndex(state.collection.config.Metric, entry.current))
		case entry.base != nil:
			deletes = append(deletes, entry.id)
		}
	}
	return puts, deletes
}

func (state *txCollectionState) workingIndexDeltaEntries() ([]*index.VectorEntry, []string) {
	ids := make([]string, 0, len(state.touched))
	for id := range state.touched {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	puts := make([]*index.VectorEntry, 0, len(ids))
	deletes := make([]string, 0, len(ids))
	for _, id := range ids {
		switch {
		case state.working[id] != nil:
			puts = append(puts, entryForIndex(state.collection.config.Metric, state.working[id]))
		case state.base[id] != nil:
			deletes = append(deletes, id)
		}
	}
	return puts, deletes
}

func (db *Database) txCollections(ops []txMutation) (map[string]*Collection, []string, error) {
	namesSet := make(map[string]struct{})
	for _, op := range ops {
		namesSet[op.collection] = struct{}{}
	}

	names := make([]string, 0, len(namesSet))
	for name := range namesSet {
		names = append(names, name)
	}
	sort.Strings(names)

	collections := make(map[string]*Collection, len(names))
	for _, name := range names {
		collection, err := db.GetCollection(name)
		if err != nil {
			parentName, shardIndex, isShard := parseShardName(name)
			if !isShard {
				return nil, nil, err
			}
			parent, parentErr := db.GetCollection(parentName)
			if parentErr != nil || shardIndex < 0 || shardIndex >= len(parent.shards) {
				return nil, nil, err
			}
			physical := &parent.shards[shardIndex]
			config := *parent.config
			config.Sharded = false
			collection = &Collection{
				name:             physical.name,
				config:           &config,
				storage:          physical.storage,
				index:            physical.index,
				writes:           parent.writes,
				graph:            parent.graph,
				transactionMu:    &physical.mu,
				transactionShard: physical,
			}
		}
		collections[name] = collection
	}

	return collections, names, nil
}

type txCollectionState struct {
	collection *Collection
	base       map[string]*index.VectorEntry
	working    map[string]*index.VectorEntry
	touched    map[string]struct{}
	expected   map[string]uint64
	casTouched map[string]struct{}
	flat       *flatTxCollectionState
}

type txCommitState struct {
	collections  map[string]*txCollectionState
	graphNodeIDs map[string]map[string]uint64
}

// flatTxSlot is deliberately pointer-free because it is allocated in a
// transaction-local mmap arena and indexed by memory.IDMap. The entry payload
// remains in flatTxCollectionState.entries so Go keeps vectors and metadata
// reachable while the storage transaction is prepared and committed.
type flatTxSlot struct {
	row uint32
}

// flatTxEntry is a bounded touched-record overlay. base is immutable and
// current evolves as staged operations for the same ID are applied in order.
// Unlike the historical base/working maps, its cardinality is the number of
// transaction IDs, never the collection size.
type flatTxEntry struct {
	base               *index.VectorEntry
	current            *index.VectorEntry
	id                 string
	slot               *flatTxSlot
	expectedVersion    uint64
	hasExpectedVersion bool
}

type flatTxCollectionState struct {
	inserts   *insertScratch
	directory []insertSlot
	lookup    *memory.TypedIDMap[flatTxSlot]
	arena     *memory.Arena
	slots     []flatTxSlot
	entries   []flatTxEntry
	headers   []index.VectorEntry
	bulk      bool
}

func alignUp8(n uint64) uint64 {
	return (n + 7) &^ 7
}

func countTxCollectionOps(ops []txMutation, collection string) (uint64, uint64) {
	var count, keyBytes uint64
	for _, op := range ops {
		if op.collection != collection {
			continue
		}
		count++
		keyBytes += alignUp8(uint64(len(op.id)))
		if op.kind == txMutationRename {
			count++
			keyBytes += alignUp8(uint64(len(op.oldID)))
		}
	}
	return count, keyBytes
}

func newFlatTxCollectionState(ops []txMutation, collection string) (*flatTxCollectionState, error) {
	count, keyBytes := countTxCollectionOps(ops, collection)
	if count == 0 {
		return nil, fmt.Errorf("%w: empty flat transaction state for %s", ErrTxValidation, collection)
	}
	if keyBytes < 4096 {
		keyBytes = 4096
	}
	slotBytes := count * uint64(unsafe.Sizeof(flatTxSlot{}))
	if slotBytes < 4096 {
		slotBytes = 4096
	}
	arena, err := memory.NewArena(slotBytes, 64)
	if err != nil {
		return nil, fmt.Errorf("flat transaction arena: %w", err)
	}
	slots, err := memory.ArenaSlice[flatTxSlot](arena, int(count))
	if err != nil {
		_ = arena.Free()
		return nil, fmt.Errorf("flat transaction slots: %w", err)
	}
	lookup, err := memory.NewTypedIDMap[flatTxSlot](memory.IDMapConfig{
		Capacity:  count,
		KeyBytes:  keyBytes,
		Alignment: 128,
	})
	if err != nil {
		_ = arena.Free()
		return nil, fmt.Errorf("flat transaction ID map: %w", err)
	}
	return &flatTxCollectionState{
		lookup:  lookup,
		arena:   arena,
		slots:   slots,
		entries: make([]flatTxEntry, 0, count),
	}, nil
}

func (s *flatTxCollectionState) close() {
	if s == nil {
		return
	}
	if s.lookup != nil {
		_ = s.lookup.Free()
		s.lookup = nil
	}
	if s.arena != nil {
		_ = s.arena.Free()
		s.arena = nil
	}
	if s.inserts != nil {
		s.inserts.release()
		s.inserts = nil
		s.directory = nil
	}
	s.slots = nil
	s.headers = nil
	s.entries = nil
}

// Keep private base and update headers in bounded blocks. A mixed batch
// with only one update should not allocate headers for all its inserts.
func (s *flatTxCollectionState) nextHeader() *index.VectorEntry {
	if len(s.headers) == 0 {
		s.headers = make([]index.VectorEntry, min(256, max(2, 2*cap(s.entries))))
	}
	h := &s.headers[0]
	s.headers = s.headers[1:]
	return h
}

func (s *flatTxCollectionState) entry(ctx context.Context, collection *Collection, id string, updates map[string]interface{}) (*flatTxEntry, error) {
	if slot, ok := s.lookup.GetString(id); ok {
		return &s.entries[slot.row], nil
	}

	store := collection.storage
	if collection.shards != nil {
		store = collection.getShard(id).storage
	}
	var base *index.VectorEntry
	var entry *index.VectorEntry
	var err error
	if native, ok := store.(*singlefile.Collection); ok && len(updates) > 0 {
		entry, err = native.GetForMergeInto(ctx, id, updates, s.nextHeader())
	} else {
		entry, err = store.Get(ctx, id)
	}
	if err != nil {
		if !isNotFoundError(err) {
			return nil, fmt.Errorf("load transaction record %s: %w", id, err)
		}
	} else {
		base = entry
	}

	slotIndex := len(s.slots)
	s.slots = s.slots[:slotIndex+1]
	slot := &s.slots[slotIndex]
	*slot = flatTxSlot{row: uint32(len(s.entries))}
	s.entries = append(s.entries, flatTxEntry{
		id:      id,
		base:    base,
		current: base,
		slot:    slot,
	})
	if err := s.lookup.PutString(id, slot); err != nil {
		s.entries = s.entries[:len(s.entries)-1]
		s.slots = s.slots[:len(s.slots)-1]
		return nil, fmt.Errorf("index flat transaction record %s: %w", id, err)
	}
	return &s.entries[slot.row], nil
}

func (s *flatTxCollectionState) sortEntries() {
	if s.bulk {
		return
	}
	sort.Slice(s.entries, func(i, j int) bool { return s.entries[i].id < s.entries[j].id })
	for i := range s.entries {
		s.entries[i].slot.row = uint32(i)
	}
}

func (s *flatTxCollectionState) apply(ctx context.Context, collection *Collection, op txMutation) error {
	if op.kind == txMutationRename {
		oldEntry, err := s.entry(ctx, collection, op.oldID, nil)
		if err != nil {
			return err
		}
		if oldEntry.current == nil {
			return fmt.Errorf("%w: vector with ID %s not found", ErrTxValidation, op.oldID)
		}
		newEntry, err := s.entry(ctx, collection, op.id, nil)
		if err != nil {
			return err
		}
		if newEntry.current != nil {
			return fmt.Errorf("%w: record %s already exists in collection %s", ErrTxConflict, op.id, op.collection)
		}
		replacement := &index.VectorEntry{ID: op.id, Vector: op.vector, Metadata: op.fields(), Ordinal: oldEntry.current.Ordinal}
		oldEntry.current = nil
		newEntry.current = replacement
		return nil
	}
	var updates map[string]interface{}
	if op.kind == txMutationUpdate {
		updates = op.metadata
	}
	entry, err := s.entry(ctx, collection, op.id, updates)
	if err != nil {
		return err
	}
	if op.hasExpectedVersion {
		if entry.hasExpectedVersion && entry.expectedVersion != op.expectedVersion {
			return fmt.Errorf("%w: conflicting expected versions for %s/%s", ErrTxConflict, op.collection, op.id)
		}
		entry.expectedVersion = op.expectedVersion
		entry.hasExpectedVersion = true
	}

	switch op.kind {
	case txMutationInsert:
		if entry.current != nil && entry.base != nil {
			return fmt.Errorf("%w: record %s already exists in collection %s", ErrTxConflict, op.id, op.collection)
		}
		replacement := &index.VectorEntry{ID: op.id, Vector: op.vector, Metadata: op.fields()}
		if entry.current != nil {
			replacement.Ordinal = entry.current.Ordinal
		}
		entry.current = replacement
	case txMutationUpsert:
		replacement := &index.VectorEntry{ID: op.id, Vector: op.vector, Metadata: op.fields()}
		if entry.current != nil {
			replacement.Ordinal = entry.current.Ordinal
		}
		entry.current = replacement
	case txMutationUpdate:
		if entry.current == nil {
			if op.hasExpectedVersion {
				return fmt.Errorf("%w: %s", ErrRecordNotFound, op.id)
			}
			return fmt.Errorf("%w: vector with ID %s not found", ErrTxValidation, op.id)
		}
		updated := s.nextHeader()
		initUpdateHeader(updated, entry.current, op)
		if op.vector != nil {
			updated.Vector = cloneVector(op.vector)
		}
		// GetForMerge omits all replaced fields. A full-row update can
		// use the private staged delta directly, without another map.
		if len(entry.current.Metadata) == 0 && len(op.metadata) > 0 {
			updated.Metadata = op.metadata
		} else {
			updated.Metadata = op.updatedMetadata(entry.current.Metadata)
		}
		entry.current = updated
	case txMutationDelete:
		if entry.current == nil {
			if op.hasExpectedVersion {
				return fmt.Errorf("%w: %s", ErrRecordNotFound, op.id)
			}
			return nil
		}
		entry.current = nil
	default:
		return fmt.Errorf("%w: unsupported mutation %d", ErrTxValidation, op.kind)
	}
	return nil
}

// Only numeric sort keys live outside the Go heap. The operation slice
// keeps the original strings and metadata reachable throughout the merge.
type metadataOrderKey struct {
	prefix uint64
	pos    int
}

func (c *Collection) orderScratch(count int) []metadataOrderKey {
	// Bound idle memory to 1 MiB per active collection. Shard views have
	// transaction lifetimes and cannot retain an arena across commits.
	if count <= 65536 && c.transactionMu == nil {
		size := uint64(count) * uint64(unsafe.Sizeof(metadataOrderKey{}))
		if a := c.metadataOrder; a != nil {
			a.Reset()
			if a.Remaining() < size {
				if a.Free() != nil {
					return make([]metadataOrderKey, 0, count)
				}
				c.metadataOrder = nil
			}
		}
		if c.metadataOrder == nil {
			a, err := memory.NewArena(size, 64)
			if err != nil {
				return make([]metadataOrderKey, 0, count)
			}
			c.metadataOrder = a
		}
		if keys, err := memory.ArenaSliceUninitialized[metadataOrderKey](c.metadataOrder, count); err == nil {
			return keys
		}
	}
	return make([]metadataOrderKey, 0, count)
}

// Large metadata-only update runs have one final row per key. Sort once
// and build the overlay directly. Mixed or duplicate operations fall back.
func bulkMetadataUpdates(collection *Collection, name string, ops []txMutation) *flatTxCollectionState {
	native, ok := collection.storage.(*singlefile.Collection)
	if !ok || collection.shards != nil || collection.config.IndexType != BTree || collection.config.Dimension != 0 || len(ops) < 1024 {
		return nil
	}
	var run []metadataOrderKey
	for i := range ops {
		op := &ops[i]
		if op.collection != name {
			continue
		}
		if op.kind != txMutationUpdate || op.vector != nil || op.replaceMetadata || len(op.metadata) == 0 {
			return nil
		}
		if run == nil {
			count, _ := countTxCollectionOps(ops, name)
			if count < 1024 {
				return nil
			}
			run = collection.orderScratch(int(count))
		}
		var prefix uint64
		for j := 0; j < min(len(op.id), 8); j++ {
			prefix |= uint64(op.id[j]) << (56 - 8*j)
		}
		run = append(run, metadataOrderKey{prefix, i})
	}
	if len(run) == 0 {
		return nil
	}
	slices.SortFunc(run, func(a, b metadataOrderKey) int {
		if a.prefix != b.prefix {
			return cmp.Compare(a.prefix, b.prefix)
		}
		return strings.Compare(ops[a.pos].id, ops[b.pos].id)
	})
	rows := make([]index.VectorEntry, len(run))
	for i, key := range run {
		op := &ops[key.pos]
		if i > 0 && rows[i-1].ID == op.id {
			return nil
		}
		rows[i].ID, rows[i].Metadata = op.id, op.metadata
	}
	if !native.MergeMetadataRows(rows) {
		return nil
	}
	flat := &flatTxCollectionState{bulk: true, entries: make([]flatTxEntry, len(run))}
	for i, key := range run {
		op := &ops[key.pos]
		// The only base data needed after merging is existence and the
		// original CAS version. Ordinals are assigned during preparation.
		flat.entries[i] = flatTxEntry{id: op.id, base: &rows[i], current: &rows[i], expectedVersion: op.expectedVersion, hasExpectedVersion: op.hasExpectedVersion}
	}
	return flat
}

func buildTransactionState(ctx context.Context, collections map[string]*Collection, names []string, ops []txMutation) (*txCommitState, error) {
	state := &txCommitState{
		collections:  make(map[string]*txCollectionState, len(names)),
		graphNodeIDs: make(map[string]map[string]uint64),
	}
	fail := func(err error) (*txCommitState, error) {
		state.close()
		return nil, err
	}

	for _, name := range names {
		collection := collections[name]
		if _, isDelta := collection.index.(index.DeltaIndex); isDelta || canCopyHNSW(collection, len(ops)) {
			if flat := packedInserts(collection, name, ops); flat != nil {
				state.collections[name] = &txCollectionState{collection: collection, flat: flat}
				continue
			}
			if flat := bulkMetadataUpdates(collection, name, ops); flat != nil {
				state.collections[name] = &txCollectionState{collection: collection, flat: flat}
				continue
			}
			flat, err := newFlatTxCollectionState(ops, name)
			if err != nil {
				return fail(err)
			}
			state.collections[name] = &txCollectionState{collection: collection, flat: flat}
			continue
		}
		entries, err := collection.getAllVectors(ctx)
		if err != nil {
			return fail(err)
		}

		base := make(map[string]*index.VectorEntry, len(entries))
		working := make(map[string]*index.VectorEntry, len(entries))
		for _, entry := range entries {
			base[entry.ID] = entry
			working[entry.ID] = entry
		}

		state.collections[name] = &txCollectionState{
			collection: collection,
			base:       base,
			working:    working,
			touched:    make(map[string]struct{}),
			expected:   make(map[string]uint64),
			casTouched: make(map[string]struct{}),
		}
	}

	return state, nil
}

func (s *txCommitState) close() {
	for _, state := range s.collections {
		state.flat.close()
	}
}

func (s *txCommitState) apply(ctx context.Context, ops []txMutation) error {
	for _, op := range ops {
		state := s.collections[op.collection]
		if state == nil {
			return fmt.Errorf("%w: collection %s not found", ErrTxValidation, op.collection)
		}
		if op.kind == txMutationRename && op.graphNodeID != 0 {
			if s.graphNodeIDs[op.collection] == nil {
				s.graphNodeIDs[op.collection] = make(map[string]uint64)
			}
			s.graphNodeIDs[op.collection][op.id] = op.graphNodeID
		}
		if state.flat != nil {
			if state.flat.bulk {
				continue
			}
			if err := state.flat.apply(ctx, state.collection, op); err != nil {
				return err
			}
			continue
		}
		if op.kind == txMutationRename {
			old := state.working[op.oldID]
			if old == nil {
				return fmt.Errorf("%w: vector with ID %s not found", ErrTxValidation, op.oldID)
			}
			if _, exists := state.working[op.id]; exists {
				return fmt.Errorf("%w: record %s already exists in collection %s", ErrTxConflict, op.id, op.collection)
			}
			state.touched[op.oldID] = struct{}{}
			state.touched[op.id] = struct{}{}
			state.working[op.oldID] = nil
			state.working[op.id] = &index.VectorEntry{ID: op.id, Vector: op.vector, Metadata: op.fields(), Ordinal: old.Ordinal}
			continue
		}
		state.touched[op.id] = struct{}{}
		if op.hasExpectedVersion {
			if existing, ok := state.expected[op.id]; ok && existing != op.expectedVersion {
				return fmt.Errorf("%w: conflicting expected versions for %s/%s", ErrTxConflict, op.collection, op.id)
			}
			state.expected[op.id] = op.expectedVersion
			state.casTouched[op.id] = struct{}{}
		}

		switch op.kind {
		case txMutationInsert:
			current := state.working[op.id]
			base := state.base[op.id]
			if current != nil && base != nil {
				return fmt.Errorf("%w: record %s already exists in collection %s", ErrTxConflict, op.id, op.collection)
			}

			replacement := &index.VectorEntry{
				ID:       op.id,
				Vector:   op.vector,
				Metadata: op.fields(),
			}
			if current != nil {
				replacement.Ordinal = current.Ordinal
			}
			state.working[op.id] = replacement
		case txMutationUpsert:
			current := state.working[op.id]
			replacement := &index.VectorEntry{
				ID:       op.id,
				Vector:   op.vector,
				Metadata: op.fields(),
			}
			if current != nil {
				replacement.Ordinal = current.Ordinal
			}
			state.working[op.id] = replacement
		case txMutationUpdate:
			current := state.working[op.id]
			if current == nil {
				if op.hasExpectedVersion {
					return fmt.Errorf("%w: %s", ErrRecordNotFound, op.id)
				}
				return fmt.Errorf("%w: vector with ID %s not found", ErrTxValidation, op.id)
			}
			updated := cloneUpdateHeader(current, op)
			if op.vector != nil {
				updated.Vector = cloneVector(op.vector)
			}
			updated.Metadata = op.updatedMetadata(current.Metadata)
			state.working[op.id] = updated
		case txMutationDelete:
			if _, exists := state.working[op.id]; !exists {
				if op.hasExpectedVersion {
					return fmt.Errorf("%w: %s", ErrRecordNotFound, op.id)
				}
				continue
			}
			delete(state.working, op.id)
		default:
			return fmt.Errorf("%w: unsupported mutation %d", ErrTxValidation, op.kind)
		}
	}

	return nil
}

func (s *txCommitState) storageOps() []storage.TxOperation {
	count := 0
	for _, state := range s.collections {
		if state.flat != nil {
			// packedInserts admits only a single collection of fresh puts.
			if f := state.flat; f.inserts != nil {
				n := len(f.directory)
				return f.inserts.ops[:n:n]
			}
			count += len(state.flat.entries)
		} else {
			count += len(state.touched)
		}
	}
	ops := make([]storage.TxOperation, 0, count)
	for collectionName, state := range s.collections {
		if state.flat != nil {
			state.flat.sortEntries()
			for i := range state.flat.entries {
				entry := &state.flat.entries[i]
				switch {
				case entry.current == nil && entry.base != nil:
					ops = append(ops, storage.TxOperation{
						Type:               storage.TxOperationDelete,
						Collection:         collectionName,
						ID:                 entry.id,
						ExpectedVersion:    entry.expectedVersion,
						HasExpectedVersion: entry.hasExpectedVersion,
					})
				case entry.current != nil:
					graphNodeID := uint64(0)
					if ids := s.graphNodeIDs[collectionName]; ids != nil {
						graphNodeID = ids[entry.id]
					}
					ops = append(ops, storage.TxOperation{
						Type:               storage.TxOperationPut,
						Collection:         collectionName,
						ID:                 entry.id,
						Ordinal:            entry.current.Ordinal,
						Vector:             entry.current.Vector,
						Metadata:           entry.current.Metadata,
						GraphNodeID:        graphNodeID,
						ExpectedVersion:    entry.expectedVersion,
						HasExpectedVersion: entry.hasExpectedVersion,
					})
				}
			}
			continue
		}
		ids := make([]string, 0, len(state.touched))
		for id := range state.touched {
			ids = append(ids, id)
		}
		sort.Strings(ids)

		for _, id := range ids {
			before := state.base[id]
			after := state.working[id]
			switch {
			case after == nil && before != nil:
				expectedVersion, hasExpectedVersion := state.expected[id]
				ops = append(ops, storage.TxOperation{
					Type:               storage.TxOperationDelete,
					Collection:         collectionName,
					ID:                 id,
					ExpectedVersion:    expectedVersion,
					HasExpectedVersion: hasExpectedVersion,
				})
			case after != nil:
				graphNodeID := uint64(0)
				if ids := s.graphNodeIDs[collectionName]; ids != nil {
					graphNodeID = ids[id]
				}
				expectedVersion, hasExpectedVersion := state.expected[id]
				ops = append(ops, storage.TxOperation{
					Type:               storage.TxOperationPut,
					Collection:         collectionName,
					ID:                 id,
					Ordinal:            after.Ordinal,
					Vector:             after.Vector,
					Metadata:           after.Metadata,
					GraphNodeID:        graphNodeID,
					ExpectedVersion:    expectedVersion,
					HasExpectedVersion: hasExpectedVersion,
				})
			}
		}
	}
	return ops
}

func (s *txCommitState) validateCAS() error {
	for collectionName, state := range s.collections {
		if state.flat != nil {
			for i := range state.flat.entries {
				entry := &state.flat.entries[i]
				if !entry.hasExpectedVersion {
					continue
				}
				if entry.base == nil {
					return fmt.Errorf("%w: %s", ErrRecordNotFound, entry.id)
				}
				if entry.base.Version != entry.expectedVersion {
					return &VersionConflictError{
						Collection:      collectionName,
						ID:              entry.id,
						ExpectedVersion: entry.expectedVersion,
						ActualVersion:   entry.base.Version,
					}
				}
			}
			continue
		}
		for id, expectedVersion := range state.expected {
			current := state.base[id]
			if current == nil {
				return fmt.Errorf("%w: %s", ErrRecordNotFound, id)
			}
			if current.Version != expectedVersion {
				return &VersionConflictError{
					Collection:      collectionName,
					ID:              id,
					ExpectedVersion: expectedVersion,
					ActualVersion:   current.Version,
				}
			}
		}
	}
	return nil
}

func (s *txCommitState) applyPreparedOrdinals(ops []storage.TxOperation) {
	// Native PrepareOwnedTx assigns ordinals in place without reordering.
	if len(ops) > 0 {
		if state := s.collections[ops[0].Collection]; state != nil && state.flat != nil && state.flat.inserts != nil {
			for i := range ops {
				state.flat.directory[i].ordinal = ops[i].Ordinal
			}
			return
		}
	}
	var last *flatTxCollectionState
	next := 0
	for _, op := range ops {
		if op.Type != storage.TxOperationPut {
			continue
		}
		state := s.collections[op.Collection]
		if state == nil {
			continue
		}
		if state.flat != nil {
			if state.flat.bulk {
				if last != state.flat {
					last, next = state.flat, 0
				}
				if next < 0 || next >= len(last.entries) || last.entries[next].id != op.ID {
					next = last.search(op.ID)
					if next < 0 {
						continue
					}
				}
				last.entries[next].current.Ordinal = op.Ordinal
				next++
				continue
			}
			slot, ok := state.flat.lookup.GetString(op.ID)
			if !ok {
				continue
			}
			entry := &state.flat.entries[slot.row]
			if entry.current == nil {
				continue
			}
			entry.current.Ordinal = op.Ordinal
			continue
		}
		entry := state.working[op.ID]
		if entry == nil {
			continue
		}
		entry.Ordinal = op.Ordinal
	}
}

func (s *txCommitState) buildIndexes(ctx context.Context, names []string, logger Logger) (map[string]index.Index, error) {
	start := time.Now()
	indexes := make(map[string]index.Index, len(names))
	totalRecords := 0
	for _, name := range names {
		colStart := time.Now()
		state := s.collections[name]
		if candidate := state.copyHNSW(ctx); candidate != nil {
			indexes[name] = candidate
			continue
		}
		entries, err := state.indexRebuildEntries(ctx)
		if err != nil {
			closeIndexes(indexes)
			return nil, err
		}
		sort.Slice(entries, func(i, j int) bool {
			return entries[i].ID < entries[j].ID
		})

		provider, _ := state.collection.storage.(interface {
			GetByOrdinal(uint32) ([]float32, error)
			Distance([]float32, uint32) (float32, error)
		})
		idx, err := buildIndexForEntries(ctx, state.collection.config, provider, entries)
		if err != nil {
			closeIndexes(indexes)
			return nil, err
		}
		indexes[name] = idx
		totalRecords += len(entries)
		if logger != nil {
			logger.Printf("libravdb: tx buildIndex collection=%s records=%d elapsed=%s", name, len(entries), time.Since(colStart).Round(time.Microsecond))
		}
	}
	if logger != nil {
		logger.Printf("libravdb: tx buildIndex summary collections=%d total_records=%d total_elapsed=%s", len(names), totalRecords, time.Since(start).Round(time.Microsecond))
	}
	return indexes, nil
}

func (state *txCollectionState) indexRebuildEntries(ctx context.Context) ([]*index.VectorEntry, error) {
	if state.flat != nil {
		return state.overlayIndexRebuildEntries(ctx)
	}
	entries := make([]*index.VectorEntry, 0, len(state.working))
	for _, entry := range state.working {
		if entry != nil {
			entries = append(entries, entry)
		}
	}
	return entries, nil
}

func (s *flatTxCollectionState) search(id string) int {
	i, found := slices.BinarySearchFunc(s.entries, id, func(row flatTxEntry, key string) int { return strings.Compare(row.id, key) })
	if !found {
		return -1
	}
	return i
}

func (state *txCollectionState) overlayIndexRebuildEntries(ctx context.Context) ([]*index.VectorEntry, error) {
	base, err := state.collection.getAllVectors(ctx)
	if err != nil {
		return nil, err
	}
	// The overlay already contains the final record mutations and the ordinals
	// assigned by storage preparation. Reuse them without staging a second write.
	if state.flat.inserts != nil {
		// Fresh IDs cannot overlap the locked base.
		return append(base, state.flat.insertEntries()...), nil
	}
	entries := base[:0]
	for _, entry := range base {
		if state.flat.bulk {
			if state.flat.search(entry.ID) < 0 {
				entries = append(entries, entry)
			}
		} else if _, touched := state.flat.lookup.GetString(entry.ID); !touched {
			entries = append(entries, entry)
		}
	}
	for i := range state.flat.entries {
		if entry := state.flat.entries[i].current; entry != nil {
			entries = append(entries, entry)
		}
	}
	return entries, nil
}

func closeIndexes(indexes map[string]index.Index) {
	for _, idx := range indexes {
		if idx != nil {
			_ = idx.Close()
		}
	}
}

// The update computes its own merged metadata. Copy only the retained vector.
func cloneUpdateHeader(current *index.VectorEntry, op txMutation) *index.VectorEntry {
	out := new(index.VectorEntry)
	initUpdateHeader(out, current, op)
	return out
}

func initUpdateHeader(out, current *index.VectorEntry, op txMutation) {
	*out = index.VectorEntry{ID: current.ID, Ordinal: current.Ordinal, Version: current.Version}
	if op.vector == nil {
		out.Vector = cloneVector(current.Vector)
	}
}

func metadataEqual(metadata map[string]interface{}, field string, value interface{}) bool {
	if metadata == nil {
		return value == nil
	}
	got, ok := metadata[field]
	if !ok {
		return value == nil
	}
	return reflect.DeepEqual(got, value)
}
