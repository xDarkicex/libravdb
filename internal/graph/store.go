package graph

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/memory"
)

// StagedGraphOpKind classifies the mutation type in the ordered operation log.
// Ordered replay must process operations in original append order; grouping by
// kind is not semantically correct because edge add/remove sequences are observable.
type StagedGraphOpKind uint8

const (
	StagedGraphEdgeAdd StagedGraphOpKind = iota
	StagedGraphEdgeRemove
	StagedGraphNodeDrop
)

// StagedGraphOp records a single graph mutation with sufficient detail for
// ordered savepoint rollback replay. Every AddEdge / RemoveEdge / DropNodeEdges
// call appends exactly one ordered op so the sequence is losslessly restorable.
type StagedGraphOp struct {
	Kind       StagedGraphOpKind
	Collection string
	Src        uint64
	Tgt        uint64
	EdgeKind   uint8
	Weight     float32
	Properties []byte
	NodeID     uint64
}

// Txn is a minimal transaction context for graph operations.
type Txn struct {
	ID        uint64
	walWriter storage.GraphWALWriter
	store     *graphStore
	*txnMutations
	// epochLSN is the snapshot LSN for read isolation. When >0, NeighborsOverlay
	// and InboundNeighborsOverlay read from NeighborsAtLSN(nodeID, epochLSN)
	// instead of the live graph. Set by epoch transactions at BeginEpochTx time.
	epochLSN uint64

	// collection is the collection name owning this graph transaction.
	// Set by EpochTx.GraphTxn for epoch transactions. Used to include
	// collection identity in WAL graph edge frames for per-collection recovery.
	collection string
}

// Collection-bound handles in a shared namespace append to one ordered log.
// Only the primary transaction is committed or rewound.
type txnMutations struct {
	buffered  bool
	adds      []storage.GraphEdgeOp
	removes   []storage.GraphEdgeOp
	nodeDrops []storage.GraphNodeDropOp
	closed    bool

	// While orderedOps is nil, adds itself is the complete ordered history.
	// Materialize a separate log before any operation can change that order
	// or cancel a prior add. All collection views share this transition.
	orderedOps []StagedGraphOp
}

func (t *Txn) ForCollection(name string) *Txn {
	if t.collection == name {
		return t
	}
	view := *t
	view.collection = name
	return &view
}

func (t *Txn) isClosed() bool {
	if t == nil {
		return true
	}
	if t.txnMutations == nil {
		t.txnMutations = &txnMutations{}
	}
	return t.closed
}

// Commit flushes all accumulated edge mutations through the unified batch
// system and waits for the durable WAL commit LSN before publishing topology
// and stamping temporal edge intervals.
//
// When epochLSN > 0 (epoch snapshot isolation), Commit uses batch-clone: each
// affected node's page chain is cloned once, all staged edges for that node
// are applied to the clone, and the index is atomically swapped via HashMap.Put.
// This eliminates spinlock contention and provides write-write safety for
// concurrent epoch sessions.
func (t *Txn) Commit(ctx context.Context) error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	t.closed = true

	// ── Direct path (all transactions) ──
	// NOTE: CoW batch-clone (commitCow) is disabled until it routes
	// through the unified WAL transaction path for durable replay.
	// Epoch graph commits currently use the standard applyCommittedOps
	// path, which is WAL-durable and recovery-safe.
	if t.walWriter == nil {
		return t.store.applyCommittedOps(t.adds, t.removes, t.nodeDrops)
	}
	store := t.store
	adds := t.adds
	removes := t.removes
	nodeDrops := t.nodeDrops
	_, err := t.walWriter.AppendGraphEdges(ctx, adds, removes, nodeDrops, func(lsn uint64) {
		if err := store.applyCommittedOps(adds, removes, nodeDrops); err == nil {
			store.recordEdgeCommitLSN(lsn, adds, removes, nodeDrops)
		}
	})
	return err
}

// Rollback discards all staged graph mutations. Since graph operations are
// published only by Commit, rollback never appends WAL frames and never
// changes the live topology.
func (t *Txn) Rollback() error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	if t.buffered {
		t.adds = t.adds[:0] // TxnBuffer.Reset clears the backing array at epoch end.
	} else {
		t.adds = nil
	}
	t.removes = nil
	t.nodeDrops = nil
	t.orderedOps = nil
	t.closed = true
	return nil
}

// SetEpochLSN pins the read snapshot for this transaction. When >0,
// NeighborsOverlay and InboundNeighborsOverlay read from the LSN-filtered
// temporal view instead of the live graph. Zero means live reads.
func (t *Txn) SetEpochLSN(lsn uint64) {
	if t != nil {
		t.epochLSN = lsn
	}
}

// SetCollection sets the owning collection name for this graph transaction.
func (t *Txn) SetCollection(name string) {
	if t != nil {
		t.collection = name
	}
}

// StagedOps returns the accumulated edge operations for combined atomic
// commit with record operations through the storage engine.
func (t *Txn) StagedOps() (adds, removes []storage.GraphEdgeOp, nodeDrops []storage.GraphNodeDropOp) {
	if t == nil || t.txnMutations == nil {
		return nil, nil, nil
	}
	return t.adds, t.removes, t.nodeDrops
}

// StagedLen is the savepoint position without copying the log.
func (t *Txn) StagedLen() int {
	if t == nil || t.txnMutations == nil {
		return 0
	}
	if t.orderedOps == nil {
		return len(t.adds)
	}
	return len(t.orderedOps)
}

// OrderedStagedOps returns an immutable copy of the canonical ordered mutation
// log. Savepoint rollback replays the prefix up to the saved position, preserving
// original append order — edge add/remove/drop sequences are semantically
// observable and must never be replayed grouped by kind.
func (t *Txn) OrderedStagedOps() []StagedGraphOp {
	if t == nil || t.txnMutations == nil {
		return nil
	}
	out := make([]StagedGraphOp, 0, t.StagedLen())
	if t.orderedOps == nil {
		out = appendOrderedAdds(out, t.adds)
	} else {
		out = append(out, t.orderedOps...)
	}
	for i := range out {
		out[i].Properties = slices.Clone(out[i].Properties)
	}
	return out
}

func appendOrderedAdds(log []StagedGraphOp, rows []storage.GraphEdgeOp) []StagedGraphOp {
	log = slices.Grow(log, len(rows))
	for _, r := range rows {
		log = append(log, StagedGraphOp{Kind: StagedGraphEdgeAdd, Collection: r.Collection, Src: r.Src, Tgt: r.Tgt, EdgeKind: r.Kind, Weight: r.Weight, Properties: r.Properties})
	}
	return log
}

func (t *Txn) materializeHistory() {
	if t.orderedOps == nil {
		t.orderedOps = appendOrderedAdds(make([]StagedGraphOp, 0, len(t.adds)+1), t.adds)
	}
}

// RemapNodeIDs replaces provisional node IDs in staged operations with
// their committed counterparts. Called after record commit assigns permanent
// node IDs to provisionally-staged records within an epoch transaction.
func (t *Txn) RemapNodeIDs(mapping map[uint64]uint64) {
	if t == nil || t.txnMutations == nil {
		return
	}
	if len(mapping) > 0 && len(t.adds) > 0 {
		t.materializeHistory()
	}
	for i := range t.adds {
		if repl, ok := mapping[t.adds[i].Src]; ok {
			t.adds[i].Src = repl
		}
		if repl, ok := mapping[t.adds[i].Tgt]; ok {
			t.adds[i].Tgt = repl
		}
	}
	for i := range t.removes {
		if repl, ok := mapping[t.removes[i].Src]; ok {
			t.removes[i].Src = repl
		}
		if repl, ok := mapping[t.removes[i].Tgt]; ok {
			t.removes[i].Tgt = repl
		}
	}
	// nodeDrops don't reference other nodes, just the dropped node itself.
	for i := range t.nodeDrops {
		drop := &t.nodeDrops[i]
		if repl, ok := mapping[drop.NodeID]; ok {
			drop.NodeID = repl
		}
	}
}

// ApplyInMemory publishes staged graph operations to the in-memory
// topology. Called after the storage engine has durably committed the
// combined record+graph WAL transaction.
func (t *Txn) ApplyInMemory() error {
	return t.applyInMemory(0)
}

// ApplyInMemoryAtLSN publishes staged graph operations and records their
// exact durable transaction boundary for temporal graph visibility. This is
// used by combined record+graph commits after the storage WAL commit marker
// has reached stable storage.
func (t *Txn) ApplyInMemoryAtLSN(lsn uint64) error {
	if lsn == 0 {
		return fmt.Errorf("graph commit LSN must be non-zero")
	}
	return t.applyInMemory(lsn)
}

func (t *Txn) applyInMemory(lsn uint64) error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	t.closed = true
	if err := t.store.applyCommittedOps(t.adds, t.removes, t.nodeDrops); err != nil {
		return err
	}
	if lsn != 0 {
		t.store.recordEdgeCommitLSN(lsn, t.adds, t.removes, t.nodeDrops)
	}
	return nil
}

// AddEdge adds a directed edge to the graph within this transaction.
func (t *Txn) AddEdge(src, tgt uint64, weight float32, kind uint8) error {
	return t.AddEdgeWithPropertiesJSON(src, tgt, weight, kind, nil)
}

// AddEdgeWithProperties adds an edge with a Go property object. The object is
// normalized into the versioned JSON envelope before it enters the staged/WAL
// operation, so callers cannot mutate committed bytes through a retained map.
func (t *Txn) AddEdgeWithProperties(src, tgt uint64, weight float32, kind uint8, properties map[string]interface{}) error {
	encoded, err := EncodeEdgeProperties(properties)
	if err != nil {
		return err
	}
	return t.AddEdgeWithPropertiesJSON(src, tgt, weight, kind, encoded)
}

// AddEdgeWithPropertiesJSON is the internal/native byte-oriented mutation
// seam. Input may be a JSON object or an already normalized property envelope.
func (t *Txn) AddEdgeWithPropertiesJSON(src, tgt uint64, weight float32, kind uint8, properties []byte) error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	if len(properties) > 0 && properties[0] != EdgePropertyEncodingVersion {
		var err error
		properties, err = NormalizeEdgeProperties(properties)
		if err != nil {
			return err
		}
	}
	properties = append([]byte(nil), properties...)
	t.adds = append(t.adds, storage.GraphEdgeOp{Collection: t.collection, Src: src, Tgt: tgt, Weight: weight, Kind: kind, Properties: properties})
	if t.orderedOps != nil {
		t.orderedOps = appendOrderedAdds(t.orderedOps, t.adds[len(t.adds)-1:])
	}
	return nil
}

// RemoveEdge removes an edge from the graph within this transaction. For an
// undirected kind either endpoint order addresses the one canonical edge.
//
// Ordered log invariant: every call appends exactly one entry so savepoint
// positions remain stable. When the edge exists in staged adds, it is removed
// from the adds slice (cancelling the staged add) but a StagedGraphEdgeRemove
// is still appended to orderedOps. During replay, the fresh Txn's RemoveEdge
// will find the replayed AddEdge in its own staged adds and cancel it identically.
func (t *Txn) RemoveEdge(src, tgt uint64, kind uint8) error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	// If the edge was staged as an add in this same transaction, cancel it
	// by removing from adds. The overlay will then fall through to the base
	// (or remaining staged ops) for this edge.
	for i := range t.adds {
		if t.adds[i].Kind == kind && ((t.adds[i].Src == src && t.adds[i].Tgt == tgt) ||
			(t.store.isUndirectedKind(kind) && t.adds[i].Src == tgt && t.adds[i].Tgt == src)) {
			removeSrc, removeTgt := t.adds[i].Src, t.adds[i].Tgt
			t.materializeHistory()
			t.adds = append(t.adds[:i], t.adds[i+1:]...)
			t.orderedOps = append(t.orderedOps, StagedGraphOp{
				Kind: StagedGraphEdgeRemove, Collection: t.collection,
				Src: removeSrc, Tgt: removeTgt, EdgeKind: kind,
			})
			return nil
		}
	}

	// Edge is not in staged adds — must exist in the base graph.
	if _, err := t.store.edge(src, tgt, kind); err != nil {
		return err
	}
	removeSrc, removeTgt := src, tgt
	if t.store.isUndirectedKind(kind) {
		if !t.store.physicalEdge(src, tgt, kind) && t.store.physicalEdge(tgt, src, kind) {
			removeSrc, removeTgt = tgt, src
		}
	}
	t.materializeHistory()
	t.orderedOps = append(t.orderedOps, StagedGraphOp{
		Kind: StagedGraphEdgeRemove, Collection: t.collection,
		Src: removeSrc, Tgt: removeTgt, EdgeKind: kind,
	})
	t.removes = append(t.removes, storage.GraphEdgeOp{Collection: t.collection, Src: removeSrc, Tgt: removeTgt, Kind: kind})
	return nil
}

// DropNodeEdges removes all edges incident to a node.
func (t *Txn) DropNodeEdges(nodeID uint64) error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	t.materializeHistory()
	t.nodeDrops = append(t.nodeDrops, storage.GraphNodeDropOp{Collection: t.collection, NodeID: nodeID})
	t.orderedOps = append(t.orderedOps, StagedGraphOp{
		Kind: StagedGraphNodeDrop, Collection: t.collection, NodeID: nodeID,
	})
	return nil
}

// NeighborsOverlay returns the live neighbors plus this transaction's staged
// edge changes. It is the primitive used by epoch read-your-writes traversal;
// it never publishes or WAL-logs the staged operations.
//
// When epochLSN > 0, the base neighbor set is read from the LSN-filtered
// temporal view (NeighborsAtLSN) instead of the live graph. This provides
// snapshot isolation: concurrent commits from other sessions at higher LSNs
// are invisible within this transaction.
func (t *Txn) NeighborsOverlay(nodeID uint64) ([]Edge, error) {
	if t.isClosed() {
		return nil, fmt.Errorf("graph transaction is closed")
	}
	var base []Edge
	var err error
	if t.epochLSN > 0 {
		base, err = t.store.NeighborsAtLSN(nodeID, t.epochLSN)
	} else {
		base, err = t.store.Neighbors(nodeID)
	}
	if err != nil {
		return nil, err
	}
	for _, op := range t.removes {
		if op.Src != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Tgt != nodeID) {
			continue
		}
		target := op.Tgt
		if op.Src != nodeID {
			target = op.Src
		}
		for i := range base {
			if base[i].Target == target && base[i].GetKind() == op.Kind {
				base = append(base[:i], base[i+1:]...)
				break
			}
		}
	}
	for _, op := range t.adds {
		if op.Src != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Tgt != nodeID) {
			continue
		}
		target := op.Tgt
		if op.Src != nodeID {
			target = op.Src
		}
		base = append(base, Edge{Target: target, Weight: op.Weight, Stamp: uint32(op.Kind) << 24})
	}
	return base, nil
}

// NeighborsOverlayWithProperties is the property-aware epoch overlay used by
// MATCH traversal. Staged properties are copied into the returned views and
// are never backed by caller-owned memory.
func (t *Txn) NeighborsOverlayWithProperties(nodeID uint64) ([]EdgeView, error) {
	if t.isClosed() {
		return nil, fmt.Errorf("graph transaction is closed")
	}
	var base []EdgeView
	var err error
	if t.epochLSN > 0 {
		base, err = t.store.NeighborsAtLSNWithProperties(nodeID, t.epochLSN)
	} else {
		base, err = t.store.NeighborsWithProperties(nodeID)
	}
	if err != nil {
		return nil, err
	}
	for _, op := range t.removes {
		if op.Src != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Tgt != nodeID) {
			continue
		}
		target := op.Tgt
		if op.Src != nodeID {
			target = op.Src
		}
		for i := range base {
			if base[i].Edge.Target == target && base[i].Edge.GetKind() == op.Kind {
				base = append(base[:i], base[i+1:]...)
				break
			}
		}
	}
	for _, op := range t.adds {
		if op.Src != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Tgt != nodeID) {
			continue
		}
		target := op.Tgt
		if op.Src != nodeID {
			target = op.Src
		}
		e := Edge{Target: target, Weight: op.Weight, Stamp: uint32(op.Kind) << 24}
		base = append(base, EdgeView{Edge: e, Properties: append([]byte(nil), op.Properties...)})
	}
	return base, nil
}

// InboundNeighborsAtLSN returns inbound edges (v→nodeID) visible at snapshotLSN.
// Combines live inbound edges with temporal-only edges visible at the snapshot.
func (g *graphStore) InboundNeighborsAtLSN(nodeID uint64, snapshotLSN uint64) ([]Edge, error) {
	views, err := g.InboundNeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil {
		return nil, err
	}
	edges := make([]Edge, len(views))
	for i := range views {
		edges[i] = views[i].Edge
	}
	return edges, nil
}

func (g *graphStore) InboundNeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]EdgeView, error) {
	return g.orientedAtLSN(nodeID, snapshotLSN, true)
}

// InboundNeighborsOverlay is the inbound counterpart of NeighborsOverlay.
func (t *Txn) InboundNeighborsOverlay(nodeID uint64) ([]Edge, error) {
	if t.isClosed() {
		return nil, fmt.Errorf("graph transaction is closed")
	}
	var base []Edge
	var err error
	if t.epochLSN > 0 {
		base, err = t.store.InboundNeighborsAtLSN(nodeID, t.epochLSN)
	} else {
		base, err = t.store.InboundNeighbors(nodeID)
	}
	if err != nil {
		return nil, err
	}
	for _, op := range t.removes {
		if op.Tgt != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Src != nodeID) {
			continue
		}
		target := op.Src
		if op.Tgt != nodeID {
			target = op.Tgt
		}
		for i := range base {
			if base[i].Target == target && base[i].GetKind() == op.Kind {
				base = append(base[:i], base[i+1:]...)
				break
			}
		}
	}
	for _, op := range t.adds {
		if op.Tgt == nodeID || (t.store.isUndirectedKind(op.Kind) && op.Src == nodeID) {
			target := op.Src
			if op.Tgt != nodeID {
				target = op.Tgt
			}
			base = append(base, Edge{Target: target, Weight: op.Weight, Stamp: uint32(op.Kind) << 24})
		}
	}
	return base, nil
}

func (t *Txn) InboundNeighborsOverlayWithProperties(nodeID uint64) ([]EdgeView, error) {
	if t.isClosed() {
		return nil, fmt.Errorf("graph transaction is closed")
	}
	var base []EdgeView
	var err error
	if t.epochLSN > 0 {
		base, err = t.store.InboundNeighborsAtLSNWithProperties(nodeID, t.epochLSN)
	} else {
		base, err = t.store.InboundNeighborsWithProperties(nodeID)
	}
	if err != nil {
		return nil, err
	}
	for _, op := range t.removes {
		if op.Tgt != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Src != nodeID) {
			continue
		}
		target := op.Src
		if op.Tgt != nodeID {
			target = op.Tgt
		}
		for i := range base {
			if base[i].Edge.Target == target && base[i].Edge.GetKind() == op.Kind {
				base = append(base[:i], base[i+1:]...)
				break
			}
		}
	}
	for _, op := range t.adds {
		if op.Tgt != nodeID && (!t.store.isUndirectedKind(op.Kind) || op.Src != nodeID) {
			continue
		}
		target := op.Src
		if op.Tgt != nodeID {
			target = op.Tgt
		}
		e := Edge{Target: target, Weight: op.Weight, Stamp: uint32(op.Kind) << 24}
		base = append(base, EdgeView{Edge: e, Properties: append([]byte(nil), op.Properties...)})
	}
	return base, nil
}

// InboundNeighborsAtLSN is now on the Graph interface for epoch inbound queries.
// It delegates to the store-level implementation above.

// Graph provides edge storage and traversal operations
type Graph interface {
	BeginTxn() *Txn
	AddEdge(txn *Txn, src, tgt uint64, weight float32, kind uint8) error
	AddEdgeWithProperties(txn *Txn, src, tgt uint64, weight float32, kind uint8, properties map[string]interface{}) error
	RemoveEdge(txn *Txn, src, tgt uint64, kind uint8) error
	DropNodeEdges(txn *Txn, nodeID uint64) error
	SetEdgeKindDirection(kind uint8, undirected bool)
	IsEdgeKindUndirected(kind uint8) bool
	Neighbors(nodeID uint64) ([]Edge, error)
	NeighborsWithProperties(nodeID uint64) ([]EdgeView, error)
	NeighborsAtLSN(nodeID uint64, snapshotLSN uint64) ([]Edge, error)
	NeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]EdgeView, error)
	Degree(nodeID uint64) (int, error)
	InboundNeighbors(nodeID uint64) ([]Edge, error)
	InboundNeighborsWithProperties(nodeID uint64) ([]EdgeView, error)
	InboundDegree(nodeID uint64) (int, error)
	NeighborsAny(nodeID uint64, kindSet KindSet) ([]Edge, error)
	ForEachEdge(fn func(src, tgt uint64, edge Edge) bool)

	BFS(start uint64, maxDepth int, visit VisitAction, bitset *Bitset, frontier *FrontierBuf) error
	BFSPattern(start uint64, edges []EdgePlan, maxDepth int, visit VisitAction, bitset *Bitset, frontier *FrontierBuf) error
	GetBitset() (*Bitset, error)
	PutBitset(b *Bitset)
	GetFrontierBuf() (*FrontierBuf, error)
	PutFrontierBuf(f *FrontierBuf)
	Stats() GraphStats
	GraphCentrality(nodeID uint64) float64
	CentralityAtLSN(nodeID uint64, snapshotLSN uint64) float64
	RecordPageRankPublication(snapshotLSN uint64, duration time.Duration)

	// Vertex label registry (MVP: in-memory only, not persisted).
	RegisterVertexLabel(nodeID uint64, label string)
	GetLabelNodes(label string) []uint64

	Close() error
}

type graphStore struct {
	cfg             GraphConfig
	lifecycleMu     sync.RWMutex
	directionMu     sync.RWMutex
	undirectedKinds KindSet
	edgePool        *memory.ShardedFreeList
	pagePools       []*memory.ShardedFreeList // segmented
	pagePoolsMu     sync.RWMutex
	writeMu         sync.Mutex
	pageSegments    map[*EdgeTablePage]int
	pageOwners      map[*EdgeTablePage]*memory.ShardedFreeList
	propertyOwners  map[*EdgePropertyPage]*memory.ShardedFreeList
	ownersMu        sync.RWMutex
	labelMu         sync.RWMutex
	bitsetPool      *scratchPool
	frontierPool    *scratchPool
	pageReg         *PageRegistry
	propertyReg     *PropertyPageRegistry
	index           *EdgeTableIndex
	reverse         *ReverseIndex
	manifest        *DBManifest
	globalStamp     atomic.Uint32
	metrics         storeMetrics
	lastFlushedGen  uint32
	nextTxnID       atomic.Uint64
	walWriter       storage.GraphWALWriter

	// MVP node label registry: in-memory only, not persisted.
	// Used for label-scan seeding in graph queries.
	labelToNodes map[string][]uint64 // label → node IDs

	// Temporal edge index: tracks LSN-based visibility for edges.
	// Protected by temporalMu for concurrent access from WAL callbacks
	// and graph queries.
	temporalMu    sync.Mutex
	temporalEdges map[edgeTemporalKey]*edgeTemporalState
	temporalHeads temporalAdjacency
	temporalHubs  map[uint64]*temporalHub
	centrality    temporalCentrality
	degreeLayout  degreeShape

	// collectionName is the owning collection for WAL frame identity.
	collectionName string
}

// edgeTemporalKey uniquely identifies a directed edge for temporal tracking.
type edgeTemporalKey struct {
	Src  uint64
	Tgt  uint64
	Kind uint8
}

// edgeTemporalVersion is one visibility interval for an edge.
// The version is visible for snapshot LSNs S where BeginLSN <= S < EndLSN
// (EndLSN == 0 means still live). Versions in a chain are ordered by BeginLSN
// and never overlap.
type edgeTemporalVersion struct {
	BeginLSN   uint64
	EndLSN     uint64 // 0 = currently live
	Weight     float32
	Properties []byte
}

// edgeTemporalState holds the ordered version chain for one edge identity.
type edgeTemporalState struct {
	key              edgeTemporalKey
	nextSrc, nextTgt *edgeTemporalState
	Versions         []edgeTemporalVersion // ascending BeginLSN, non-overlapping
}

func normalizeScratchPoolSizes(cfg GraphConfig) GraphConfig {
	defaults := DefaultGraphConfig()
	if cfg.BitsetPoolSize <= 0 {
		cfg.BitsetPoolSize = defaults.BitsetPoolSize
	}
	if cfg.FrontierPoolSize <= 0 {
		cfg.FrontierPoolSize = defaults.FrontierPoolSize
	}
	return cfg
}

// NewGraph initializes the Graph store with off-heap allocators.
func NewGraph(cfg GraphConfig) (Graph, error) {
	cfg = normalizeScratchPoolSizes(cfg)
	edgePool, err := memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  uint64(cfg.EdgeSlots * cfg.EdgeSlotSize),
		SlotSize:  uint64(cfg.EdgeSlotSize),
		SlabSize:  2 * 1024 * 1024,
		SlabCount: 32,
		Prealloc:  false,
	}, 64, cfg.EdgeShards)
	if err != nil {
		return nil, err
	}

	pagePool0, err := memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  uint64(cfg.PageSlots * 4096),
		SlotSize:  4096,
		SlabSize:  2 * 1024 * 1024,
		SlabCount: 32,
		Prealloc:  false,
	}, 64, cfg.PageShards)
	if err != nil {
		return nil, freeGraphPools(err, edgePool)
	}

	bitsetPool, err := newScratchPool(bitsetSlotSize, cfg.BitsetPoolSize, 64)
	if err != nil {
		return nil, freeGraphPools(err, edgePool, pagePool0)
	}

	frontierPool, err := newScratchPool(frontierSlotSize, cfg.FrontierPoolSize, 64)
	if err != nil {
		return nil, errors.Join(freeGraphPools(err, edgePool, pagePool0), bitsetPool.free())
	}

	revIdx, err := newReverseIndex(cfg)
	if err != nil {
		return nil, errors.Join(freeGraphPools(err, edgePool, pagePool0), bitsetPool.free(), frontierPool.free())
	}

	return &graphStore{
		cfg:            cfg,
		edgePool:       edgePool,
		pagePools:      []*memory.ShardedFreeList{pagePool0},
		pageSegments:   make(map[*EdgeTablePage]int),
		pageOwners:     make(map[*EdgeTablePage]*memory.ShardedFreeList),
		propertyOwners: make(map[*EdgePropertyPage]*memory.ShardedFreeList),
		bitsetPool:     bitsetPool,
		frontierPool:   frontierPool,
		pageReg:        NewPageRegistry(),
		propertyReg:    NewPropertyPageRegistry(),
		index:          NewEdgeTableIndex(1024),
		reverse:        revIdx,
		manifest:       NewDBManifest(),
		labelToNodes:   make(map[string][]uint64),
	}, nil
}

func freeGraphPools(cause error, pools ...*memory.ShardedFreeList) error {
	errs := []error{cause}
	for _, pool := range pools {
		if pool == nil {
			continue
		}
		if err := pool.Free(); err != nil {
			errs = append(errs, fmt.Errorf("free graph pool: %w", err))
		}
	}
	return errors.Join(errs...)
}

func tryLockPage(m *uint64) bool {
	for i := 0; i < 100; i++ {
		if atomic.CompareAndSwapUint64(m, 0, 1) {
			return true
		}
		runtime.Gosched()
	}
	return false
}

func retryOp(op func() error) error {
	backoff := 1 * time.Millisecond
	maxBackoff := 64 * time.Millisecond
	for i := 0; i < 100; i++ {
		err := op()
		if err == nil {
			return nil
		}
		if err == ErrConcurrentModification {
			jitter := time.Duration(rand.Intn(1<<min(i, 10))) * time.Microsecond
			time.Sleep(backoff + jitter)
			backoff *= 2
			if backoff > maxBackoff {
				backoff = maxBackoff
			}
			continue
		}
		return err
	}
	return ErrConcurrentModification
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func unlockPage(m *uint64) {
	atomic.StoreUint64(m, 0)
}

// allocatePageSlot is a segmented allocator for the forward page pools.
// For non-segmented pools (reverse index), it falls through to pool.Allocate().
func (g *graphStore) allocatePageSlot(pool *memory.ShardedFreeList, shard int) (*memory.ShardedFreeList, []byte, error) {
	// Only segment the forward page pool; reverse pool is standalone.
	g.pagePoolsMu.RLock()
	isForward := len(g.pagePools) > 0 && pool == g.pagePools[0]
	g.pagePoolsMu.RUnlock()
	if !isForward {
		slot, err := pool.Allocate()
		return pool, slot, err
	}

	// Pool growth and the slice append are serialized with readers. Readers
	// hold pagePoolsMu.RLock while entering every live pool, so a page cannot be
	// published from a newly-created segment outside their protection set.
	g.pagePoolsMu.Lock()
	defer g.pagePoolsMu.Unlock()
	for i := len(g.pagePools) - 1; i >= 0; i-- {
		slot, err := g.pagePools[i].Allocate()
		if err == nil {
			return g.pagePools[i], slot, nil
		}
		if err != memory.ErrFreelistExhausted {
			return nil, nil, err
		}
	}
	newPool, err := memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  uint64(g.cfg.PageSlots * 4096),
		SlotSize:  4096,
		SlabSize:  2 * 1024 * 1024,
		SlabCount: 1,
		Prealloc:  false,
	}, 64, g.cfg.PageShards)
	if err != nil {
		return nil, nil, err
	}
	g.pagePools = append(g.pagePools, newPool)
	slot, err := newPool.Allocate()
	if err != nil {
		_ = newPool.Free()
		g.pagePools = g.pagePools[:len(g.pagePools)-1]
		return nil, nil, err
	}
	return newPool, slot, nil
}

func (g *graphStore) appendEdgeToTable(nodeID uint64, edge Edge, properties []byte, index *EdgeTableIndex, pool *memory.ShardedFreeList) error {
	if index == g.reverse.locator {
		return g.appendReverse(nodeID, edge, properties)
	}
	return g.appendPagedEdge(nodeID, edge, properties, index, pool)
}

func (g *graphStore) appendPagedEdge(nodeID uint64, edge Edge, properties []byte, index *EdgeTableIndex, pool *memory.ShardedFreeList) error {
	shard := nodeID % uint64(g.cfg.PageShards)
	return g.withHyalineWrite(pool, int(shard), func() error {

		page := index.Lookup(nodeID)

		if page == nil {
			actualPool, slotBytes, err := g.allocatePageSlot(pool, int(shard))
			if err != nil {
				// Memory exhaustion handling: attempt GC and retry
				runtime.GC()
				actualPool, slotBytes, err = g.allocatePageSlot(pool, int(shard))
				if err != nil {
					return err
				}
			}
			g.metrics.pagesAllocated.Add(1)
			// The user data area starts at offset 64.
			page = (*EdgeTablePage)(unsafe.Pointer(&slotBytes[64]))

			page.Header.Count = 0
			page.Header.InlineCap = EdgePageInlineCapacity
			page.Header.Overflow = 0
			page.Header.PropertyRoot = 0
			page.Header.Generation = 0
			page.Header.Mutex = 0
			page.Header.HyalineSlot = uint16(shard)
			page.Header.LayoutTag = LayoutV3

			g.rememberPageOwner(page, actualPool)
			page.Header.PageSlot = g.pageReg.Register(page)
			page.TailSlot = page.Header.PageSlot
			page.PropertyTail = 0

			actualPage, loaded := index.InsertIfAbsent(nodeID, page)
			if loaded {
				// Another thread concurrently created the page.
				g.pageReg.Unregister(page.Header.PageSlot)
				g.forgetPageOwner(page)
				if err := actualPool.Deallocate(slotBytes); err != nil {
					return err
				}
				g.metrics.pagesAllocated.Add(^uint64(0))
				page = actualPage
			}
		}

		if !tryLockPage(&page.Header.Mutex) {
			return ErrConcurrentModification
		}

		totalCount := page.Header.Count
		if totalCount == math.MaxUint32 {
			unlockPage(&page.Header.Mutex)
			return fmt.Errorf("node %d exceeds the graph edge count limit", nodeID)
		}
		if len(properties) > 0 {
			ref, err := g.appendPropertyBytes(page, properties, pool, int(shard))
			if err != nil {
				unlockPage(&page.Header.Mutex)
				return err
			}
			edge.PropertyRef = ref
		}
		tail := page
		if totalCount > EdgePageCapacity {
			tail = g.pageReg.Get(page.TailSlot)
			if tail == nil {
				unlockPage(&page.Header.Mutex)
				return fmt.Errorf("missing graph tail page %d", page.TailSlot)
			}
		}
		pos := totalCount % EdgePageCapacity
		if pos == 0 && totalCount != 0 {
			actualPool, slot, err := g.allocatePageSlot(pool, int(shard))
			if err != nil {
				runtime.GC()
				actualPool, slot, err = g.allocatePageSlot(pool, int(shard))
				if err != nil {
					unlockPage(&page.Header.Mutex)
					return err
				}
			}
			next := (*EdgeTablePage)(unsafe.Pointer(&slot[64]))
			next.Header = EdgeTableHeader{InlineCap: EdgePageInlineCapacity, LayoutTag: LayoutV3}
			g.rememberPageOwner(next, actualPool)
			next.Header.PageSlot = g.pageReg.Register(next)
			tail.Header.Overflow = next.Header.PageSlot
			page.TailSlot = next.Header.PageSlot
			tail = next
			g.metrics.pagesAllocated.Add(1)
			g.metrics.overfullPages.Add(1)
		}
		if pos < EdgePageInlineCapacity {
			tail.Inline[pos] = edge
		} else {
			extra := unsafe.Slice((*Edge)(unsafe.Pointer(&tail.Padding[0])), EdgePageOverflowCapacity)
			extra[pos-EdgePageInlineCapacity] = edge
		}

		page.Header.Count++

		atomic.AddUint32(&page.Header.Generation, 1)
		unlockPage(&page.Header.Mutex)

		return nil
	})
}

func (g *graphStore) removeEdgeFromTable(nodeID uint64, targetToRemove uint64, kindToRemove uint8, index *EdgeTableIndex, pool *memory.ShardedFreeList) error {
	if index == g.reverse.locator {
		sh := g.reverse.shard(nodeID)
		sh.Lock()
		defer sh.Unlock()
		if e, ok := sh.edges[nodeID]; ok {
			if e.Target != targetToRemove || e.GetKind() != kindToRemove {
				return ErrEdgeNotFound
			}
			delete(sh.edges, nodeID)
			return nil
		}
	}
	return g.removePagedEdge(nodeID, targetToRemove, kindToRemove, index, pool)
}

func (g *graphStore) removePagedEdge(nodeID uint64, targetToRemove uint64, kindToRemove uint8, index *EdgeTableIndex, pool *memory.ShardedFreeList) error {
	shard := nodeID % uint64(g.cfg.PageShards)
	return g.withHyalineWrite(pool, int(shard), func() error {

		page := index.Lookup(nodeID)
		if page == nil {
			return ErrEdgeNotFound
		}

		// page already set

		if !tryLockPage(&page.Header.Mutex) {
			return ErrConcurrentModification
		}
		defer unlockPage(&page.Header.Mutex)

		totalCount := page.Header.Count
		if totalCount == 0 {
			return ErrEdgeNotFound
		}

		var targetEdgePtr *Edge
		var lastEdgePtr *Edge
		var prevToLastPage *EdgeTablePage
		var lastPage = page

		currPage := page
		remaining := totalCount

		for currPage != nil && remaining > 0 {
			pageCount := remaining
			if pageCount > EdgePageCapacity {
				pageCount = EdgePageCapacity
			}

			inlineLimit := pageCount
			if inlineLimit > 8 {
				inlineLimit = 8
			}
			for i := uint32(0); i < inlineLimit; i++ {
				edge := &currPage.Inline[i]
				if targetEdgePtr == nil && edge.Target == targetToRemove && edge.GetKind() == kindToRemove {
					targetEdgePtr = edge
				}
				if remaining == 1 {
					lastEdgePtr = edge
				}
				remaining--
			}

			if pageCount > EdgePageInlineCapacity {
				extraCount := pageCount - EdgePageInlineCapacity
				extra := unsafe.Slice((*Edge)(unsafe.Pointer(&currPage.Padding[0])), EdgePageOverflowCapacity)
				for i := uint32(0); i < extraCount; i++ {
					edge := &extra[i]
					if targetEdgePtr == nil && edge.Target == targetToRemove && edge.GetKind() == kindToRemove {
						targetEdgePtr = edge
					}
					if remaining == 1 {
						lastEdgePtr = edge
					}
					remaining--
				}
			}

			if remaining > 0 {
				if currPage.Header.Overflow != 0 {
					prevToLastPage = currPage
					currPage = g.pageReg.Get(currPage.Header.Overflow)
					lastPage = currPage
				} else {
					currPage = nil
				}
			} else {
				currPage = nil
			}
		}

		if targetEdgePtr == nil {
			return ErrEdgeNotFound
		}

		*targetEdgePtr = *lastEdgePtr

		page.Header.Count--
		atomic.AddUint32(&page.Header.Generation, 1)

		if totalCount > EdgePageCapacity && (totalCount-1)%EdgePageCapacity == 0 {
			if prevToLastPage != nil {
				prevToLastPage.Header.Overflow = 0
				page.TailSlot = prevToLastPage.Header.PageSlot
				slotBytes := unsafe.Slice((*byte)(unsafe.Add(unsafe.Pointer(lastPage), -64)), 4096)
				owner := g.forgetPageOwner(lastPage)
				g.pageReg.Unregister(lastPage.Header.PageSlot)
				if owner == nil {
					return fmt.Errorf("graph: missing owner for overflow page %d", lastPage.Header.PageSlot)
				}
				if err := owner.Retire(slotBytes); err != nil {
					return fmt.Errorf("retire overflow page %d: %w", lastPage.Header.PageSlot, err)
				}
			}
		}
		return nil
	})
}

func (g *graphStore) neighborsFromTable(nodeID uint64, index *EdgeTableIndex, pool *memory.ShardedFreeList, numShards int) ([]Edge, error) {
	if index == g.reverse.locator {
		if e, ok := g.reverse.single(nodeID); ok {
			return []Edge{e}, nil
		}
	}
	return g.neighborsFromTablePaged(nodeID, index, pool, numShards)
}

func (g *graphStore) neighborsFromTablePaged(nodeID uint64, index *EdgeTableIndex, pool *memory.ShardedFreeList, numShards int) ([]Edge, error) {
	shard := nodeID % uint64(numShards)

retry:
	guard, err := g.enterHyaline(pool, int(shard))
	if err != nil {
		return nil, err
	}

	page := index.Lookup(nodeID)
	if page == nil {
		return []Edge{}, guard.leave()
	}

	// page already set
	gen := atomic.LoadUint32(&page.Header.Generation)
	totalCount := page.Header.Count

	edges := make([]Edge, 0, totalCount)

	currPage := page
	remaining := totalCount

	for currPage != nil && remaining > 0 {
		pageCount := remaining
		if pageCount > EdgePageCapacity {
			pageCount = EdgePageCapacity
		}

		if pageCount <= EdgePageInlineCapacity {
			edges = append(edges, currPage.Inline[:pageCount]...)
			remaining -= pageCount
		} else {
			edges = append(edges, currPage.Inline[:EdgePageInlineCapacity]...)
			extra := unsafe.Slice((*Edge)(unsafe.Pointer(&currPage.Padding[0])), EdgePageOverflowCapacity)
			extraCount := pageCount - EdgePageInlineCapacity
			edges = append(edges, extra[:extraCount]...)
			remaining -= pageCount
		}

		if currPage.Header.Overflow != 0 {
			currPage = g.pageReg.Get(currPage.Header.Overflow)
			g.metrics.chainedPageReads.Add(1)
		} else {
			currPage = nil
		}
	}

	if atomic.LoadUint32(&page.Header.Generation) != gen {
		if err := guard.leave(); err != nil {
			return nil, err
		}
		goto retry
	}

	return edges, guard.leave()
}

func (g *graphStore) neighborsWithPropertiesFromTable(nodeID uint64, index *EdgeTableIndex, pool *memory.ShardedFreeList, numShards int) ([]EdgeView, error) {
	if index == g.reverse.locator {
		if e, ok := g.reverse.single(nodeID); ok {
			return []EdgeView{{Edge: e}}, nil
		}
	}
	return g.neighborsWithPropertiesFromTablePaged(nodeID, index, pool, numShards)
}

func (g *graphStore) neighborsWithPropertiesFromTablePaged(nodeID uint64, index *EdgeTableIndex, pool *memory.ShardedFreeList, numShards int) ([]EdgeView, error) {
	shard := nodeID % uint64(numShards)
	payload := func(edge Edge) ([]byte, error) {
		return g.propertyBytes(edge.PropertyRef)
	}

retry:
	guard, err := g.enterHyaline(pool, int(shard))
	if err != nil {
		return nil, err
	}
	page := index.Lookup(nodeID)
	if page == nil {
		return []EdgeView{}, guard.leave()
	}
	gen := atomic.LoadUint32(&page.Header.Generation)
	views := make([]EdgeView, 0, page.Header.Count)
	currPage := page
	remaining := page.Header.Count
	for currPage != nil && remaining > 0 {
		pageCount := remaining
		if pageCount > EdgePageCapacity {
			pageCount = EdgePageCapacity
		}
		inlineCount := pageCount
		if inlineCount > EdgePageInlineCapacity {
			inlineCount = EdgePageInlineCapacity
		}
		for i := 0; i < int(inlineCount); i++ {
			props, err := payload(currPage.Inline[i])
			if err != nil {
				return nil, errors.Join(err, guard.leave())
			}
			views = append(views, EdgeView{Edge: currPage.Inline[i], Properties: props})
		}
		if pageCount > EdgePageInlineCapacity {
			extra := unsafe.Slice((*Edge)(unsafe.Pointer(&currPage.Padding[0])), EdgePageOverflowCapacity)
			for i := 0; i < int(pageCount-EdgePageInlineCapacity); i++ {
				props, err := payload(extra[i])
				if err != nil {
					return nil, errors.Join(err, guard.leave())
				}
				views = append(views, EdgeView{Edge: extra[i], Properties: props})
			}
		}
		remaining -= pageCount
		if currPage.Header.Overflow == 0 {
			currPage = nil
		} else {
			currPage = g.pageReg.Get(currPage.Header.Overflow)
		}
	}
	if atomic.LoadUint32(&page.Header.Generation) != gen {
		if err := guard.leave(); err != nil {
			return nil, err
		}
		goto retry
	}
	return views, guard.leave()
}

// BeginTxn starts a new graph transaction.
func (g *graphStore) BeginTxn() *Txn {
	return g.BeginTxnFor(g.collectionName)
}

// BeginTxnFor starts a transaction bound to one collection without mutating
// the graph-wide collection name. This is required by database-wide graph
// namespaces, where concurrent collections share topology but WAL frames must
// retain their owning collection for record/recovery routing.
func (g *graphStore) BeginTxnFor(collection string) *Txn {
	return g.beginTxnFor(collection, new(TxnBuffer), false)
}

func (g *graphStore) beginTxnFor(collection string, b *TxnBuffer, buffered bool) *Txn {
	if g == nil {
		return nil
	}
	g.lifecycleMu.RLock()
	available := g.graphAvailableUnlocked()
	g.lifecycleMu.RUnlock()
	if !available {
		return nil
	}
	b.log.buffered = buffered
	b.primary = Txn{txnMutations: &b.log, ID: g.nextTxnID.Add(1), walWriter: g.walWriter, store: g, collection: collection}
	return &b.primary
}

// SetWALWriter wires the storage engine's WAL writer to the graph so
// Txn.Commit() durably records edge mutations.
func (g *graphStore) SetWALWriter(w storage.GraphWALWriter) {
	g.walWriter = w
}

// SetCollectionName stores the owning collection name. Called by
// Collection.SetGraph so that Txn.AddEdge/Txn.RemoveEdge propagate
// the collection identity into WAL frames for per-collection recovery.
func (g *graphStore) SetCollectionName(name string) {
	g.collectionName = name
}

// SetEdgeKindDirection installs collection-local direction metadata. The
// storage format keeps one canonical edge and the reverse index; this flag
// controls whether that reverse index is exposed as a logical outbound edge.
func (g *graphStore) SetEdgeKindDirection(kind uint8, undirected bool) {
	if g == nil || kind == 0 {
		return
	}
	g.directionMu.Lock()
	if undirected {
		g.undirectedKinds.Set(kind)
	} else {
		g.undirectedKinds.Clear(kind)
	}
	g.directionMu.Unlock()
}

func (g *graphStore) isUndirectedKind(kind uint8) bool {
	g.directionMu.RLock()
	value := g.undirectedKinds.Has(kind)
	g.directionMu.RUnlock()
	return value
}

func (g *graphStore) IsEdgeKindUndirected(kind uint8) bool {
	return g.isUndirectedKind(kind)
}

func (g *graphStore) hasUndirectedKinds() bool {
	g.directionMu.RLock()
	value := g.undirectedKinds != (KindSet{})
	g.directionMu.RUnlock()
	return value
}

// ── Temporal edge visibility ──────────────────────────────────────────

// Registry IDs normally increase sequentially. Grow by one page only for
// adjacent IDs; a sparse or very large ID must never size the page directory.
const temporalPageSize = 64

type temporalAdjacency struct {
	pages  []*[temporalPageSize]*edgeTemporalState
	sparse map[uint64]*edgeTemporalState
}

func (a *temporalAdjacency) head(id uint64) *edgeTemporalState {
	page := id / temporalPageSize
	if page < uint64(len(a.pages)) {
		return a.pages[page][id%temporalPageSize]
	}
	return a.sparse[id]
}
func (a *temporalAdjacency) push(id uint64, state *edgeTemporalState) *edgeTemporalState {
	page := id / temporalPageSize
	if page == uint64(len(a.pages)) {
		p := new([temporalPageSize]*edgeTemporalState)
		// Earlier out-of-order inserts may already point into this page.
		if len(a.sparse) > 0 {
			for i := range p {
				node := page*temporalPageSize + uint64(i)
				if head := a.sparse[node]; head != nil {
					p[i] = head
					delete(a.sparse, node)
				}
			}
		}
		a.pages = append(a.pages, p)
	}
	if page < uint64(len(a.pages)) {
		slot := &a.pages[page][id%temporalPageSize]
		prev := *slot
		*slot = state
		return prev
	}
	if a.sparse == nil {
		a.sparse = make(map[uint64]*edgeTemporalState)
	}
	prev := a.sparse[id]
	a.sparse[id] = state
	return prev
}

// Each historical key belongs to both endpoint lists, once for a self-loop.
// Keep closed edges linked for older snapshots. Direction is evaluated at
// read time because kind definitions may be restored separately from the WAL.
func (s *edgeTemporalState) nextAt(node uint64) *edgeTemporalState {
	if s.key.Src == node {
		return s.nextSrc
	}
	return s.nextTgt
}

// Caller holds temporalMu. Both commit and WAL replay use this insertion path.
func (g *graphStore) temporalStateLocked(key edgeTemporalKey) *edgeTemporalState {
	if state := g.temporalEdges[key]; state != nil {
		return state
	}
	state := &edgeTemporalState{key: key}
	state.nextSrc = g.temporalHeads.push(key.Src, state)
	if key.Src != key.Tgt {
		state.nextTgt = g.temporalHeads.push(key.Tgt, state)
	}
	g.temporalEdges[key] = state
	return state
}

// Only an actual change in visibility affects inbound degree. Replacing
// a live version closes its interval without changing the degree.
func (g *graphStore) transitionEdge(s *edgeTemporalState, lsn uint64, adding bool) {
	i := len(s.Versions) - 1
	live := i >= 0 && s.Versions[i].EndLSN == 0
	if live {
		s.Versions[i].EndLSN = lsn
	}
	if g.degreeLayout.n >= 0 {
		g.degreeLayout.observe(s.key.Tgt, lsn)
	}
	if live == adding {
		return
	}
	c := &g.centrality
	c.valid = false
	if t := c.timeline; t != nil {
		if lsn < t.last {
			// Replay can supply older commits for a different key. Rebuild from
			// ordered per-key intervals on the next historical lookup.
			c.timeline = nil
			return
		}
		delta := -1
		if adding {
			delta = 1
		}
		t.apply(degreeEvent{lsn, s.key.Tgt, delta})
	}
}

// recordEdgeCommitLSN stamps one committed graph transaction. The operation
// lists are deliberately transaction-local: a storage flush can coalesce
// independently submitted graph transactions, so a graph-wide pending queue
// cannot safely be associated with one commit LSN.
func (g *graphStore) recordEdgeCommitLSN(lsn uint64, adds, removes []storage.GraphEdgeOp, nodeDrops []storage.GraphNodeDropOp) {
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	if g.temporalEdges == nil {
		g.temporalEdges = make(map[edgeTemporalKey]*edgeTemporalState)
	}
	for _, remove := range removes {
		key := edgeTemporalKey{Src: remove.Src, Tgt: remove.Tgt, Kind: remove.Kind}
		if state, ok := g.temporalEdges[key]; ok {
			g.transitionEdge(state, lsn, false)
		}
	}
	for _, add := range adds {
		key := edgeTemporalKey{Src: add.Src, Tgt: add.Tgt, Kind: add.Kind}
		state := g.temporalStateLocked(key)
		// Close any currently live version at this LSN, then append a new one.
		g.transitionEdge(state, lsn, true)
		state.Versions = append(state.Versions, edgeTemporalVersion{
			BeginLSN: lsn, EndLSN: 0, Weight: add.Weight, Properties: append([]byte(nil), add.Properties...),
		})
	}
	for _, drop := range nodeDrops {
		nid := drop.NodeID
		for state := g.temporalHeads.head(nid); state != nil; state = state.nextAt(nid) {
			g.transitionEdge(state, lsn, false)
		}
	}
}

// RecordEdgeAddLSN is used during WAL replay to directly register an edge
// add at a known LSN without going through the pending queue.
func (g *graphStore) RecordEdgeAddLSN(src, tgt uint64, weight float32, kind uint8, properties []byte, lsn uint64) {
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	if g.temporalEdges == nil {
		g.temporalEdges = make(map[edgeTemporalKey]*edgeTemporalState)
	}
	key := edgeTemporalKey{Src: src, Tgt: tgt, Kind: kind}
	state := g.temporalStateLocked(key)
	// Close any live version, append new one.
	g.transitionEdge(state, lsn, true)
	state.Versions = append(state.Versions, edgeTemporalVersion{
		BeginLSN: lsn, EndLSN: 0, Weight: weight, Properties: append([]byte(nil), properties...),
	})
}

// RecordEdgeRemoveLSN is the replay counterpart of RecordEdgeAddLSN.
func (g *graphStore) RecordEdgeRemoveLSN(src, tgt uint64, kind uint8, lsn uint64) {
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	if g.temporalEdges == nil {
		g.temporalEdges = make(map[edgeTemporalKey]*edgeTemporalState)
	}
	key := edgeTemporalKey{Src: src, Tgt: tgt, Kind: kind}
	if state, ok := g.temporalEdges[key]; ok {
		g.transitionEdge(state, lsn, false)
	}
}

// NeighborsAtLSN returns edges from nodeID that are visible at snapshotLSN.
// It combines live edges with temporal-only edges (no longer live) that were
// visible at the snapshot. Pre-temporal edges (no temporal state) are always
// included. Temporal edges are filtered by version chain visibility.
func (g *graphStore) NeighborsAtLSN(nodeID uint64, snapshotLSN uint64) ([]Edge, error) {
	views, err := g.NeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil {
		return nil, err
	}
	edges := make([]Edge, len(views))
	for i := range views {
		edges[i] = views[i].Edge
	}
	return edges, nil
}

type orientedEdgeView struct {
	view EdgeView
	key  edgeTemporalKey
}

// liveOrientedNeighbors reads both physical indexes and attaches the
// canonical source/target identity needed by temporal visibility. The reverse
// index stores a view of every edge, but it is only a logical outbound view
// for an undirected kind.
func (g *graphStore) liveOrientedNeighbors(nodeID uint64, inbound bool) ([]orientedEdgeView, error) {
	var outbound, reverse []EdgeView
	var err error
	both := g.hasUndirectedKinds()
	if !inbound || both {
		outbound, err = g.neighborsWithPropertiesFromTable(nodeID, g.index, g.pagePools[0], g.cfg.PageShards)
		if err != nil {
			return nil, err
		}
	}
	if inbound || both {
		reverse, err = g.neighborsWithPropertiesFromTable(nodeID, g.reverse.locator, g.reverse.pool, g.cfg.PageShards)
		if err != nil {
			return nil, err
		}
	}
	result := make([]orientedEdgeView, 0, len(outbound)+len(reverse))
	if inbound {
		for _, view := range reverse {
			result = append(result, orientedEdgeView{
				view: view,
				key:  edgeTemporalKey{Src: view.Edge.Target, Tgt: nodeID, Kind: view.Edge.GetKind()},
			})
		}
		for _, view := range outbound {
			if view.Edge.Target != nodeID && g.isUndirectedKind(view.Edge.GetKind()) {
				result = append(result, orientedEdgeView{
					view: view,
					key:  edgeTemporalKey{Src: nodeID, Tgt: view.Edge.Target, Kind: view.Edge.GetKind()},
				})
			}
		}
		return result, nil
	}

	for _, view := range outbound {
		result = append(result, orientedEdgeView{
			view: view,
			key:  edgeTemporalKey{Src: nodeID, Tgt: view.Edge.Target, Kind: view.Edge.GetKind()},
		})
	}
	for _, view := range reverse {
		if view.Edge.Target != nodeID && g.isUndirectedKind(view.Edge.GetKind()) {
			result = append(result, orientedEdgeView{
				view: view,
				key:  edgeTemporalKey{Src: view.Edge.Target, Tgt: nodeID, Kind: view.Edge.GetKind()},
			})
		}
	}
	return result, nil
}

// A new edge key changes the list head. Version updates reuse the same
// states, so only the head and direction metadata determine membership.
type temporalHub struct {
	head    *edgeTemporalState
	kinds   KindSet
	out, in []*edgeTemporalState
}

func (g *graphStore) appendHistoricalNeighbors(result []EdgeView, seen map[edgeTemporalKey]bool, node, lsn uint64, inbound bool) []EdgeView {
	head := g.temporalHeads.head(node)
	if head == nil {
		return result
	}
	g.directionMu.RLock()
	kinds := g.undirectedKinds
	g.directionMu.RUnlock()
	hub := g.temporalHubs[node]
	if hub == nil || hub.head != head || hub.kinds != kinds {
		// Small lists need no additional persistent storage.
		n := 0
		for s := head; s != nil; s = s.nextAt(node) {
			n++
			if n > 64 {
				break
			}
		}
		if n <= 64 {
			for s := head; s != nil; s = s.nextAt(node) {
				k := s.key
				if (inbound && k.Tgt == node) || (!inbound && k.Src == node) || kinds.Has(k.Kind) {
					result = appendHistoricalEdge(result, seen, s, node, lsn)
				}
			}
			return result
		}
		hub = &temporalHub{head: head, kinds: kinds}
		for s := head; s != nil; s = s.nextAt(node) {
			k := s.key
			if k.Src == node || kinds.Has(k.Kind) {
				hub.out = append(hub.out, s)
			}
			if k.Tgt == node || kinds.Has(k.Kind) {
				hub.in = append(hub.in, s)
			}
		}
		if g.temporalHubs == nil {
			g.temporalHubs = make(map[uint64]*temporalHub)
		}
		g.temporalHubs[node] = hub
	}
	states := hub.out
	if inbound {
		states = hub.in
	}
	// Count visible rows before reserving space so sparse snapshots stay small.
	if len(states) > 64 {
		count := 0
		for _, s := range states {
			if !seen[s.key] {
				if _, ok := visibleEdgeVersion(s, lsn); ok {
					count++
				}
			}
		}
		if count == 0 {
			return result
		}
		result = slices.Grow(result, count)
	}
	for _, s := range states {
		result = appendHistoricalEdge(result, seen, s, node, lsn)
	}
	return result
}

func appendHistoricalEdge(result []EdgeView, seen map[edgeTemporalKey]bool, s *edgeTemporalState, node, lsn uint64) []EdgeView {
	if seen[s.key] {
		return result
	}
	v, ok := visibleEdgeVersion(s, lsn)
	if !ok {
		return result
	}
	target := s.key.Tgt
	if s.key.Src != node {
		target = s.key.Src
	}
	edge := Edge{Target: target, Weight: v.Weight}
	edge.SetKind(s.key.Kind)
	return append(result, EdgeView{Edge: edge, Properties: append([]byte(nil), v.Properties...)})
}

func visibleEdgeVersion(state *edgeTemporalState, snapshotLSN uint64) (edgeTemporalVersion, bool) {
	versions := state.Versions
	i := len(versions) - 1
	// Keep current reads constant time. An upper bound selects the final
	// write among multiple versions starting at the same LSN.
	if i >= 0 && versions[i].BeginLSN > snapshotLSN {
		i = sort.Search(i, func(j int) bool { return versions[j].BeginLSN > snapshotLSN }) - 1
	}
	if i < 0 || versions[i].EndLSN != 0 && snapshotLSN >= versions[i].EndLSN {
		return edgeTemporalVersion{}, false
	}
	return versions[i], true
}

func (g *graphStore) NeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]EdgeView, error) {
	return g.orientedAtLSN(nodeID, snapshotLSN, false)
}

func (g *graphStore) orientedAtLSN(nodeID, snapshotLSN uint64, inbound bool) ([]EdgeView, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return nil, ErrGraphClosed
	}
	liveEdges, err := g.liveOrientedNeighbors(nodeID, inbound)
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	if err != nil {
		return nil, err
	}

	// Build result set: start with live edges, remove those not visible
	// at snapshot, add temporal-only edges that were visible.
	var result []EdgeView
	var seen map[edgeTemporalKey]bool
	for _, oriented := range liveEdges {
		key, view := oriented.key, oriented.view
		if state := g.temporalEdges[key]; state != nil {
			version, visible := visibleEdgeVersion(state, snapshotLSN)
			if !visible {
				continue
			}
			view.Edge.Weight = version.Weight
			view.Properties = append([]byte(nil), version.Properties...)
		}
		if seen == nil {
			seen = make(map[edgeTemporalKey]bool, len(liveEdges))
			result = make([]EdgeView, 0, len(liveEdges))
		}
		result = append(result, view)
		seen[key] = true
	}
	return g.appendHistoricalNeighbors(result, seen, nodeID, snapshotLSN, inbound), nil
}

func (g *graphStore) retirePageChain(nodeID uint64, index *EdgeTableIndex, pool *memory.ShardedFreeList) error {
	if index == g.reverse.locator {
		sh := g.reverse.shard(nodeID)
		sh.Lock()
		defer sh.Unlock()
		delete(sh.edges, nodeID)
	}
	return g.retirePagedChain(nodeID, index, pool)
}

func (g *graphStore) retirePagedChain(nodeID uint64, index *EdgeTableIndex, pool *memory.ShardedFreeList) error {
	shard := int(nodeID % uint64(g.cfg.PageShards))
	return g.withHyalineWrite(pool, shard, func() error {
		page := index.Lookup(nodeID)
		if page == nil {
			return nil
		}

		index.Delete(nodeID)

		if !tryLockPage(&page.Header.Mutex) {
			// Cleanup must complete before the chain is detached. The Hyaline
			// interval protects readers; this lock serializes concurrent writers.
			for !tryLockPage(&page.Header.Mutex) {
				time.Sleep(time.Millisecond)
			}
		}
		defer unlockPage(&page.Header.Mutex)

		currPage := page
		for currPage != nil {
			nextSlot := currPage.Header.Overflow
			propertyRoot := currPage.Header.PropertyRoot
			nextPage := g.pageReg.Get(nextSlot)
			g.pageReg.Unregister(currPage.Header.PageSlot)
			owner := g.forgetPageOwner(currPage)
			if owner == nil {
				return fmt.Errorf("missing owner for page %d", currPage.Header.PageSlot)
			}
			slotBytes := unsafe.Slice((*byte)(unsafe.Add(unsafe.Pointer(currPage), -64)), 4096)
			if err := owner.Retire(slotBytes); err != nil {
				return fmt.Errorf("retire page %d: %w", currPage.Header.PageSlot, err)
			}
			if propertyRoot != 0 {
				if err := g.retirePropertyChain(propertyRoot); err != nil {
					return err
				}
			}

			currPage = nextPage
		}
		return nil
	})
}

func (g *graphStore) AddEdge(txn *Txn, src, tgt uint64, weight float32, kind uint8) error {
	if txn == nil {
		return ErrNoTransaction
	}
	stamp := g.globalStamp.Add(1)
	return g.AddEdgeWithStamp(txn, src, tgt, weight, kind, stamp)
}

func (g *graphStore) AddEdgeWithProperties(txn *Txn, src, tgt uint64, weight float32, kind uint8, properties map[string]interface{}) error {
	if txn == nil {
		return ErrNoTransaction
	}
	return txn.AddEdgeWithProperties(src, tgt, weight, kind, properties)
}

func (g *graphStore) AddEdgeWithStamp(txn *Txn, src, tgt uint64, weight float32, kind uint8, stamp uint32) error {
	return g.AddEdgeWithStampAndProperties(txn, src, tgt, weight, kind, stamp, nil)
}

func (g *graphStore) AddEdgeWithStampAndProperties(txn *Txn, src, tgt uint64, weight float32, kind uint8, stamp uint32, properties []byte) error {
	if g == nil {
		return ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	fEdge := Edge{Target: tgt, Weight: weight}
	fEdge.SetStamp(stamp)
	fEdge.SetKind(kind)
	err := retryOp(func() error {
		return g.appendEdgeToTable(src, fEdge, properties, g.index, g.pagePools[0])
	})
	if err != nil {
		return err
	}

	rEdge := Edge{Target: src, Weight: weight}
	rEdge.SetStamp(stamp)
	rEdge.SetKind(kind)
	err = retryOp(func() error {
		return g.appendEdgeToTable(tgt, rEdge, properties, g.reverse.locator, g.reverse.pool)
	})
	if err != nil {
		_ = retryOp(func() error {
			return g.removeEdgeFromTable(src, tgt, kind, g.index, g.pagePools[0])
		})
		return err
	}

	g.metrics.edgesAdded.Add(1)
	return nil
}

// addEdgeInternal performs the in-memory edge insertion without Txn validation
// or WAL recording. Used by ReplayEdgeAdd during recovery when the WAL frame
// is already committed.
func (g *graphStore) addEdgeInternal(txn *Txn, src, tgt uint64, weight float32, kind uint8, properties []byte) error {
	stamp := g.globalStamp.Add(1)
	return g.AddEdgeWithStampAndProperties(txn, src, tgt, weight, kind, stamp, properties)
}

// removeEdgeInternal performs the in-memory edge removal without Txn validation
// or WAL recording. Used by ReplayEdgeRemove during recovery.
func (g *graphStore) removeEdgeInternal(txn *Txn, src, tgt uint64, kind uint8) error {
	return g.RemoveEdge(txn, src, tgt, kind)
}

// dropNodeEdgesInternal performs the in-memory node drop without Txn validation
// or WAL recording. Used by ReplayNodeEdgeDrop during recovery.
func (g *graphStore) dropNodeEdgesInternal(txn *Txn, nodeID uint64) error {
	return g.DropNodeEdges(txn, nodeID)
}

// ReplayEdgeAdd replays a committed edge-add from the WAL during recovery.
func (g *graphStore) ReplayEdgeAdd(src, tgt uint64, weight float32, kind uint8, properties []byte, commitLSN uint64) error {
	if err := g.addEdgeInternal(nil, src, tgt, weight, kind, properties); err != nil {
		return err
	}
	g.RecordEdgeAddLSN(src, tgt, weight, kind, properties, commitLSN)
	return nil
}

// ReplayEdgeRemove replays a committed edge-remove from the WAL during recovery.
func (g *graphStore) ReplayEdgeRemove(src, tgt uint64, kind uint8, commitLSN uint64) error {
	if err := g.removeEdgeInternal(nil, src, tgt, kind); err != nil {
		return err
	}
	g.RecordEdgeRemoveLSN(src, tgt, kind, commitLSN)
	return nil
}

// ReplayNodeEdgeDrop replays a committed node-edge-drop from the WAL during recovery.
func (g *graphStore) ReplayNodeEdgeDrop(nodeID uint64, commitLSN uint64) error {
	if err := g.dropNodeEdgesInternal(nil, nodeID); err != nil {
		return err
	}
	g.recordEdgeCommitLSN(commitLSN, nil, nil, []storage.GraphNodeDropOp{{NodeID: nodeID}})
	return nil
}

func (g *graphStore) ReplayVertexLabel(nodeID uint64, label string, _ uint64) error {
	g.registerVertexLabel(nodeID, label)
	return nil
}

func (g *graphStore) applyCommittedOps(adds, removes []storage.GraphEdgeOp, nodeDrops []storage.GraphNodeDropOp) error {
	for _, remove := range removes {
		if err := g.removeEdgeInternal(nil, remove.Src, remove.Tgt, remove.Kind); err != nil {
			return err
		}
	}
	for _, add := range adds {
		if err := g.addEdgeInternal(nil, add.Src, add.Tgt, add.Weight, add.Kind, add.Properties); err != nil {
			return err
		}
	}
	for _, drop := range nodeDrops {
		if err := g.dropNodeEdgesInternal(nil, drop.NodeID); err != nil {
			return err
		}
	}
	if len(adds) > 0 || len(removes) > 0 || len(nodeDrops) > 0 {
		g.metrics.mutationGeneration.Add(1)
	}
	return nil
}

// RecordPageRankPublication records an atomically published derived PageRank
// vector. The computation itself is intentionally separate from graph writes;
// controllers can use Stats to decide when to run it.
func (g *graphStore) RecordPageRankPublication(snapshotLSN uint64, duration time.Duration) {
	g.metrics.lastPageRankGeneration.Store(g.metrics.mutationGeneration.Load())
	g.metrics.lastPageRankLSN.Store(snapshotLSN)
	g.metrics.pageRankDuration.Store(duration.Nanoseconds())
	g.metrics.pageRankAvailable.Store(true)
}

func (g *graphStore) GraphEdgeSnapshot(source, target uint64, kind uint8) (bool, float32, []byte, error) {
	views, err := g.NeighborsWithProperties(source)
	if err != nil {
		return false, 0, nil, err
	}
	for _, view := range views {
		if view.Edge.Target == target && view.Edge.GetKind() == kind {
			return true, view.Edge.Weight, view.Properties, nil
		}
	}
	return false, 0, nil, nil
}

func (g *graphStore) edge(src, tgt uint64, kind uint8) (Edge, error) {
	edges, err := g.Neighbors(src)
	if err != nil {
		return Edge{}, err
	}
	for _, edge := range edges {
		if edge.Target == tgt && edge.GetKind() == kind {
			return edge, nil
		}
	}
	return Edge{}, ErrEdgeNotFound
}

func (g *graphStore) physicalEdge(src, tgt uint64, kind uint8) bool {
	edges, err := g.neighborsFromTable(src, g.index, g.pagePools[0], g.cfg.PageShards)
	if err != nil {
		return false
	}
	for _, edge := range edges {
		if edge.Target == tgt && edge.GetKind() == kind {
			return true
		}
	}
	return false
}

func (g *graphStore) RemoveEdge(txn *Txn, src, tgt uint64, kind uint8) error {
	if g == nil {
		return ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	edges, _ := g.neighborsUnlocked(src)
	var weight float32
	var stamp uint32
	var properties []byte
	var found bool
	for _, e := range edges {
		if e.Target == tgt && e.GetKind() == kind {
			weight = e.Weight
			stamp = e.GetStamp()
			properties, _ = g.propertyBytes(e.PropertyRef)
			found = true
			break
		}
	}
	if !found {
		return ErrEdgeNotFound
	}

	err := retryOp(func() error {
		return g.removeEdgeFromTable(src, tgt, kind, g.index, g.pagePools[0])
	})
	if err != nil {
		return err
	}

	err = retryOp(func() error {
		return g.removeEdgeFromTable(tgt, src, kind, g.reverse.locator, g.reverse.pool)
	})
	if err != nil && err != ErrEdgeNotFound {
		// Rollback forward remove
		fEdge := Edge{Target: tgt, Weight: weight}
		fEdge.SetStamp(stamp)
		fEdge.SetKind(kind)
		_ = retryOp(func() error {
			return g.appendEdgeToTable(src, fEdge, properties, g.index, g.pagePools[0])
		})
		return err
	}

	g.metrics.edgesRemoved.Add(1)
	return nil
}

func (g *graphStore) DropNodeEdges(txn *Txn, nodeID uint64) error {
	if g == nil {
		return ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	var firstErr error
	inboundEdges, err := g.neighborsFromTable(nodeID, g.reverse.locator, g.reverse.pool, g.cfg.PageShards)
	if err != nil {
		return err
	}
	for _, edge := range inboundEdges {
		err := retryOp(func() error {
			return g.removeEdgeFromTable(edge.Target, nodeID, edge.GetKind(), g.index, g.pagePools[0])
		})
		if err != nil && err != ErrEdgeNotFound && firstErr == nil {
			firstErr = err
		}
	}

	outboundEdges, err := g.neighborsWithPropertiesUnlocked(nodeID)
	if err != nil {
		return err
	}
	for _, view := range outboundEdges {
		edge := view.Edge
		err := retryOp(func() error {
			return g.removeEdgeFromTable(edge.Target, nodeID, edge.GetKind(), g.reverse.locator, g.reverse.pool)
		})
		if err != nil && err != ErrEdgeNotFound && firstErr == nil {
			firstErr = err
		}
	}

	if err := g.retirePageChain(nodeID, g.index, g.pagePools[0]); err != nil && firstErr == nil {
		firstErr = err
	}
	if err := g.retirePageChain(nodeID, g.reverse.locator, g.reverse.pool); err != nil && firstErr == nil {
		firstErr = err
	}

	return firstErr
}

func (g *graphStore) Neighbors(nodeID uint64) ([]Edge, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	return g.neighborsUnlocked(nodeID)
}

func (g *graphStore) neighborsUnlocked(nodeID uint64) ([]Edge, error) {
	if !g.graphAvailableUnlocked() {
		return nil, ErrGraphClosed
	}
	outbound, err := g.neighborsFromTable(nodeID, g.index, g.pagePools[0], g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	if !g.hasUndirectedKinds() {
		return outbound, nil
	}
	reverse, err := g.neighborsFromTable(nodeID, g.reverse.locator, g.reverse.pool, g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	for _, edge := range reverse {
		if edge.Target != nodeID && g.isUndirectedKind(edge.GetKind()) {
			outbound = append(outbound, edge)
		}
	}
	return outbound, nil
}

func (g *graphStore) NeighborsWithProperties(nodeID uint64) ([]EdgeView, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	return g.neighborsWithPropertiesUnlocked(nodeID)
}

func (g *graphStore) neighborsWithPropertiesUnlocked(nodeID uint64) ([]EdgeView, error) {
	if !g.graphAvailableUnlocked() {
		return nil, ErrGraphClosed
	}
	outbound, err := g.neighborsWithPropertiesFromTable(nodeID, g.index, g.pagePools[0], g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	if !g.hasUndirectedKinds() {
		return outbound, nil
	}
	reverse, err := g.neighborsWithPropertiesFromTable(nodeID, g.reverse.locator, g.reverse.pool, g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	for _, view := range reverse {
		if view.Edge.Target != nodeID && g.isUndirectedKind(view.Edge.GetKind()) {
			outbound = append(outbound, view)
		}
	}
	return outbound, nil
}

func (g *graphStore) InboundNeighbors(nodeID uint64) ([]Edge, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return nil, ErrGraphClosed
	}
	inbound, err := g.neighborsFromTable(nodeID, g.reverse.locator, g.reverse.pool, g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	if !g.hasUndirectedKinds() {
		return inbound, nil
	}
	outbound, err := g.neighborsFromTable(nodeID, g.index, g.pagePools[0], g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	for _, edge := range outbound {
		if edge.Target != nodeID && g.isUndirectedKind(edge.GetKind()) {
			inbound = append(inbound, edge)
		}
	}
	return inbound, nil
}

func (g *graphStore) InboundNeighborsWithProperties(nodeID uint64) ([]EdgeView, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return nil, ErrGraphClosed
	}
	inbound, err := g.neighborsWithPropertiesFromTable(nodeID, g.reverse.locator, g.reverse.pool, g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	if !g.hasUndirectedKinds() {
		return inbound, nil
	}
	outbound, err := g.neighborsWithPropertiesFromTable(nodeID, g.index, g.pagePools[0], g.cfg.PageShards)
	if err != nil {
		return nil, err
	}
	for _, view := range outbound {
		if view.Edge.Target != nodeID && g.isUndirectedKind(view.Edge.GetKind()) {
			inbound = append(inbound, view)
		}
	}
	return inbound, nil
}

func (g *graphStore) Degree(nodeID uint64) (int, error) {
	edges, err := g.Neighbors(nodeID)
	return len(edges), err
}

func (g *graphStore) InboundDegree(nodeID uint64) (int, error) {
	edges, err := g.InboundNeighbors(nodeID)
	return len(edges), err
}

// GraphCentrality returns normalized inbound degree centrality for nodeID.
// Computed as inbound_degree(node) / max_inbound_degree in the graph.
// Returns 0.0 for zero-degree nodes and empty graphs.
func (g *graphStore) GraphCentrality(nodeID uint64) float64 {
	deg, err := g.InboundDegree(nodeID)
	if err != nil || deg == 0 {
		return 0.0
	}
	stats := g.Stats()
	if stats.EdgesAdded == 0 {
		return 0.0
	}
	// Use total edges as normalization factor (approximation of max degree).
	maxDeg := 0
	g.ForEachEdge(func(src, tgt uint64, e Edge) bool {
		if d, _ := g.InboundDegree(tgt); d > maxDeg {
			maxDeg = d
		}
		return true
	})
	if maxDeg == 0 {
		return 0.0
	}
	return float64(deg) / float64(maxDeg)
}

// Cache one snapshot until a different LSN justifies building the timeline.
type temporalCentrality struct {
	timeline *degreeTimeline
	single   bool
	counts   [8]int
	valid    bool
	lsn      uint64
	inbound  map[uint64]int
	maximum  int
}

// CentralityAtLSN divides visible stored edges targeting nodeID by the
// largest such count. Parallel kinds count separately, as in the full scan.
func (g *graphStore) CentralityAtLSN(nodeID uint64, snapshotLSN uint64) float64 {
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	c := &g.centrality
	if c.single && c.lsn != snapshotLSN {
		c.timeline = g.buildDegreeTimeline()
		c.inbound = nil
		c.single = false
		c.valid = false
	}
	if t := c.timeline; t != nil {
		if t.dense != nil && snapshotLSN < t.denseEnd {
			return t.dense.score(nodeID, snapshotLSN)
		}
		if !c.valid || c.lsn != snapshotLSN {
			c.maximum = t.maximum.at(snapshotLSN)
			c.lsn = snapshotLSN
			c.valid = true
		}
		if c.maximum == 0 {
			return 0
		}
		return float64(t.targets[nodeID].at(snapshotLSN)) / float64(c.maximum)
	}
	// The layout tracks every distinct target until its fixed array fills.
	// IDs are append-only. A new key invalidates the counts before reuse.
	c.single = true
	if p := &g.degreeLayout; p.n >= 0 {
		ids := p.ids[:p.n]
		if !c.valid {
			c.maximum = 0
			for i, id := range ids {
				count := 0
				for s := g.temporalHeads.head(id); s != nil; s = s.nextAt(id) {
					if s.key.Tgt == id {
						if _, ok := visibleEdgeVersion(s, snapshotLSN); ok {
							count++
						}
					}
				}
				c.counts[i] = count
				c.maximum = max(c.maximum, count)
			}
			c.lsn, c.valid = snapshotLSN, true
		}
		if i := slices.Index(ids, nodeID); i >= 0 && c.maximum != 0 {
			return float64(c.counts[i]) / float64(c.maximum)
		}
		return 0
	}
	if !c.valid {
		if c.inbound == nil {
			c.inbound = make(map[uint64]int)
		} else {
			clear(c.inbound)
		}
		c.maximum = 0
		for key, s := range g.temporalEdges {
			if _, ok := visibleEdgeVersion(s, snapshotLSN); ok {
				n := c.inbound[key.Tgt] + 1
				c.inbound[key.Tgt] = n
				c.maximum = max(c.maximum, n)
			}
		}
		c.lsn, c.valid = snapshotLSN, true
	}
	if c.maximum == 0 {
		return 0
	}
	return float64(c.inbound[nodeID]) / float64(c.maximum)
}

func (g *graphStore) ForEachEdge(fn func(src, tgt uint64, edge Edge) bool) {
	if g == nil || fn == nil {
		return
	}
	g.lifecycleMu.RLock()
	if !g.graphAvailableUnlocked() {
		g.lifecycleMu.RUnlock()
		return
	}
	type edgeRecord struct {
		src, tgt uint64
		edge     Edge
	}
	records := make([]edgeRecord, 0)
	g.index.Iterate(func(nodeID uint64) {
		edges, err := g.neighborsUnlocked(nodeID)
		if err != nil {
			return
		}
		for _, e := range edges {
			records = append(records, edgeRecord{src: nodeID, tgt: e.Target, edge: e})
		}
	})
	g.lifecycleMu.RUnlock()
	for _, record := range records {
		if !fn(record.src, record.tgt, record.edge) {
			return
		}
	}
}

// GraphAvailable reports whether the graph still owns live traversal
// resources. It is intentionally an optional lifecycle seam so callers that
// replace a graph can distinguish an empty graph from one already closed.
func (g *graphStore) GraphAvailable() bool {
	if g == nil {
		return false
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	return g.graphAvailableUnlocked()
}

func (g *graphStore) graphAvailableUnlocked() bool {
	if g == nil {
		return false
	}
	g.pagePoolsMu.RLock()
	defer g.pagePoolsMu.RUnlock()
	return g.index != nil && g.reverse != nil && g.reverse.locator != nil && len(g.pagePools) > 0 && g.pagePools[0] != nil
}

func (g *graphStore) NeighborsAny(nodeID uint64, kindSet KindSet) ([]Edge, error) {
	edges, err := g.Neighbors(nodeID)
	if err != nil {
		return nil, err
	}

	filtered := make([]Edge, 0, len(edges))
	for _, e := range edges {
		if kindSet.Has(e.GetKind()) {
			filtered = append(filtered, e)
		}
	}
	return filtered, nil
}

func (g *graphStore) Stats() GraphStats {
	if g == nil {
		return GraphStats{}
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	stats := g.metrics.get()
	if !g.graphAvailableUnlocked() {
		return stats
	}
	g.pagePoolsMu.RLock()
	var pageAllocated uint64
	for _, pool := range g.pagePools {
		if pool != nil {
			pageAllocated += pool.Stats().Allocated
		}
	}
	g.pagePoolsMu.RUnlock()
	stats.OffHeapMemory = g.edgePool.Stats().Allocated +
		pageAllocated +
		g.bitsetPool.allocatedBytes() +
		g.frontierPool.allocatedBytes()
	stats.BitsetPoolSegments = g.bitsetPool.segmentCount()
	stats.FrontierPoolSegments = g.frontierPool.segmentCount()
	return stats
}

func (g *graphStore) GetBitset() (*Bitset, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() || g.bitsetPool == nil {
		return nil, ErrGraphClosed
	}
	seg, slot, grew, err := g.bitsetPool.allocate()
	if grew {
		g.metrics.bitsetPoolGrows.Add(1)
	}
	if err == nil && slot != nil {
		return newBitset(slot, seg), nil
	}
	if errors.Is(err, ErrGraphClosed) {
		return nil, ErrGraphClosed
	}
	g.metrics.bitsetFallbacks.Add(1)
	return newHeapBitset(), nil
}

func (g *graphStore) PutBitset(b *Bitset) {
	if b == nil {
		return
	}
	if b.slot == nil || b.pool == nil {
		b.slot = nil
		b.pool = nil
		return
	}
	if g == nil {
		b.slot = nil
		b.pool = nil
		return
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() || g.bitsetPool == nil {
		b.slot = nil
		b.pool = nil
		return
	}
	// These buffers are caller-owned scratch space. No shared reader can retain
	// a pointer after the BFS call returns, so ordinary Deallocate is the
	// correct lifecycle and avoids putting short-lived buffers through Hyaline.
	_ = b.pool.Deallocate(b.slot)
	b.slot = nil
	b.pool = nil
}

func (g *graphStore) GetFrontierBuf() (*FrontierBuf, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() || g.frontierPool == nil {
		return nil, ErrGraphClosed
	}
	seg, slot, grew, err := g.frontierPool.allocate()
	if grew {
		g.metrics.frontierPoolGrows.Add(1)
	}
	if err == nil && slot != nil {
		return newFrontierBuf(slot, seg), nil
	}
	if errors.Is(err, ErrGraphClosed) {
		return nil, ErrGraphClosed
	}
	g.metrics.frontierFallbacks.Add(1)
	return newHeapFrontierBuf(), nil
}

func (g *graphStore) PutFrontierBuf(f *FrontierBuf) {
	if f == nil {
		return
	}
	if f.slot == nil || f.pool == nil {
		f.slot = nil
		f.pool = nil
		return
	}
	if g == nil {
		f.slot = nil
		f.pool = nil
		return
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() || g.frontierPool == nil {
		f.slot = nil
		f.pool = nil
		return
	}
	_ = f.pool.Deallocate(f.slot)
	f.slot = nil
	f.pool = nil
}

func (g *graphStore) Close() error {
	if g == nil {
		return nil
	}
	g.lifecycleMu.Lock()
	defer g.lifecycleMu.Unlock()
	// Stop new graph writers, then wait for every reader's Hyaline interval
	// before unmapping the indexes or freeing any page pool. Readers hold
	// pagePoolsMu.RLock for their complete raw-pointer traversal, including
	// reverse-index reads, so this lock establishes the teardown barrier.
	g.writeMu.Lock()
	defer g.writeMu.Unlock()
	g.pagePoolsMu.Lock()
	defer g.pagePoolsMu.Unlock()

	var closeErrs []error
	if g.index != nil {
		if err := g.index.Close(); err != nil {
			closeErrs = append(closeErrs, fmt.Errorf("close graph index: %w", err))
		}
		g.index = nil
	}
	if g.edgePool != nil {
		if err := g.edgePool.Free(); err != nil {
			closeErrs = append(closeErrs, fmt.Errorf("free edge pool: %w", err))
		}
		g.edgePool = nil
	}
	pagePools := g.pagePools
	g.pagePools = nil
	for _, p := range pagePools {
		if err := p.Free(); err != nil {
			closeErrs = append(closeErrs, fmt.Errorf("free page pool: %w", err))
		}
	}
	if g.bitsetPool != nil {
		if err := g.bitsetPool.free(); err != nil {
			closeErrs = append(closeErrs, fmt.Errorf("free bitset pool: %w", err))
		}
		g.bitsetPool = nil
	}
	if g.frontierPool != nil {
		if err := g.frontierPool.free(); err != nil {
			closeErrs = append(closeErrs, fmt.Errorf("free frontier pool: %w", err))
		}
		g.frontierPool = nil
	}
	if g.reverse != nil {
		if err := g.reverse.Close(); err != nil {
			closeErrs = append(closeErrs, fmt.Errorf("close reverse index: %w", err))
		}
		g.reverse = nil
	}
	return errors.Join(closeErrs...)
}

func (g *graphStore) rebuildReverseIndex() {
	g.index.Iterate(func(nodeID uint64) {
		views, _ := g.NeighborsWithProperties(nodeID)
		for _, view := range views {
			e := view.Edge
			rEdge := Edge{Target: nodeID, Weight: e.Weight}
			rEdge.SetStamp(e.GetStamp())
			rEdge.SetKind(e.GetKind())
			_ = g.appendEdgeToTable(e.Target, rEdge, view.Properties, g.reverse.locator, g.reverse.pool)
		}
	})
}

// RegisterVertexLabel assigns a label to a graph node. This mapping is
// in-memory only and is not persisted. It is an MVP feature for label-scan
// seeding in graph queries.
func (g *graphStore) RegisterVertexLabel(nodeID uint64, label string) {
	if g == nil {
		return
	}
	g.lifecycleMu.RLock()
	available := g.graphAvailableUnlocked()
	g.lifecycleMu.RUnlock()
	if !available {
		return
	}
	g.registerVertexLabel(nodeID, label)
	if writer, ok := g.walWriter.(storage.GraphLabelWALWriter); ok {
		_ = writer.AppendGraphLabel(context.Background(), nodeID, label, nil)
	}
}

func (g *graphStore) registerVertexLabel(nodeID uint64, label string) {
	g.labelMu.Lock()
	defer g.labelMu.Unlock()
	if g.labelToNodes == nil {
		g.labelToNodes = make(map[string][]uint64)
	}
	// Simple append — duplicates are possible if called twice for same node+label.
	// The caller is responsible for deduplication if needed.
	g.labelToNodes[label] = append(g.labelToNodes[label], nodeID)
}

// GetLabelNodes returns all node IDs registered under the given label.
// Returns nil if no nodes have the label.
func (g *graphStore) GetLabelNodes(label string) []uint64 {
	if g == nil {
		return nil
	}
	g.labelMu.RLock()
	nodes := append([]uint64(nil), g.labelToNodes[label]...)
	g.labelMu.RUnlock()
	return nodes
}

// ForEachVertexLabel exposes the in-memory label registry to the owning
// libravdb package for runtime graph replacement. It is intentionally an
// optional method rather than part of the public Graph interface.
func (g *graphStore) ForEachVertexLabel(fn func(nodeID uint64, label string) bool) {
	if g == nil || fn == nil {
		return
	}
	g.labelMu.RLock()
	labels := make([]struct {
		nodeID uint64
		label  string
	}, 0)
	for label, nodes := range g.labelToNodes {
		for _, nodeID := range nodes {
			labels = append(labels, struct {
				nodeID uint64
				label  string
			}{nodeID: nodeID, label: label})
		}
	}
	g.labelMu.RUnlock()
	for _, item := range labels {
		if !fn(item.nodeID, item.label) {
			return
		}
	}
}

// ReadOverlay composes the staged changes of transactions over one graph
// snapshot. A relationship changed through two owners has no defined write
// order, so fail instead of choosing one of them.
func (t *Txn) ReadOverlay(peers []*Txn) (*Txn, error) {
	if len(peers) == 0 {
		return t, nil
	}
	if len(peers) == 1 && t.sameLog(peers[0]) {
		return t, nil
	}
	out := &Txn{txnMutations: &txnMutations{}, store: t.store, epochLSN: t.epochLSN, collection: t.collection}
	owners := make(map[edgeTemporalKey]*Txn)
	if err := out.overlayTxn(t, owners); err != nil {
		return nil, err
	}
	for _, peer := range peers {
		if t.sameLog(peer) {
			continue
		}
		if err := out.overlayTxn(peer, owners); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (t *Txn) sameLog(peer *Txn) bool {
	return peer != nil && t.txnMutations != nil && t.txnMutations == peer.txnMutations && t.epochLSN == peer.epochLSN && !t.closed
}

func (out *Txn) overlayTxn(tx *Txn, owners map[edgeTemporalKey]*Txn) error {
	if tx.isClosed() || tx.store != out.store || tx.epochLSN != out.epochLSN {
		return fmt.Errorf("incompatible graph transaction overlay")
	}
	for _, ops := range [][]storage.GraphEdgeOp{tx.adds, tx.removes} {
		for _, op := range ops {
			if err := tx.claimEdge(owners, op); err != nil {
				return err
			}
		}
	}
	out.adds = append(out.adds, tx.adds...)
	out.removes = append(out.removes, tx.removes...)
	out.nodeDrops = append(out.nodeDrops, tx.nodeDrops...)
	return nil
}

func (t *Txn) claimEdge(owners map[edgeTemporalKey]*Txn, op storage.GraphEdgeOp) error {
	source, target := op.Src, op.Tgt
	if t.store.isUndirectedKind(op.Kind) && source > target {
		source, target = target, source
	}
	key := edgeTemporalKey{Src: source, Tgt: target, Kind: op.Kind}
	if previous := owners[key]; previous != nil && previous != t {
		return fmt.Errorf("unsupported overlapping relationship changes across graph owners")
	}
	owners[key] = t
	return nil
}

// AppendPreparedEdges takes ownership of normalized property buffers. Check
// everything before extending the log, so a rejected batch stages no prefix.
func (t *Txn) AppendPreparedEdges(rows []storage.GraphEdgeOp) error {
	if t.isClosed() {
		return fmt.Errorf("graph transaction is closed")
	}
	for _, r := range rows {
		if len(r.Properties) > 0 && r.Properties[0] != EdgePropertyEncodingVersion {
			return fmt.Errorf("invalid edge property envelope")
		}
	}
	t.adds = append(t.adds, rows...)
	if t.orderedOps != nil {
		t.orderedOps = appendOrderedAdds(t.orderedOps, rows)
	}
	return nil
}
