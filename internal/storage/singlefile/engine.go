package singlefile

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"log"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/filter"
	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/storage/fsdurability"
	"github.com/xDarkicex/libravdb/internal/util"
	"github.com/xDarkicex/memory"
)

const (
	pageSize      = 4096
	formatVersion = uint16(2) // On-disk file layout (header page, metapage, chunk framing)
	// The layout is unchanged. Earlier engines accept higher numeric
	// versions, so only a distinct signature fences the edge-block codec.
	fileMagic              = "LIBRASOA"
	feedFileMagic          = "LIBRAFDB"
	legacyFileMagic        = "LIBRAVDB"
	fileCreator            = "libravdb/2.0.0 xDarkicex" // 24 bytes — embedded in file header
	headerMagic     uint32 = 0x4C564442
	metaMagic       uint32 = 0x4C56444D
	metaMagicV2     uint32 = 0x4C56444E // V2 metapage includes index persistence fields
	metaMagicV3     uint32 = 0x4C56444F // V3 metapage includes community registry fields
	chunkMagic      uint32 = 0x4C564443

	chunkTypeSnapshot  = uint16(1)
	chunkTypeWAL       = uint16(2)
	chunkTypeIndex     = uint16(3)
	chunkTypeCommunity = uint16(4)
	indexBlockMagic    = uint32(0x4C564449) // "LVDI"
	indexBlockVersion  = uint16(1)

	recordTypeTxBegin          = uint16(1)
	recordTypeTxCommit         = uint16(2)
	recordTypeTxAbort          = uint16(3)
	recordTypeCollectionCreate = uint16(10)
	recordTypeCollectionDelete = uint16(11)
	recordTypeCollectionStats  = uint16(12)
	recordTypeCollectionConfig = uint16(13)
	recordTypeRecordPut        = uint16(20)
	recordTypeRecordDelete     = uint16(21)
	recordTypeGraphEdgeAdd     = uint16(22)
	recordTypeGraphEdgeRemove  = uint16(23)
	recordTypeGraphNodeDrop    = uint16(24)
	recordTypeCommitTimestamp  = uint16(25) // commit LSN → UTC timestamp mapping
	recordTypeGraphVertexLabel = uint16(26)
	recordTypeEdgeKindCreate   = uint16(27)
	recordTypeOrdinalReserve   = uint16(28)
	recordTypeGraphIDReserve   = uint16(29)
	recordTypeSQLCatalog       = uint16(30)
)

// ReserveGraphNodeIDs reserves n sequential graph node IDs atomically.
func (e *Engine) ReserveGraphNodeIDs(ctx context.Context, n int) (uint64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if n <= 0 {
		return 0, nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed.Load() {
		return 0, fmt.Errorf("database is closed")
	}
	if err := e.writesAvailable(); err != nil {
		return 0, err
	}
	if err := e.beginRowCommit(); err != nil {
		return 0, err
	}
	defer e.endCommit()
	first := e.state.NextGraphNodeID
	if uint64(n) > math.MaxUint64-first {
		return 0, fmt.Errorf("GraphNodeID overflow")
	}
	next := first + uint64(n)
	payload := make([]byte, 8)
	binary.LittleEndian.PutUint64(payload, next)
	txID := e.nextTxID()
	begin, op, commit := e.nextLSN(), e.nextLSN(), e.nextLSN()
	frames := []walRecord{
		newFrame(recordTypeTxBegin, begin, txID, 0, emptyPayload()),
		newFrame(recordTypeGraphIDReserve, op, txID, begin, encodedPayload{bytes: payload}),
		e.makeTxCommitFrame(commit, txID, op),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return 0, err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return 0, err
	}
	e.state.NextGraphNodeID = next
	e.nextGraphNodeID.Store(next)
	e.recordPendingCommitLocked()
	e.markDirtyLocked(written, 1)
	return first, nil
}

// testCommitFailpoint is a test-only hook injected by epoch atomicity tests.
// When non-nil, CommitTx calls it after building all WAL frames but before
// appending the commit marker.
var testCommitFailpoint func() error

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

var (
	replaceDatabaseFile = fsdurability.ReplaceFile
	syncDatabaseParent  = fsdurability.SyncParent
)

const (
	// Checkpoints are recovery accelerators, not the durability boundary.
	// Keeping them less frequent reduces sync pressure while WAL fsync still
	// preserves crash safety for acknowledged writes.
	checkpointThresholdBytes = 256 << 20
	checkpointThresholdOps   = 65536
	// Batch WAL buffer settings: vector entries are buffered and flushed together
	// to reduce fsync overhead. A batch is flushed when the buffered entry count
	// reaches batchSize or after batchFlushInterval elapses.
	batchSize          = 256                   // flush when buffer reaches this many vector entries
	batchFlushInterval = 10 * time.Millisecond // flush periodically if buffer not full
	// WAL transactions are serialized under Engine.mu, so their contiguous write
	// image can reuse one mmap-backed arena without synchronization or GC scans.
	walWriteArenaSize = 64 << 20
)

// groupCommitWindow is the short delay used to coalesce flushNow requests
// into a single durable WAL commit. Tests may temporarily override this.
// Each atomic is padded to 64 bytes to prevent false sharing between the
// ingestion threads (Store/Add) and the flusher loop (Load) on the same
// cache line.
var (
	groupCommitWindow     atomic.Int64
	_                     [7]uint64 // pad to 64-byte cache line boundary
	groupCommitMaxWindow  atomic.Int64
	_                     [7]uint64
	groupCommitStepWindow atomic.Int64
)

func init() {
	groupCommitWindow.Store(int64(defaultCommitWindow))
	groupCommitMaxWindow.Store(int64(defaultMaxCommitWindow))
	groupCommitStepWindow.Store(int64(500 * time.Microsecond))
}

type fileHeader struct {
	Seal              baseSeal
	Magic             [8]byte
	FormatVersion     uint16
	PageSize          uint16
	FeatureFlags      uint32
	FileID            uint64
	CreatedUnixNano   uint64
	Creator           [24]byte // "libravdb/2.0.0 xDarkicex"
	LastCheckpointLSN uint64
	ActiveMetaPage    uint64
	WALStartPage      uint64
	WALHeadPage       uint64
	WALTailPage       uint64
	Checksum          uint32
}

type metaPage struct {
	PageNumber             uint64
	Magic                  uint32
	MetaEpoch              uint64
	RootCatalog            uint64
	RootFreelist           uint64
	LastAppliedLSN         uint64
	PageCount              uint64
	CollectionCount        uint64
	SnapshotOffset         uint64
	SnapshotLength         uint64
	IndexOffset            uint64 // byte offset of index chunk (0 = no index persisted)
	IndexLength            uint64 // payload length of index chunk
	IndexChecksum          uint32 // CRC32 of entire indexBlock payload
	CommunityOffset        uint64 // byte offset of community chunk
	CommunityLength        uint64 // payload length of community chunk
	CommunityIndexChecksum uint32 // snapshot of IndexChecksum when communities were built
	Checksum               uint32
}

type recoveryCandidate struct {
	meta  *metaPage
	state *persistedState
}

type chunkHeader struct {
	Magic      uint32
	Kind       uint16
	Version    uint16
	PayloadLen uint64
	Checksum   uint32
}

type walFrameHeader struct {
	Magic      uint32
	Version    uint16
	RecordType uint16
	LSN        uint64
	TxID       uint64
	PrevLSN    uint64
	PayloadLen uint32
	Checksum   uint32
}

type walRecord struct {
	PayloadEncoder *util.BinaryEncoder
	Payload        []byte
	Header         walFrameHeader
}

type persistedState struct {
	checkpointIdentity     *byte // unique to this loaded state, never serialized
	SQLCatalogLSN          uint64
	SQLCatalogData         []byte
	ChangeFeedVersion      uint32                          `json:"change_feed_version,omitempty"`
	ChangeStartLSN         uint64                          `json:"change_start_lsn,omitempty"`
	ChangeCommits          []changeCommit                  `json:"change_commits,omitempty"`
	ChangeRows             changeColumns                   `json:"change_rows,omitempty"`
	Collections            map[string]*persistedCollection `json:"collections"`
	NextCollectionID       uint64                          `json:"next_collection_id"`
	NextGraphNodeID        uint64                          `json:"next_graph_node_id"`
	TombstonedGraphNodeIDs []uint64                        `json:"tombstoned_graph_node_ids,omitempty"`
	CommitCatalog          []commitEntry                   `json:"commit_catalog,omitempty"`
	OldestRetainedLSN      uint64                          `json:"oldest_retained_lsn,omitempty"`
	EdgeKinds              map[string]uint8                `json:"edge_kinds,omitempty"`
	UndirectedEdgeKinds    map[string]bool                 `json:"undirected_edge_kinds,omitempty"`
}

// Keep write-side work bounded, even for large or nested documents.
func (c *persistedCollection) observeGraphRow(vector []float32, metadata map[string]any) {
	if c.complexGraphRows {
		return
	}
	if len(vector) > 11 || len(metadata) > 4 {
		c.complexGraphRows = true
		return
	}
	for _, value := range metadata {
		switch value.(type) {
		case int, int32, int64, uint32, uint64, float32, float64:
		default:
			c.complexGraphRows = true
			return
		}
	}
	c.complexGraphRows = 80+4*len(vector)+util.EstimateMetadataSize(metadata) > 128
}

func (e *Engine) NarrowNumericGraphRows(collection string, snapshot uint64) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	c := e.state.Collections[collection]
	return c != nil && !c.Deleted && !c.complexGraphRows && len(e.commitCatalog) > 0 && e.commitCatalog[len(e.commitCatalog)-1].LSN == snapshot
}

type persistedCollection struct {
	runs recordRuns
	// Pointer-bearing records live in bounded GC-visible blocks.
	recordTail       []recordValue
	changedOrdinals  map[uint32]string
	demand           *demandView
	missingGraphIDs  bool
	textIndexes      map[string]*bm25.Index
	secondaryChanges []secondaryChange
	secondaryBase    uint64
	secondary        *secondaryImage        // optional derived checkpoint data
	labels           labelCache             // engine lock, never persisted
	encodedHistory   map[string]historySpan // private background snapshot only
	// Monotone until reopen. Never serialized or used to decide visibility.
	complexGraphRows bool
	graphColumns     map[string]*graphColumn
	graphIDs         graphOrdinals
	Records          map[string]*recordValue `json:"records"`
	// HistoricalVersions stores retained record snapshots keyed by record ID.
	// Versions are appended in LSN order; the most recent version with
	// endLSN == 0 is the live one (mirrored in Records). Older versions are
	// retained for temporal queries and never mutated in place.
	HistoricalVersions map[string][]recordVersion `json:"historical_versions,omitempty"`
	historyFree        [4][]recordVersion
	// vectorSFLs is an append-only chain of bounded fixed-capacity allocators.
	// ShardedFreeList intentionally precomputes capacity-proportional metadata;
	// a single database-sized instance therefore should not be used as a
	// collection's speculative maximum. A full segment stays live for its
	// existing vector slots while later slots move to the next segment.
	vectorSFLs  []vectorSegment
	Config      storage.CollectionConfig `json:"config"`
	ordinalToID []string
	// Slots within a segment have the same width. Keep the base pointer
	// only, and rebuild the allocator's exact span when returning a slot.
	vectorSlots         []*byte
	vectorSlotSegments  []uint32
	ID                  uint64 `json:"id"`
	CreatedLSN          uint64 `json:"created_lsn"`
	UpdatedLSN          uint64 `json:"updated_lsn"`
	LiveCount           uint64 `json:"live_count"`
	NextOrdinal         uint32 `json:"next_ordinal"`
	reservedNextOrdinal atomic.Uint32
	Deleted             bool `json:"deleted"`
}

type recordValue struct {
	pages       *pageRegion
	pageOffset  uint32
	payloadSize uint32 // encoded vector and metadata size hint for the next snapshot
	pending     *snapshotPayload
	Metadata    map[string]interface{} `json:"metadata"`
	Vector      []float32              `json:"vector"`
	Version     uint64                 `json:"version"`
	CreatedLSN  uint64                 `json:"created_lsn"`
	UpdatedLSN  uint64                 `json:"updated_lsn"`
	Ordinal     uint32                 `json:"ordinal"`
	GraphNodeID uint64                 `json:"graph_node_id"`
	Deleted     bool                   `json:"deleted"`
	labelSlot   uint16                 // one-based index in the owning collection, zero for uncached metadata
}

// recordVersion is a retained historical snapshot of a record's vector and
// metadata at a specific LSN interval. The version is visible for snapshot
// LSNs S where beginLSN <= S < endLSN (endLSN == 0 means still live).
// Historical versions are append-only and never mutated in place.
type recordVersion struct {
	Metadata map[string]interface{} `json:"metadata"`
	Vector   []float32              `json:"vector"`
	BeginLSN uint64                 `json:"begin_lsn"`
	EndLSN   uint64                 `json:"end_lsn"` // 0 = live until overridden
	Ordinal  uint32                 `json:"ordinal"`
}

type collectionCreatePayload struct {
	Name   string                   `json:"name"`
	Config storage.CollectionConfig `json:"config"`
}

type collectionDeletePayload struct {
	Name string `json:"name"`
}

type recordPutPayload struct {
	Packed      storage.PackedMetadata `json:"-"`
	Metadata    map[string]interface{} `json:"metadata"`
	Collection  string                 `json:"collection"`
	ID          string                 `json:"id"`
	Vector      []float32              `json:"vector"`
	Ordinal     uint32                 `json:"ordinal"`
	GraphNodeID uint64                 `json:"graph_node_id"`
}

type recordDeletePayload struct {
	Collection string `json:"collection"`
	ID         string `json:"id"`
}

// IndexSnapshotProvider is implemented by the layer above the engine to
// provide index serialization during checkpoint and deserialization during
// recovery. The engine itself has no knowledge of index internals.
type IndexSnapshotProvider interface {
	// SerializeIndex returns serialized bytes for a collection's index, or
	// (nil, nil) if the collection has no index yet (e.g. empty collection).
	SerializeIndex(collectionName string) ([]byte, error)
	// DeserializeIndex restores a collection's index from serialized bytes.
	// Config provides the collection's dimension, index type, and other
	// parameters needed to reconstruct the index.
	DeserializeIndex(collectionName string, indexBytes []byte, config *storage.CollectionConfig) error
	// RebuildIndex rebuilds a collection's index from scratch using the
	// engine's current Records. Called when no valid index checkpoint exists
	// or when the checkpoint is corrupt. Config provides the collection's
	// dimension, index type, and other parameters needed to create the index.
	RebuildIndex(collectionName string, config *storage.CollectionConfig) error
	// IndexTypeVersion returns the index type code (0=flat,1=hnsw,2=ivfpq)
	// and format version for verification on load.
	IndexTypeVersion(collectionName string) (indexType uint8, indexVersion uint16)
	// SnapshotVectors copies node vectors from provider-backed collections
	// into local storage so that SerializeIndex can proceed without calling
	// back into the provider (which would deadlock if the engine lock is held).
	// Called before e.mu.Lock in Compact and checkpoint paths.
	SnapshotVectors(ctx context.Context) error
}

// CoordinatedIndexSnapshotProvider attaches a WAL frontier to
// each serialized derived index. Recovery only trusts an index whose frontier
// covers that collection's state at the selected snapshot; lagging images are
// rebuilt once at that boundary before later WAL deltas are applied.
type CoordinatedIndexSnapshotProvider interface {
	SerializeIndexAt(collectionName string, checkpointLSN uint64) (indexBytes []byte, appliedLSN uint64, err error)
}

// IndexRestorePolicy lets a provider reject direct restoration of an otherwise
// compatible persisted index. Rejected indexes are rebuilt from durable records.
type IndexRestorePolicy interface {
	CanRestoreIndex(collectionName string, indexType uint8, indexVersion uint16) bool
}

// IncrementalIndexRecoveryProvider applies committed WAL mutations to an index
// that already represents the selected snapshot. Recovery invokes these methods
// in transaction and LSN order. A delta failure invalidates the derived index
// for that collection; the caller falls back to rebuilding it from records.
type IncrementalIndexRecoveryProvider interface {
	CanApplyIndexDeltas(collectionName string, config *storage.CollectionConfig) bool
	ApplyIndexPut(collectionName string, entry *index.VectorEntry, replace bool, previousOrdinal uint32, config *storage.CollectionConfig) error
	ApplyIndexDelete(collectionName, id string, ordinal uint32, config *storage.CollectionConfig) error
	DiscardIndex(collectionName string)
}

// indexBlockEntry is a single collection's serialized index within the index chunk.
type indexBlockEntry struct {
	name            string
	payload         []byte
	payloadChecksum uint32
	appliedLSN      uint64
	indexVersion    uint16
	indexType       uint8
	hasAppliedLSN   bool
}

// Engine is the single-file storage engine.
type Engine struct {
	peers             *peerGroup
	seenGeneration    atomic.Uint64
	syncedFile        *os.File
	syncedEnd         int64
	seal              baseSeal
	pagedBaseEnd      int64 // survives temporal reads that materialize a paged handle
	demand            *demandView
	paged             atomic.Bool
	repeatScratch     atomic.Pointer[[]*recordValue]
	recoveryErr       atomic.Value
	ctx               context.Context
	closeImages       map[string]CloseImage
	indexProvider     IndexSnapshotProvider
	secondaryKeys     secondaryKeyProvider
	cancel            context.CancelFunc
	file              *os.File
	catalogData       []byte // persisted catalog binary, written to page 3 at checkpoint
	catalogCheckpoint sqlCatalogCheckpoint
	catalogDirty      bool // set when catalog data changes and needs persistence
	walWriteArena     *memory.Arena
	walRequests       *walRequestPool
	state             *persistedState
	collections       map[string]*Collection
	path              string
	batchBuffer       struct {
		mu                 sync.Mutex
		flushMu            sync.Mutex
		entries            []batchEntry
		spareEntries       []batchEntry
		flusher            chan struct{}
		flushNow           []walRequestHandle
		spareFlushNow      []walRequestHandle
		flushSignalPending int32
		pendingWaiters     int32
		soloFlushes        uint8 // protected by batchBuffer.mu
	}
	checkpointDone       chan struct{}
	historyImage         historyImage // exclusively owned by the checkpoint worker
	checkpointCapturedFn func()       // test hook after freezing a background image
	changeGeneration     uint64
	packedFrames         []walRecord
	packedPuts           []pendingPut
	packedSizes          []uint32
	packedIngest         bool
	bulkGeneration       uint64 // synced owned metadata batches only, under mu
	dirtyOps             int
	compactionErrors     uint64
	lastTxID             atomic.Uint64
	fileID               uint64
	dirtyBytes           uint64
	metaEpoch            uint64
	walTransactions      uint64
	walBytes             uint64
	batchFlushes         uint64
	batchedEntries       uint64
	checkpoints          uint64
	replayedTxs          uint64
	discardedTxs         uint64
	restoredIndexes      uint64
	rebuiltIndexes       uint64
	replayedIndexPuts    uint64
	replayedIndexDeletes uint64
	lastLSN              atomic.Uint64
	activeMetaPage       uint64
	// walReplayStart is normally page 3. Recovery sets it to the end of the
	// selected snapshot when it safely skips a stale legacy relocation prefix;
	// compaction uses the same boundary so it never reparses that prefix.
	walReplayStart int64
	// walAppliedOffset is the file offset just past the last write-ahead-log
	// chunk this instance has applied. Another process may have appended
	// since; the refresh scans from here.
	walAppliedOffset int64
	refreshPending   map[uint64][]walRecord
	// commitDepth counts nested commit sections, so an inner one does not
	// release the lock the outer one holds. All access is protected by e.mu.
	commitDepth     int
	fileChanged     bool
	nextGraphNodeID atomic.Uint64
	reverseDir      *reverseDirectory
	mu              sync.RWMutex
	// Keep the frequently modified reader count off the cache line read
	// by status and closed checks on every lookup.
	_      [64]byte
	status atomic.Int32
	closed atomic.Bool
	// writesDisabled is set when a post-WAL-write durability or cleanup
	// failure makes the transaction outcome ambiguous. Mutation paths reject
	// writes until close and reopen recovery. Never reset in-process: reserved
	// GraphNodeID capacity stays reserved.
	writesDisabled        atomic.Bool
	historyCheckpoints    bool
	walSync               bool
	groupCommitTarget     int32
	groupCommitMaxDelay   time.Duration
	reverseDirectoryLimit int
	walWriteFn            func([]byte) (int, error) // test hook; nil uses e.file.Write
	walSyncFn             func(*os.File) error      // test hook; nil uses (*os.File).Sync
	walArenaFreeFn        func(*memory.Arena) error // test hook; nil uses Arena.Free
	// checkpointWriteFn intercepts every raw file write issued by
	// checkpointLocked (snapshot chunk, metapage, header). Test hook;
	// nil uses the direct file methods.
	checkpointWriteFn func(offset int64, data []byte) (int, error)
	// checkpointSyncFn intercepts the fsync issued by checkpointLocked.
	// Test hook; nil uses e.file.Sync.
	checkpointSyncFn func(*os.File) error
	// batchQueueOwnedHook is a test-only synchronization seam invoked after
	// flushBatch detaches the current queue and before it acquires e.mu. The
	// replacement queue accepts concurrent admissions in this exact window.
	// Production engines leave it nil.
	batchQueueOwnedHook func()
	dirty               bool // completion channels for foreground flushes
	collectionsByID     map[uint64]string

	// Graph edge batch queue — coalesces multiple Txn.Commit() calls into
	// one WAL transaction, amortizing lock acquisition and fsync cost.

	pendingCommunityChunk    []byte
	pendingCommunityChecksum uint32

	// graphRecoveryTargets maps collection name → graph recovery target.
	// Wired before WAL replay so committed graph edge frames are routed
	// to the correct collection's in-memory graph.
	graphRecoveryTargets map[string]storage.GraphRecoveryTarget
	// deferredGraphFrames buffers graph edge WAL frames encountered during
	// replay when no target is registered for their collection. They are
	// applied when SetGraphRecoveryTarget is later called for that collection.
	graphImage          graphImage
	deferredGraphFrames []deferredGraphFrame

	// commitCatalog is the durable timestamp→LSN index, rebuilt from WAL
	// replay on every open. Entries are ordered by LSN. Populated during
	// replayWAL and appended to on every subsequent syncWALLocked.
	commitCatalog []commitEntry
	// oldestRetainedLSN is the earliest LSN whose commit timestamp is still
	// available. Future WAL compaction advances this boundary. Zero means
	// no entries have been evicted yet.
	oldestRetainedLSN uint64

	// Pending commit timestamp buffers set by makeTxCommitFrame and consumed
	// by recordPendingCommitLocked after WAL sync succeeds.
	pendingChanges   []stagedChangeCommit
	pendingCommitLSN uint64
	pendingCommitTS  int64

	// graphTemporalLSN is called after each graph edge WAL transaction is
	// synced, passing the commit LSN so the graph can stamp pending edges.
	graphTemporalLSN func(lsn uint64)
}

// SetGraphTemporalLSNCallback sets a callback invoked after each graph edge
// WAL sync with the commit LSN. Used for temporal edge visibility tracking.
func (e *Engine) SetGraphTemporalLSNCallback(fn func(lsn uint64)) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.graphTemporalLSN = fn
}

// CompactTemporalHistory prunes record/vector historical versions and graph
// edge temporal state up to (but not including) retainLSN. Versions with
// EndLSN <= retainLSN and entirely before the boundary are removed.
// The commit catalog is compacted to match.
func (e *Engine) CompactTemporalHistory(retainLSN uint64) (uint64, error) {
	if err := e.materialize(); err != nil {
		return 0, err
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	return e.pruneHistoryLocked(retainLSN), nil
}

func (e *Engine) pruneHistoryLocked(retainLSN uint64) uint64 {
	e.changeGeneration++
	prunedRecords := 0
	prunedEdges := 0

	// Prune record historical versions.
	for _, col := range e.state.Collections {
		if col == nil || col.Deleted || col.HistoricalVersions == nil {
			continue
		}
		for id, versions := range col.HistoricalVersions {
			// A background encoder may hold the old prefix. Never compact
			// or clear that backing array until the worker has joined.
			if e.checkpointDone != nil && len(versions) > 8 {
				if versions[0].EndLSN > retainLSN {
					continue
				}
				versions = slices.Clone(versions)
			}
			kept := versions[:0]
			for _, v := range versions {
				// Keep version if it may be visible at or after retainLSN.
				// Visible when: BeginLSN <= S < EndLSN. Keep if EndLSN == 0
				// or EndLSN > retainLSN.
				if v.EndLSN == 0 || v.EndLSN > retainLSN {
					kept = append(kept, v)
				}
			}
			clear(versions[len(kept):])
			if len(kept) == 0 {
				delete(col.HistoricalVersions, id)
				prunedRecords += len(versions)
			} else if len(kept) < len(versions) {
				col.HistoricalVersions[id] = kept
				prunedRecords += len(versions) - len(kept)
			}
		}
	}

	// Compact commit catalog: keep entries needed to resolve timestamps
	// at/after retainLSN.
	newCatalog := e.commitCatalog[:0]
	for _, entry := range e.commitCatalog {
		if entry.LSN >= retainLSN || len(newCatalog) == 0 {
			newCatalog = append(newCatalog, entry)
		}
	}
	e.commitCatalog = newCatalog

	// Advance the retention boundary.
	if retainLSN > e.oldestRetainedLSN {
		e.oldestRetainedLSN = retainLSN
	}

	_ = prunedRecords
	_ = prunedEdges
	return e.oldestRetainedLSN
}

// OldestRetained returns the earliest timestamp and LSN still available.
func (e *Engine) OldestRetained() (time.Time, uint64, error) {
	if err := e.materialize(); err != nil {
		return time.Time{}, 0, err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()
	if len(e.commitCatalog) == 0 {
		return time.Time{}, 0, ErrNoCommits
	}
	entry := e.commitCatalog[0]
	if e.oldestRetainedLSN > 0 && entry.LSN < e.oldestRetainedLSN {
		for _, c := range e.commitCatalog {
			if c.LSN >= e.oldestRetainedLSN {
				entry = c
				break
			}
		}
	}
	return time.Unix(0, entry.Timestamp).UTC(), entry.LSN, nil
}

// OldestRetainedLSN returns the boundary below which historical versions have been pruned.
func (e *Engine) OldestRetainedLSN() uint64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.oldestRetainedLSN
}

// RetainedHistoryStats returns the number and deterministic payload size of
// archived record versions still available to temporal reads. Live Records
// are intentionally excluded: this is history-retention telemetry, not a
// general database-size estimate. The byte count matches the historical
// version fields represented by the snapshot codec (temporal bounds,
// ordinal, vector, and metadata) and excludes WAL/index/process overhead.
func (e *Engine) RetainedHistoryStats() (uint64, uint64, error) {
	if err := e.materialize(); err != nil {
		return 0, 0, err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	var versions uint64
	var bytes uint64
	for _, collection := range e.state.Collections {
		if collection == nil || collection.HistoricalVersions == nil {
			continue
		}
		for _, history := range collection.HistoricalVersions {
			for _, version := range history {
				versions++
				// begin_lsn, end_lsn, ordinal, vector length, vector data,
				// and the encoded metadata map.
				bytes += 8 + 8 + 4 + 4 + uint64(len(version.Vector))*4 + uint64(util.EstimateMetadataSize(version.Metadata))
			}
		}
	}
	return versions, bytes, nil
}

// commitEntry is one entry in the durable commit catalog.
type commitEntry struct {
	LSN       uint64
	Timestamp int64 // UTC unix nano
}

type deferredGraphFrame struct {
	record    walRecord
	commitLSN uint64
}

// newNodeAssignment records a freshly allocated GraphNodeID together
// with its pre-admitted reverse-directory slot. The reservedPtr comes
// from reverseDirectory.reserve() and must be committed after sync
// succeeds; it is abandoned (leaked) on abort.
type newNodeAssignment struct {
	graphNodeID  uint64
	reservedPtr  unsafe.Pointer
	collectionID uint64
	ordinal      uint32
}

// batchEntry holds a buffered record pending WAL flush. It may also carry
// graph edge operations that share the same commit LSN as the records.
type batchEntry struct {
	collection string
	entry      *index.VectorEntry
	entries    []*index.VectorEntry
	firstLSN   uint64
	commitLSN  uint64
	walBytes   uint64
	encodedOne encodedPayload
	// encoded holds pre-encoded recordPut payloads, 1:1 with entries.
	encoded []encodedPayload
	// assignedNodeIDs holds GraphNodeIDs assigned during WAL framing,
	// indexed 1:1 with entries (by count()). Written back to caller's
	// VectorEntry only after sync succeeds.
	assignedNodeIDs []uint64
	// newNodeAssignments holds reverse-directory reservation state for
	// entries that received a fresh GraphNodeID. The reserved pointers are
	// committed (reverseDir.commitEntry) after sync succeeds.
	newNodeAssignments []newNodeAssignment
	// Graph operations that share this batch's commit LSN. Staged graph
	// mutations are published only after the WAL transaction syncs.
	graphWork      int // scheduling only; never used to index record entries
	graphAdds      []storage.GraphEdgeOp
	graphRemoves   []storage.GraphEdgeOp
	graphNodeDrops []storage.GraphNodeDropOp
	// graphCommitTarget is called after sync with the shared commit LSN to
	// publish staged graph mutations and temporal edge intervals.
	graphCommitTarget func(lsn uint64)
}

func (b *batchEntry) count() int {
	if b.entry != nil {
		return 1
	}
	return len(b.entries)
}

func (b *batchEntry) entryAt(i int) *index.VectorEntry {
	if b.entry != nil {
		return b.entry
	}
	return b.entries[i]
}

// startBatchFlusher is a hook for testing. It starts the background flusher goroutine.
// Defaults to launching the goroutine directly; can be overridden in tests.
var startBatchFlusher = func(e *Engine) {
	go e.batchFlusher()
}

// RecoveryStats exposes WAL and derived-index recovery outcomes.
type RecoveryStats struct {
	Paged                 bool // Current handle still uses the sparse checkpoint view.
	ReplayedTransactions  uint64
	DiscardedTransactions uint64
	RestoredIndexes       uint64
	RebuiltIndexes        uint64
	ReplayedIndexPuts     uint64
	ReplayedIndexDeletes  uint64
}

// Collection is a storage-backed collection view.
type Collection struct {
	engine *Engine
	name   string
	closed atomic.Bool
}

// Option is a functional option for New.
type Option func(*Engine) error

// WithReverseDirectoryLimit configures the memory boundary for the off-heap reverse directory.
func WithReverseDirectoryLimit(limit int) Option {
	return func(e *Engine) error {
		if limit <= 0 {
			return fmt.Errorf("reverse directory limit must be positive")
		}
		e.reverseDirectoryLimit = limit
		return nil
	}
}

// WithIndexSnapshotProvider wires the index persistence bridge before recovery
// so persisted indexes can be deserialized during openExisting/loadIndexes.
func WithIndexSnapshotProvider(provider IndexSnapshotProvider) Option {
	return func(e *Engine) error {
		e.indexProvider = provider
		e.secondaryKeys, _ = provider.(secondaryKeyProvider)
		if es, ok := provider.(interface{ SetEngine(storage.Engine) }); ok {
			es.SetEngine(e)
		}
		return nil
	}
}

// WithWALSync controls whether foreground WAL commits wait for file.Sync.
// Production callers should keep this enabled. Disabling it is only suitable
// for benchmarks that intentionally measure the non-durable upper bound.
func WithWALSync(enabled bool) Option {
	return func(e *Engine) error {
		e.walSync = enabled
		return nil
	}
}

// WithWALGroupCommitTarget waits for up to maxDelay for target concurrent WAL
// transactions before syncing. It is intended for asynchronous index admission,
// where graph construction no longer needs to hold foreground writers open.
func WithWALGroupCommitTarget(target int, maxDelay time.Duration) Option {
	return func(e *Engine) error {
		if target <= 0 {
			return fmt.Errorf("WAL group commit target must be positive")
		}
		if maxDelay <= 0 {
			return fmt.Errorf("WAL group commit maximum delay must be positive")
		}
		e.groupCommitTarget = int32(target)
		e.groupCommitMaxDelay = maxDelay
		return nil
	}
}

// New opens or creates a single-file database.
func New(path string, opts ...Option) (storage.Engine, error) {
	resolved, err := resolveDatabasePath(path)
	if err != nil {
		return nil, err
	}

	engine := &Engine{path: resolved}
	opened := false
	// Not O_APPEND: the engine writes its fixed pages with WriteAt, which the
	// runtime refuses on an append-mode file. The append stream is serialised
	// by the commit lock instead, which also allocates the LSNs.
	file, err := openDatabaseFile(resolved, os.O_RDWR|os.O_CREATE, 0644)
	if err != nil {
		return nil, fmt.Errorf("open database file: %w", err)
	}

	engine.file = file
	if err := engine.lockFile(); err != nil {
		engine.file.Close()
		return nil, err
	}
	file = engine.file
	engine.fileChanged = false
	engine.commitDepth = 1
	openingLocked := true
	defer func() {
		if openingLocked {
			engine.commitDepth = 0
			engine.unlockFile()
		}
		if !opened {
			engine.releaseFailedOpen()
			_ = engine.file.Close()
		}
	}()
	finishOpen := func() {
		engine.joinPeers()
		engine.commitDepth = 0
		engine.unlockFile()
		openingLocked = false
	}

	// Check format version early before applying options or starting goroutines
	stat, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("stat database file: %w", err)
	}

	if stat.Size() > 0 {
		buf := make([]byte, 10)
		if _, err := file.ReadAt(buf, 0); err == nil {
			magic := string(buf[:8])
			version := binary.LittleEndian.Uint16(buf[8:10])
			if magic == legacyFileMagic && version == 1 {
				file.Close()
				return nil, storage.ErrV1FormatMigrationRequired
			}
		}
	}

	// Record that this process has the store open, so that a compaction in
	// another process waits rather than replacing the file underneath us.
	engine.file = file
	engine.state = &persistedState{NextCollectionID: 1, NextGraphNodeID: 1, Collections: make(map[string]*persistedCollection), EdgeKinds: make(map[string]uint8), UndirectedEdgeKinds: make(map[string]bool)}
	engine.collections = make(map[string]*Collection)
	engine.walSync = true
	engine.ctx, engine.cancel = context.WithCancel(context.Background())

	// Apply options before recovery so provider is available to loadIndexes.
	for _, opt := range opts {
		if err := opt(engine); err != nil {
			file.Close()
			return nil, err
		}
	}

	// Initialize WAL batch buffer channels (flusher goroutine started after init succeeds)
	engine.batchBuffer.flusher = make(chan struct{})
	engine.batchBuffer.entries = make([]batchEntry, 0, batchSize)
	engine.batchBuffer.spareEntries = make([]batchEntry, 0, batchSize)
	engine.batchBuffer.flushNow = make([]walRequestHandle, 0, batchSize)
	engine.batchBuffer.spareFlushNow = make([]walRequestHandle, 0, batchSize)

	engine.walRequests, err = newWALRequestPool()
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("initialize WAL request pool: %w", err)
	}

	if stat.Size() == 0 {
		// Existing stores allocate this once during snapshot recovery.
		engine.reverseDir, err = newReverseDirectory(engine.reverseDirectoryLimit)
		if err != nil {
			_ = engine.walRequests.close()
			return nil, fmt.Errorf("initialize reverse directory: %w", err)
		}
		if err := engine.initializeEmpty(); err != nil {
			_ = engine.walRequests.close()
			file.Close()
			return nil, err
		}
		if err := syncDatabaseParent(resolved); err != nil {
			_ = engine.walRequests.close()
			file.Close()
			return nil, fmt.Errorf("sync new database directory entry: %w", err)
		}
		// Start background flusher only after successful initialization
		finishOpen()
		startBatchFlusher(engine)
		engine.status.Store(int32(storage.StatusReady))
		engine.initReservedOrdinals()
		opened = true
		return engine, nil
	}

	if err := engine.openExistingFenced(); err != nil {
		_ = engine.walRequests.close()
		file.Close()
		return nil, err
	}

	// Start background flusher only after successful open
	finishOpen()
	startBatchFlusher(engine)
	engine.initReservedOrdinals()
	opened = true
	return engine, nil
}

// releaseFailedOpen frees recovery allocations when New cannot return an engine.
func (e *Engine) releaseFailedOpen() {
	if e.cancel != nil {
		e.cancel()
	}
	if e.state != nil {
		for _, collection := range e.state.Collections {
			collection.freeVectorSFLs()
		}
	}
	if e.reverseDir != nil {
		if err := e.reverseDir.close(); err != nil {
			log.Printf("singlefile: release failed-open reverse directory: %v", err)
		}
		e.reverseDir = nil
	}
}

func resolveDatabasePath(path string) (string, error) {
	if path == "" {
		path = "./data.libravdb"
	}
	path = filepath.Clean(path)

	if strings.HasPrefix(path, ":memory:") {
		name := strings.TrimPrefix(path, ":memory:")
		if name == "" {
			name = "default"
		}
		safe := strings.NewReplacer(":", "-", "/", "-", "\\", "-").Replace(name)
		if safe == "" {
			safe = "default"
		}
		return filepath.Join(os.TempDir(), fmt.Sprintf("%s-%d.libravdb", safe, time.Now().UnixNano())), nil
	}

	if info, err := os.Stat(path); err == nil && info.IsDir() {
		return "", fmt.Errorf("storage path must be a .libravdb file, got directory %q", path)
	}

	if strings.HasSuffix(path, string(filepath.Separator)) {
		return "", fmt.Errorf("storage path must be a database file path, got directory-like path %q", path)
	}

	parent := filepath.Dir(path)
	if parent != "." && parent != "" {
		if err := os.MkdirAll(parent, 0755); err != nil {
			return "", fmt.Errorf("create parent directory: %w", err)
		}
	}

	return path, nil
}

func (e *Engine) initializeEmpty() error {
	e.fileID = uint64(time.Now().UnixNano())
	e.activeMetaPage = 1
	// Both initial metapages already describe a complete, empty database.
	// Sync them once under the creation lock. The first committed transaction
	// can replay from page 3 until a checkpoint publishes a nonempty snapshot.
	e.walAppliedOffset = 3 * pageSize
	return e.writeInitialPages()
}

func (e *Engine) openExisting() error {
	e.status.Store(int32(storage.StatusStarting))

	header, err := e.readHeader()
	if err != nil {
		e.fail(fmt.Errorf("read header: %w", err))
		return err
	}
	return e.openExistingWithHeader(header)
}

func (e *Engine) openExistingWithHeader(header *fileHeader) error {
	e.status.Store(int32(storage.StatusStarting))
	e.fileID = header.FileID
	e.seal = header.Seal
	if e.seal.End > 0 {
		info, err := e.file.Stat()
		if err != nil {
			return err
		}
		if info.Size() < e.seal.End {
			return fmt.Errorf("%w: truncated incremental base", ErrPageCorrupt)
		}
	}

	chosen, err := e.selectRecoveryCandidate()
	if err != nil {
		e.fail(err)
		return err
	}
	e.metaEpoch = chosen.meta.MetaEpoch
	e.activeMetaPage = metaPageNumber(chosen.meta)
	e.lastLSN.Store(chosen.meta.LastAppliedLSN)
	e.state = chosen.state
	if e.state.ChangeFeedVersion == 0 {
		e.state.ChangeFeedVersion = 1
		e.state.ChangeStartLSN = chosen.meta.LastAppliedLSN
	}
	if e.state.EdgeKinds == nil {
		e.state.EdgeKinds = make(map[string]uint8)
	}
	if e.state.UndirectedEdgeKinds == nil {
		e.state.UndirectedEdgeKinds = make(map[string]bool)
	}
	e.commitCatalog = append([]commitEntry(nil), e.state.CommitCatalog...)
	e.normalizeCommitCatalogLocked()
	e.oldestRetainedLSN = max(e.state.OldestRetainedLSN, header.Seal.Floor)

	// A pre-catalog writer could relocate the legacy chunk tail more than
	// once. In that failure mode page 3 contains a repeated stale prefix and
	// the first WAL chunk straddles a page boundary, so replay must begin at
	// the authoritative snapshot instead of treating the stale prefix as live
	// WAL. This is read-only recovery; the file is repaired by the next normal
	// checkpoint after the database has opened successfully.
	replayStart := int64(3 * pageSize)
	staleRelocation, err := e.detectStaleRelocationPrefix(chosen.meta)
	if err != nil {
		e.fail(fmt.Errorf("inspect legacy catalog relocation: %w", err))
		return err
	}
	if staleRelocation {
		e.catalogData = nil
		replayStart = int64(chosen.meta.SnapshotOffset) + 16 + int64(chosen.meta.SnapshotLength)
	} else {
		// Legacy checkpoints stored the catalog on page 3.
		e.catalogData = e.readCatalogPageLocked()
	}
	if len(e.state.SQLCatalogData) > 0 {
		e.catalogData = e.state.SQLCatalogData
	}
	e.rememberSQLCatalogCheckpoint(chosen.meta)
	e.walReplayStart = replayStart

	e.collectionsByID = make(map[uint64]string, len(e.state.Collections))
	for name, col := range e.state.Collections {
		e.collectionsByID[col.ID] = name
	}
	e.nextGraphNodeID.Store(e.state.NextGraphNodeID)
	// A live engine following a replacement may already own a directory.
	if e.reverseDir != nil {
		if err := e.reverseDir.close(); err != nil {
			e.fail(fmt.Errorf("close prior reverse directory: %w", err))
			return err
		}
		e.reverseDir = nil
	}
	var revDirErr error
	e.reverseDir, revDirErr = newReverseDirectory(e.reverseDirectoryLimit)
	if revDirErr != nil {
		e.fail(fmt.Errorf("create reverse directory: %w", revDirErr))
		return revDirErr
	}

	// Phase 1 was completed while selecting a complete recovery candidate. State
	// is only published after the newest complete snapshot has been decoded.
	e.status.Store(int32(storage.StatusRecoveringSnapshot))

	if e.demand != nil {
		return e.attachDemand()
	}
	// Phase 2: load or rebuild indexes
	e.status.Store(int32(storage.StatusRecoveringIndexes))
	e.graphImage = graphImage{}
	if err := e.loadIndexes(chosen.meta); err != nil {
		e.fail(fmt.Errorf("load indexes: %w", err))
		return err
	}

	for _, col := range e.state.Collections {
		if !col.Deleted {
			col.ensureTextIndexes()
		}
	}
	if e.graphImage.start != 0 {
		replayStart = e.graphImage.start
		e.prepareDenseDirectory()
		e.lastTxID.Store(max(e.lastTxID.Load(), e.graphImage.txID))
	}
	// Phase 3: replay WAL
	e.status.Store(int32(storage.StatusReplayingWAL))
	if err := e.replayWALFrom(chosen.meta.LastAppliedLSN, replayStart); err != nil {
		e.fail(fmt.Errorf("replay WAL: %w", err))
		return err
	}
	// Everything in the file has been applied. A later refresh scans from
	// here, so it only ever looks at what another process appended.
	if stat, statErr := e.file.Stat(); statErr == nil {
		e.walAppliedOffset = stat.Size()
	}

	if traceEnabled() {
		total := 0
		for _, c := range e.state.Collections {
			total += int(c.LiveCount)
		}
		log.Printf("singlefile: after recovery the state has %d records (lastLSN=%d)", total, e.lastLSN.Load())
	}

	// Phase 4: legacy V2 migration — assign GraphNodeIDs to any live records
	// that lack one (written by pre-v3 codec). Must checkpoint durably before
	// StatusReady so the next open does not re-migrate.
	if migrated, err := e.migrateUncoveredIDs(); err != nil {
		e.fail(fmt.Errorf("V2 graph node ID migration: %w", err))
		return err
	} else if migrated {
		// Synchronous checkpoint to persist the assigned IDs as a v3 snapshot.
		e.dirty = true
		if err := e.checkpointLocked(); err != nil {
			e.fail(fmt.Errorf("V2 migration checkpoint: %w", err))
			return err
		}
	}

	// Phase 5: rebuild reverse directory from final state (post-WAL, post-migration).
	if err := e.rebuildReverseDirectoryFromRecords(); err != nil {
		e.fail(fmt.Errorf("rebuild reverse directory: %w", err))
		return err
	}
	if traceEnabled() {
		log.Printf("singlefile: graph checkpoint owners=%d suffix offset=%d deferred WAL frames=%d", len(e.graphImage.owners), e.graphImage.start, len(e.deferredGraphFrames))
		log.Printf("singlefile: primary indexes restored=%d rebuilt=%d", e.restoredIndexes, e.rebuiltIndexes)
	}
	// Sync nextGraphNodeID atomic with state (migration may have advanced it).
	e.nextGraphNodeID.Store(e.state.NextGraphNodeID)

	e.status.Store(int32(storage.StatusReady))
	return nil
}

// A validated graph checkpoint and empty WAL suffix let us use the
// completeness check already performed by the record decoder.
func (e *Engine) migrateUncoveredIDs() (bool, error) {
	if e.graphImage.start == 0 || e.walAppliedOffset != e.graphImage.start {
		return e.migrateV2GraphNodeIDsLocked()
	}
	for _, c := range e.state.Collections {
		if c.missingGraphIDs {
			return e.migrateV2GraphNodeIDsLocked()
		}
	}
	return false, nil
}

// migrateV2GraphNodeIDsLocked scans all live records with GraphNodeID == 0
// and assigns fresh, monotonically increasing IDs. It returns true if any
// records were migrated. Must be called with e.mu held (or during single-
// threaded recovery).
func (e *Engine) migrateV2GraphNodeIDsLocked() (bool, error) {
	next := e.state.NextGraphNodeID
	if next == 0 {
		next = 1
	}
	migrated := false
	// Deterministic ordering: sort collection names, then record IDs within each.
	colNames := make([]string, 0, len(e.state.Collections))
	for name := range e.state.Collections {
		colNames = append(colNames, name)
	}
	sort.Strings(colNames)
	for _, name := range colNames {
		col := e.state.Collections[name]
		if col == nil || col.Deleted {
			continue
		}
		// Deterministic ordinal-order traversal: iterate ordinalToID
		// instead of building an O(V) string slice. Ordinal assignment
		// is deterministic within a collection replay, so this produces
		// deterministic GraphNodeID assignments without heap materialization.
		for ordinal := 0; ordinal < len(col.ordinalToID); ordinal++ {
			id := col.ordinalToID[ordinal]
			if id == "" {
				continue
			}
			rec := col.Records[id]
			if rec == nil || rec.Deleted || rec.GraphNodeID != 0 {
				continue
			}
			if next == 0 || next == ^uint64(0) {
				return migrated, fmt.Errorf("graph node ID space exhausted during V2 migration")
			}
			rec.GraphNodeID = next
			next++
			migrated = true
		}
	}
	if migrated {
		e.state.NextGraphNodeID = next
	}
	return migrated, nil
}

// loadIndexes loads serialized indexes from the index chunk, or rebuilds
// them from Records if no valid index chunk exists.
func (e *Engine) loadIndexes(chosen *metaPage) error {

	// No index persisted — rebuild all from Records.
	if chosen.IndexOffset == 0 || chosen.IndexLength == 0 {
		return e.rebuildIndexesFromRecords()
	}

	// Read and validate the index chunk.
	indexBlock, err := e.readChunkAtKind(chosen.IndexOffset, chunkTypeIndex)
	if err != nil {
		// Index chunk unreadable — rebuild all.
		return e.rebuildIndexesFromRecords()
	}
	if uint64(len(indexBlock)) != chosen.IndexLength {
		return e.rebuildIndexesFromRecords()
	}
	if crc32.Checksum(indexBlock, castagnoli) != chosen.IndexChecksum {
		// Block-level checksum mismatch — rebuild all.
		return e.rebuildIndexesFromRecords()
	}

	// Validate community registry staleness
	// If the community snapshot of the index checksum doesn't match the current index checksum,
	// the community registry is stale and should be ignored/rebuilt lazily.
	communitiesStale := chosen.Magic == metaMagicV3 && chosen.CommunityIndexChecksum != chosen.IndexChecksum

	_ = communitiesStale // TODO: pass staleness down to collections if needed, or simply don't load communities

	entries, err := decodeIndexBlock(indexBlock)
	if err != nil {
		return e.rebuildIndexesFromRecords()
	}
	return e.restoreIndexes(chosen, entries)
}

func (e *Engine) compatibleIndex(entry indexBlockEntry, col *persistedCollection, lsn uint64) bool {
	if crc32.Checksum(entry.payload, castagnoli) != entry.payloadChecksum || entry.indexType != uint8(col.Config.IndexType) {
		return false
	}
	// Unrelated collections may advance the checkpoint without invalidating this image.
	if !entry.hasAppliedLSN || entry.appliedLSN < col.UpdatedLSN || entry.appliedLSN > lsn {
		return false
	}
	kind, version := e.recoveryDescriptor(entry.name, &col.Config)
	if kind != entry.indexType || version != entry.indexVersion {
		return false
	}
	policy, ok := e.indexProvider.(IndexRestorePolicy)
	return !ok || policy.CanRestoreIndex(entry.name, kind, version)
}

func (e *Engine) restorePrimary(entry indexBlockEntry, col *persistedCollection, lsn uint64) error {
	if !e.compatibleIndex(entry, col, lsn) {
		return e.rebuildCollectionIndexFromRecords(entry.name, col)
	}
	if err := e.indexProvider.DeserializeIndex(entry.name, entry.payload, &col.Config); err != nil {
		if traceEnabled() {
			log.Printf("singlefile: rebuilding index %q after restore failure: %v", entry.name, err)
		}
		return e.rebuildCollectionIndexFromRecords(entry.name, col)
	}
	e.restoredIndexes++
	return nil
}

func (e *Engine) restoreIndexes(chosen *metaPage, entries []indexBlockEntry) error {
	handled := make(map[string]struct{}, len(entries))

	// Per-collection validation and deserialization.
	for _, entry := range entries {
		if entry.name == "" && entry.indexType == bm25Type {
			e.restoreTextIndex(entry, chosen.LastAppliedLSN)
			continue
		}
		if entry.name == "" && entry.indexType == secondaryType {
			e.restoreSecondary(entry, chosen.LastAppliedLSN)
			continue
		}
		if entry.name == "" && entry.indexType == graphImageType {
			e.loadGraphImage(entry, chosen)
			continue
		}
		collection := e.state.Collections[entry.name]
		if collection == nil || e.indexProvider == nil {
			continue // stale collection, skip
		}
		if err := e.restorePrimary(entry, collection, chosen.LastAppliedLSN); err != nil {
			return err
		}
		handled[entry.name] = struct{}{}
	}
	return e.rebuildMissingIndexes(handled)
}

func (e *Engine) rebuildMissingIndexes(handled map[string]struct{}) error {
	// A valid index block may intentionally omit derived indexes that were
	// behind durable records at checkpoint time. Rebuild every live collection
	// absent from the block so recovery never exposes a partial index.
	for name, collection := range e.state.Collections {
		if collection.Deleted {
			continue
		}
		if _, ok := handled[name]; ok {
			continue
		}
		if err := e.rebuildCollectionIndexFromRecords(name, collection); err != nil {
			return err
		}
	}

	return nil
}

// rebuildIndexesFromRecords rebuilds every collection's index from its Records map.
func (e *Engine) rebuildReverseDirectoryFromRecords() error {
	// If no reverse directory exists yet, create one.
	if e.reverseDir == nil {
		var revDirErr error
		e.reverseDir, revDirErr = newReverseDirectory(e.reverseDirectoryLimit)
		if revDirErr != nil {
			return revDirErr
		}
	}

	colNames := make([]string, 0, len(e.state.Collections))
	for name := range e.state.Collections {
		colNames = append(colNames, name)
	}
	sort.Strings(colNames)

	// Iterate Records directly to capture tombstones and deleted entries
	// that are no longer reachable via ordinalToID.
	for _, name := range colNames {
		col := e.state.Collections[name]
		if col.Deleted {
			// Still publish tombstones for records in deleted collections.
			for _, rec := range col.allRecords {
				if rec == nil || rec.GraphNodeID == 0 {
					continue
				}
				if err := e.reverseDir.put(rec.GraphNodeID, reverseEntry{
					collectionID: uint64(col.ID),
					ordinal:      rec.Ordinal,
					tombstone:    true,
				}); err != nil {
					return err
				}
			}
			continue
		}
		for id, rec := range col.allRecords {
			if rec == nil || rec.GraphNodeID == 0 {
				continue
			}
			if !rec.Deleted {
				if rec.pending != nil || rec.pages != nil {
					col.complexGraphRows = true
				}
				col.observeGraphRow(rec.Vector, rec.Metadata)
				col.indexNumbers(rec.GraphNodeID, rec.Ordinal, rec.Metadata)
			}
			// Skip records with no ordinal (e.g. zero-GraphNodeID entries
			// that were never fully committed).
			if id == "" {
				continue
			}
			err := e.reverseDir.put(rec.GraphNodeID, reverseEntry{
				collectionID: uint64(col.ID),
				ordinal:      rec.Ordinal,
				tombstone:    rec.Deleted,
			})
			if err != nil {
				return err // memory limit exceeded
			}
		}
	}
	for _, id := range e.state.TombstonedGraphNodeIDs {
		if id == 0 {
			continue
		}
		if err := e.reverseDir.tombstone(id); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) rebuildIndexesFromRecords() error {
	if e.indexProvider == nil {
		return nil
	}
	for name, collection := range e.state.Collections {
		if collection.Deleted {
			continue
		}
		if err := e.rebuildCollectionIndexFromRecords(name, collection); err != nil {
			return err
		}
	}
	return nil
}

// rebuildCollectionIndexFromRecords rebuilds a single collection's index from
// its Records map via the registered provider. This is faster than WAL replay
// because it iterates Records directly without JSON decoding or transaction
// bookkeeping overhead.
func (e *Engine) rebuildCollectionIndexFromRecords(name string, collection *persistedCollection) error {
	if e.indexProvider == nil {
		return nil
	}
	if err := e.indexProvider.RebuildIndex(name, &collection.Config); err != nil {
		return err
	}
	e.rebuiltIndexes++
	return nil
}

// errRecoveryRequired is returned by every mutation path after a post-WAL
// durability failure. The live instance cannot distinguish committed from
// uncommitted transactions, so writes are refused until close and reopen.
var errRecoveryRequired = errors.New("storage: recovery required; close and reopen the database before writing")

// ambiguousWriteError marks a WAL append that may be replayed after an error.
// Callers must treat the transaction as potentially durable and gate further
// writes; a plain error with n == 0 is a known pre-write failure and safe to retry.
type ambiguousWriteError struct {
	n   int
	err error
}

func (e *ambiguousWriteError) Error() string { return e.err.Error() }

func (e *ambiguousWriteError) Unwrap() error { return e.err }

// isAmbiguousWriteError reports whether err came from a WAL append that may
// have persisted bytes.
func isAmbiguousWriteError(err error) bool {
	var a *ambiguousWriteError
	return errors.As(err, &a)
}

// disableWrites permanently gates all mutation paths on this instance.
// Reserved GraphNodeID capacity from the ambiguous transaction is neither
// reused nor released in-process; recovery at reopen reconciles the WAL.
func (e *Engine) disableWrites() {
	e.writesDisabled.Store(true)
}

// writesAvailable returns errRecoveryRequired if a post-WAL durability
// failure has gated writes on this instance.
func (e *Engine) writesAvailable() error {
	if e.writesDisabled.Load() {
		return errRecoveryRequired
	}
	return nil
}

// fail transitions the engine to storage.StatusFailed and stores the error.
func (e *Engine) fail(err error) {
	e.recoveryErr.Store(err)
	e.status.Store(int32(storage.StatusFailed))
}

func (e *Engine) ResolveNodeID(ctx context.Context, id uint64) (string, string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.resolveNodeIDLocked(id)
}

func (e *Engine) resolveNodeIDLocked(id uint64) (string, string, error) {

	if e.reverseDir == nil {
		return "", "", storage.ErrUnknownGraphNodeID
	}
	entry, ok := e.reverseDir.get(id)
	if !ok && e.demand != nil {
		return e.demand.runIdentity("", 0, id)
	}
	if !ok {
		return "", "", storage.ErrUnknownGraphNodeID
	}
	if entry.tombstone {
		return "", "", storage.ErrTombstonedGraphNodeID
	}

	name, ok := e.collectionsByID[entry.collectionID]
	if !ok && e.demand != nil {
		return e.demand.runIdentity("", 0, id)
	}
	if !ok {
		return "", "", fmt.Errorf("collection ID %d not found", entry.collectionID)
	}

	col := e.state.Collections[name]
	if col == nil || col.Deleted {
		return "", "", storage.ErrUnknownGraphNodeID
	}
	if col.demand != nil {
		key, err := col.pagedID(entry.ordinal)
		return name, key, err
	}
	if int(entry.ordinal) >= col.ordinalLimit() {
		return "", "", storage.ErrUnknownGraphNodeID
	}
	recordID := col.ordinalID(entry.ordinal)
	if recordID == "" {
		return "", "", storage.ErrUnknownGraphNodeID
	}
	return name, recordID, nil
}

// CurrentGraphRecord resolves either an anchor ID (node == 0) or a traversed
// node. Check the catalog, identity, and payload under one read lock. A false
// result requires the caller to use the historical reader. Node zero with
// ok=true denotes an absent anchor.
func (e *Engine) CurrentGraphRecord(collection, id string, node, snapshot uint64) (storage.TemporalRecord, uint64, uint64, bool) {
	tr, found, count, current, err := e.CurrentGraphPoint(collection, id, node, snapshot, "", "")
	return tr, found, count, current && err == nil && (node == 0 || found != 0)
}

// CurrentGraphPoint reads a single typed MATCH endpoint. A zero node in a
// current result means absent, owned by another table or definitely rejected.
// Callers must recheck the original predicate on every surviving record.
func (e *Engine) CurrentGraphPoint(collection, id string, node, snapshot uint64, field, want string) (storage.TemporalRecord, uint64, uint64, bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	var empty storage.TemporalRecord
	if !e.currentGraphSnapshot(snapshot) {
		return empty, 0, 0, false, nil
	}
	col := e.state.Collections[collection]
	if col == nil || col.Deleted {
		return empty, 0, 0, false, nil
	}
	if node != 0 {
		name, key, err := e.resolveNodeIDLocked(node)
		if err != nil {
			if errors.Is(err, ErrPageCorrupt) {
				return empty, 0, 0, false, err
			}
			return empty, 0, 0, false, nil
		}
		if name != collection {
			return empty, 0, col.LiveCount, true, nil
		}

		id = key
	}
	r := col.record(id, &recordValue{})
	if r == nil && col.demand != nil {
		var err error
		r, err = col.demand.lookup(collection, id)
		if err != nil && !errors.Is(err, storage.ErrRecordNotFound) {
			return empty, 0, 0, false, err
		}
	}
	if r == nil || r.Deleted {
		return empty, 0, col.LiveCount, node == 0, nil
	}
	if r.CreatedLSN > snapshot || r.GraphNodeID == 0 || (node != 0 && r.GraphNodeID != node) {
		return empty, 0, 0, false, nil
	}
	if field != "" && r.graphStringMismatch(field, want) {
		return empty, 0, col.LiveCount, true, nil
	}
	return graphPointRecord(id, r), r.GraphNodeID, col.LiveCount, true, nil
}

func (e *Engine) GetNodeID(ctx context.Context, collection, id string) (uint64, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	col := e.state.Collections[collection]
	if col == nil || col.Deleted {
		return 0, fmt.Errorf("collection %s not found", collection)
	}
	if d := e.demand; d != nil && col.record(id, &recordValue{}) == nil {
		r, err := d.primary(collection, id)
		if err != nil {
			return 0, err
		}
		return r.node, nil
	}
	rec := col.record(id, &recordValue{})
	if rec == nil || rec.Deleted {
		return 0, fmt.Errorf("%w: %s", storage.ErrRecordNotFound, id)
	}
	if rec.GraphNodeID == 0 {
		return 0, storage.ErrUnknownGraphNodeID
	}
	return rec.GraphNodeID, nil
}

// GraphNodeIDForRecordVersion resolves the identity of a visible record version.
// A deletion gap separates incarnations even when storage reuses the ordinal.
func (e *Engine) GraphNodeIDForRecordVersion(collection, id string, ordinal uint32, snapshot uint64) (uint64, error) {
	if err := e.materialize(); err != nil {
		return 0, err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()
	col := e.state.Collections[collection]
	if col == nil || col.Deleted {
		return 0, storage.ErrUnknownGraphNodeID
	}
	record := col.record(id, &recordValue{})
	if record == nil || record.Ordinal != ordinal || record.GraphNodeID == 0 {
		return 0, storage.ErrUnknownGraphNodeID
	}
	begin := record.CreatedLSN
	versions := col.HistoricalVersions[id]
	if record.Deleted && len(versions) != 0 && versions[len(versions)-1].BeginLSN == begin {
		// The last archived version is also represented by the tombstone.
		versions = versions[:len(versions)-1]
	}
	for i := len(versions) - 1; snapshot < begin && i >= 0; i-- {
		if versions[i].EndLSN != begin {
			return 0, storage.ErrUnknownGraphNodeID
		}
		begin = versions[i].BeginLSN
	}
	if snapshot < begin {
		return 0, storage.ErrUnknownGraphNodeID
	}
	return record.GraphNodeID, nil
}

func metaPageNumber(meta *metaPage) uint64 {
	if meta == nil {
		return 1
	}
	return meta.PageNumber
}

func (e *Engine) writeInitialPages() error {
	header := &fileHeader{
		FormatVersion:   formatVersion,
		PageSize:        pageSize,
		FileID:          e.fileID,
		CreatedUnixNano: uint64(time.Now().UnixNano()),
		ActiveMetaPage:  1,
		WALStartPage:    3,
		WALHeadPage:     3,
		WALTailPage:     3,
	}
	copy(header.Magic[:], []byte(fileMagic))
	copy(header.Creator[:], []byte(fileCreator))
	if err := writeFixedPage(e.file, 0, encodeHeader(header, make([]byte, pageSize))); err != nil {
		return err
	}

	metaA := &metaPage{Magic: metaMagic, RootFreelist: 0}
	metaB := &metaPage{Magic: metaMagic, RootFreelist: math.MaxUint64}
	if err := writeFixedPage(e.file, 1, encodeMeta(metaA, make([]byte, pageSize))); err != nil {
		return err
	}
	if err := writeFixedPage(e.file, 2, encodeMeta(metaB, make([]byte, pageSize))); err != nil {
		return err
	}

	return e.file.Sync()
}

var pagePool = sync.Pool{
	New: func() interface{} {
		buf := make([]byte, pageSize)
		return &buf
	},
}

func writeFixedPage(file *os.File, page uint64, data []byte) error {
	if len(data) > pageSize {
		return fmt.Errorf("page payload too large: %d", len(data))
	}
	return writeFullAt(file, data, int64(page)*pageSize)
}

func writeFullAt(file *os.File, data []byte, offset int64) error {
	n, err := file.WriteAt(data, offset)
	if err != nil {
		return err
	}
	if n != len(data) {
		return io.ErrShortWrite
	}
	return nil
}

func writeFull(file *os.File, data []byte) error {
	for len(data) > 0 {
		n, err := file.Write(data)
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrShortWrite
		}
		data = data[n:]
	}
	return nil
}

func encodeHeader(header *fileHeader, buf []byte) []byte {
	copy(buf[:8], header.Magic[:])
	binary.LittleEndian.PutUint16(buf[8:10], header.FormatVersion)
	binary.LittleEndian.PutUint16(buf[10:12], header.PageSize)
	binary.LittleEndian.PutUint32(buf[12:16], header.FeatureFlags)
	binary.LittleEndian.PutUint64(buf[16:24], header.FileID)
	binary.LittleEndian.PutUint64(buf[24:32], header.CreatedUnixNano)
	copy(buf[32:56], header.Creator[:])
	binary.LittleEndian.PutUint64(buf[56:64], header.LastCheckpointLSN)
	binary.LittleEndian.PutUint64(buf[64:72], header.ActiveMetaPage)
	binary.LittleEndian.PutUint64(buf[72:80], header.WALStartPage)
	binary.LittleEndian.PutUint64(buf[80:88], header.WALHeadPage)
	binary.LittleEndian.PutUint64(buf[88:96], header.WALTailPage)
	checksum := crc32.Checksum(buf[:96], castagnoli)
	binary.LittleEndian.PutUint32(buf[96:100], checksum)
	if header.FormatVersion >= sealedVersion {
		header.Seal.encode(buf)
	}
	return buf
}

func encodeMeta(meta *metaPage, buf []byte) []byte {
	binary.LittleEndian.PutUint32(buf[0:4], metaMagicV3) // Update to V3
	binary.LittleEndian.PutUint64(buf[4:12], meta.MetaEpoch)
	binary.LittleEndian.PutUint64(buf[12:20], meta.RootCatalog)
	binary.LittleEndian.PutUint64(buf[20:28], meta.RootFreelist)
	binary.LittleEndian.PutUint64(buf[28:36], meta.LastAppliedLSN)
	binary.LittleEndian.PutUint64(buf[36:44], meta.PageCount)
	binary.LittleEndian.PutUint64(buf[44:52], meta.CollectionCount)
	binary.LittleEndian.PutUint64(buf[52:60], meta.SnapshotOffset)
	binary.LittleEndian.PutUint64(buf[60:68], meta.SnapshotLength)
	binary.LittleEndian.PutUint64(buf[68:76], meta.IndexOffset)
	binary.LittleEndian.PutUint64(buf[76:84], meta.IndexLength)
	binary.LittleEndian.PutUint32(buf[84:88], meta.IndexChecksum)
	binary.LittleEndian.PutUint64(buf[88:96], meta.CommunityOffset)
	binary.LittleEndian.PutUint64(buf[96:104], meta.CommunityLength)
	binary.LittleEndian.PutUint32(buf[104:108], meta.CommunityIndexChecksum)
	checksum := crc32.Checksum(buf[:108], castagnoli)
	binary.LittleEndian.PutUint32(buf[108:112], checksum)
	return buf
}

func (e *Engine) readHeader() (*fileHeader, error) {
	header, err := e.readHeaderAllowLegacy()
	if err != nil {
		return nil, err
	}
	if string(header.Magic[:]) != fileMagic {
		return nil, fmt.Errorf("legacy database requires fenced upgrade")
	}
	return header, nil
}

func knownFileMagic(magic string) bool {
	return magic == fileMagic || magic == feedFileMagic || magic == legacyFileMagic
}

func (e *Engine) readHeaderAllowLegacy() (*fileHeader, error) {
	bufPtr := pagePool.Get().(*[]byte)
	buf := *bufPtr
	defer pagePool.Put(bufPtr)
	if _, err := e.file.ReadAt(buf, 0); err != nil {
		return nil, fmt.Errorf("read header: %w", err)
	}
	if !knownFileMagic(string(buf[:8])) {
		return nil, fmt.Errorf("invalid database file magic")
	}
	version := binary.LittleEndian.Uint16(buf[8:10])
	if version != formatVersion && ((version < packedHeaderVersion || version > streamVersion) || string(buf[:8]) != fileMagic) && (version != 1 || string(buf[:8]) != legacyFileMagic) {
		return nil, fmt.Errorf("unsupported database format version %d (reader supports %d through %d)", version, formatVersion, streamVersion)
	}
	header := &fileHeader{}
	copy(header.Magic[:], buf[:8])
	header.FormatVersion = version
	header.PageSize = binary.LittleEndian.Uint16(buf[10:12])
	header.FeatureFlags = binary.LittleEndian.Uint32(buf[12:16])
	header.FileID = binary.LittleEndian.Uint64(buf[16:24])
	header.CreatedUnixNano = binary.LittleEndian.Uint64(buf[24:32])

	if version >= sealedVersion {
		if !header.Seal.decode(buf, version >= historyVersion) {
			return nil, ErrPageCorrupt
		}
	}
	if version >= formatVersion {
		// V2 header: 96-byte data with Creator field, checksum at 96:100.
		expected := crc32.Checksum(buf[:96], castagnoli)
		if got := binary.LittleEndian.Uint32(buf[96:100]); got != expected {
			return nil, fmt.Errorf("invalid header checksum")
		}
		copy(header.Creator[:], buf[32:56])
		header.LastCheckpointLSN = binary.LittleEndian.Uint64(buf[56:64])
		header.ActiveMetaPage = binary.LittleEndian.Uint64(buf[64:72])
		header.WALStartPage = binary.LittleEndian.Uint64(buf[72:80])
		header.WALHeadPage = binary.LittleEndian.Uint64(buf[80:88])
		header.WALTailPage = binary.LittleEndian.Uint64(buf[88:96])
		header.Checksum = binary.LittleEndian.Uint32(buf[96:100])
	} else {
		// V1 header: 72-byte data, checksum at 72:76.
		expected := crc32.Checksum(buf[:72], castagnoli)
		if got := binary.LittleEndian.Uint32(buf[72:76]); got != expected {
			return nil, fmt.Errorf("invalid header checksum")
		}
		header.LastCheckpointLSN = binary.LittleEndian.Uint64(buf[32:40])
		header.ActiveMetaPage = binary.LittleEndian.Uint64(buf[40:48])
		header.WALStartPage = binary.LittleEndian.Uint64(buf[48:56])
		header.WALHeadPage = binary.LittleEndian.Uint64(buf[56:64])
		header.WALTailPage = binary.LittleEndian.Uint64(buf[64:72])
		header.Checksum = binary.LittleEndian.Uint32(buf[72:76])
	}
	return header, nil
}

func (e *Engine) readMetaPage(page uint64) (*metaPage, error) {
	bufPtr := pagePool.Get().(*[]byte)
	buf := *bufPtr
	defer pagePool.Put(bufPtr)
	if _, err := e.file.ReadAt(buf, int64(page)*pageSize); err != nil {
		return nil, err
	}
	magic := binary.LittleEndian.Uint32(buf[0:4])

	meta := &metaPage{PageNumber: page, Magic: magic}
	meta.MetaEpoch = binary.LittleEndian.Uint64(buf[4:12])
	meta.RootCatalog = binary.LittleEndian.Uint64(buf[12:20])
	meta.RootFreelist = binary.LittleEndian.Uint64(buf[20:28])
	meta.LastAppliedLSN = binary.LittleEndian.Uint64(buf[28:36])
	meta.PageCount = binary.LittleEndian.Uint64(buf[36:44])
	meta.CollectionCount = binary.LittleEndian.Uint64(buf[44:52])
	meta.SnapshotOffset = binary.LittleEndian.Uint64(buf[52:60])
	meta.SnapshotLength = binary.LittleEndian.Uint64(buf[60:68])

	switch magic {
	case metaMagicV3:
		meta.IndexOffset = binary.LittleEndian.Uint64(buf[68:76])
		meta.IndexLength = binary.LittleEndian.Uint64(buf[76:84])
		meta.IndexChecksum = binary.LittleEndian.Uint32(buf[84:88])
		meta.CommunityOffset = binary.LittleEndian.Uint64(buf[88:96])
		meta.CommunityLength = binary.LittleEndian.Uint64(buf[96:104])
		meta.CommunityIndexChecksum = binary.LittleEndian.Uint32(buf[104:108])
		meta.Checksum = binary.LittleEndian.Uint32(buf[108:112])
		expected := crc32.Checksum(buf[:108], castagnoli)
		if meta.Checksum != expected {
			return nil, fmt.Errorf("invalid V3 metapage checksum")
		}
	case metaMagicV2:
		meta.IndexOffset = binary.LittleEndian.Uint64(buf[68:76])
		meta.IndexLength = binary.LittleEndian.Uint64(buf[76:84])
		meta.IndexChecksum = binary.LittleEndian.Uint32(buf[84:88])
		meta.Checksum = binary.LittleEndian.Uint32(buf[88:92])
		expected := crc32.Checksum(buf[:88], castagnoli)
		if meta.Checksum != expected {
			return nil, fmt.Errorf("invalid V2 metapage checksum")
		}
	case metaMagic:
		meta.Checksum = binary.LittleEndian.Uint32(buf[68:72])
		expected := crc32.Checksum(buf[:68], castagnoli)
		if meta.Checksum != expected {
			return nil, fmt.Errorf("invalid metapage checksum")
		}
		// IndexOffset==0 means "no index persisted" — correct for V1 files.
	default:
		return nil, fmt.Errorf("invalid metapage magic: 0x%X", magic)
	}
	return meta, nil
}

func (e *Engine) selectRecoveryCandidate() (*recoveryCandidate, error) {
	meta1, err1 := e.readMetaPage(1)
	meta2, err2 := e.readMetaPage(2)
	if err1 != nil && err2 != nil {
		return nil, fmt.Errorf("failed to read any valid metapage: meta 1: %v; meta 2: %v", err1, err2)
	}

	ordered := [2]*metaPage{}
	count := 0
	if err1 == nil {
		ordered[count] = meta1
		count++
	}
	if err2 == nil {
		ordered[count] = meta2
		count++
	}
	// Order the candidates by what the file says, not by the epoch. The
	// epoch is a per-process counter, so two processes' epochs are not
	// comparable: one process's second checkpoint can look newer than
	// another's tenth, and the recovery would then pick the older snapshot
	// and lose everything the newer one holds.
	//
	// The snapshot's last applied LSN is global, because the LSNs are
	// allocated under the commit lock. Its offset says where the snapshot
	// sits in the file, which breaks a tie.
	if count == 2 && metaHoldsNewerSnapshot(ordered[1], ordered[0]) {
		ordered[0], ordered[1] = ordered[1], ordered[0]
	}

	var candidateErrors [2]error
	for i := 0; i < count; i++ {
		candidate, err := e.decodeRecoveryCandidate(ordered[i])
		if traceEnabled() {
			total := 0
			if candidate != nil {
				for _, c := range candidate.state.Collections {
					total += int(c.LiveCount)
				}
			}
			log.Printf("singlefile: recovery candidate page=%d epoch=%d snapshotLen=%d lastApplied=%d records=%d err=%v",
				ordered[i].PageNumber, ordered[i].MetaEpoch, ordered[i].SnapshotLength,
				ordered[i].LastAppliedLSN, total, err)
		}
		if err == nil {
			return candidate, nil
		}
		candidateErrors[i] = err
	}
	if count == 1 {
		return nil, fmt.Errorf("failed to read complete checkpoint from metapage %d: %w", ordered[0].PageNumber, candidateErrors[0])
	}
	return nil, fmt.Errorf(
		"failed to read any complete checkpoint: metapage %d: %v; metapage %d: %v",
		ordered[0].PageNumber,
		candidateErrors[0],
		ordered[1].PageNumber,
		candidateErrors[1],
	)
}

// metaHoldsNewerSnapshot reports whether one meta page holds a newer
// snapshot than another.
func metaHoldsNewerSnapshot(a, b *metaPage) bool {
	if a.LastAppliedLSN != b.LastAppliedLSN {
		return a.LastAppliedLSN > b.LastAppliedLSN
	}
	return a.SnapshotOffset > b.SnapshotOffset
}

func (e *Engine) decodeRecoveryCandidate(meta *metaPage) (*recoveryCandidate, error) {
	page := meta.PageNumber
	state := &persistedState{
		NextCollectionID: 1,
		NextGraphNodeID:  1,
		Collections:      make(map[string]*persistedCollection),
	}
	if meta.SnapshotLength == 0 {
		if meta.SnapshotOffset != 0 {
			return nil, fmt.Errorf("metapage %d has snapshot offset %d with zero length", page, meta.SnapshotOffset)
		}
		return &recoveryCandidate{meta: meta, state: state}, nil
	}
	if meta.SnapshotOffset < 3*pageSize {
		return nil, fmt.Errorf("metapage %d snapshot offset %d overlaps fixed pages", page, meta.SnapshotOffset)
	}
	if state := e.openDemand(meta); state != nil {
		e.paged.Store(true)
		return &recoveryCandidate{meta: meta, state: state}, nil
	}
	state, err := e.readSnapshotRegion(meta)
	if err != nil {
		return nil, fmt.Errorf("metapage %d decode snapshot: %w", page, err)
	}
	return &recoveryCandidate{meta: meta, state: state}, nil
}

func (e *Engine) readChunkAt(offset uint64) ([]byte, error) {
	return e.readChunkAtKind(offset, 0)
}

func (e *Engine) readChunkAtKind(offset uint64, expectedKind uint16) ([]byte, error) {
	header, err := e.checkedChunkHeader(offset, expectedKind)
	if err != nil {
		return nil, err
	}
	return e.readCheckedPayload(offset, header)
}

func (e *Engine) checkedChunkHeader(offset uint64, expectedKind uint16) (chunkHeader, error) {
	if offset > math.MaxInt64-16 {
		return chunkHeader{}, fmt.Errorf("chunk offset %d exceeds file address range", offset)
	}
	headerBuf := make([]byte, 16)
	if _, err := e.file.ReadAt(headerBuf, int64(offset)); err != nil {
		return chunkHeader{}, err
	}
	header := decodeChunkHeader(headerBuf)
	if header.Magic != chunkMagic {
		return chunkHeader{}, fmt.Errorf("invalid chunk magic at offset %d", offset)
	}
	if expectedKind != 0 && header.Kind != expectedKind {
		return chunkHeader{}, fmt.Errorf("chunk kind %d at offset %d, want %d", header.Kind, offset, expectedKind)
	}
	if header.Version == 0 || header.Version > formatVersion {
		return chunkHeader{}, fmt.Errorf("unsupported chunk version %d at offset %d", header.Version, offset)
	}
	if err := checkChunkSize(header.Kind, header.PayloadLen); err != nil {
		return chunkHeader{}, fmt.Errorf("%w at offset %d", err, offset)
	}
	return e.validateChunkExtent(offset, header)
}

func (e *Engine) validateChunkExtent(offset uint64, header chunkHeader) (chunkHeader, error) {
	chunkEnd := offset + 16 + header.PayloadLen
	if chunkEnd < offset {
		return chunkHeader{}, fmt.Errorf("chunk at offset %d overflows file address range", offset)
	}
	stat, err := e.file.Stat()
	if err != nil {
		return chunkHeader{}, err
	}
	if stat.Size() < 0 || chunkEnd > uint64(stat.Size()) {
		return chunkHeader{}, fmt.Errorf("chunk at offset %d ends at %d beyond file size %d", offset, chunkEnd, stat.Size())
	}
	return header, nil
}

func (e *Engine) readCheckedPayload(offset uint64, header chunkHeader) ([]byte, error) {
	payload := make([]byte, header.PayloadLen)
	if _, err := e.file.ReadAt(payload, int64(offset)+16); err != nil {
		return nil, err
	}
	if crc32.Checksum(payload, castagnoli) != header.Checksum {
		return nil, fmt.Errorf("invalid chunk checksum at offset %d", offset)
	}
	return payload, nil
}

func decodeChunkHeader(buf []byte) chunkHeader {
	if binary.LittleEndian.Uint32(buf) == streamMagic {
		size := binary.LittleEndian.Uint64(buf[8:])
		if size <= math.MaxUint32 || size > maxSnapshotSize {
			return chunkHeader{}
		}
		return chunkHeader{Magic: chunkMagic, Kind: chunkTypeSnapshot, Version: formatVersion, PayloadLen: size, Checksum: binary.LittleEndian.Uint32(buf[4:])}
	}
	return chunkHeader{
		Magic:      binary.LittleEndian.Uint32(buf[0:4]),
		Kind:       binary.LittleEndian.Uint16(buf[4:6]),
		Version:    binary.LittleEndian.Uint16(buf[6:8]),
		PayloadLen: uint64(binary.LittleEndian.Uint32(buf[8:12])),
		Checksum:   binary.LittleEndian.Uint32(buf[12:16]),
	}
}

// detectStaleRelocationPrefix identifies the specific interrupted legacy
// catalog migration that duplicated the first chunk page at page 3. The
// detector is deliberately conservative: it requires a page-aligned
// post-page-3 snapshot, repeated page contents, a valid WAL prefix, and a
// WAL chunk whose payload crosses the repeated page boundary with a failed
// chunk CRC. A normal catalog page, a truncated final WAL chunk, and any
// prefix containing graph or edge-kind frames are not classified as this
// case, because silently skipping those bytes could lose topology.
func (e *Engine) detectStaleRelocationPrefix(meta *metaPage) (bool, error) {
	if meta == nil || meta.SnapshotLength == 0 || meta.SnapshotOffset < uint64(4*pageSize) || meta.SnapshotOffset%uint64(pageSize) != 0 {
		return false, nil
	}
	stat, err := e.file.Stat()
	if err != nil {
		return false, err
	}
	if meta.SnapshotOffset > uint64(stat.Size()) {
		return false, nil
	}

	first := make([]byte, pageSize)
	if n, err := e.file.ReadAt(first, int64(3*pageSize)); err != nil {
		if errors.Is(err, io.EOF) && n == 0 {
			return false, nil
		}
		return false, err
	} else if n != len(first) {
		return false, io.ErrUnexpectedEOF
	}
	if binary.LittleEndian.Uint32(first[:4]) != chunkMagic {
		return false, nil
	}

	// Every page from the stale prefix through the page before the selected
	// snapshot must be identical. This is the signature of the old
	// read-tail/write-at+page relocation being applied repeatedly.
	for offset := uint64(4 * pageSize); offset < meta.SnapshotOffset; offset += uint64(pageSize) {
		page := make([]byte, pageSize)
		if n, err := e.file.ReadAt(page, int64(offset)); err != nil {
			return false, err
		} else if n != len(page) {
			return false, io.ErrUnexpectedEOF
		}
		if !bytes.Equal(first, page) {
			return false, nil
		}
	}

	// The first copied page must contain a valid chunk prefix followed by a
	// WAL header whose payload extends into the next copied page and whose
	// checksum does not match the bytes available in the stale page. Validate
	// every complete WAL frame before that boundary and reject graph frames,
	// which cannot safely be skipped because graph topology is external to the
	// record snapshot.
	var foundWAL, foundBoundary bool
	for relative := 0; relative+16 <= len(first); {
		header := decodeChunkHeader(first[relative : relative+16])
		if header.Magic != chunkMagic || header.Version == 0 || header.Version > formatVersion || header.PayloadLen > maxChunkSize {
			return false, nil
		}
		end := relative + 16 + int(header.PayloadLen)
		if end > len(first) {
			if header.Kind != chunkTypeWAL {
				return false, nil
			}
			available := first[relative+16:]
			if crc32.Checksum(available, castagnoli) == header.Checksum {
				return false, nil
			}
			foundBoundary = true
			break
		}
		payload := first[relative+16 : end]
		if header.Kind == chunkTypeWAL {
			foundWAL = true
			if crc32.Checksum(payload, castagnoli) != header.Checksum {
				return false, nil
			}
			record, err := decodeWALRecord(payload)
			if err != nil || record.Header.LSN > meta.LastAppliedLSN {
				return false, nil
			}
			switch record.Header.RecordType {
			case recordTypeGraphEdgeAdd, recordTypeGraphEdgeRemove,
				recordTypeGraphNodeDrop, recordTypeGraphVertexLabel,
				recordTypeEdgeKindCreate:
				return false, nil
			}
		}
		relative = end
	}
	return foundWAL && foundBoundary, nil
}

func (e *Engine) replayWAL(lastApplied uint64) error {
	return e.replayWALFrom(lastApplied, int64(3*pageSize))
}

// replayWALFrom replays complete chunks beginning at startOffset. The
// ordinary format starts scanning at page 3. Recovery of a known interrupted
// legacy catalog relocation may start at the end of the selected snapshot,
// after validating that the bytes before it are stale and not live WAL.
func (e *Engine) replayWALFrom(lastApplied uint64, startOffset int64) error {
	stat, err := e.file.Stat()
	if err != nil {
		return err
	}
	return e.replayWALRange(lastApplied, startOffset, stat.Size())
}

func (e *Engine) replayWALRange(lastApplied uint64, startOffset, fileSize int64) error {
	offset := startOffset
	started := false
	pending := make(map[uint64][]walRecord)
	touchedCollections := make(map[string]struct{})
	deltaProvider, _ := e.indexProvider.(IncrementalIndexRecoveryProvider)

	reader := replayReader{file: e.file, end: fileSize}
	var headerBuf [16]byte
	for fileSize >= 16 && offset >= 0 && offset <= fileSize-16 {
		if err := reader.read(headerBuf[:], offset, false); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return err
		}
		chunk := decodeChunkHeader(headerBuf[:])
		if chunk.Magic != chunkMagic {
			// Page 3 is the fixed catalog page for normal checkpoints. The
			// first appended chunk starts at page 4, while compacted files
			// place the snapshot at page 3. Skip reserved non-chunk pages
			// only before the first chunk; a gap after WAL begins indicates
			// the end of the append stream.
			// A catalog-page reservation or a legacy file migration may
			// leave zero padding between chunks. If the scan stopped in the
			// middle of such a gap, align to the next page before deciding
			// that the append stream has ended.
			if rem := offset % int64(pageSize); rem != 0 {
				offset += int64(pageSize) - rem
				continue
			}
			if !started {
				offset += int64(pageSize)
				continue
			}
			break
		}
		started = true
		if chunk.PayloadLen > chunkLimit(chunk.Kind) {
			if chunk.Kind != chunkTypeWAL {
				break
			}
			return fmt.Errorf("chunk size %d exceeds limit %d during replay", chunk.PayloadLen, maxChunkSize)
		}
		chunkEnd := offset + 16 + int64(chunk.PayloadLen)
		if chunkEnd < offset || chunkEnd > fileSize {
			// A live copier or interrupted append may stop inside the final
			// chunk. No complete commit frame exists beyond this boundary.
			break
		}

		// Skip non-WAL chunks. Snapshot and index chunks are validated
		// by recoverSnapshot / loadIndexes before replayWAL runs;
		// re-validating them here is redundant and fatal on legitimate
		// corruption that those paths already handle gracefully.
		if chunk.Kind != chunkTypeWAL {
			offset = chunkEnd
			continue
		}

		payload := make([]byte, chunk.PayloadLen)
		if err := reader.read(payload, offset+16, true); err != nil {
			return err
		}
		calculated := crc32.Checksum(payload, castagnoli)
		if calculated != chunk.Checksum {
			return fmt.Errorf(
				"invalid chunk checksum during replay at offset %d (kind=%d version=%d payload=%d stored=%08x calculated=%08x)",
				offset, chunk.Kind, chunk.Version, chunk.PayloadLen, chunk.Checksum, calculated,
			)
		}

		record, err := decodeWALRecord(payload)
		if err != nil {
			return err
		}
		if record.Header.LSN <= lastApplied {
			// The state snapshot covers record/catalog mutations through
			// lastApplied, but graph topology is owned by an external graph
			// target and is intentionally not part of the storage snapshot.
			// Keep graph frames from pre-checkpoint transactions so they can
			// be deferred and replayed when Collection.SetGraph is called.
			// Likewise, the temporal commit catalog is rebuilt from commit
			// payloads even when the corresponding data frames are already in
			// the snapshot.
			switch record.Header.RecordType {
			case recordTypeTxBegin:
				pending[record.Header.TxID] = []walRecord{record}
			case recordTypeGraphEdgeAdd, recordTypeGraphEdgeRemove,
				recordTypeGraphNodeDrop, recordTypeGraphVertexLabel:
				pending[record.Header.TxID] = append(pending[record.Header.TxID], record)
			case recordTypeTxCommit:
				frames := append(pending[record.Header.TxID], record)
				if err := e.replayCommittedGraphFrames(frames); err != nil {
					return err
				}
				if commitPayload, ok := decodeTxCommitPayload(record.Payload); ok {
					e.recordCommitLocked(record.Header.LSN, commitPayload.Timestamp)
				}
				// The record state itself is already covered by the selected
				// snapshot, but this committed WAL frame still had to be
				// inspected to rebuild temporal/graph recovery state.
				e.replayedTxs++
				delete(pending, record.Header.TxID)
			case recordTypeTxAbort:
				delete(pending, record.Header.TxID)
			}
			offset = chunkEnd
			continue
		}
		switch record.Header.RecordType {
		case recordTypeTxBegin:
			pending[record.Header.TxID] = []walRecord{record}
		case recordTypeTxCommit:
			frames := append(pending[record.Header.TxID], record)
			if err := e.applyCommittedFrames(frames, touchedCollections, deltaProvider); err != nil {
				return err
			}
			// Rebuild commit catalog: extract timestamp from TxCommit payload.
			if payload, ok := decodeTxCommitPayload(record.Payload); ok {
				e.recordCommitLocked(record.Header.LSN, payload.Timestamp)
			}
			e.replayedTxs++
			if record.Header.LSN > e.lastLSN.Load() {
				e.lastLSN.Store(record.Header.LSN)
			}
			if record.Header.TxID > e.lastTxID.Load() {
				e.lastTxID.Store(record.Header.TxID)
			}
			delete(pending, record.Header.TxID)
		case recordTypeTxAbort:
			e.discardedTxs++
			if record.Header.LSN > e.lastLSN.Load() {
				e.lastLSN.Store(record.Header.LSN)
			}
			if record.Header.TxID > e.lastTxID.Load() {
				e.lastTxID.Store(record.Header.TxID)
			}
			delete(pending, record.Header.TxID)
		default:
			pending[record.Header.TxID] = append(pending[record.Header.TxID], record)
		}
		offset = chunkEnd
	}
	e.discardedTxs += uint64(len(pending))
	if e.indexProvider != nil {
		for name := range touchedCollections {
			collection := e.state.Collections[name]
			if collection == nil || collection.Deleted {
				if discarder, ok := e.indexProvider.(interface{ DiscardIndex(string) }); ok {
					discarder.DiscardIndex(name)
				}
				continue
			}
			if err := e.rebuildCollectionIndexFromRecords(name, collection); err != nil {
				return fmt.Errorf("rebuild replayed index %s: %w", name, err)
			}
		}
	}

	return nil
}

// replayCommittedGraphFrames replays only graph operations from a committed
// transaction. Record and collection frames at or below a checkpoint frontier
// are already represented by the recovered snapshot, while graph topology is
// maintained by an external per-collection graph and must still be rebuilt.
func (e *Engine) replayCommittedGraphFrames(frames []walRecord) error {
	if len(frames) == 0 {
		return nil
	}
	commitLSN := frames[len(frames)-1].Header.LSN
	for _, record := range frames {
		var err error
		switch record.Header.RecordType {
		case recordTypeGraphEdgeAdd:
			err = e.replayGraphEdgeAdd(record, commitLSN)
		case recordTypeGraphEdgeRemove:
			err = e.replayGraphEdgeRemove(record, commitLSN)
		case recordTypeGraphNodeDrop:
			err = e.replayGraphNodeDrop(record, commitLSN)
		case recordTypeGraphVertexLabel:
			err = e.replayGraphVertexLabel(record, commitLSN)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func decodeWALHeader(payload []byte) walFrameHeader {
	return walFrameHeader{
		Magic:      binary.LittleEndian.Uint32(payload[0:4]),
		Version:    binary.LittleEndian.Uint16(payload[4:6]),
		RecordType: binary.LittleEndian.Uint16(payload[6:8]),
		LSN:        binary.LittleEndian.Uint64(payload[8:16]),
		TxID:       binary.LittleEndian.Uint64(payload[16:24]),
		PrevLSN:    binary.LittleEndian.Uint64(payload[24:32]),
		PayloadLen: binary.LittleEndian.Uint32(payload[32:36]),
		Checksum:   binary.LittleEndian.Uint32(payload[36:40]),
	}
}

func decodeWALRecord(payload []byte) (walRecord, error) {
	if len(payload) < 40 {
		return walRecord{}, fmt.Errorf("wal payload too small")
	}
	header := decodeWALHeader(payload)
	body := payload[40:]
	if uint32(len(body)) != header.PayloadLen {
		return walRecord{}, fmt.Errorf("wal payload length mismatch")
	}
	if crc32.Checksum(body, castagnoli) != header.Checksum {
		return walRecord{}, fmt.Errorf("invalid wal frame checksum")
	}
	if header.RecordType == recordTypeRecordPut && len(body) > 0 && body[0] == packedPut {
		decoded, err := expandPackedPut(body)
		if err != nil {
			return walRecord{}, err
		}
		body = decoded
		header.PayloadLen = uint32(len(body))
		header.Checksum = crc32.Checksum(body, castagnoli)
	}
	return walRecord{Header: header, Payload: body}, nil
}

func (e *Engine) applyCommittedFrames(
	frames []walRecord,
	touchedCollections map[string]struct{},
	deltaProvider IncrementalIndexRecoveryProvider,
) error {
	commitLSN := frames[len(frames)-1].Header.LSN
	if err := expandRepeatPrefixes(frames); err != nil {
		return err
	}
	if e.demand != nil {
		for _, frame := range frames {
			if frame.Header.RecordType != recordTypeRecordPut && frame.Header.RecordType != recordTypeRecordDelete {
				continue
			}
			m, err := decodeChangeRecord(frame)
			if err != nil {
				return err
			}
			if err = e.seedRow(m.Collection, m.ID); err != nil {
				return err
			}
		}
	}
	if err := e.replayChanges(frames); err != nil {
		return err
	}
	for _, record := range frames {
		switch record.Header.RecordType {
		case recordTypeGraphIDReserve:
			if len(record.Payload) != 8 {
				return fmt.Errorf("invalid graph ID reservation")
			}
			next := binary.LittleEndian.Uint64(record.Payload)
			if next > e.state.NextGraphNodeID {
				e.state.NextGraphNodeID = next
				e.nextGraphNodeID.Store(next)
			}
		case recordTypeOrdinalReserve:
			if len(record.Payload) < 4 {
				return fmt.Errorf("invalid ordinal reservation")
			}
			next := binary.LittleEndian.Uint32(record.Payload[:4])
			if col := e.state.Collections[string(record.Payload[4:])]; col != nil && next > col.NextOrdinal {
				col.NextOrdinal = next
				if next > 0 {
					advanceReservedOrdinal(col, next-1)
				}
			}
		case recordTypeCollectionCreate:
			payload, err := decodeCollectionCreatePayloadBinary(record.Payload)
			if err != nil {
				return err
			}
			previous := e.state.Collections[payload.Name]
			created := previous == nil || previous.Deleted
			e.applyCreateCollection(payload.Name, payload.Config, record.Header.LSN)
			if !created {
				continue
			}
			if deltaProvider == nil || !deltaProvider.CanApplyIndexDeltas(payload.Name, &payload.Config) {
				touchedCollections[payload.Name] = struct{}{}
				continue
			}
			deltaProvider.DiscardIndex(payload.Name)
			collection := e.state.Collections[payload.Name]
			if err := e.rebuildCollectionIndexFromRecords(payload.Name, collection); err != nil {
				return fmt.Errorf("initialize replayed index %s at LSN %d: %w", payload.Name, record.Header.LSN, err)
			}
		case recordTypeCollectionDelete:
			payload, err := decodeCollectionDeletePayloadBinary(record.Payload)
			if err != nil {
				return err
			}
			collection := e.state.Collections[payload.Name]
			deleted := collection != nil && !collection.Deleted
			var config *storage.CollectionConfig
			if collection != nil {
				config = &collection.Config
			}
			e.applyDeleteCollection(payload.Name, record.Header.LSN)
			if !deleted {
				continue
			}
			if deltaProvider == nil || !deltaProvider.CanApplyIndexDeltas(payload.Name, config) {
				touchedCollections[payload.Name] = struct{}{}
				continue
			}
			deltaProvider.DiscardIndex(payload.Name)
		case recordTypeCollectionStats:
			payload, err := decodeCollectionStatsPayloadBinary(record.Payload)
			if err != nil {
				return err
			}
			e.applyCollectionCostModelStats(payload.Name, payload.Stats)
		case recordTypeSQLCatalog:
			e.applySQLCatalog(record.Payload, commitLSN)
		case recordTypeCollectionConfig:
			payload, err := decodeCollectionCreatePayloadBinary(record.Payload)
			if err != nil {
				return err
			}
			e.applyCollectionConfig(payload.Name, payload.Config, record.Header.LSN)
		case recordTypeEdgeKindCreate:
			payload, err := decodeEdgeKindCreatePayload(record.Payload)
			if err != nil {
				return err
			}
			e.applyEdgeKindCreate(payload.Name, payload.Kind, payload.Undirected)
		case recordTypeRecordPut:
			payload, err := e.replayPut(record.Payload)
			if err != nil {
				return err
			}
			collection := e.state.Collections[payload.Collection]
			if collection == nil || collection.Deleted {
				return fmt.Errorf("collection %s not found during index delta replay", payload.Collection)
			}
			previous := collection.record(payload.ID, &recordValue{})
			replace := previous != nil && !previous.Deleted
			var previousOrdinal uint32
			if replace {
				previousOrdinal = previous.Ordinal
			}
			if err := e.applyRecordPut(payload, commitLSN); err != nil {
				return err
			}
			if deltaProvider == nil || !deltaProvider.CanApplyIndexDeltas(payload.Collection, &collection.Config) {
				touchedCollections[payload.Collection] = struct{}{}
				continue
			}
			// Once a delta fails, stop applying further deltas to this
			// collection. The durable record state is authoritative and the
			// complete derived index is rebuilt after WAL replay. This keeps a
			// stale/corrupt index snapshot from making the whole database fail
			// to open.
			if _, rebuilding := touchedCollections[payload.Collection]; rebuilding {
				continue
			}
			current := collection.record(payload.ID, &recordValue{})
			entry := &index.VectorEntry{
				ID:       payload.ID,
				Vector:   current.readVector(),
				Metadata: current.readMetadata(),
				Version:  current.Version,
				Ordinal:  current.Ordinal,
			}
			if err := deltaProvider.ApplyIndexPut(payload.Collection, entry, replace, previousOrdinal, &collection.Config); err != nil {
				touchedCollections[payload.Collection] = struct{}{}
				deltaProvider.DiscardIndex(payload.Collection)
				continue
			}
			e.replayedIndexPuts++
		case recordTypeRecordDelete:
			payload, err := decodeRecordDeletePayloadBinary(record.Payload)
			if err != nil {
				return err
			}
			collection := e.state.Collections[payload.Collection]
			var (
				ordinal uint32
				present bool
			)
			if collection != nil && !collection.Deleted {
				current := collection.record(payload.ID, &recordValue{})
				if current != nil && !current.Deleted {
					ordinal = current.Ordinal
					present = true
				}
			}
			e.applyRecordDelete(payload.Collection, payload.ID, commitLSN)
			if !present {
				continue
			}
			if deltaProvider == nil || !deltaProvider.CanApplyIndexDeltas(payload.Collection, &collection.Config) {
				touchedCollections[payload.Collection] = struct{}{}
				continue
			}
			if _, rebuilding := touchedCollections[payload.Collection]; rebuilding {
				continue
			}
			if err := deltaProvider.ApplyIndexDelete(payload.Collection, payload.ID, ordinal, &collection.Config); err != nil {
				touchedCollections[payload.Collection] = struct{}{}
				deltaProvider.DiscardIndex(payload.Collection)
				continue
			}
			e.replayedIndexDeletes++
		case recordTypeGraphEdgeAdd:
			if err := e.replayGraphEdgeAdd(record, commitLSN); err != nil {
				return err
			}
		case recordTypeGraphEdgeRemove:
			if err := e.replayGraphEdgeRemove(record, commitLSN); err != nil {
				return err
			}
		case recordTypeGraphNodeDrop:
			if err := e.replayGraphNodeDrop(record, commitLSN); err != nil {
				return err
			}
		case recordTypeGraphVertexLabel:
			if err := e.replayGraphVertexLabel(record, commitLSN); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *Engine) applyCollectionCostModelStats(name string, stats []byte) {
	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return
	}
	collection.Config.CostModelStats = append(collection.Config.CostModelStats[:0], stats...)
}

func (e *Engine) applyEdgeKindCreate(name string, kind uint8, undirected bool) {
	if e.state.EdgeKinds == nil {
		e.state.EdgeKinds = make(map[string]uint8)
	}
	if e.state.UndirectedEdgeKinds == nil {
		e.state.UndirectedEdgeKinds = make(map[string]bool)
	}
	e.state.EdgeKinds[name] = kind
	if undirected {
		e.state.UndirectedEdgeKinds[name] = true
	} else {
		delete(e.state.UndirectedEdgeKinds, name)
	}
}

func (e *Engine) applyCreateCollection(name string, config storage.CollectionConfig, lsn uint64) {
	if collection := e.state.Collections[name]; collection != nil && !collection.Deleted {
		return
	}
	newCol := &persistedCollection{
		ID:         e.state.NextCollectionID,
		Config:     config,
		CreatedLSN: lsn,
		UpdatedLSN: lsn,
		Records:    make(map[string]*recordValue),
	}
	newCol.ensureTextIndexes()
	e.state.Collections[name] = newCol
	if e.collectionsByID == nil {
		e.collectionsByID = make(map[uint64]string)
	}
	e.collectionsByID[newCol.ID] = name
	e.state.NextCollectionID++
}

func (e *Engine) applyCollectionConfig(name string, config storage.CollectionConfig, lsn uint64) {
	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return
	}
	collection.Config = config
	collection.secondaryChanges = nil
	collection.textIndexes = nil
	collection.ensureTextIndexes()
	collection.UpdatedLSN = lsn
}

func (e *Engine) applyDeleteCollection(name string, lsn uint64) {
	if collection := e.state.Collections[name]; collection != nil {
		collection.Deleted = true
		collection.UpdatedLSN = lsn
		// Tombstone all GraphNodeIDs in the deleted collection.
		if e.reverseDir != nil {
			for _, rec := range collection.allRecords {
				if rec != nil && rec.GraphNodeID != 0 {
					e.rememberTombstonedGraphNodeID(rec.GraphNodeID)
					_ = e.reverseDir.tombstone(rec.GraphNodeID)
				}
			}
		}
		// The collection remains in the persisted state as a tombstone until
		// the next compaction/checkpoint, but its live vectors are about to be
		// unmapped below. Clear those borrowed mmap views before serializing
		// the tombstoned collection; otherwise a close-time checkpoint can
		// dereference freed memory while encoding the snapshot.
		for _, rec := range collection.Records {
			if rec != nil {
				rec.pending, rec.pages = nil, nil
				rec.Vector = nil
				rec.Metadata, rec.labelSlot = nil, 0
			}
		}
		// Remove from reverse-lookup map.
		delete(e.collectionsByID, collection.ID)
		// Free all off-heap vector slots. Individual deallocation is
		// unnecessary: Free() releases all mmap'd slabs at once.
		collection.freeVectorSFLs()
	}
}

// rememberTombstonedGraphNodeID persists the fact that a durable graph-node
// identity was retired even if its record is later reinserted under a new
// identity. The reverse directory is rebuilt from snapshots on reopen, so
// this history must live in the snapshot as well as in the in-memory map.
func (e *Engine) rememberTombstonedGraphNodeID(id uint64) {
	if id == 0 {
		return
	}
	for _, existing := range e.state.TombstonedGraphNodeIDs {
		if existing == id {
			return
		}
	}
	e.state.TombstonedGraphNodeIDs = append(e.state.TombstonedGraphNodeIDs, id)
}

func (e *Engine) applyRecordPut(payload recordPutPayload, lsn uint64) error {
	return e.applyRecordPutFields(payload.Collection, payload.ID, payload.Ordinal, payload.GraphNodeID, payload.Vector, cloneMetadata(payload.Metadata), lsn, false)
}

// sflMetadataOverhead is the minimum reserved bytes at the start of each
// ShardedFreeList slot. The memory package's SFL metadata occupies offsets
// 0–43 (Hyaline chain at 0/8/16/24/32, structIdx+shardIdx at 40); rounded
// up to the nearest 8-byte boundary: 48.
const sflMetadataOverhead = 48

const (
	vectorSFLSegmentSlabSize           = uint64(2 * 1024 * 1024)
	vectorSFLSegmentMaxBytes           = uint64(8 * 1024 * 1024 * 1024)
	vectorSFLSegmentMaxGenerationBytes = uint64(32 * 1024 * 1024)
	vectorSFLGenerationBytesPerSlot    = uint64(8)
)

// vectorSegmentPoolSize bounds one fixed-capacity SFL segment by both payload
// bytes and its capacity-proportional generation table. Collection growth is
// represented by another segment, preserving ShardedFreeList's fixed-pool
// semantics and all of its lock-free/Hyaline invariants.
func (c *persistedCollection) vectorSegmentPoolSize(slotSize uint64) (uint64, error) {
	if slotSize == 0 || slotSize > vectorSFLSegmentSlabSize {
		return 0, fmt.Errorf("vector slot size %d is outside segment slab size %d", slotSize, vectorSFLSegmentSlabSize)
	}
	slotsPerSlab := vectorSFLSegmentSlabSize / slotSize
	if slotsPerSlab == 0 {
		return 0, fmt.Errorf("vector slot size %d leaves no slots per slab", slotSize)
	}
	targetSlots := vectorSFLSegmentMaxGenerationBytes / vectorSFLGenerationBytesPerSlot
	if byBytes := vectorSFLSegmentMaxBytes / slotSize; byBytes < targetSlots {
		targetSlots = byBytes
	}
	if c.Config.RawStoreCap > 0 && uint64(c.Config.RawStoreCap) < targetSlots {
		targetSlots = uint64(c.Config.RawStoreCap)
	}
	if targetSlots == 0 {
		targetSlots = 1
	}
	slabCount := (targetSlots + slotsPerSlab - 1) / slotsPerSlab
	if maxSlabs := vectorSFLSegmentMaxBytes / vectorSFLSegmentSlabSize; slabCount > maxSlabs {
		slabCount = maxSlabs
	}
	return slabCount * vectorSFLSegmentSlabSize, nil
}

type vectorSegment struct {
	*memory.ShardedFreeList
	slotBytes int
}

func (s vectorSegment) release(base *byte) error {
	// The segment owns the allocation until Deallocate. Use its original
	// aligned slot size including the allocator's metadata prefix.
	return s.Deallocate(unsafe.Slice(base, s.slotBytes))
}

func (c *persistedCollection) newVectorSFLSegment() (vectorSegment, error) {
	slotSize := uint64(sflMetadataOverhead + c.Config.Dimension*4)
	slotSize = (slotSize + 7) &^ 7 // 8-byte alignment
	poolSize, err := c.vectorSegmentPoolSize(slotSize)
	if err != nil {
		return vectorSegment{}, err
	}
	sfl, err := memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  poolSize,
		SlotSize:  slotSize,
		SlabSize:  vectorSFLSegmentSlabSize,
		SlabCount: 1,
	}, 64, 8)
	if err != nil {
		return vectorSegment{}, err
	}
	// The allocator can round the requested width up to its own alignment.
	return vectorSegment{sfl, int(sfl.Stats().SlotSize)}, nil
}

// initVectorSFL lazily initializes the ShardedFreeList for off-heap vector storage.
func (c *persistedCollection) initVectorSFL() error {
	if len(c.vectorSFLs) != 0 {
		return nil
	}
	sfl, err := c.newVectorSFLSegment()
	if err != nil {
		return fmt.Errorf("init vector SFL: %w", err)
	}
	c.vectorSFLs = []vectorSegment{sfl}
	c.vectorSlots = make([]*byte, nextOrdinalCapacity(0, 16))
	c.vectorSlotSegments = make([]uint32, len(c.vectorSlots))
	return nil
}

// storeVectorOffHeap allocates an SFL slot, copies vector data into it, and
// returns a []float32 view of the off-heap slot. frees any previous slot at ordinal.
func (c *persistedCollection) storeVectorOffHeap(ordinal uint32, vector []float32) ([]float32, error) {
	if len(vector) != c.Config.Dimension {
		return nil, fmt.Errorf("vector dimension %d != collection dimension %d", len(vector), c.Config.Dimension)
	}
	// Metadata-only rows have no vector payload or slot to reclaim.
	if c.Config.Dimension == 0 {
		return nil, nil
	}
	if err := c.initVectorSFL(); err != nil {
		return nil, err
	}
	// Grow vectorSlots if needed.
	if int(ordinal) >= len(c.vectorSlots) {
		grown := make([]*byte, nextOrdinalCapacity(len(c.vectorSlots), int(ordinal)+1))
		copy(grown, c.vectorSlots)
		c.vectorSlots = grown
		segments := make([]uint32, len(grown))
		copy(segments, c.vectorSlotSegments)
		c.vectorSlotSegments = segments
	}
	// Free previous slot if replacing.
	if existing := c.vectorSlots[ordinal]; existing != nil {
		segment := c.vectorSlotSegments[ordinal]
		if int(segment) >= len(c.vectorSFLs) {
			return nil, fmt.Errorf("vector slot %d references missing segment %d", ordinal, segment)
		}
		if err := c.vectorSFLs[segment].release(existing); err != nil {
			return nil, fmt.Errorf("free replaced vector slot: %w", err)
		}
		c.vectorSlots[ordinal] = nil
	}
	segment := -1
	var slot []byte
	var err error
	// Prefer the newest segment for locality, but reuse free slots in older
	// segments before growing the chain after updates or deletes.
	for i := len(c.vectorSFLs) - 1; i >= 0; i-- {
		slot, err = c.vectorSFLs[i].Allocate()
		if err == nil {
			segment = i
			break
		}
		if err != memory.ErrFreelistExhausted {
			return nil, fmt.Errorf("allocate vector slot: %w", err)
		}
	}
	if segment < 0 {
		next, newErr := c.newVectorSFLSegment()
		if newErr != nil {
			return nil, fmt.Errorf("grow vector SFL segment: %w", newErr)
		}
		c.vectorSFLs = append(c.vectorSFLs, next)
		segment = len(c.vectorSFLs) - 1
		slot, err = next.Allocate()
	}
	if err != nil {
		return nil, fmt.Errorf("allocate vector slot: %w", err)
	}
	// Copy vector bytes after the SFL metadata prefix.
	data := slot[sflMetadataOverhead:]
	if len(vector) > 0 {
		copy(data, unsafe.Slice((*byte)(unsafe.Pointer(&vector[0])), len(vector)*4))
	}
	c.vectorSlots[ordinal] = unsafe.SliceData(slot)
	c.vectorSlotSegments[ordinal] = uint32(segment)
	return unsafe.Slice((*float32)(unsafe.Pointer(&data[0])), c.Config.Dimension), nil
}

// freeVectorSlot returns a vector's off-heap slot to the SFL.
func (c *persistedCollection) freeVectorSlot(ordinal uint32) {
	if int(ordinal) >= len(c.vectorSlots) || int(ordinal) >= len(c.vectorSlotSegments) {
		return
	}
	if slot := c.vectorSlots[ordinal]; slot != nil {
		segment := c.vectorSlotSegments[ordinal]
		if int(segment) >= len(c.vectorSFLs) {
			return
		}
		_ = c.vectorSFLs[segment].release(slot)
		c.vectorSlots[ordinal] = nil
	}
}

func (c *persistedCollection) freeVectorSFLs() {
	c.freeGraphColumns()
	for _, sfl := range c.vectorSFLs {
		if sfl.ShardedFreeList != nil {
			_ = sfl.Free()
		}
	}
	c.vectorSFLs = nil
	c.vectorSlots = nil
	c.vectorSlotSegments = nil
}

// Allocate short histories from bounded blocks of 1, 2, 4 or 8 slots.
// Cap every slice at its own boundary. Clearing retired slots releases
// payloads even while adjacent histories keep the block live.
func (c *persistedCollection) archive(id string, v recordVersion) {
	if c.HistoricalVersions == nil {
		c.HistoricalVersions = make(map[string][]recordVersion)
	}
	old := c.HistoricalVersions[id]
	if len(old) == cap(old) && len(old) < 8 && c.Config.Dimension == 0 && len(c.HistoricalVersions) >= 128 {
		class := bits.Len(uint(len(old)))
		width := 1 << class
		block := c.historyFree[class]
		if len(block) == 0 {
			block = make([]recordVersion, 256)
		}
		next := block[: len(old)+1 : width]
		copy(next, old)
		next[len(old)] = v
		c.HistoricalVersions[id] = next
		c.historyFree[class] = block[width:]
		if len(c.historyFree[class]) == 0 {
			c.historyFree[class] = nil
		}
		clear(old)
		return
	}
	c.HistoricalVersions[id] = append(old, v)
	if len(old) == cap(old) && len(old) <= 8 {
		clear(old)
	}
}

// applyRecordPutFields takes ownership of metadata. Callers must isolate it from user input.
func (e *Engine) applyRecordPutFields(collectionName, id string, ordinal uint32, graphNodeID uint64, vector []float32, metadata map[string]interface{}, lsn uint64, reversePublished bool) error {
	collection := e.state.Collections[collectionName]
	if collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found during replay", collectionName)
	}
	// Base-row mutations invalidate optimizer statistics. The payload is cleared
	// in the same replay path, so recovered databases cannot use a snapshot
	// known to predate a committed write.
	collection.Config.CostModelStats = nil
	current := collection.mutableRecord(id)
	if current == nil {
		if len(collection.recordTail) > 0 {
			current = &collection.recordTail[0]
			collection.recordTail = collection.recordTail[1:]
		} else {
			current = new(recordValue)
		}
		*current = recordValue{
			Version:    1,
			CreatedLSN: lsn,
			Ordinal:    ordinal,
		}
		collection.Records[id] = current
		collection.LiveCount++
	} else if current.Deleted {
		current.Deleted = false
		current.CreatedLSN = lsn
		current.Version++
		collection.LiveCount++
	} else {
		// Archive the current version as a historical snapshot before
		// overwriting. The historical version is visible for LSNs
		// [current.CreatedLSN, lsn).
		archived := recordVersion{
			Metadata: current.readMetadata(),
			Vector:   cloneVector(current.readVector()),
			BeginLSN: current.CreatedLSN,
			EndLSN:   lsn,
			Ordinal:  current.Ordinal,
		}
		collection.archive(id, archived)
		for _, x := range collection.textIndexes {
			x.Remove(current.Ordinal, id, archived.Metadata)
		}
		current.CreatedLSN = lsn
		current.Version++
	}
	if next := ordinal + 1; next > collection.NextOrdinal {
		collection.NextOrdinal = next
	}
	advanceReservedOrdinal(collection, ordinal)
	ensureOrdinalSlot(collection, current.Ordinal, id)
	// Store vector off-heap via ShardedFreeList.
	owned, err := collection.storeVectorOffHeap(current.Ordinal, vector)
	if err != nil {
		return fmt.Errorf("store vector off-heap: %w", err)
	}
	current.pending, current.pages = nil, nil
	current.payloadSize = 0
	current.Vector = owned
	current.Metadata, current.labelSlot = collection.labels.intern(metadata)
	for _, x := range collection.textIndexes {
		x.Add(current.Ordinal, id, current.Metadata)
	}
	collection.invalidateNumber(current.GraphNodeID)
	collection.observeGraphRow(vector, metadata)
	collection.indexNumbers(graphNodeID, current.Ordinal, metadata)
	current.GraphNodeID = graphNodeID
	current.UpdatedLSN = lsn
	collection.secondaryChanged(lsn, current.Ordinal)
	collection.UpdatedLSN = lsn
	// During WAL replay, reserve the replayed ID in the
	// allocator and populate the reverse directory so subsequent delete
	// operations can tombstone the correct ID. Replayed GraphNodeIDs must
	// never be reused: the durable WAL is authoritative for allocation.
	if !reversePublished && graphNodeID != 0 {
		if graphNodeID >= e.state.NextGraphNodeID {
			e.state.NextGraphNodeID = graphNodeID + 1
		}
		if e.reverseDir != nil {
			_ = e.reverseDir.put(graphNodeID, reverseEntry{
				collectionID: uint64(collection.ID),
				ordinal:      ordinal,
				tombstone:    false,
			})
		}
	}
	return nil
}

func ensureOrdinalSlot(collection *persistedCollection, ordinal uint32, id string) {
	if collection.demand != nil || collection.runs.count != 0 {
		collection.changedOrdinals[ordinal] = id
		return
	}
	if int(ordinal) >= len(collection.ordinalToID) {
		grown := make([]string, nextOrdinalCapacity(len(collection.ordinalToID), int(ordinal)+1))
		copy(grown, collection.ordinalToID)
		collection.ordinalToID = grown
	}
	collection.ordinalToID[ordinal] = id
}

// reserveOrdinal allocates from the same monotonic counter used by direct
// collection writes. It may be called while the engine is only RLocked: the
// atomic CAS is the serialization point shared by concurrent transactions and
// direct writes. Aborted reservations intentionally leave gaps.
func reserveOrdinal(collection *persistedCollection) (uint32, error) {
	return reserveOrdinalWithTrace(collection, traceEnabled())
}

func reserveOrdinalWithTrace(collection *persistedCollection, trace bool) (uint32, error) {
	if collection == nil {
		return 0, fmt.Errorf("collection is nil")
	}
	for {
		current := collection.reservedNextOrdinal.Load()
		if current == ^uint32(0) {
			return 0, fmt.Errorf("ordinal space exhausted")
		}
		if collection.reservedNextOrdinal.CompareAndSwap(current, current+1) {
			if trace {
				log.Printf("singlefile: reserved ordinal %d (frontier was %d)", current, current)
			}
			return current, nil
		}
	}
}

// advanceReservedOrdinal raises the shared reservation frontier without ever
// moving it backward. Replay and transactional commit both call this because
// they may apply an ordinal allocated by another write path.
func advanceReservedOrdinal(collection *persistedCollection, ordinal uint32) {
	if collection == nil {
		return
	}
	next := ordinal + 1
	if next == 0 { // uint32 overflow; the allocator will reject future writes.
		return
	}
	for {
		current := collection.reservedNextOrdinal.Load()
		if current >= next || collection.reservedNextOrdinal.CompareAndSwap(current, next) {
			return
		}
	}
}

func ensureOrdinalCapacity(collection *persistedCollection, minSize int) {
	if collection == nil || collection.demand != nil || collection.runs.count != 0 || minSize <= len(collection.ordinalToID) {
		return
	}
	grown := make([]string, nextOrdinalCapacity(len(collection.ordinalToID), minSize))
	copy(grown, collection.ordinalToID)
	collection.ordinalToID = grown
}

func nextOrdinalCapacity(currentLen, minSize int) int {
	if minSize <= currentLen {
		return currentLen
	}
	newSize := currentLen
	if newSize < 16 {
		newSize = 16
	}
	for newSize < minSize {
		if newSize < 1024 {
			newSize *= 2
		} else {
			newSize += newSize / 2
		}
	}
	return newSize
}

func ensureRecordCapacity(collection *persistedCollection, additional int) {
	if collection == nil || additional <= 0 {
		return
	}
	if collection.Records == nil {
		collection.Records = make(map[string]*recordValue, additional)
		return
	}
	if len(collection.Records) != 0 {
		return
	}
	collection.Records = make(map[string]*recordValue, additional)
}

// cloneVector returns a defensive copy of v suitable for archival.
func cloneVector(v []float32) []float32 {
	if len(v) == 0 {
		return nil
	}
	c := make([]float32, len(v))
	copy(c, v)
	return c
}

// GetRecordAtLSN returns the record version visible at the given snapshot LSN.
func (e *Engine) GetRecordAtLSN(collectionName, id string, snapshotLSN uint64) (*storage.TemporalRecord, error) {
	var tr storage.TemporalRecord
	found, err := e.readRecordAtLSN(collectionName, id, snapshotLSN, &tr)
	if !found {
		return nil, err
	}
	return &tr, nil
}

// RecordVisibleAtLSN applies the same snapshot and retention checks without
// materializing metadata or vectors for graph endpoint validation.
func (e *Engine) RecordVisibleAtLSN(collectionName, id string, snapshotLSN uint64) (bool, error) {
	return e.readRecordAtLSN(collectionName, id, snapshotLSN, nil)
}

// ListVisibleAtLSN iterates all records visible at snapshotLSN.
func (e *Engine) ListVisibleAtLSN(collectionName string, snapshotLSN uint64, fn func(*storage.TemporalRecord) bool) error {
	return e.listVisibleAtLSN(collectionName, snapshotLSN, func(tr *temporalRecord) bool {
		return fn(&storage.TemporalRecord{
			ID: tr.ID, Vector: tr.Vector, Metadata: tr.Metadata,
			Ordinal: tr.Ordinal, Version: tr.Version,
		})
	})
}

// temporalRecord is the engine-internal historical record type.
type temporalRecord struct {
	Metadata map[string]interface{}
	ID       string
	Vector   []float32
	Ordinal  uint32
	Version  uint64
}

// A nil destination requests only existence.
func (e *Engine) readRecordAtLSN(collectionName, id string, snapshotLSN uint64, dst *storage.TemporalRecord) (bool, error) {
	if e.paged.Load() {
		e.mu.RLock()
		found, handled, err := e.historyLookupLocked(historyKey{collectionName, id}, snapshotLSN, dst)
		e.mu.RUnlock()
		if handled || err != nil {
			return found, err
		}
	}
	if err := e.materialize(); err != nil {
		return false, err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	collection := e.state.Collections[collectionName]
	if collection == nil || collection.Deleted {
		return false, fmt.Errorf("collection %s not found", collectionName)
	}
	if snapshotLSN < e.oldestRetainedLSN {
		return false, fmt.Errorf("%w: LSN %d < oldest retained %d", ErrRetentionExpired, snapshotLSN, e.oldestRetainedLSN)
	}

	if historicalAtLSN(collection.HistoricalVersions[id], id, snapshotLSN, dst) {
		return true, nil
	}
	// Check current (live) version.
	current := collection.record(id, &recordValue{})
	if current != nil && !current.Deleted && current.CreatedLSN <= snapshotLSN {
		if dst != nil {
			*dst = storage.TemporalRecord{
				ID: id, Vector: current.readVector(), Metadata: current.readMetadata(),
				Ordinal: current.Ordinal, Version: current.Version,
			}
		}
		return true, nil
	}

	return false, nil
}

func historicalAtLSN(versions []recordVersion, id string, snapshotLSN uint64, dst *storage.TemporalRecord) bool {
	// Check historical versions first (most recent matching wins).

	for i := len(versions) - 1; i >= 0; i-- {
		v := &versions[i]
		if v.BeginLSN <= snapshotLSN && (v.EndLSN == 0 || snapshotLSN < v.EndLSN) {
			if dst != nil {
				*dst = storage.TemporalRecord{
					ID: id, Vector: v.Vector, Metadata: v.Metadata,
					Ordinal: v.Ordinal, Version: uint64(i + 1),
				}
			}
			return true
		}
	}

	return false
}

// listVisibleAtLSN iterates all records visible at snapshotLSN.
func (e *Engine) listVisibleAtLSN(collectionName string, snapshotLSN uint64, fn func(*temporalRecord) bool) error {
	if err := e.materialize(); err != nil {
		return err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	collection := e.state.Collections[collectionName]
	if collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found", collectionName)
	}
	if snapshotLSN < e.oldestRetainedLSN {
		return fmt.Errorf("%w: LSN %d < oldest retained %d", ErrRetentionExpired, snapshotLSN, e.oldestRetainedLSN)
	}

	for id, current := range collection.allRecords {
		found := false
		if versions, ok := collection.HistoricalVersions[id]; ok {
			for i := len(versions) - 1; i >= 0; i-- {
				v := &versions[i]
				if v.BeginLSN <= snapshotLSN && (v.EndLSN == 0 || snapshotLSN < v.EndLSN) {
					if !fn(&temporalRecord{
						ID: id, Vector: v.Vector, Metadata: v.Metadata,
						Ordinal: v.Ordinal, Version: uint64(i + 1),
					}) {
						return nil
					}
					found = true
					break
				}
			}
		}
		if found {
			continue
		}
		if current != nil && !current.Deleted && current.CreatedLSN <= snapshotLSN {
			if !fn(&temporalRecord{
				ID: id, Vector: current.readVector(), Metadata: current.readMetadata(),
				Ordinal: current.Ordinal, Version: current.Version,
			}) {
				return nil
			}
		}
	}
	return nil
}

// ListVersionsBetween enumerates every retained record version whose validity
// interval overlaps [startLSN,endLSN]. Historical rows are returned in
// deterministic record-ID/version order and are defensively cloned before
// the callback observes them.
func (e *Engine) ListVersionsBetween(collectionName string, startLSN, endLSN uint64, fn func(*storage.TemporalVersion) bool) error {
	return e.ListOwnedVersionsBetween(collectionName, startLSN, endLSN, storage.TemporalRangeOptions{Metadata: true, Vector: true}, fn)
}

// ListOwnedVersionsBetween only copies payloads the caller will consume.
func (e *Engine) ListOwnedVersionsBetween(collectionName string, startLSN, endLSN uint64, opts storage.TemporalRangeOptions, fn func(*storage.TemporalVersion) bool) error {
	if err := e.materialize(); err != nil {
		return err
	}

	if fn == nil {
		return fmt.Errorf("temporal version callback is nil")
	}
	if startLSN > endLSN {
		return fmt.Errorf("temporal range start LSN %d is after end LSN %d", startLSN, endLSN)
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	collection := e.state.Collections[collectionName]
	if collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found", collectionName)
	}
	if startLSN < e.oldestRetainedLSN {
		return fmt.Errorf("%w: LSN %d < oldest retained %d", ErrRetentionExpired, startLSN, e.oldestRetainedLSN)
	}
	var ids []string
	if opts.ID != nil {
		ids = []string{*opts.ID}
	} else {
		ids = make([]string, 0, collection.recordCount()+len(collection.HistoricalVersions))
		for id := range collection.allRecords {
			ids = append(ids, id)
		}
		for id := range collection.HistoricalVersions {
			if collection.record(id, &recordValue{}) == nil {
				ids = append(ids, id)
			}
		}
		sort.Strings(ids)
	}
	toTime := func(lsn uint64) time.Time {
		if lsn == 0 {
			return time.Time{}
		}
		ts, ok := e.commitTimestampForLSN(lsn)
		if !ok {
			return time.Time{}
		}
		return time.Unix(0, ts).UTC()
	}
	for _, id := range ids {
		versions := collection.HistoricalVersions[id]
		for i := range versions {
			v := &versions[i]
			if v.BeginLSN > endLSN || (v.EndLSN != 0 && v.EndLSN <= startLSN) {
				continue
			}
			row := &storage.TemporalVersion{
				ID: id, Ordinal: v.Ordinal, Version: uint64(i + 1),
				BeginLSN: v.BeginLSN, EndLSN: v.EndLSN,
				BeginTime: toTime(v.BeginLSN), EndTime: toTime(v.EndLSN),
			}
			if opts.Metadata {
				row.Metadata = cloneMetadata(v.Metadata)
			}
			if opts.Vector {
				row.Vector = cloneVector(v.Vector)
			}
			if !fn(row) {
				return nil
			}
		}
		if current := collection.record(id, &recordValue{}); current != nil && !current.Deleted && current.CreatedLSN <= endLSN {
			row := &storage.TemporalVersion{
				ID: id, Ordinal: current.Ordinal, Version: current.Version, BeginLSN: current.CreatedLSN, BeginTime: toTime(current.CreatedLSN),
			}
			if opts.Metadata {
				row.Metadata = cloneMetadata(current.readMetadata())
			}
			if opts.Vector {
				row.Vector = cloneVector(current.readVector())
			}
			if !fn(row) {
				return nil
			}
		}
	}
	return nil
}

func (e *Engine) applyRecordDelete(collectionName, id string, lsn uint64) {
	collection := e.state.Collections[collectionName]
	if collection == nil || collection.Deleted {
		return
	}
	collection.Config.CostModelStats = nil
	current := collection.mutableRecord(id)
	if current == nil || current.Deleted {
		return
	}
	// Archive the current version before marking deleted. The vector slot
	// is NOT freed — temporal queries at prior LSNs still need it.
	archived := recordVersion{
		Metadata: current.readMetadata(),
		Vector:   cloneVector(current.readVector()),
		BeginLSN: current.CreatedLSN,
		EndLSN:   lsn,
		Ordinal:  current.Ordinal,
	}
	collection.archive(id, archived)
	for _, x := range collection.textIndexes {
		x.Remove(current.Ordinal, id, archived.Metadata)
	}
	current.Deleted = true
	collection.invalidateNumber(current.GraphNodeID)
	current.UpdatedLSN = lsn
	// Clear live vector reference but retain slot for historical reads.
	current.pending, current.pages = nil, nil
	current.payloadSize = 0
	current.Vector = nil
	current.Metadata, current.labelSlot = nil, 0
	if collection.LiveCount > 0 {
		collection.LiveCount--
	}
	if collection.demand != nil {
		collection.changedOrdinals[current.Ordinal] = ""
		collection.demand.noteDeletion(collectionName, current.Ordinal)
	}
	if collection.runs.count != 0 {
		collection.changedOrdinals[current.Ordinal] = ""
	} else if int(current.Ordinal) < len(collection.ordinalToID) {
		collection.ordinalToID[current.Ordinal] = ""
	}
	if current.GraphNodeID != 0 {
		e.rememberTombstonedGraphNodeID(current.GraphNodeID)
	}
	if e.reverseDir != nil && current.GraphNodeID != 0 {
		if err := e.reverseDir.tombstone(current.GraphNodeID); err != nil {
			_ = err
		}
	}
	collection.secondaryChanged(lsn, current.Ordinal)
	collection.UpdatedLSN = lsn
}

// indexBlockSize counts the serialized bytes across all sections.
// Format: magic, version, collectionCount | repeated
// { nameLen, name, indexType, indexVersion, appliedLSN, payloadLen, payload, payloadChecksum }.
func indexBlockSize(entries []indexBlockEntry) int {
	size := 12 // magic uint32 + version/reserved uint16 + collectionCount uint32
	for _, e := range entries {
		size += 2 + len(e.name)        // nameLen uint16 + name bytes
		size += 1 + 2 + 8              // indexType uint8 + indexVersion uint16 + appliedLSN uint64
		size += 4 + len(e.payload) + 4 // payloadLen uint32 + payload bytes + payloadChecksum uint32
	}
	return size
}

// decodeIndexBlock deserializes the index block. Returns entries for valid
// collections; entries with mismatched checksums are skipped (caller rebuilds).
func decodeIndexBlock(data []byte) ([]indexBlockEntry, error) {
	if len(data) < 4 {
		return nil, fmt.Errorf("index block too small")
	}
	versioned := binary.LittleEndian.Uint32(data) == indexBlockMagic
	count := binary.LittleEndian.Uint32(data)
	pos := 4
	if versioned {
		if len(data) < 12 {
			return nil, fmt.Errorf("versioned index block too small")
		}
		version := binary.LittleEndian.Uint16(data[4:6])
		if version != indexBlockVersion {
			return nil, fmt.Errorf("unsupported index block version %d", version)
		}
		count = binary.LittleEndian.Uint32(data[8:12])
		pos = 12
	}
	minEntrySize := 13 // empty name and payload in the legacy layout
	if versioned {
		minEntrySize += 8
	}
	if uint64(count) > uint64((len(data)-pos)/minEntrySize) {
		return nil, fmt.Errorf("index block entry count %d exceeds payload capacity", count)
	}
	entries := make([]indexBlockEntry, 0, count)
	for i := uint32(0); i < count; i++ {
		if pos+2 > len(data) {
			return nil, fmt.Errorf("truncated index block: expected entry %d name length at offset %d", i, pos)
		}
		nameLen := int(binary.LittleEndian.Uint16(data[pos:]))
		pos += 2
		if pos+nameLen > len(data) {
			return nil, fmt.Errorf("truncated index block: entry %d name extends past end at offset %d", i, pos)
		}
		name := string(data[pos : pos+nameLen])
		pos += nameLen
		headerSize := 7
		if versioned {
			headerSize += 8
		}
		if pos+headerSize > len(data) {
			return nil, fmt.Errorf("truncated index block: entry %d (%s) header cut at offset %d", i, name, pos)
		}
		indexType := data[pos]
		indexVersion := binary.LittleEndian.Uint16(data[pos+1:])
		pos += 3
		var appliedLSN uint64
		if versioned {
			appliedLSN = binary.LittleEndian.Uint64(data[pos:])
			pos += 8
		}
		payloadLen := int(binary.LittleEndian.Uint32(data[pos:]))
		pos += 4
		if pos+payloadLen+4 > len(data) {
			return nil, fmt.Errorf("truncated index entry for collection %s", name)
		}
		if payloadLen > maxIndexEntrySize {
			return nil, fmt.Errorf("index entry size %d exceeds limit %d", payloadLen, maxIndexEntrySize)
		}
		// The verified block stays live through recovery. Limit capacity
		// so appending to one payload cannot overwrite the next entry.
		payload := data[pos : pos+payloadLen : pos+payloadLen]
		pos += payloadLen
		payloadChecksum := binary.LittleEndian.Uint32(data[pos:])
		pos += 4
		entries = append(entries, indexBlockEntry{
			name:            name,
			indexType:       indexType,
			indexVersion:    indexVersion,
			appliedLSN:      appliedLSN,
			hasAppliedLSN:   versioned,
			payload:         payload,
			payloadChecksum: payloadChecksum,
		})
	}
	if pos != len(data) {
		return nil, fmt.Errorf("index block has %d trailing bytes", len(data)-pos)
	}
	return entries, nil
}

func (e *Engine) serializeIndexEntry(name string, checkpointLSN uint64) (indexBlockEntry, bool, error) {
	var (
		indexBytes []byte
		appliedLSN = checkpointLSN
		err        error
	)
	if provider, ok := e.indexProvider.(CoordinatedIndexSnapshotProvider); ok {
		indexBytes, appliedLSN, err = provider.SerializeIndexAt(name, checkpointLSN)
	} else {
		indexBytes, err = e.indexProvider.SerializeIndex(name)
	}
	if err != nil {
		return indexBlockEntry{}, false, err
	}
	if indexBytes == nil {
		return indexBlockEntry{}, false, nil
	}
	indexType, indexVersion := e.indexProvider.IndexTypeVersion(name)
	return indexBlockEntry{
		name:            name,
		indexType:       indexType,
		indexVersion:    indexVersion,
		appliedLSN:      appliedLSN,
		hasAppliedLSN:   true,
		payload:         indexBytes,
		payloadChecksum: crc32.Checksum(indexBytes, castagnoli),
	}, true, nil
}

// checkpointWriteAtLocked issues a raw positioned write for checkpoint data,
// routing through checkpointWriteFn when installed.
func (e *Engine) checkpointWriteAtLocked(offset int64, data []byte) error {
	if e.checkpointWriteFn != nil {
		n, err := e.checkpointWriteFn(offset, data)
		if err != nil {
			return err
		}
		if n != len(data) {
			return fmt.Errorf("checkpoint short write: wrote %d of %d bytes", n, len(data))
		}
		return nil
	}
	n, err := e.file.WriteAt(data, offset)
	if err != nil {
		return err
	}
	if n != len(data) {
		return fmt.Errorf("checkpoint short write: wrote %d of %d bytes", n, len(data))
	}
	return nil
}

// checkpointSyncLocked issues the checkpoint fsync, routing through
// checkpointSyncFn when installed.
func (e *Engine) checkpointSyncLocked() error {
	if e.checkpointSyncFn != nil {
		return e.checkpointSyncFn(e.file)
	}
	return e.file.Sync()
}

// SetPendingCommunityState stages a computed community chunk for persistence
// in the next checkpoint. This fulfills the requirement that communities are
// snapshotted alongside a durable index state.
func (e *Engine) SetPendingCommunityState(chunk []byte, checksum uint32) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.changeGeneration++
	e.pendingCommunityChunk = chunk
	e.pendingCommunityChecksum = checksum
	e.dirty = true
}

// replayGraphEdgeAdd routes a committed edge-add WAL frame to the correct
// collection graph. If no target is registered for the collection, the frame
// is deferred for later replay.
func (e *Engine) replayGraphEdgeAdd(record walRecord, commitLSN uint64) error {
	if isEdgeBlock(record) {
		block, err := decodeEdgeBlock(record.Payload)
		if err != nil {
			return fmt.Errorf("edge block LSN %d: %w", record.Header.LSN, err)
		}
		if target := e.graphRecoveryTargets[block.name]; target != nil {
			return block.replay(target, commitLSN)
		}
		e.deferredGraphFrames = append(e.deferredGraphFrames, deferredGraphFrame{record: record, commitLSN: commitLSN})
		return nil
	}
	payload, err := decodeGraphEdgeAddPayload(record.Payload)
	if err != nil {
		return fmt.Errorf("decode graph edge add at LSN %d: %w", record.Header.LSN, err)
	}
	target := e.graphRecoveryTargets[payload.Collection]
	if target == nil {
		e.deferredGraphFrames = append(e.deferredGraphFrames, deferredGraphFrame{record: record, commitLSN: commitLSN})
		return nil
	}
	if err := target.ReplayEdgeAdd(payload.Src, payload.Tgt, payload.Weight, payload.Kind, payload.Properties, commitLSN); err != nil {
		return fmt.Errorf("replay edge add %d->%d (collection %q) at LSN %d: %w", payload.Src, payload.Tgt, payload.Collection, record.Header.LSN, err)
	}
	return nil
}

func (e *Engine) replayGraphEdgeRemove(record walRecord, commitLSN uint64) error {
	payload, err := decodeGraphEdgeRemovePayload(record.Payload)
	if err != nil {
		return fmt.Errorf("decode graph edge remove at LSN %d: %w", record.Header.LSN, err)
	}
	target := e.graphRecoveryTargets[payload.Collection]
	if target == nil {
		e.deferredGraphFrames = append(e.deferredGraphFrames, deferredGraphFrame{record: record, commitLSN: commitLSN})
		return nil
	}
	if err := target.ReplayEdgeRemove(payload.Src, payload.Tgt, payload.Kind, commitLSN); err != nil {
		return fmt.Errorf("replay edge remove %d->%d (collection %q) at LSN %d: %w", payload.Src, payload.Tgt, payload.Collection, record.Header.LSN, err)
	}
	return nil
}

func (e *Engine) replayGraphNodeDrop(record walRecord, commitLSN uint64) error {
	payload, err := decodeGraphNodeDropPayload(record.Payload)
	if err != nil {
		return fmt.Errorf("decode graph node drop at LSN %d: %w", record.Header.LSN, err)
	}
	target := e.graphRecoveryTargets[payload.Collection]
	if target == nil {
		e.deferredGraphFrames = append(e.deferredGraphFrames, deferredGraphFrame{record: record, commitLSN: commitLSN})
		return nil
	}
	if err := target.ReplayNodeEdgeDrop(payload.NodeID, commitLSN); err != nil {
		return fmt.Errorf("replay node drop %d (collection %q) at LSN %d: %w", payload.NodeID, payload.Collection, record.Header.LSN, err)
	}
	return nil
}

func (e *Engine) replayGraphVertexLabel(record walRecord, commitLSN uint64) error {
	payload, err := decodeGraphVertexLabelPayload(record.Payload)
	if err != nil {
		return fmt.Errorf("decode graph vertex label at LSN %d: %w", record.Header.LSN, err)
	}
	if payload.Collection != "" {
		if target := e.graphRecoveryTargets[payload.Collection]; target != nil {
			return target.ReplayVertexLabel(payload.NodeID, payload.Label, commitLSN)
		}
	} else {
		// Older label frames did not name a collection.
		for _, target := range e.graphRecoveryTargets {
			return target.ReplayVertexLabel(payload.NodeID, payload.Label, commitLSN)
		}
	}
	e.deferredGraphFrames = append(e.deferredGraphFrames, deferredGraphFrame{record: record, commitLSN: commitLSN})
	return nil
}

// SetGraphRecoveryTarget wires a collection's graph as the replay target
// for committed graph edge WAL records. Deferred frames for this collection
// are replayed; frames that fail replay are retained and the engine is
// marked unhealthy.
func (e *Engine) SetGraphRecoveryTarget(collection string, target storage.GraphRecoveryTarget) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.graphRecoveryTargets == nil {
		e.graphRecoveryTargets = make(map[string]storage.GraphRecoveryTarget)
	}
	e.graphRecoveryTargets[collection] = target
	if err := e.restoreGraphOwner(collection, target); err != nil {
		e.fail(err)
		return
	}

	e.restoreClosedEdges(collection, target)
	// Replay deferred frames for this collection.
	// Frames that fail replay are retained and the engine transitions to
	// a failed state so the caller cannot silently ignore replay corruption.
	var remaining []deferredGraphFrame
	var replayErr error
	for _, deferred := range e.deferredGraphFrames {
		record := deferred.record
		keep := true
		switch record.Header.RecordType {
		case recordTypeGraphEdgeAdd:
			if isEdgeBlock(record) {
				block, err := decodeEdgeBlock(record.Payload)
				if err != nil {
					replayErr = err
				} else if block.name == collection {
					if err := block.replay(target, deferred.commitLSN); err != nil {
						replayErr = err
					} else {
						keep = false
					}
				}
				break
			}
			if payload, err := decodeGraphEdgeAddPayload(record.Payload); err == nil && payload.Collection == collection {
				if err := target.ReplayEdgeAdd(payload.Src, payload.Tgt, payload.Weight, payload.Kind, payload.Properties, deferred.commitLSN); err != nil {
					replayErr = fmt.Errorf("deferred edge add replay LSN %d: %w", deferred.commitLSN, err)
				} else {
					keep = false
				}
			}
		case recordTypeGraphEdgeRemove:
			if payload, err := decodeGraphEdgeRemovePayload(record.Payload); err == nil && payload.Collection == collection {
				if err := target.ReplayEdgeRemove(payload.Src, payload.Tgt, payload.Kind, deferred.commitLSN); err != nil {
					replayErr = fmt.Errorf("deferred edge remove replay LSN %d: %w", deferred.commitLSN, err)
				} else {
					keep = false
				}
			}
		case recordTypeGraphNodeDrop:
			if payload, err := decodeGraphNodeDropPayload(record.Payload); err == nil && payload.Collection == collection {
				if err := target.ReplayNodeEdgeDrop(payload.NodeID, deferred.commitLSN); err != nil {
					replayErr = fmt.Errorf("deferred node drop replay LSN %d: %w", deferred.commitLSN, err)
				} else {
					keep = false
				}
			}
		case recordTypeGraphVertexLabel:
			if payload, err := decodeGraphVertexLabelPayload(record.Payload); err == nil && (payload.Collection == "" || payload.Collection == collection) {
				if err := target.ReplayVertexLabel(payload.NodeID, payload.Label, deferred.commitLSN); err != nil {
					replayErr = fmt.Errorf("deferred vertex label replay LSN %d: %w", deferred.commitLSN, err)
				} else {
					keep = false
				}
			}
		}
		if keep {
			remaining = append(remaining, deferred)
		}
	}
	e.deferredGraphFrames = remaining
	if replayErr != nil {
		e.status.Store(int32(storage.StatusFailed))
		e.recoveryErr.Store(replayErr)
	}
}

// AppendGraphLabel writes one committed label assignment. Labels are rare and
// use a dedicated synchronous WAL transaction so RegisterVertexLabel remains
// source-compatible while being restart-safe.
func (e *Engine) AppendGraphLabel(ctx context.Context, nodeID uint64, label string, onCommit func(uint64)) error { // The commit lock covers the LSN allocation and the append that go
	// with it, and brings this instance up to date with the file first.
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.writesAvailable(); err != nil {
		return err
	}
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	if label == "" {
		return fmt.Errorf("graph label must not be empty")
	}
	txID, beginLSN := e.nextTxID(), e.nextLSN()
	opLSN, commitLSN := e.nextLSN(), e.nextLSN()
	payload := encodeGraphVertexLabelPayload(graphVertexLabelPayload{NodeID: nodeID, Label: label})
	frames := []walRecord{newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()), newFrame(recordTypeGraphVertexLabel, opLSN, txID, beginLSN, payload), e.makeTxCommitFrame(commitLSN, txID, opLSN)}
	if _, err := e.appendTransactionLocked(frames); err != nil {
		releaseDetachedPayload(payload.bytes, payload.encoder)
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()
	if onCommit != nil {
		onCommit(commitLSN)
	}
	return nil
}

// ListEdgeKinds returns the durable SQL graph edge-kind registry. The map is
// copied so callers can register names with the runtime graph package without
// holding the storage lock.
func (e *Engine) ListEdgeKinds() (map[string]uint8, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	result := make(map[string]uint8, len(e.state.EdgeKinds))
	for name, kind := range e.state.EdgeKinds {
		result[name] = kind
	}
	return result, nil
}

// ListEdgeKindDefinitions returns the durable SQL edge-kind registry,
// including traversal direction metadata. The result is copied so callers can
// rebuild process-local graph registries without holding the storage lock.
func (e *Engine) ListEdgeKindDefinitions() (map[string]storage.EdgeKindDefinition, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	result := make(map[string]storage.EdgeKindDefinition, len(e.state.EdgeKinds))
	for name, kind := range e.state.EdgeKinds {
		result[name] = storage.EdgeKindDefinition{Kind: kind, Undirected: e.state.UndirectedEdgeKinds[name]}
	}
	return result, nil
}

// CreateEdgeKind durably registers one SQL edge type using the same
// transaction/WAL/checkpoint machinery as collection and graph mutations.
// Numeric kinds are assigned by libravdb; this storage method validates and
// records the already-resolved mapping.
func (e *Engine) CreateEdgeKind(name string, kind uint8) error {
	return e.CreateEdgeKindDefinition(name, kind, false)
}

// CreateEdgeKindDefinition durably registers a named SQL edge type and its
// direction through the same transaction/WAL/checkpoint machinery as other
// database metadata.
func (e *Engine) CreateEdgeKindDefinition(name string, kind uint8, undirected bool) error { // The commit lock covers the LSN allocation and the append that go
	// with it, and brings this instance up to date with the file first.
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.writesAvailable(); err != nil {
		return err
	}
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	if name == "" {
		return fmt.Errorf("edge type name must not be empty")
	}
	if kind == 0 {
		return fmt.Errorf("edge type kind 0 is reserved")
	}
	if existing, ok := e.state.EdgeKinds[name]; ok {
		if existing == kind {
			if e.state.UndirectedEdgeKinds[name] == undirected {
				return nil
			}
			return fmt.Errorf("edge type %q already has a conflicting direction", name)
		}
		return fmt.Errorf("edge type %q already uses kind %d", name, existing)
	}
	if err := checkEdgeKindAvailable(e.state.EdgeKinds, name, kind); err != nil {
		return err
	}

	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	opLSN := e.nextLSN()
	commitLSN := e.nextLSN()
	payload := encodeEdgeKindCreatePayload(edgeKindCreatePayload{Name: name, Kind: kind, Undirected: undirected})
	frames := []walRecord{
		newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()),
		newFrame(recordTypeEdgeKindCreate, opLSN, txID, beginLSN, payload),
		e.makeTxCommitFrame(commitLSN, txID, opLSN),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		releaseDetachedPayload(payload.bytes, payload.encoder)
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()
	e.applyEdgeKindCreate(name, kind, undirected)
	e.markDirtyLocked(written, 1)
	return e.maybeCheckpointLocked()
}

// A graph stores only the numeric kind, so two names in one database cannot
// share a kind without making typed traversals indistinguishable.
func checkEdgeKindAvailable(kinds map[string]uint8, name string, kind uint8) error {
	for existingName, existingKind := range kinds {
		if existingKind == kind {
			return fmt.Errorf("edge type %q cannot use kind %d: already used by %q", name, kind, existingName)
		}
	}
	return nil
}

// AppendGraphEdges submits graph edge operations into the unified batch
// system. The ops share a commit LSN with any concurrent record writes in
// the same flush. It waits for that flush so Graph Txn.Commit has a real
// commit boundary: a following graph transaction cannot be coalesced at the
// same LSN and erase the first transaction's historical visibility interval.
// onCommit is invoked after WAL sync with the durable commit LSN.
func (e *Engine) AppendGraphEdges(ctx context.Context, adds, removes []storage.GraphEdgeOp, nodeDrops []storage.GraphNodeDropOp, onCommit func(lsn uint64)) (uint64, error) {
	if len(adds) == 0 && len(removes) == 0 && len(nodeDrops) == 0 {
		return 0, nil
	}
	if err := e.writesAvailable(); err != nil {
		return 0, err
	}
	if e.closed.Load() {
		return 0, fmt.Errorf("database is closed")
	}
	// Graph operations use the same request/flush completion mechanism as
	// record writes. A graph transaction is not considered committed until its
	// callback has received the WAL commit LSN.
	work := graphFlushWork(adds, removes, nodeDrops)
	request, err := e.admitBatch(batchEntry{
		graphWork:         work,
		graphAdds:         adds,
		graphRemoves:      removes,
		graphNodeDrops:    nodeDrops,
		graphCommitTarget: onCommit,
	}, work)
	if err != nil {
		return 0, err
	}
	durable, err := e.waitForWALFlush(ctx, request)
	if err != nil {
		return 0, err
	}
	return durable.CommitLSN, nil
}

// ensureFileExtendsPastReservedLocked ensures the file is large enough that
// chunk appends (which use SeekEnd) don't land inside pages 0-3 (header,
// metapages, catalog). Without this, a snapshot chunk could be overwritten
// by the fixed-location catalog page write at offset 3*pageSize.
func (e *Engine) ensureFileExtendsPastReservedLocked() error {
	stat, err := e.file.Stat()
	if err != nil {
		return err
	}
	minSize := int64(4 * pageSize) // header + 2 metapages + catalog = 4 pages
	if stat.Size() < minSize {
		// Extend the file with zeros so that SeekEnd returns >= minSize.
		zero := make([]byte, pageSize)
		if err := writeFullAt(e.file, zero, minSize-pageSize); err != nil {
			return err
		}
	}
	return nil
}

// relocateLegacyChunksPastCatalogLocked upgrades a file whose first snapshot
// was appended at page 3 before the catalog page was introduced. Once catalog
// bytes are installed, page 3 is reserved permanently; shift the complete
// chunk tail by one page and adjust both recovery metapages/header offsets so
// a catalog write cannot overwrite the snapshot or WAL.
func (e *Engine) relocateLegacyChunksPastCatalogLocked() error {
	stat, err := e.file.Stat()
	if err != nil {
		return err
	}
	legacyOffset := int64(3 * pageSize)
	if stat.Size() < legacyOffset+16 {
		return e.ensureFileExtendsPastReservedLocked()
	}
	var magicBuf [4]byte
	if _, err := e.file.ReadAt(magicBuf[:], legacyOffset); err != nil {
		return err
	}
	if binary.LittleEndian.Uint32(magicBuf[:]) != chunkMagic {
		return e.ensureFileExtendsPastReservedLocked()
	}
	// A previous relocation may have completed the tail move and persisted the
	// adjusted recovery offsets before a process stopped. Do not move the same
	// tail again. The catalog page is cleared below during a successful move;
	// this guard covers the crash window before that clear becomes durable.
	for page := uint64(1); page <= 2; page++ {
		meta, metaErr := e.readMetaPage(page)
		if metaErr == nil && meta.SnapshotOffset >= uint64(4*pageSize) {
			return nil
		}
	}
	tailLen := stat.Size() - legacyOffset
	tail := make([]byte, tailLen)
	if n, err := e.file.ReadAt(tail, legacyOffset); err != nil {
		return err
	} else if n != len(tail) {
		return io.ErrUnexpectedEOF
	}
	if err := writeFullAt(e.file, tail, legacyOffset+pageSize); err != nil {
		return err
	}
	// Make page 3 unambiguously reserved before publishing the adjusted
	// metapage/header offsets. This makes the relocation idempotent on the next
	// catalog update and prevents replay from seeing the stale first page.
	if err := writeFullAt(e.file, make([]byte, pageSize), legacyOffset); err != nil {
		return err
	}
	if err := e.file.Truncate(stat.Size() + pageSize); err != nil {
		return err
	}

	for page := uint64(1); page <= 2; page++ {
		meta, err := e.readMetaPage(page)
		if err != nil {
			continue
		}
		meta.PageCount++
		for _, offset := range []*uint64{&meta.SnapshotOffset, &meta.IndexOffset, &meta.CommunityOffset} {
			if *offset >= uint64(legacyOffset) {
				*offset += uint64(pageSize)
			}
		}
		buf := make([]byte, pageSize)
		if err := writeFixedPage(e.file, page, encodeMeta(meta, buf)); err != nil {
			return err
		}
	}
	header, err := e.readHeader()
	if err != nil {
		return err
	}
	for _, page := range []*uint64{&header.WALStartPage, &header.WALHeadPage, &header.WALTailPage} {
		if *page >= 3 {
			*page += 1
		}
	}
	buf := make([]byte, pageSize)
	if err := e.checkpointWriteAtLocked(0, encodeHeader(header, buf)); err != nil {
		return err
	}
	return nil
}

func (e *Engine) checkpointLocked() error {
	if !e.dirty && !e.catalogDirty {
		return nil
	}
	// The commit lock covers the checkpoint too. It writes the file header,
	// the metapage and the snapshot, and the header says where the write-
	// ahead log ends. Two processes writing the header would leave one
	// process's log frames past the recorded head, and the recovery would
	// skip them.
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()
	return e.publishCheckpointLocked(nil, nil)
}

// publishCheckpointLocked runs under both the engine and file locks.
// An older snapshot is valid only with its complete, synced WAL suffix.
func (e *Engine) publishCheckpointLocked(prepared *snapshotImage, prefix *checkpointPoint) (result error) {
	applied := e.lastLSN.Load()
	if prefix != nil {
		applied = prefix.lsn
	}
	// Commit timestamps/LSNs are part of the temporal snapshot contract. Keep
	// the persisted state copy synchronized before encoding so compaction and
	// reopen can resolve historical timestamps even after old WAL is removed.
	e.state.CommitCatalog = append(e.state.CommitCatalog[:0], e.commitCatalog...)
	e.state.OldestRetainedLSN = e.oldestRetainedLSN

	// Page 3 is the legacy first-chunk location when no catalog is present.
	// Once catalog bytes exist, reserve that page permanently and append at
	// page 4 so a later catalog write cannot overwrite the first chunk.
	if len(e.catalogData) > 0 {
		if err := e.ensureFileExtendsPastReservedLocked(); err != nil {
			return err
		}
	}

	// STEP 1: write snapshot chunk
	if traceEnabled() {
		total := 0
		for _, c := range e.state.Collections {
			total += int(c.LiveCount)
		}
		log.Printf("singlefile: checkpoint snapshot has %d records, lastLSN=%d, lastTxID=%d, appliedOffset=%d",
			total, e.lastLSN.Load(), e.lastTxID.Load(), e.walAppliedOffset)
	}
	e.state.SQLCatalogData = e.catalogData
	// The synchronized WAL and its change feed have consumed the write
	// image. Reuse the arena until the synchronous snapshot append finishes.
	snapshot := prepared
	layout := make(snapshotLayout)
	var err error

	var scratch *memory.Arena
	if prepared == nil {
		estimated := estimateStateSize(e.state)
		var data []byte
		if estimated >= streamThreshold {
			snapshot, err = streamSnapshot(e.path, e.state)
			if err == nil {
				defer snapshot.close()
			}
		} else if e.walWriteArena != nil || estimated >= 64<<10 {
			var buf []byte
			buf, scratch, err = e.allocateWALWriteBufferLocked(max(estimated, walWriteArenaSize))
			if err == nil {
				data, err = encodeIndexedState(e.state, &util.BinaryEncoder{Buf: buf}, layout)
			}
		} else {
			data, err = encodeIndexedSized(e.state, estimated, layout)
		}
		if err != nil {
			if scratch != nil {
				err = errors.Join(err, scratch.Free())
			}
			return fmt.Errorf("marshal snapshot: %w", err)
		}
		if snapshot == nil {
			snapshot = memorySnapshot(data)
		}
	}
	snapshotSize := snapshot.size
	if scratch != nil {
		defer func() {
			if freeErr := scratch.Free(); freeErr != nil {
				result = errors.Join(result, freeErr)
			}
		}()
	}
	stat, err := e.file.Stat()
	if err != nil {
		return err
	}
	snapshotOffset := uint64(stat.Size())
	if snapshot.size > math.MaxUint32 {
		// Leave the mutable catalog page outside any mapped image.
		snapshotOffset = max(snapshotOffset, 4*pageSize)
	}
	if err := snapshot.writeAt(e.file, int64(snapshotOffset), false); err != nil {
		// A short append cannot be left ahead of future committed WAL frames.
		if rollback := e.file.Truncate(stat.Size()); rollback != nil {
			e.disableWrites()
			return errors.Join(err, rollback)
		}
		return err
	}

	// STEP 2: serialize and write index chunk (after snapshot, before metapage)
	var buffers checkpointBuffers
	defer buffers.release()
	indexBlock, err := e.snapshotIndexes(&buffers, applied, prefix, snapshot.data, layout)
	if err != nil {
		return fmt.Errorf("serialize indexes: %w", err)
	}
	var indexOffset uint64
	var indexLength uint64
	if indexBlock.size > 0 {
		indexOffset, err = e.appendIndex(indexBlock)
		if err != nil {
			return err
		}
		indexLength = uint64(indexBlock.size)
	}

	// Do not retain the index image across automatic compaction.
	buffers.release()
	// STEP 2b: serialize and write community chunk
	var communityOffset uint64
	var communityLength uint64
	var communityIndexChecksum uint32
	if len(e.pendingCommunityChunk) > 0 {
		communityOffset, err = e.appendChunkLocked(chunkTypeCommunity, e.pendingCommunityChunk)
		if err != nil {
			return err
		}
		communityLength = uint64(len(e.pendingCommunityChunk))
		communityIndexChecksum = e.pendingCommunityChecksum
	}

	// STEP 3: write metapage (now authoritative: snapshot + index)
	e.metaEpoch++
	// The metapage must be the one the file is not using. Another process may
	// have checkpointed since this engine last looked, and two writers
	// choosing the same page overwrite each other's snapshot -- and a snapshot
	// that names an LSN past the records it holds makes the recovery skip
	// them.
	header, err := e.readHeader()
	if err != nil {
		return err
	}
	nextMetaPage := uint64(1)
	rootFreelist := uint64(0)
	if header.ActiveMetaPage == 1 {
		nextMetaPage = 2
		rootFreelist = math.MaxUint64
	}

	stat, err = e.file.Stat()
	if err != nil {
		return err
	}
	pageCount := uint64((stat.Size() + pageSize - 1) / pageSize)

	meta := &metaPage{
		PageNumber:             nextMetaPage,
		Magic:                  metaMagicV3,
		MetaEpoch:              e.metaEpoch,
		RootCatalog:            3,
		RootFreelist:           rootFreelist,
		LastAppliedLSN:         applied,
		PageCount:              pageCount,
		CollectionCount:        uint64(e.visibleCollectionCountLocked()),
		SnapshotOffset:         snapshotOffset,
		SnapshotLength:         snapshotSize,
		IndexOffset:            indexOffset,
		IndexLength:            indexLength,
		IndexChecksum:          indexBlock.crc,
		CommunityOffset:        communityOffset,
		CommunityLength:        communityLength,
		CommunityIndexChecksum: communityIndexChecksum,
	}
	bufPtr := pagePool.Get().(*[]byte)
	buf := *bufPtr
	defer pagePool.Put(bufPtr)

	for i := range buf {
		buf[i] = 0
	}
	// STEP 3b: write the catalog before publishing a metapage that points at
	// this snapshot. A crash after publishing the metapage but before writing
	// page 3 otherwise leaves a valid checkpoint paired with a stale catalog
	// page, which is exactly the ordering that exposed the relocation bug.
	if len(e.catalogData) > 0 {
		catalogPage := make([]byte, pageSize)
		copy(catalogPage, e.catalogData)
		if err := e.checkpointWriteAtLocked(3*pageSize, catalogPage); err != nil {
			return fmt.Errorf("write catalog page: %w", err)
		}
	}

	// STEP 4: fsync (durable: snapshot + index + catalog + metapage)
	if err := e.checkpointWriteAtLocked(int64(nextMetaPage)*pageSize, encodeMeta(meta, buf)); err != nil {
		return err
	}
	if err := e.checkpointSyncLocked(); err != nil {
		return err
	}

	// STEP 5: write header (publishes the new metapage as authoritative)
	snapshot.setVersion(header)
	header.LastCheckpointLSN = applied
	header.ActiveMetaPage = nextMetaPage
	header.WALHeadPage = pageCount

	for i := range buf {
		buf[i] = 0
	}
	if err := e.checkpointWriteAtLocked(0, encodeHeader(header, buf)); err != nil {
		return err
	}
	if err := e.checkpointSyncLocked(); err != nil {
		return err
	}
	if len(e.catalogData) > 0 {
		e.catalogDirty = false
	}

	e.walAppliedOffset = stat.Size()

	e.activeMetaPage = nextMetaPage
	e.rememberSQLCatalogCheckpoint(meta)
	if prefix != nil {
		// Recovery scans all WAL chunks by LSN, including those before
		// this snapshot. Compacting this image would remove that suffix.
		e.dirtyBytes -= prefix.bytes
		e.dirtyOps -= prefix.ops
		e.checkpoints++
		return nil
	}
	e.dirty = false
	e.dirtyBytes = 0
	e.dirtyOps = 0
	e.checkpoints++

	// Auto-compact when WAL bloat exceeds 2× the minimum file size.
	// The compaction replaces the file, so it waits for anyone else who
	// has the store open to go away first.
	compactSize := int64(3*pageSize) + 16 + int64(snapshotSize) + 16 + int64(indexBlock.size)
	if stat.Size() > compactSize*2 {
		// No intervening writes can change the image under these locks.
		// The index was synchronously written. Drop its temporary slabs
		// before constructing the compacted file, and reuse the sealed
		// snapshot with its directory offsets for rebuilding indexes.
		buffers.release()
		if prepared == nil && (e.indexProvider != nil || e.closeImages != nil) {
			snapshot.layout = layout
		}
		if err := e.compactSnapshotLocked(snapshot); err != nil {
			log.Printf("singlefile: auto-compact failed: %v", err)
		}
	}
	return nil
}

func captureState(e *Engine) *persistedState { return captureSnapshot(e, false) }

func captureSnapshot(e *Engine, immutable bool) *persistedState {
	cloned := &persistedState{
		SQLCatalogLSN:          e.state.SQLCatalogLSN,
		SQLCatalogData:         bytes.Clone(e.catalogData),
		ChangeFeedVersion:      e.state.ChangeFeedVersion,
		ChangeStartLSN:         e.state.ChangeStartLSN,
		ChangeCommits:          append([]changeCommit(nil), e.state.ChangeCommits...),
		ChangeRows:             e.state.ChangeRows.snapshot(),
		NextCollectionID:       e.state.NextCollectionID,
		NextGraphNodeID:        e.state.NextGraphNodeID,
		TombstonedGraphNodeIDs: append([]uint64(nil), e.state.TombstonedGraphNodeIDs...),
		CommitCatalog:          append([]commitEntry(nil), e.commitCatalog...),
		OldestRetainedLSN:      e.oldestRetainedLSN,
		EdgeKinds:              make(map[string]uint8, len(e.state.EdgeKinds)),
		UndirectedEdgeKinds:    make(map[string]bool, len(e.state.UndirectedEdgeKinds)),
		Collections:            make(map[string]*persistedCollection, len(e.state.Collections)),
	}
	for name, kind := range e.state.EdgeKinds {
		cloned.EdgeKinds[name] = kind
	}
	for name, undirected := range e.state.UndirectedEdgeKinds {
		if undirected {
			cloned.UndirectedEdgeKinds[name] = true
		}
	}
	for name, coll := range e.state.Collections {
		c := &persistedCollection{
			runs:             coll.runs,
			complexGraphRows: coll.complexGraphRows,
			ID:               coll.ID,
			Config:           coll.Config,
			CreatedLSN:       coll.CreatedLSN,
			UpdatedLSN:       coll.UpdatedLSN,
			LiveCount:        coll.LiveCount,
			NextOrdinal:      coll.NextOrdinal,
			Deleted:          coll.Deleted,
			Records:          make(map[string]*recordValue, len(coll.Records)),
		}
		c.Config.CostModelStats = bytes.Clone(coll.Config.CostModelStats)
		records := make([]recordValue, len(coll.Records))
		i := 0
		for id, rec := range coll.Records {
			r := &records[i]
			i++
			*r = *rec
			r.labelSlot = 0 // snapshots have no live label cache
			// Metadata is immutable once published. Updates replace the
			// entire map and archive the previous one. Vectors can be mmap-backed.
			r.Vector = cloneVector(rec.Vector)
			if !immutable && rec.Metadata != nil {
				r.Metadata = make(map[string]any, len(rec.Metadata))
				for k, v := range rec.Metadata {
					r.Metadata[k] = v
				}
			}
			c.Records[id] = r
		}
		// Appends only write beyond the frozen length. Short blocks can
		// be cleared on growth, so copy those even for background work.
		// Standalone backups outlive the worker fence and copy everything.
		if len(coll.HistoricalVersions) > 0 {
			c.HistoricalVersions = make(map[string][]recordVersion, len(coll.HistoricalVersions))
			total := 0
			for _, h := range coll.HistoricalVersions {
				if !immutable || len(h) <= 8 {
					total += len(h)
				}
			}
			versions := make([]recordVersion, total)
			for id, history := range coll.HistoricalVersions {
				if immutable && len(history) > 8 {
					c.HistoricalVersions[id] = history[:len(history):len(history)]
					continue
				}
				n := copy(versions, history)
				c.HistoricalVersions[id] = versions[:n:n]
				versions = versions[n:]
			}
		}
		cloned.Collections[name] = c
	}
	return cloned
}

// Vacuum reclaims disk space by writing a compacted database to a temporary file
// and atomically replacing the active file under the database commit lock.
// It shares Compact's inode handoff so concurrent writers follow the replacement.
func (e *Engine) Vacuum(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return e.Compact()
}

// Backup creates a point-in-time copy of the active database to destPath.
// It copies a checkpoint and catches up with appended WAL.
func (e *Engine) Backup(ctx context.Context, destPath string) error {
	if err := e.materialize(); err != nil {
		return err
	}

	var buffers checkpointBuffers
	defer buffers.release()
	capture, err := e.captureBackup(ctx, &buffers)
	if err != nil {
		return err
	}
	snapshotState, origHeader := capture.state, capture.header
	phase1Size, phase1LSN := capture.size, capture.lsn

	// Phase 2: Serialization and writing backup file (Unlocked)
	snapshot, err := encodeDiskSnapshot(destPath, snapshotState, nil)
	if err != nil {
		return fmt.Errorf("backup encode state: %w", err)
	}
	defer snapshot.close()
	indexBlock, err := e.indexesWithGraph(&buffers, snapshotState, phase1LSN, true, capture.graphWAL, true, nil, nil)
	if err != nil {
		return fmt.Errorf("serialize indexes: %w", err)
	}
	if err := checkChunkSize(chunkTypeIndex, uint64(indexBlock.size)); err != nil {
		return fmt.Errorf("backup index: %w", err)
	}
	destFile, err := os.OpenFile(destPath, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return fmt.Errorf("backup create file: %w", err)
	}

	cleanup := true
	defer func() {
		if cleanup {
			destFile.Close()
			os.Remove(destPath)
		}
	}()

	snapshotOffset := uint64(3 * pageSize)
	if len(snapshotState.SQLCatalogData) > 0 || snapshot.spool != nil || snapshot.size > math.MaxUint32 {
		snapshotOffset += pageSize
	}
	indexOffset := snapshotOffset + 16 + snapshot.size
	indexLength := uint64(indexBlock.size)
	totalSize := int64(indexOffset)
	if indexBlock.size > 0 {
		totalSize += 16 + int64(indexLength)
	}
	graphOffset := totalSize
	totalSize += int64(len(capture.graphWAL))
	pageCount := uint64((totalSize + pageSize - 1) / pageSize)

	fh := &fileHeader{
		FormatVersion:     origHeader.FormatVersion,
		PageSize:          origHeader.PageSize,
		FeatureFlags:      origHeader.FeatureFlags,
		FileID:            origHeader.FileID,
		CreatedUnixNano:   origHeader.CreatedUnixNano,
		Creator:           origHeader.Creator,
		LastCheckpointLSN: phase1LSN,
		ActiveMetaPage:    1,
		WALStartPage:      uint64(graphOffset / pageSize),
		WALHeadPage:       pageCount,
		WALTailPage:       pageCount,
	}
	copy(fh.Magic[:], origHeader.Magic[:])
	snapshot.setVersion(fh)

	bufPtr := pagePool.Get().(*[]byte)
	buf := *bufPtr
	for i := range buf {
		buf[i] = 0
	}
	if err := writeFixedPage(destFile, 0, encodeHeader(fh, buf)); err != nil {
		pagePool.Put(bufPtr)
		return fmt.Errorf("backup write header: %w", err)
	}

	meta := &metaPage{
		Magic:           metaMagicV2,
		MetaEpoch:       1,
		RootCatalog:     3,
		RootFreelist:    0,
		LastAppliedLSN:  phase1LSN,
		PageCount:       pageCount,
		CollectionCount: uint64(len(snapshotState.Collections)),
		SnapshotOffset:  snapshotOffset,
		SnapshotLength:  snapshot.size,
		IndexOffset:     indexOffset,
		IndexLength:     indexLength,
		IndexChecksum:   indexBlock.crc,
	}
	for i := range buf {
		buf[i] = 0
	}
	if err := writeFixedPage(destFile, 1, encodeMeta(meta, buf)); err != nil {
		pagePool.Put(bufPtr)
		return fmt.Errorf("backup write meta A: %w", err)
	}

	meta.RootFreelist = math.MaxUint64
	for i := range buf {
		buf[i] = 0
	}
	if err := writeFixedPage(destFile, 2, encodeMeta(meta, buf)); err != nil {
		pagePool.Put(bufPtr)
		return fmt.Errorf("backup write meta B: %w", err)
	}
	pagePool.Put(bufPtr)

	if len(snapshotState.SQLCatalogData) > 0 {
		catalogPage := make([]byte, pageSize)
		copy(catalogPage, snapshotState.SQLCatalogData)
		if err := writeFixedPage(destFile, 3, catalogPage); err != nil {
			return fmt.Errorf("backup write catalog: %w", err)
		}
	}

	if err := snapshot.writeAt(destFile, int64(snapshotOffset), false); err != nil {
		return fmt.Errorf("backup snapshot: %w", err)
	}
	if indexBlock.size > 0 {
		var idxHdr [16]byte
		binary.LittleEndian.PutUint32(idxHdr[0:4], chunkMagic)
		binary.LittleEndian.PutUint16(idxHdr[4:6], chunkTypeIndex)
		binary.LittleEndian.PutUint16(idxHdr[6:8], formatVersion)
		binary.LittleEndian.PutUint32(idxHdr[8:12], uint32(indexBlock.size))
		binary.LittleEndian.PutUint32(idxHdr[12:16], indexBlock.crc)
		if err := writeFullAt(destFile, idxHdr[:], int64(indexOffset)); err != nil {
			return fmt.Errorf("backup write index chunk header: %w", err)
		}
		if err := indexBlock.writeAt(destFile, int64(indexOffset)+16); err != nil {
			return fmt.Errorf("backup write index payload: %w", err)
		}
	}

	// The record checkpoint omits graph state. Preserve the committed graph
	// prefix before appending any transactions after the capture boundary.
	if len(capture.graphWAL) > 0 {
		if err := writeFullAt(destFile, capture.graphWAL, graphOffset); err != nil {
			return fmt.Errorf("backup write graph WAL: %w", err)
		}
	}

	// Phase 3: Catch-up (Brief Lock)
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed.Load() {
		return fmt.Errorf("engine closed during backup")
	}

	if err := e.checkpointLocked(); err != nil {
		return fmt.Errorf("backup final checkpoint: %w", err)
	}

	stat, err := e.file.Stat()
	if err != nil {
		return fmt.Errorf("backup final stat: %w", err)
	}
	currentSize := stat.Size()

	if currentSize > phase1Size {
		if _, err := destFile.Seek(0, io.SeekEnd); err != nil {
			return fmt.Errorf("backup seek temp file: %w", err)
		}
		deltaReader := io.NewSectionReader(e.file, phase1Size, currentSize-phase1Size)
		if _, err := io.Copy(destFile, deltaReader); err != nil {
			return fmt.Errorf("backup copy WAL deltas: %w", err)
		}
	}

	if err := destFile.Sync(); err != nil {
		return fmt.Errorf("backup final sync: %w", err)
	}
	if err := destFile.Close(); err != nil {
		return fmt.Errorf("backup close dest: %w", err)
	}
	if err := syncDatabaseParent(destPath); err != nil {
		return fmt.Errorf("backup sync parent directory: %w", err)
	}

	cleanup = false
	return nil
}

type backupCapture struct {
	graphWAL []byte
	state    *persistedState
	header   *fileHeader
	size     int64
	lsn      uint64
}

func (e *Engine) captureBackup(ctx context.Context, buffers *checkpointBuffers) (backupCapture, error) {
	// Provider-backed indexes read vectors through the storage engine.
	// Call them before holding either the engine mutex or inode lock.
	e.mu.RLock()
	provider := e.indexProvider
	e.mu.RUnlock()
	if provider != nil {
		if err := provider.SnapshotVectors(ctx); err != nil {
			return backupCapture{}, fmt.Errorf("backup snapshot vectors: %w", err)
		}
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed.Load() {
		return backupCapture{}, fmt.Errorf("engine closed")
	}
	if err := e.beginCommit(); err != nil {
		return backupCapture{}, fmt.Errorf("refresh backup snapshot: %w", err)
	}
	defer e.endCommit()
	if err := e.checkpointLocked(); err != nil {
		return backupCapture{}, fmt.Errorf("backup pre-checkpoint: %w", err)
	}
	stat, err := e.file.Stat()
	if err != nil {
		return backupCapture{}, fmt.Errorf("backup stat: %w", err)
	}
	header, err := e.readHeader()
	if err != nil {
		return backupCapture{}, fmt.Errorf("backup read header: %w", err)
	}
	graph, err := e.graphWALThrough(stat.Size(), buffers)
	if err != nil {
		return backupCapture{}, fmt.Errorf("backup capture graph WAL: %w", err)
	}
	return backupCapture{graphWAL: graph, state: captureState(e), header: header, size: stat.Size(), lsn: e.lastLSN.Load()}, nil
}

// Drop destroys the storage engine by closing its file descriptor and removing it
// from the filesystem.
func (e *Engine) Drop(ctx context.Context) error {
	e.mu.Lock()
	if e.closed.Load() {
		e.mu.Unlock()
		return fmt.Errorf("database already closed")
	}
	e.mu.Unlock()

	if err := e.Close(); err != nil {
		return fmt.Errorf("drop close: %w", err)
	}

	if err := os.Remove(e.path); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("drop remove: %w", err)
	}
	if err := syncDatabaseParent(e.path); err != nil {
		return fmt.Errorf("drop sync parent directory: %w", err)
	}

	return nil
}

// compactFile rewrites the database into a fresh temp file containing only the
// current snapshot, then atomically renames it over the original. Caller must
// hold e.mu. The checkpoint that precedes this call must already be fsynced.
func (e *Engine) compactFile() error {
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()
	return e.compactSnapshotLocked(nil)
}

func (e *Engine) compactSnapshotLocked(prepared *snapshotImage) error {
	err := e.compactFileLocked(prepared)
	if err != nil {
		e.compactionErrors++
	}
	return err
}

// checkpointWAL preserves committed graph frames and their transaction
// boundaries in WAL order. Caller must hold the writer lock.
func (e *Engine) checkpointWAL(buffers *checkpointBuffers) ([]byte, error) {
	stat, err := e.file.Stat()
	if err != nil {
		return nil, err
	}
	return e.graphWALThrough(stat.Size(), buffers)
}

func (e *Engine) graphWALThrough(end int64, buffers *checkpointBuffers) ([]byte, error) {
	type graphWALChunk struct {
		off  int64
		size int
		txID uint64
	}
	var scratch []byte
	var headerBuf [16]byte
	var chunks []graphWALChunk
	graphTx := make(map[uint64]bool)
	committedTx := make(map[uint64]bool)
	offset := e.walReplayStart
	if offset < int64(3*pageSize) {
		offset = int64(3 * pageSize)
	}
	reader := replayReader{file: e.file, end: end}
	started := false
	for offset <= end-16 {
		if err := reader.read(headerBuf[:], offset, false); err != nil {
			return nil, err
		}
		header := decodeChunkHeader(headerBuf[:])
		if header.Magic != chunkMagic {
			if rem := offset % int64(pageSize); rem != 0 {
				offset += int64(pageSize) - rem
				continue
			}
			if !started {
				offset += int64(pageSize)
				continue
			}
			break
		}
		started = true
		chunkEnd := offset + 16 + int64(header.PayloadLen)
		if chunkEnd < offset || chunkEnd > end {
			break
		}
		if header.Kind == chunkTypeWAL {
			if int64(cap(scratch)) < int64(header.PayloadLen) {
				scratch = make([]byte, header.PayloadLen)
			}
			payload := scratch[:header.PayloadLen]
			if err := reader.read(payload, offset+16, true); err != nil {
				return nil, err
			}
			record, err := decodeWALRecord(payload)
			if err != nil {
				return nil, err
			}
			switch record.Header.RecordType {
			case recordTypeGraphEdgeAdd, recordTypeGraphEdgeRemove,
				recordTypeGraphNodeDrop, recordTypeGraphVertexLabel:
				graphTx[record.Header.TxID] = true
			case recordTypeTxCommit:
				committedTx[record.Header.TxID] = true
			case recordTypeTxBegin:
				// A later frame determines whether this transaction contains graph data.
			default:
				offset = chunkEnd
				continue
			}
			chunks = append(chunks, graphWALChunk{off: offset, size: 16 + len(payload), txID: record.Header.TxID})
		}
		offset = chunkEnd
	}
	total := 0
	for _, chunk := range chunks {
		if graphTx[chunk.txID] && committedTx[chunk.txID] {
			total += chunk.size
		}
	}
	if total == 0 {
		return nil, nil
	}
	// The writer lock pins this file prefix. Read selected ranges directly
	// into their final positions instead of retaining and joining frame copies.
	preserved := buffers.reserve(total)[:total]
	pos := 0
	for _, chunk := range chunks {
		if !graphTx[chunk.txID] || !committedTx[chunk.txID] {
			continue
		}
		if err := reader.read(preserved[pos:pos+chunk.size], chunk.off, true); err != nil {
			return nil, err
		}
		pos += chunk.size
	}
	return preserved, nil
}

// compactFileLocked implements the actual compaction logic. The caller
// (compactFile) wraps it to increment compactionErrors on failure.
func (e *Engine) compactFileLocked(prepared *snapshotImage) error {
	return e.compactThroughLocked(prepared, nil, nil)
}

func (e *Engine) compactThroughLocked(prepared *snapshotImage, prefix *checkpointPoint, staged *os.File) error {
	e.state.SQLCatalogData = e.catalogData
	snapshot := prepared
	layout := make(snapshotLayout)
	rebuild := prepared == nil || prepared.layout != nil
	if prepared != nil && prepared.layout != nil {
		layout = prepared.layout
	}
	var err error
	if snapshot == nil {
		// Vacuum can run before any regular checkpoint. Preserve the same
		// temporal frontier the append-only checkpoint would publish.
		e.state.CommitCatalog = append(e.state.CommitCatalog[:0], e.commitCatalog...)
		e.state.OldestRetainedLSN = e.oldestRetainedLSN
		snapshot, err = encodeDiskSnapshot(e.path, e.state, layout)
		if err == nil {
			defer snapshot.close()
		}
	}
	if err != nil {
		return fmt.Errorf("compact: encode state: %w", err)
	}
	// Preserve FileID and CreatedUnixNano from the live header.
	origHeader, err := e.readHeader()
	if err != nil {
		return fmt.Errorf("compact: read header: %w", err)
	}

	// Build index block (same as checkpointLocked).
	applied := e.lastLSN.Load()
	if prefix != nil {
		applied = prefix.lsn
	}
	// Graph topology is maintained by external graph instances and is not
	// represented in the persisted record snapshot. Preserve committed graph
	// WAL transactions across compaction so a freshly attached graph can
	// reconstruct its topology after reopen.
	var buffers checkpointBuffers
	defer buffers.release()
	var graphWAL []byte
	var suffix int64
	if prefix != nil {
		// Keep graph-only frames through the captured LSN, then the exact
		// bytes of every subsequent transaction (including graph frames).
		suffix = e.walAppliedOffset - prefix.offset
		graphWAL, err = e.graphWALThrough(prefix.offset, &buffers)
	} else {
		graphWAL, err = e.checkpointWAL(&buffers)
	}
	if err != nil {
		return fmt.Errorf("compact: preserve graph WAL: %w", err)
	}

	if prefix == nil && rebuild {
		graphWAL, err = pruneClosedGraph(graphWAL, e.oldestRetainedLSN)
		if err != nil {
			return fmt.Errorf("compact graph history: %w", err)
		}
	}
	var indexed []byte
	if prefix == nil && rebuild {
		indexed = snapshot.data
	}
	indexBlock, err := e.indexesWithGraph(&buffers, e.state, applied, rebuild, graphWAL, true, indexed, layout)
	if err != nil {
		return fmt.Errorf("serialize indexes: %w", err)
	}
	tmpFile := staged
	if tmpFile == nil {
		tmpFile, err = createCompactionFile(e.file, e.path)
		if err != nil {
			return fmt.Errorf("compact: create temp file: %w", err)
		}
	}
	tmpPath := tmpFile.Name()
	ok := false
	defer func() {
		if !ok && staged == nil {
			tmpFile.Close()
			os.Remove(tmpPath)
		}
	}()

	// ── Calculate layout ───────────────────────────────────────────────────
	// Page 3 is the fixed catalog page. Keep the compacted snapshot after
	// it, just like normal checkpoints, so catalog persistence cannot be
	// overwritten by the snapshot chunk.
	const snapshotOffset = uint64(4 * pageSize)
	indexOffset := snapshotOffset + 16 + snapshot.size
	indexLength := uint64(indexBlock.size)
	totalSize := int64(indexOffset)
	if indexBlock.size > 0 {
		totalSize += 16 + int64(indexLength)
	}
	graphWALOffset := uint64(totalSize)
	if len(graphWAL) > 0 {
		totalSize += int64(len(graphWAL))
	}
	totalSize += suffix
	pageCount := uint64((totalSize + pageSize - 1) / pageSize)

	// ── Page 0: file header ────────────────────────────────────────────────
	fh := &fileHeader{
		FormatVersion:     origHeader.FormatVersion,
		PageSize:          origHeader.PageSize,
		FeatureFlags:      origHeader.FeatureFlags,
		FileID:            origHeader.FileID,
		CreatedUnixNano:   origHeader.CreatedUnixNano,
		Creator:           origHeader.Creator,
		LastCheckpointLSN: applied,
		ActiveMetaPage:    1,
		WALStartPage:      uint64(graphWALOffset / pageSize),
		WALHeadPage:       pageCount,
		WALTailPage:       pageCount,
	}
	copy(fh.Magic[:], origHeader.Magic[:])
	snapshot.setVersion(fh)

	bufPtr := pagePool.Get().(*[]byte)
	buf := *bufPtr
	defer pagePool.Put(bufPtr)
	for i := range buf {
		buf[i] = 0
	}

	if err := writeFixedPage(tmpFile, 0, encodeHeader(fh, buf)); err != nil {
		return fmt.Errorf("compact: write header: %w", err)
	}

	// ── Pages 1 & 2: dual metapages (V2 with index fields) ────────────────
	meta := &metaPage{
		Magic:           metaMagicV2,
		MetaEpoch:       1,
		RootCatalog:     3,
		RootFreelist:    0, // meta A marker
		LastAppliedLSN:  applied,
		PageCount:       pageCount,
		CollectionCount: uint64(e.visibleCollectionCountLocked()),
		SnapshotOffset:  snapshotOffset,
		SnapshotLength:  snapshot.size,
		IndexOffset:     indexOffset,
		IndexLength:     indexLength,
		IndexChecksum:   indexBlock.crc,
	}
	if indexBlock.size > maxChunkSize {
		return fmt.Errorf("compact: index block size %d exceeds limit %d", indexBlock.size, maxChunkSize)
	}

	for i := range buf {
		buf[i] = 0
	}
	if err := writeFixedPage(tmpFile, 1, encodeMeta(meta, buf)); err != nil {
		return fmt.Errorf("compact: write meta A: %w", err)
	}
	meta.RootFreelist = math.MaxUint64 // meta B marker
	for i := range buf {
		buf[i] = 0
	}
	if err := writeFixedPage(tmpFile, 2, encodeMeta(meta, buf)); err != nil {
		return fmt.Errorf("compact: write meta B: %w", err)
	}

	// Write the snapshot after the reserved catalog page.
	if err := snapshot.writeAt(tmpFile, int64(snapshotOffset), staged != nil); err != nil {
		return fmt.Errorf("compact snapshot: %w", err)
	}
	if len(e.catalogData) > 0 {
		catalogPage := make([]byte, pageSize)
		copy(catalogPage, e.catalogData)
		if err := writeFixedPage(tmpFile, 3, catalogPage); err != nil {
			return fmt.Errorf("compact: write catalog page: %w", err)
		}
		e.catalogDirty = false
	}

	// ── Index chunk (if present) ──────────────────────────────────────────
	if indexBlock.size > 0 {
		var idxHdr [16]byte
		binary.LittleEndian.PutUint32(idxHdr[0:4], chunkMagic)
		binary.LittleEndian.PutUint16(idxHdr[4:6], chunkTypeIndex)
		binary.LittleEndian.PutUint16(idxHdr[6:8], formatVersion)
		binary.LittleEndian.PutUint32(idxHdr[8:12], uint32(indexBlock.size))
		binary.LittleEndian.PutUint32(idxHdr[12:16], indexBlock.crc)
		if err := writeFullAt(tmpFile, idxHdr[:], int64(indexOffset)); err != nil {
			return fmt.Errorf("compact: write index chunk header: %w", err)
		}
		if err := indexBlock.writeAt(tmpFile, int64(indexOffset)+16); err != nil {
			return fmt.Errorf("compact: write index block payload: %w", err)
		}
	}
	if len(graphWAL) > 0 {
		if err := writeFullAt(tmpFile, graphWAL, int64(graphWALOffset)); err != nil {
			return fmt.Errorf("compact: write graph WAL: %w", err)
		}
	}

	// ── Fsync before rename ───────────────────────────────────────────────
	if prefix != nil {
		dst := io.NewOffsetWriter(tmpFile, totalSize-suffix)
		src := io.NewSectionReader(e.file, prefix.offset, suffix)
		if _, err := io.CopyN(dst, src, suffix); err != nil {
			return fmt.Errorf("compact: copy WAL suffix: %w", err)
		}
	}
	if err := validateReplacementMetadata(e.file, tmpFile, e.path); err != nil {
		return fmt.Errorf("compact: validate replacement: %w", err)
	}
	if err := tmpFile.Sync(); err != nil {
		return fmt.Errorf("compact: sync: %w", err)
	}
	// Keep both inodes locked through publication. Never close the original
	// before rename: waiters could otherwise append to the orphaned inode.
	if err := e.replaceLocked(tmpPath, tmpFile); err != nil {
		return fmt.Errorf("compact: replace: %w", err)
	}
	// The candidate is now the live descriptor. Never let failure cleanup
	// close it after publication.
	ok = true
	newFile := tmpFile

	// ── Reset bookkeeping to match the compacted file ─────────────────────
	e.activeMetaPage = 1
	e.metaEpoch = 1
	e.rememberSQLCatalogCheckpoint(meta)
	e.walReplayStart = int64(3 * pageSize)
	stat, err := newFile.Stat()
	if err != nil {
		e.disableWrites()
		return err
	}
	e.walAppliedOffset = stat.Size()
	e.pagedBaseEnd = 0
	e.refreshPending = nil
	if prefix != nil {
		e.dirtyBytes -= prefix.bytes
		e.dirtyOps -= prefix.ops
	} else {
		e.dirty = false
		e.dirtyBytes = 0
		e.dirtyOps = 0
	}
	e.checkpoints++

	if err := syncDatabaseParent(e.path); err != nil {
		e.disableWrites()
		return fmt.Errorf("compact: sync parent directory: %w", err)
	}
	return nil
}

// Compact explicitly rewrites the database file, discarding all WAL history
// subsumed by the current snapshot. Blocks until complete. Safe to call at any
// time; the caller does not need to hold any lock.
func (e *Engine) Compact() error {
	// Snapshot vectors from provider-backed indexes into local storage
	// before acquiring e.mu.Lock. Once the lock is held, provider calls
	// would deadlock (e.mu.Lock held; provider.GetByOrdinal needs e.mu.RLock).
	if e.indexProvider != nil {
		if err := e.indexProvider.SnapshotVectors(context.Background()); err != nil {
			return fmt.Errorf("compact: snapshot vectors: %w", err)
		}
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed.Load() {
		return fmt.Errorf("compact: database is closed")
	}
	return e.compactFile()
}

// CompactionErrors returns the count of compaction errors since engine startup.
func (e *Engine) CompactionErrors() uint64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.compactionErrors
}

// appendChunkLocked writes a chunk header + payload at the current file end.
// Caller must hold e.mu. Does NOT fsync — callers that require durability
// (e.g. checkpointLocked) must call e.file.Sync() after appending all chunks.
func (e *Engine) appendChunkLocked(kind uint16, payload []byte) (uint64, error) {
	return e.appendChunkHeaderPayloadLocked(kind, nil, payload)
}

func (e *Engine) appendChunkHeaderPayloadLocked(kind uint16, headerPart, payloadPart []byte) (uint64, error) {
	size := uint64(len(headerPart)) + uint64(len(payloadPart))
	if err := checkChunkSize(kind, size); err != nil {
		return 0, err
	}
	offset, err := e.file.Seek(0, io.SeekEnd)
	if err != nil {
		return 0, err
	}
	checksum := crc32.Update(0, castagnoli, headerPart)
	checksum = crc32.Update(checksum, castagnoli, payloadPart)
	var header [16]byte
	if kind == chunkTypeSnapshot {
		header = snapshotHeader(size, checksum)
	} else {
		binary.LittleEndian.PutUint32(header[0:4], chunkMagic)
		binary.LittleEndian.PutUint16(header[4:6], kind)
		binary.LittleEndian.PutUint16(header[6:8], formatVersion)
		binary.LittleEndian.PutUint32(header[8:12], uint32(size))
		binary.LittleEndian.PutUint32(header[12:16], checksum)
	}
	if err := writeFull(e.file, header[:]); err != nil {
		return 0, err
	}
	if len(headerPart) > 0 {
		if err := writeFull(e.file, headerPart); err != nil {
			return 0, err
		}
	}
	if len(payloadPart) > 0 {
		if err := writeFull(e.file, payloadPart); err != nil {
			return 0, err
		}
	}
	return uint64(offset), nil
}

func (e *Engine) appendTransactionLocked(records []walRecord) (uint64, error) {
	return e.appendTransactionBufferLocked(records, nil, nil, nil)
}

// buf, when provided, is a reservation in the engine's write arena. Put
// workers have already filled their payloads at their final offsets.
func (e *Engine) appendTransactionBufferLocked(records []walRecord, buf []byte, ops []storage.TxOperation, puts []pendingPut) (lsn uint64, retErr error) {
	defer releaseWALFramePayloads(records)
	offset, err := e.file.Seek(0, io.SeekEnd)
	if err != nil {
		return 0, err
	}

	totalSize := 0
	for _, record := range records {
		if err := checkChunkSize(chunkTypeWAL, 40+uint64(len(record.Payload))); err != nil {
			return 0, err
		}
		totalSize += 16 + 40 + len(record.Payload)
	}

	var temporaryArena *memory.Arena
	if totalSize > cap(buf) {
		buf, temporaryArena, err = e.allocateWALWriteBufferLocked(totalSize)
		if err != nil {
			return 0, err
		}
	}
	walWriteComplete := false
	walWriteBytes := 0
	if temporaryArena != nil {
		defer func() {
			if err := e.freeWALWriteArena(temporaryArena); err != nil {
				cleanupErr := fmt.Errorf("free temporary WAL arena: %w", err)
				if walWriteComplete {
					// The transaction reached the WAL, but cleanup prevents the
					// caller from syncing and publishing it. Recovery may still
					// replay it, so fence this Engine and report ambiguity.
					e.disableWrites()
					cleanupErr = &ambiguousWriteError{n: walWriteBytes, err: cleanupErr}
				}
				retErr = errors.Join(retErr, cleanupErr)
			}
		}()
	}
	var written uint64
	for _, record := range records {
		// Reserve space in buf for chunk header + frame header.
		start := len(buf)
		buf = buf[:start+16+40]

		// Write frame header directly into buf — no stack array escape.
		fh := buf[start+16 : start+16+40]
		binary.LittleEndian.PutUint32(fh[0:4], record.Header.Magic)
		binary.LittleEndian.PutUint16(fh[4:6], record.Header.Version)
		binary.LittleEndian.PutUint16(fh[6:8], record.Header.RecordType)
		binary.LittleEndian.PutUint64(fh[8:16], record.Header.LSN)
		binary.LittleEndian.PutUint64(fh[16:24], record.Header.TxID)
		binary.LittleEndian.PutUint64(fh[24:32], record.Header.PrevLSN)
		binary.LittleEndian.PutUint32(fh[32:36], record.Header.PayloadLen)
		binary.LittleEndian.PutUint32(fh[36:40], record.Header.Checksum)

		payloadLen := uint32(40 + len(record.Payload))
		checksum := crc32.Update(0, castagnoli, fh)
		checksum = crc32.Update(checksum, castagnoli, record.Payload)

		// Write chunk header directly into buf.
		ch := buf[start : start+16]
		binary.LittleEndian.PutUint32(ch[0:4], chunkMagic)
		binary.LittleEndian.PutUint16(ch[4:6], chunkTypeWAL)
		binary.LittleEndian.PutUint16(ch[6:8], formatVersion)
		binary.LittleEndian.PutUint32(ch[8:12], payloadLen)
		binary.LittleEndian.PutUint32(ch[12:16], checksum)

		buf = append(buf, record.Payload...)
		written += uint64(16 + 40 + len(record.Payload))
	}

	e.syncedFile = nil
	var writeErr error
	var n int
	if e.walWriteFn != nil {
		n, writeErr = e.walWriteFn(buf)
	} else {
		n, writeErr = e.file.Write(buf)
	}
	if writeErr != nil {
		if n > 0 {
			// Partial bytes reached the file before the error: ambiguous.
			return written, &ambiguousWriteError{n: n, err: writeErr}
		}
		// Nothing reached the file: known pre-write failure, safe to retry.
		return written, writeErr
	}
	if n != len(buf) {
		return written, &ambiguousWriteError{n: n, err: fmt.Errorf("short write: wrote %d of %d bytes", n, len(buf))}
	}
	walWriteComplete = true
	walWriteBytes = n
	if err := e.stageChanges(records, ops, puts); err != nil {
		e.disableWrites()
		return written, err
	}
	e.walTransactions++
	e.walBytes += written
	// The append lock is held, so the bytes just written are ours and the
	// file now ends where this instance has applied up to.
	e.walAppliedOffset = offset + int64(written)
	return written, nil
}

func (e *Engine) freeWALWriteArena(arena *memory.Arena) error {
	if e.walArenaFreeFn != nil {
		return e.walArenaFreeFn(arena)
	}
	return arena.Free()
}

func releaseWALFramePayloads(records []walRecord) {
	for i := range records {
		if records[i].PayloadEncoder != nil {
			releaseDetachedPayload(records[i].Payload, records[i].PayloadEncoder)
			records[i].PayloadEncoder = nil
		}
	}
}

func (e *Engine) syncWALLocked() error {
	if !e.walSync {
		return nil
	}
	var err error
	if e.walSyncFn != nil {
		err = e.walSyncFn(e.file)
	} else {
		err = e.file.Sync()
	}
	if err != nil {
		return fmt.Errorf("sync WAL: %w", err)
	}
	if e.walSyncFn == nil {
		e.syncedFile, e.syncedEnd = e.file, e.walAppliedOffset
	}
	return nil
}

// allocateWALWriteBufferLocked returns an off-heap buffer with exactly size
// bytes of append capacity. Normal transactions reuse one mmap-backed arena;
// unusually large transactions receive a temporary exact-size mapping rather
// than falling back to the Go heap. Caller must hold e.mu.
func (e *Engine) allocateWALWriteBufferLocked(size int) ([]byte, *memory.Arena, error) {
	if size <= 0 {
		return nil, nil, fmt.Errorf("invalid WAL write buffer size %d", size)
	}

	arena := e.walWriteArena
	if size <= walWriteArenaSize {
		if arena == nil {
			var err error
			arena, err = memory.NewArena(walWriteArenaSize, 64)
			if err != nil {
				return nil, nil, fmt.Errorf("allocate WAL write arena: %w", err)
			}
			e.walWriteArena = arena
		} else {
			arena.Reset()
		}
	} else {
		var err error
		arena, err = memory.NewArena(uint64(size), 64)
		if err != nil {
			return nil, nil, fmt.Errorf("allocate temporary WAL write arena (%d bytes): %w", size, err)
		}
	}

	ptr, err := arena.Alloc(uint64(size))
	if err != nil {
		if arena != e.walWriteArena {
			_ = arena.Free()
		}
		return nil, nil, fmt.Errorf("reserve WAL write buffer (%d bytes): %w", size, err)
	}
	buf := unsafe.Slice((*byte)(ptr), size)[:0:size]
	if arena == e.walWriteArena {
		return buf, nil, nil
	}
	return buf, arena, nil
}

func (e *Engine) nextLSN() uint64 {
	return e.lastLSN.Add(1)
}

func (e *Engine) nextTxID() uint64 {
	return e.lastTxID.Add(1)
}

func newFrame(recordType uint16, lsn, txID, prevLSN uint64, payload encodedPayload) walRecord {
	return walRecord{
		Header: walFrameHeader{
			Magic:      chunkMagic,
			Version:    formatVersion,
			RecordType: recordType,
			LSN:        lsn,
			TxID:       txID,
			PrevLSN:    prevLSN,
			PayloadLen: uint32(len(payload.bytes)),
			Checksum:   crc32.Checksum(payload.bytes, castagnoli),
		},
		Payload:        payload.bytes,
		PayloadEncoder: payload.encoder,
	}
}

func releaseDetachedPayload(payload []byte, enc *util.BinaryEncoder) {
	if enc == nil {
		return
	}
	if payload != nil {
		enc.Buf = payload[:0]
	}
	util.ReleaseBinaryEncoder(enc)
}

// pendingCommitTS buffers the timestamp of the next TxCommit frame. It is
// set by makeTxCommitFrame and consumed by recordPendingCommitLocked after
// the WAL sync succeeds. This avoids recording non-durable commits.
var _ = func() int { return 0 } // suppress unused warning for the field reference below

// makeTxCommitFrame creates a TxCommit WAL frame with the current UTC
// timestamp embedded in the payload. The timestamp is clamped to never
// decrease: if the wall clock moves backward or the previous pending
// timestamp is higher, the maximum is used. The timestamp is buffered in
// pendingCommitLSN/TS; the caller must invoke recordPendingCommitLocked after
// syncWALLocked succeeds. Caller must hold e.mu.
func (e *Engine) makeTxCommitFrame(commitLSN, txID, prevLSN uint64) walRecord {
	now := time.Now().UTC().UnixNano()
	// Clamp to previous entry if clock moved backward.
	if len(e.commitCatalog) > 0 {
		if prev := e.commitCatalog[len(e.commitCatalog)-1].Timestamp; now < prev {
			now = prev
		}
	}
	// Clamp to pending timestamp from an earlier frame in the same batch.
	if e.pendingCommitTS != 0 && now < e.pendingCommitTS {
		now = e.pendingCommitTS
	}
	e.pendingCommitTS = now
	e.pendingCommitLSN = commitLSN
	payload := encodeTxCommitPayload(txCommitPayload{Timestamp: now, Nonce: changeNonce()})
	return newFrame(recordTypeTxCommit, commitLSN, txID, prevLSN, payload)
}

// recordPendingCommitLocked publishes the buffered commit timestamp to the
// in-memory catalog. Must be called after syncWALLocked succeeds.
func (e *Engine) recordPendingCommitLocked() {
	if e.peers != nil && (len(e.pendingChanges) > 0 || e.pendingCommitLSN != 0) {
		e.seenGeneration.Store(e.peers.generation.Add(1))
	}
	for _, commit := range e.pendingChanges {
		e.publishChanges(commit)
		e.recordCommitLocked(commit.LSN, commit.Timestamp)
	}
	clear(e.pendingChanges)
	e.pendingChanges = e.pendingChanges[:0]
	if e.pendingCommitLSN != 0 {
		e.recordCommitLocked(e.pendingCommitLSN, e.pendingCommitTS)
		e.pendingCommitLSN = 0
		e.pendingCommitTS = 0
	}
}

// recordCommitLocked merges a commit from live publication or WAL recovery.
// Checkpoints already contain their commit catalog, while retained graph WAL
// may replay older commits. Replaying those must not regress the catalog tail
// or duplicate entries used by timestamp-to-LSN resolution.
func (e *Engine) recordCommitLocked(lsn uint64, ts int64) {
	if lsn < e.oldestRetainedLSN {
		return
	}
	n := len(e.commitCatalog)
	if n == 0 || e.commitCatalog[n-1].LSN < lsn {
		e.commitCatalog = append(e.commitCatalog, commitEntry{LSN: lsn, Timestamp: ts})
		return
	}
	pos := sort.Search(n, func(i int) bool { return e.commitCatalog[i].LSN >= lsn })
	if pos < n && e.commitCatalog[pos].LSN == lsn {
		return
	}
	e.commitCatalog = append(e.commitCatalog, commitEntry{})
	copy(e.commitCatalog[pos+1:], e.commitCatalog[pos:n])
	e.commitCatalog[pos] = commitEntry{LSN: lsn, Timestamp: ts}
}

// normalizeCommitCatalogLocked repairs snapshots written by earlier versions
// that appended already-checkpointed WAL commits after the catalog's true tail.
func (e *Engine) normalizeCommitCatalogLocked() {
	sort.SliceStable(e.commitCatalog, func(i, j int) bool { return e.commitCatalog[i].LSN < e.commitCatalog[j].LSN })
	count := 0
	for _, entry := range e.commitCatalog {
		if count > 0 && e.commitCatalog[count-1].LSN == entry.LSN {
			continue
		}
		e.commitCatalog[count] = entry
		count++
	}
	e.commitCatalog = e.commitCatalog[:count]
}

// commitTimestampForLSN returns the UTC timestamp for a committed LSN by
// binary-searching the catalog. Returns (0, false) if the LSN is not found.
func (e *Engine) commitTimestampForLSN(lsn uint64) (int64, bool) {
	entries := e.commitCatalog
	if n := len(entries); n > 0 && entries[n-1].LSN == lsn {
		return entries[n-1].Timestamp, true
	}
	i := sort.Search(len(entries), func(i int) bool { return entries[i].LSN >= lsn })
	if i < len(entries) && entries[i].LSN == lsn {
		return entries[i].Timestamp, true
	}
	return 0, false
}

// ResolveTimestamp returns the latest committed LSN whose commit timestamp
// is <= t, and that timestamp. If t is before the earliest retained commit,
// ErrRetentionExpired is returned. If t is after the latest commit, the
// latest commit is returned.
func (e *Engine) ResolveTimestamp(t time.Time) (uint64, time.Time, error) {
	if err := e.RefreshLocalCommits(); err != nil {
		return 0, time.Time{}, err
	}
	if e.paged.Load() {
		if c, ok, err := e.pagedCommit(0, &t); err != nil {
			return 0, time.Time{}, err
		} else if ok {
			return c.LSN, time.Unix(0, c.Timestamp).UTC(), nil
		}
	}
	if err := e.materialize(); err != nil {
		return 0, time.Time{}, err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	return e.resolveTimestampLocked(t)
}

func (e *Engine) resolveTimestampLocked(t time.Time) (uint64, time.Time, error) {
	if len(e.commitCatalog) == 0 {
		return 0, time.Time{}, ErrNoCommits
	}

	first := e.commitCatalog[0]

	// Before the earliest retained commit.
	if e.oldestRetainedLSN > 0 && first.LSN < e.oldestRetainedLSN {
		// Scan forward to the first retained entry.
		for _, entry := range e.commitCatalog {
			if entry.LSN >= e.oldestRetainedLSN {
				first = entry
				break
			}
		}
	}
	if t.Before(time.Unix(0, first.Timestamp)) {
		return 0, time.Time{}, fmt.Errorf("%w: requested %s, oldest retained %s",
			ErrRetentionExpired, t.UTC().Format(time.RFC3339Nano),
			time.Unix(0, first.Timestamp).UTC().Format(time.RFC3339Nano))
	}

	// Binary search: find the rightmost entry with Timestamp <= target.
	lo, hi := 0, len(e.commitCatalog)-1
	for lo < hi {
		mid := (lo + hi + 1) / 2
		if !t.Before(time.Unix(0, e.commitCatalog[mid].Timestamp)) {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	entry := e.commitCatalog[lo]
	return entry.LSN, time.Unix(0, entry.Timestamp).UTC(), nil
}

// ResolveLSN returns the commit timestamp for an exact LSN.
func (e *Engine) ResolveLSN(lsn uint64) (time.Time, error) {
	if err := e.RefreshLocalCommits(); err != nil {
		return time.Time{}, err
	}
	if e.paged.Load() {
		if c, ok, err := e.pagedCommit(lsn, nil); err != nil {
			return time.Time{}, err
		} else if ok {
			return time.Unix(0, c.Timestamp).UTC(), nil
		}
	}
	if err := e.materialize(); err != nil {
		return time.Time{}, err
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	if e.oldestRetainedLSN > 0 && lsn < e.oldestRetainedLSN {
		return time.Time{}, fmt.Errorf("%w: LSN %d < oldest retained %d", ErrRetentionExpired, lsn, e.oldestRetainedLSN)
	}
	ts, ok := e.commitTimestampForLSN(lsn)
	if !ok {
		return time.Time{}, fmt.Errorf("%w: LSN %d", ErrUnknownLSN, lsn)
	}
	return time.Unix(0, ts).UTC(), nil
}

// LatestCommitLSN returns the latest committed TxCommit LSN from the durable
// commit catalog. It never reports an allocated-but-uncommitted sequence.
func (e *Engine) LatestCommitLSN() (uint64, error) {
	// Another process may have committed since this instance last looked.
	// Catch up before answering, so the commit LSN is the file's, not this
	// instance's memory of it.
	if err := e.refreshIfBehind(); err != nil {
		return 0, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()

	if len(e.commitCatalog) == 0 {
		return 0, ErrNoCommits
	}
	return e.commitCatalog[len(e.commitCatalog)-1].LSN, nil
}

var (
	ErrNoCommits        = fmt.Errorf("no commits in catalog")
	ErrRetentionExpired = fmt.Errorf("retention expired")
	ErrUnknownLSN       = fmt.Errorf("unknown LSN")
)

func (e *Engine) createCollection(name string, config storage.CollectionConfig) error { // The commit lock covers the LSN allocation and the append that go
	// with it, and brings this instance up to date with the file first.
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.writesAvailable(); err != nil {
		return err
	}
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}
	if collection := e.state.Collections[name]; collection != nil && !collection.Deleted {
		return fmt.Errorf("collection %s already exists", name)
	}

	payload, err := encodeCollectionCreatePayloadBinary(collectionCreatePayload{Name: name, Config: config})
	if err != nil {
		return err
	}
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	opLSN := e.nextLSN()
	commitLSN := e.nextLSN()
	frames := []walRecord{
		newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()),
		newFrame(recordTypeCollectionCreate, opLSN, txID, beginLSN, payload),
		e.makeTxCommitFrame(commitLSN, txID, opLSN),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()
	e.applyCreateCollection(name, config, opLSN)
	e.collections[name] = &Collection{engine: e, name: name}
	e.markDirtyLocked(written, 1)
	return e.maybeCheckpointLocked()
}

// batchFlusher is a background goroutine that periodically flushes the WAL batch buffer.
// It wakes up every batchFlushInterval and flushes any accumulated entries.
func (e *Engine) batchFlusher() {
	ticker := time.NewTicker(batchFlushInterval)
	defer ticker.Stop()

	timer := time.NewTimer(batchFlushInterval)
	defer timer.Stop()

	for {
		select {
		case <-e.ctx.Done():
			return
		case <-ticker.C:
			_ = e.flushBatch()
		case <-e.batchBuffer.flusher:
			e.waitForGroupCommit()
			_ = e.flushBatch()
		case <-timer.C:
			_ = e.flushBatch()
		}
		// Reset timer for next iteration
		if !timer.Stop() {
			select {
			case <-timer.C:
			default:
			}
		}
		timer.Reset(batchFlushInterval)
	}
}

// A serial writer cannot submit its next operation until this one completes.
// After two solo flushes, skip the default coalescing delay while the queue
// stays isolated. Periodically probe for new peers. Explicit group targets
// bypass this policy, and all writes still use the same durable flush.
func (e *Engine) defaultGroupCommitDelay() time.Duration {
	waiters := atomic.LoadInt32(&e.batchBuffer.pendingWaiters)
	if waiters == 1 {
		e.batchBuffer.mu.Lock()
		entries := e.batchBuffer.entries
		graphOnly := len(entries) == 1 && entries[0].graphWork > 0 && entries[0].count() == 0
		serial := len(entries) == 1 && e.batchBuffer.soloFlushes >= 2
		e.batchBuffer.mu.Unlock()
		if graphOnly || serial {
			return 0
		}
	}
	return adaptiveGroupCommitWindow(waiters)
}

func (e *Engine) waitForGroupCommit() {
	target := e.groupCommitTarget
	if target <= 0 {
		delay := e.defaultGroupCommitDelay()
		if delay > 0 {
			time.Sleep(delay)
		}
		return
	}

	deadline := time.Now().Add(e.groupCommitMaxDelay)
	step := time.Duration(groupCommitStepWindow.Load())
	if step <= 0 {
		step = 100 * time.Microsecond
	}
	for atomic.LoadInt32(&e.batchBuffer.pendingWaiters) < target {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return
		}
		if step > remaining {
			step = remaining
		}
		time.Sleep(step)
	}
}

func adaptiveGroupCommitWindow(waiters int32) time.Duration {
	window := time.Duration(groupCommitWindow.Load())
	if window <= 0 {
		return 0
	}
	if waiters <= 1 {
		return window
	}
	step := time.Duration(groupCommitStepWindow.Load())
	maxWindow := time.Duration(groupCommitMaxWindow.Load())
	delay := window + time.Duration(waiters-1)*step
	if delay > maxWindow {
		return maxWindow
	}
	return delay
}

func (e *Engine) requestBatchFlush() {
	if !atomic.CompareAndSwapInt32(&e.batchBuffer.flushSignalPending, 0, 1) {
		return
	}
	select {
	case e.batchBuffer.flusher <- struct{}{}:
	default:
	}
}

// flushBatch flushes all accumulated entries in the batch buffer to WAL.
// It acquires the engine mutex and writes all buffered entries as a single transaction.
// If the buffer is empty, this is a no-op.
// After flushing, it signals any waiting foreground flush completions.
// Returns the first error encountered during flush, or nil on success.
func (e *Engine) flushBatch() error {
	e.batchBuffer.flushMu.Lock()
	defer e.batchBuffer.flushMu.Unlock()

	e.batchBuffer.mu.Lock()
	if len(e.batchBuffer.entries) == 0 && len(e.batchBuffer.flushNow) == 0 {
		e.batchBuffer.mu.Unlock()
		atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
		return nil
	}
	// Take ownership of the buffer and reset
	entries := e.batchBuffer.entries
	e.batchBuffer.entries = e.batchBuffer.spareEntries[:0]
	e.batchBuffer.spareEntries = nil
	// Take ownership of pending flush completions
	pendingFlushes := e.batchBuffer.flushNow
	if len(entries) == 1 && len(pendingFlushes) == 1 {
		e.batchBuffer.soloFlushes = (e.batchBuffer.soloFlushes + 1) % 32
	} else {
		e.batchBuffer.soloFlushes = 0
	}
	e.batchBuffer.flushNow = e.batchBuffer.spareFlushNow[:0]
	e.batchBuffer.spareFlushNow = nil
	e.batchBuffer.mu.Unlock()
	atomic.AddInt32(&e.batchBuffer.pendingWaiters, -int32(len(pendingFlushes)))
	if e.batchQueueOwnedHook != nil {
		e.batchQueueOwnedHook()
	}
	defer func() {
		for i := range entries {
			releaseBatchEntryPayloads(&entries[i])
			entries[i] = batchEntry{}
		}
		clear(pendingFlushes)
		e.batchBuffer.mu.Lock()
		e.batchBuffer.spareEntries = entries[:0]
		e.batchBuffer.spareFlushNow = pendingFlushes[:0]
		e.batchBuffer.mu.Unlock()
	}()

	// Nothing to flush and no one waiting — unless graph edges are queued.
	if len(entries) == 0 && len(pendingFlushes) == 0 {
		hasGraphEdges := false
		for i := range entries {
			if len(entries[i].graphAdds)+len(entries[i].graphRemoves)+len(entries[i].graphNodeDrops) > 0 {
				hasGraphEdges = true
				break
			}
		}
		if !hasGraphEdges {
			return nil
		}
	}

	// Acquire engine lock for state modifications
	e.mu.Lock()
	defer e.mu.Unlock()

	// Signal all waiters with the result
	var firstErr error
	signalErr := func(err error) {
		if err != nil && firstErr == nil {
			firstErr = err
		}
		for i, request := range pendingFlushes {
			var durable storage.DurableRange
			if i < len(entries) {
				durable.FirstLSN = entries[i].firstLSN
				durable.CommitLSN = entries[i].commitLSN
			}
			e.walRequests.complete(request, durable, err)
		}
	}

	if e.closed.Load() {
		signalErr(fmt.Errorf("database is closed"))
		atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
		return fmt.Errorf("database is closed")
	}

	// Re-check the write gate AFTER taking ownership of the queue. A writer
	// may have been admitted just before another batch hit an ambiguous
	// WAL/sync failure; its entry now sits in this owned buffer. No queued
	// work may survive the transition into recovery-required state: complete
	// every waiter with errRecoveryRequired, recycle the entries without
	// any WAL write, and never write back GraphNodeIDs.
	if err := e.writesAvailable(); err != nil {
		signalErr(err)
		atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
		return err
	}

	batchedEntries := 0
	for i := range entries {
		batchedEntries += entries[i].count()
	}

	// Write contiguous collection runs directly. This preserves grouping without
	// allocating merged descriptor and pointer slices for the common scalar path.
	for start := 0; start < len(entries); {
		end := start + 1
		for end < len(entries) && entries[end].collection == entries[start].collection {
			end++
		}
		written, firstLSN, commitLSN, err := e.appendBatchRunWALLocked(entries[start:end])
		if err != nil {
			// Ambiguous write: partial bytes may have reached the file. Gate
			// all further writes on this instance; recovery at reopen
			// reconciles the WAL. A known pre-write failure (zero bytes)
			// stays retryable.
			if isAmbiguousWriteError(err) {
				e.disableWrites()
			}
			signalErr(err)
			atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
			return err
		}
		for i := start; i < end; i++ {
			entries[i].firstLSN = firstLSN
			entries[i].commitLSN = commitLSN
		}
		entries[start].walBytes = written
		start = end
	}
	if err := e.syncWALLocked(); err != nil {
		// Post-WAL-write sync failure: the transaction is ambiguous — it may
		// replay after restart. Refuse all further writes on this instance
		// so no candidate ID can be reused in-process.
		e.disableWrites()
		signalErr(err)
		atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
		return err
	}
	e.recordPendingCommitLocked()
	// Publish staged graph mutations AFTER durable sync. Each batch's
	// graphCommitTarget receives the shared commit LSN so temporal edge
	// intervals are stamped correctly.
	for i := range entries {
		if entries[i].graphCommitTarget != nil && entries[i].commitLSN != 0 {
			entries[i].graphCommitTarget(entries[i].commitLSN)
		}
	}

	// Sync succeeded — now commit GraphNodeID state: advance counter,
	// publish reverse-directory mappings, and write IDs back to caller entries.
	for start := 0; start < len(entries); {
		end := start + 1
		for end < len(entries) && entries[end].collection == entries[start].collection {
			end++
		}
		for i := start; i < end; i++ {
			for j := 0; j < entries[i].count(); j++ {
				if j >= len(entries[i].assignedNodeIDs) {
					continue
				}
				gid := entries[i].assignedNodeIDs[j]
				if gid == 0 {
					continue
				}
				entry := entries[i].entryAt(j)
				// Only advance counter for freshly allocated IDs (those >= current state).
				if gid >= e.state.NextGraphNodeID {
					e.state.NextGraphNodeID = gid + 1
					e.nextGraphNodeID.Store(e.state.NextGraphNodeID)
				}
				// Write-back to caller's entry — safe now that sync succeeded.
				entry.GraphNodeID = gid
			}
			entries[i].assignedNodeIDs = nil
		}
		// Publish reverse-directory mappings for fresh IDs.
		if e.reverseDir != nil {
			for _, a := range entries[start].newNodeAssignments {
				e.reverseDir.commitEntry(a.graphNodeID, a.reservedPtr, reverseEntry{
					collectionID: a.collectionID,
					ordinal:      a.ordinal,
					tombstone:    false,
				})
			}
		}
		entries[start].newNodeAssignments = nil
		start = end
	}
	for start := 0; start < len(entries); {
		end := start + 1
		for end < len(entries) && entries[end].collection == entries[start].collection {
			end++
		}
		lsn := entries[start].firstLSN
		for i := start; i < end; i++ {
			for j := 0; j < entries[i].count(); j++ {
				entry := entries[i].entryAt(j)
				if err := e.applyRecordPutFields(entries[i].collection, entry.ID, entry.Ordinal, entry.GraphNodeID, entry.Vector, entry.Metadata, entries[start].commitLSN, true); err != nil {
					signalErr(err)
					atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
					return err
				}
				lsn++
			}
		}
		e.markDirtyLocked(entries[start].walBytes, int(lsn-entries[start].firstLSN))
		start = end
	}
	if err := e.maybeCheckpointLocked(); err != nil {
		signalErr(err)
		atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)
		return err
	}

	e.batchFlushes++
	e.batchedEntries += uint64(batchedEntries)
	signalErr(nil)
	atomic.StoreInt32(&e.batchBuffer.flushSignalPending, 0)

	e.batchBuffer.mu.Lock()
	pendingAgain := len(e.batchBuffer.entries) > 0 || len(e.batchBuffer.flushNow) > 0
	e.batchBuffer.mu.Unlock()
	if pendingAgain {
		e.requestBatchFlush()
	}
	return nil
}

func (e *Engine) appendBatchRunWALLocked(batches []batchEntry) (uint64, uint64, uint64, error) {
	if len(batches) == 0 {
		return 0, 0, 0, nil
	}
	// The commit lock covers the LSN allocation and the append that go with
	// it, and brings this instance up to date with the file first.
	if err := e.beginRowCommit(); err != nil {
		return 0, 0, 0, err
	}
	defer e.endCommit()
	hasRecords := false
	for i := range batches {
		if batches[i].count() > 0 {
			hasRecords = true
			break
		}
	}

	var collection *persistedCollection
	if hasRecords {
		collection = e.state.Collections[batches[0].collection]
		if collection == nil || collection.Deleted {
			return 0, 0, 0, fmt.Errorf("collection %s not found", batches[0].collection)
		}
	} else {
		collection = e.state.Collections[batches[0].collection]
	}

	// Private storage writes reserve speculatively so group commit remains cheap.
	// A remote writer may have consumed those slots before the batch flushes.
	// Public reservations are already durable and must retain their hook/index ID.
	for i := range batches {
		for j := 0; j < batches[i].count(); j++ {
			entry := batches[i].entryAt(j)
			if entry == nil {
				continue
			}
			if err := e.seedRow(batches[i].collection, entry.ID); err != nil {
				return 0, 0, 0, err
			}
			if current := collection.record(entry.ID, &recordValue{}); current != nil {
				entry.Ordinal = current.Ordinal
			} else if !entry.OrdinalReserved && entry.Ordinal < collection.NextOrdinal {
				ordinal, err := reserveOrdinal(collection)
				if err != nil {
					return 0, 0, 0, err
				}
				entry.Ordinal = ordinal
			}
		}
	}

	entryCount := 0
	maxOrdinal := -1
	for i := range batches {
		entryCount += batches[i].count()
		for j := 0; j < batches[i].count(); j++ {
			entry := batches[i].entryAt(j)
			if entry != nil && int(entry.Ordinal) > maxOrdinal {
				maxOrdinal = int(entry.Ordinal)
			}
		}
	}
	if maxOrdinal >= 0 {
		ensureOrdinalCapacity(collection, maxOrdinal+1)
	}
	ensureRecordCapacity(collection, entryCount)

	// Estimate one frame per contiguous block. Mixed runs grow on demand.
	graphFrameCount := 0
	for i := range batches {
		graphFrameCount += (len(batches[i].graphAdds)+maxBlockRows-1)/maxBlockRows + len(batches[i].graphRemoves) + len(batches[i].graphNodeDrops)
	}

	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	frames := make([]walRecord, entryCount+1, entryCount+graphFrameCount+2)
	frames[0] = newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload())
	prevLSN := beginLSN
	frameIndex := 1

	type recordKey struct{ id string }
	assignedIDs := make(map[recordKey]uint64)
	nextID := e.state.NextGraphNodeID
	numAllocated := uint64(0)
	// entryNodeIDs[i][j] is the GraphNodeID for batches[i].entryAt(j).
	// Populated here, written to caller entries only after sync succeeds.
	entryNodeIDs := make([][]uint64, len(batches))
	for i := range batches {
		entryNodeIDs[i] = make([]uint64, batches[i].count())
	}

	// Phase 1: determine candidate GraphNodeIDs for every entry. New IDs
	// are counted but NOT yet published to the reverse directory.
	for i := range batches {
		for j := 0; j < batches[i].count(); j++ {
			entry := batches[i].entryAt(j)

			var graphNodeID uint64
			mapKey := recordKey{id: entry.ID}

			current := collection.record(entry.ID, &recordValue{})
			if assigned, ok := assignedIDs[mapKey]; ok {
				graphNodeID = assigned
			} else if current != nil && !current.Deleted && current.GraphNodeID != 0 {
				graphNodeID = current.GraphNodeID
			} else {
				if nextID == math.MaxUint64 {
					releaseWALFramePayloads(frames[:frameIndex])
					return 0, 0, 0, fmt.Errorf("GraphNodeID overflow")
				}
				graphNodeID = nextID
				nextID++
				numAllocated++
				assignedIDs[mapKey] = graphNodeID
			}

			entryNodeIDs[i][j] = graphNodeID
		}
	}

	// Phase 2: pre-admission — reserve reverse directory capacity for new
	// IDs before WAL append. Failing here means we reject the batch before
	// writing anything to disk.
	var newAssignments []newNodeAssignment
	if e.reverseDir != nil && numAllocated > 0 {
		ptrs, err := e.reverseDir.reserve(int(numAllocated))
		if err != nil {
			releaseWALFramePayloads(frames[:frameIndex])
			return 0, 0, 0, err
		}
		seenGIDs := make(map[uint64]bool, int(numAllocated))
		ptrIdx := 0
		for i := range batches {
			for j := 0; j < batches[i].count(); j++ {
				entry := batches[i].entryAt(j)
				gid := entryNodeIDs[i][j]
				// Only freshly-allocated IDs need a reverse mapping.
				if _, isAssigned := assignedIDs[recordKey{id: entry.ID}]; !isAssigned {
					continue
				}
				if seenGIDs[gid] {
					continue
				}
				seenGIDs[gid] = true
				newAssignments = append(newAssignments, newNodeAssignment{
					graphNodeID:  gid,
					reservedPtr:  ptrs[ptrIdx],
					collectionID: uint64(collection.ID),
					ordinal:      entry.Ordinal,
				})
				ptrIdx++
			}
		}
	}

	// Phase 3: build WAL frames with candidate IDs.
	for i := range batches {
		for j := 0; j < batches[i].count(); j++ {
			entry := batches[i].entryAt(j)
			graphNodeID := entryNodeIDs[i][j]

			encoded, err := encodeRecordPutPayloadBinary(recordPutPayload{
				Collection:  batches[i].collection,
				ID:          entry.ID,
				Ordinal:     entry.Ordinal,
				Vector:      entry.Vector,
				Metadata:    entry.Metadata,
				GraphNodeID: graphNodeID,
			})
			if err != nil {
				releaseWALFramePayloads(frames[:frameIndex])
				return 0, 0, 0, err
			}

			lsn := e.nextLSN()
			frames[frameIndex] = newFrame(recordTypeRecordPut, lsn, txID, prevLSN, encoded)
			if batches[i].entry != nil {
				batches[i].encodedOne = encodedPayload{}
			} else if j < len(batches[i].encoded) {
				batches[i].encoded[j] = encodedPayload{}
			}
			prevLSN = lsn
			frameIndex++
		}
	}
	// Insert graph edge frames into the same WAL transaction.
	for i := range batches {
		for _, op := range batches[i].graphRemoves {
			lsn := e.nextLSN()
			payload := encodeGraphEdgeRemovePayload(graphEdgeRemovePayload{Collection: op.Collection, Src: op.Src, Tgt: op.Tgt, Kind: op.Kind})
			frames = append(frames, newFrame(recordTypeGraphEdgeRemove, lsn, txID, prevLSN, payload))
			prevLSN = lsn
		}
		for adds := batches[i].graphAdds; len(adds) > 0; {
			lsn := e.nextLSN()
			frame, n := e.edgeFrame(edgeRun{adds: adds}, lsn, txID, prevLSN)
			frames = append(frames, frame)
			prevLSN = lsn
			adds = adds[n:]
		}
		for _, drop := range batches[i].graphNodeDrops {
			lsn := e.nextLSN()
			payload := encodeGraphNodeDropPayload(graphNodeDropPayload{Collection: drop.Collection, NodeID: drop.NodeID})
			frames = append(frames, newFrame(recordTypeGraphNodeDrop, lsn, txID, prevLSN, payload))
			prevLSN = lsn
		}
	}
	commitLSN := e.nextLSN()
	frames = append(frames, e.makeTxCommitFrame(commitLSN, txID, prevLSN))

	written, err := e.appendTransactionLocked(frames)
	for i := range batches {
		batches[i].encoded = nil
	}
	if err != nil {
		return written, 0, 0, err
	}

	// WAL bytes are on disk (not yet synced). Store per-entry IDs and
	// reverse-directory reservations so flushBatch can publish them after
	// sync succeeds. Do NOT advance NextGraphNodeID or write to caller
	// entries yet.
	for i := range batches {
		batches[i].assignedNodeIDs = entryNodeIDs[i]
	}
	if len(newAssignments) > 0 {
		batches[0].newNodeAssignments = newAssignments
	}

	return written, frames[1].Header.LSN, commitLSN, nil
}

func releaseBatchEntryPayloads(batch *batchEntry) {
	if batch.encodedOne.encoder != nil {
		releaseDetachedPayload(batch.encodedOne.bytes, batch.encodedOne.encoder)
		batch.encodedOne = encodedPayload{}
	}
	for i := range batch.encoded {
		if batch.encoded[i].encoder != nil {
			releaseDetachedPayload(batch.encoded[i].bytes, batch.encoded[i].encoder)
			batch.encoded[i] = encodedPayload{}
		}
	}
}

func (e *Engine) putRecords(ctx context.Context, name string, entries []*index.VectorEntry) (walRequestHandle, error) {
	if err := e.writesAvailable(); err != nil {
		return walRequestHandle{}, err
	}
	if e.closed.Load() {
		return walRequestHandle{}, fmt.Errorf("database is closed")
	}

	return e.admitBatch(batchEntry{collection: name, entries: entries}, len(entries))
}

func (e *Engine) putRecord(ctx context.Context, name string, entry *index.VectorEntry) (walRequestHandle, error) {
	if err := e.writesAvailable(); err != nil {
		return walRequestHandle{}, err
	}
	if e.closed.Load() {
		return walRequestHandle{}, fmt.Errorf("database is closed")
	}
	select {
	case <-ctx.Done():
		return walRequestHandle{}, ctx.Err()
	default:
	}
	return e.admitBatch(batchEntry{collection: name, entry: entry}, 1)
}

// Budget graph requests by both row count and property volume. Half a
// default group or 1 MiB of properties can trigger the fast flush. Explicit
// group targets keep their existing delay until a full group accumulates.
func graphFlushWork(adds, removes []storage.GraphEdgeOp, drops []storage.GraphNodeDropOp) int {
	rows := len(adds) + len(removes) + len(drops)
	if rows >= batchSize {
		return batchSize
	}
	const bytesPerUnit = (2 << 20) / batchSize
	size := 0
	for i := range adds {
		size += len(adds[i].Properties)
		if size >= 2<<20 {
			return batchSize
		}
	}
	return max(rows, size/bytesPerUnit)
}

func (e *Engine) admitBatch(batch batchEntry, entryCount int) (walRequestHandle, error) {
	if err := e.writesAvailable(); err != nil {
		return walRequestHandle{}, err
	}
	request := e.walRequests.acquire(entryCount)
	e.batchBuffer.mu.Lock()
	if e.closed.Load() {
		e.batchBuffer.mu.Unlock()
		if batch.entry != nil {
			releaseDetachedPayload(batch.encodedOne.bytes, batch.encodedOne.encoder)
		} else {
			for j := range batch.encoded {
				releaseDetachedPayload(batch.encoded[j].bytes, batch.encoded[j].encoder)
			}
		}
		e.walRequests.cancel(request)
		return walRequestHandle{}, fmt.Errorf("database is closed")
	}
	bufferedEntries := 0
	for i := range e.batchBuffer.entries {
		bufferedEntries += e.batchBuffer.entries[i].count() + e.batchBuffer.entries[i].graphWork
	}
	// A single request occupying at least half a group is already batched.
	// Under default grouping, flush it without waiting for more writers.
	// Keep the normal limit for scalar writes and explicit group targets.
	readyBatch := e.groupCommitTarget == 0 && entryCount >= batchSize/2
	shouldFlush := readyBatch || bufferedEntries+entryCount >= batchSize
	e.batchBuffer.entries = append(e.batchBuffer.entries, batch)
	e.batchBuffer.flushNow = append(e.batchBuffer.flushNow, request)
	atomic.AddInt32(&e.batchBuffer.pendingWaiters, 1)
	e.batchBuffer.mu.Unlock()

	// Both paths complete the same request via flushBatch, including sync
	// errors. Avoid waking the background flusher for an empty queue.
	if shouldFlush {
		_ = e.flushBatch()
	} else {
		e.requestBatchFlush()
	}

	return request, nil
}

func (e *Engine) waitForWALFlush(ctx context.Context, request walRequestHandle) (storage.DurableRange, error) {
	_ = ctx
	// Once admitted to the WAL group, the transaction may commit even if the
	// caller's context is canceled. Wait for the definitive durable result so
	// callers never abandon follow-up index work for a committed record.
	return e.walRequests.waitFor(request)
}

func (e *Engine) deleteRecord(name, id string) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.writesAvailable(); err != nil {
		return err
	}
	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}
	if err := e.beginRowCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found", name)
	}
	if err := e.seedRow(name, id); err != nil {
		return err
	}
	record := collection.record(id, &recordValue{})
	if record == nil || record.Deleted {
		return fmt.Errorf("entry %s does not exist", id)
	}

	payload, err := encodeRecordDeletePayloadBinary(recordDeletePayload{Collection: name, ID: id})
	if err != nil {
		return err
	}
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	opLSN := e.nextLSN()
	commitLSN := e.nextLSN()
	frames := []walRecord{
		newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()),
		newFrame(recordTypeRecordDelete, opLSN, txID, beginLSN, payload),
		e.makeTxCommitFrame(commitLSN, txID, opLSN),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()
	e.applyRecordDelete(name, id, commitLSN)
	e.markDirtyLocked(written, 1)
	return e.maybeCheckpointLocked()
}

// PrepareTx validates transactional operations and reserves ordinals for new
// rows from the shared live-write allocator. The reservation is not durable
// until commit, but it is intentionally visible to concurrent direct and
// transactional writers so they cannot receive the same ordinal.
func (e *Engine) PrepareTx(ctx context.Context, ops []storage.TxOperation) ([]storage.TxOperation, error) {
	return e.prepareTx(ctx, ops, false)
}

// PrepareOwnedTx consumes private transaction operations. The caller must
// keep their vectors and metadata immutable through CommitTx. Storage owns
// a separate copy of metadata and publishes it only after WAL sync.
func (e *Engine) PrepareOwnedTx(ctx context.Context, ops []storage.TxOperation) ([]storage.TxOperation, error) {
	return e.prepareTx(ctx, ops, true)
}

func (e *Engine) prepareTx(ctx context.Context, ops []storage.TxOperation, owned bool) ([]storage.TxOperation, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if e.closed.Load() {
		return nil, fmt.Errorf("database is closed")
	}
	if err := e.writesAvailable(); err != nil {
		return nil, err
	}

	if err := e.beginRowCommit(); err != nil {
		return nil, err
	}
	defer e.endCommit()

	if e.closed.Load() {
		return nil, fmt.Errorf("database is closed")
	}

	if err := e.seedOps(ops); err != nil {
		return nil, err
	}
	prepared := ops
	if !owned {
		prepared = make([]storage.TxOperation, len(ops))
	}
	frontiers := make(map[string]uint32)
	trace := traceEnabled()
	for i, op := range ops {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Graph edge operations are prepared as-is (no ordinal assignment).
		if op.Type >= storage.TxOperationGraphEdgeAdd {
			prepared[i] = op
			continue
		}
		collection := e.state.Collections[op.Collection]
		if collection == nil || collection.Deleted {
			return nil, fmt.Errorf("collection %s not found", op.Collection)
		}

		if !owned {
			prepared[i] = storage.TxOperation{
				Type:               op.Type,
				Collection:         op.Collection,
				ID:                 op.ID,
				Ordinal:            op.Ordinal,
				Vector:             append([]float32(nil), op.Vector...),
				Metadata:           cloneMetadata(op.Metadata),
				Packed:             op.Packed,
				ExpectedVersion:    op.ExpectedVersion,
				HasExpectedVersion: op.HasExpectedVersion,
				GraphNodeID:        op.GraphNodeID,
			}
		}
		if op.Type != storage.TxOperationPut {
			continue
		}

		if current := collection.record(op.ID, &recordValue{}); current != nil {
			prepared[i].Ordinal = current.Ordinal
			// Preserve identity before the epoch reserves IDs for new rows.
			// Otherwise an update can encode a fresh ID in the WAL while
			// publishing the old ID in memory, orphaning edges on recovery.
			if !current.Deleted && prepared[i].GraphNodeID == 0 {
				prepared[i].GraphNodeID = current.GraphNodeID
			}
			continue
		}

		ordinal, err := reserveOrdinalWithTrace(collection, trace)
		if err != nil {
			return nil, fmt.Errorf("reserve ordinal for %s/%s: %w", op.Collection, op.ID, err)
		}
		prepared[i].Ordinal = ordinal
		frontiers[op.Collection] = ordinal + 1
	}

	if err := e.persistOrdinalReservationsLocked(frontiers); err != nil {
		return nil, err
	}
	return prepared, nil
}

// CommitTx durably appends a single atomic transaction spanning multiple collections.
// It preserves the legacy error-only API; callers that need the exact durable
// boundary should use CommitTxDurable.
func (e *Engine) CommitTx(ctx context.Context, ops []storage.TxOperation) error {
	return e.commitTx(ctx, ops, nil, false, nil)
}

// CommitTxDurable durably appends a single atomic transaction and returns the
// exact TxCommit WAL LSN. The receipt is populated once the commit marker has
// reached stable storage.
func (e *Engine) CommitTxDurable(ctx context.Context, ops []storage.TxOperation) (storage.CommitReceipt, error) {
	var receipt storage.CommitReceipt
	err := e.commitTx(ctx, ops, &receipt, false, nil)
	return receipt, err
}

// CommitOwnedTxDurable takes exclusive ownership of all put metadata,
// including nested values. Callers must never mutate it, even on error.
// Vectors still move to storage-owned off-heap memory.
func (e *Engine) CommitOwnedTxDurable(ctx context.Context, ops []storage.TxOperation) (storage.CommitReceipt, error) {
	var receipt storage.CommitReceipt
	err := e.commitTx(ctx, ops, &receipt, true, nil)
	return receipt, err
}

type pendingPut struct {
	repeat    *recordValue
	metadata  map[string]interface{}
	frame, op int
	size      int
	node      uint64
}

// reservePutSpans lays out disjoint, capacity-limited payloads in the
// existing WAL arena. Larger transactions retain the temporary arena path.
// The caller holds e.mu through encoding, write and change-feed staging.
func (e *Engine) reservePutSpans(frames []walRecord, ops []storage.TxOperation, puts []pendingPut) ([]byte, error) {
	buf, _, err := e.allocateWALWriteBufferLocked(walWriteArenaSize)
	if err != nil {
		return nil, err
	}
	// Estimate nested values in parallel, then assign offsets in log order.
	workers := putWorkers(len(puts))
	var wg sync.WaitGroup
	for i := range workers {
		batch := puts[i*len(puts)/workers : (i+1)*len(puts)/workers]
		wg.Go(func() {
			for j := range batch {
				p := &batch[j]
				op := &ops[p.op]
				if p.repeat != nil {
					p.size = repeatPutSize(op)
					if prefix := repeatPrefix(ops, puts, i*len(puts)/workers+j); prefix != 0 {
						p.size = 5 + len(op.ID) - prefix + repeatTrailerSize
					}
					continue
				}
				p.size = estimateRecordPutPayloadSize(recordPutPayload{Collection: op.Collection, ID: op.ID, Vector: op.Vector, Packed: op.Packed, Metadata: op.Metadata})
			}
		})
	}
	wg.Wait()
	offset, next := 0, 0
	for i := range frames {
		if next == len(puts) {
			break
		}
		offset += 56 // chunk and frame headers
		if i != puts[next].frame {
			offset += len(frames[i].Payload)
			continue
		}
		n := puts[next].size
		if n <= 0 || offset > cap(buf)-n {
			for _, p := range puts[:next] {
				frames[p.frame].Payload = nil
			}
			return nil, nil
		}
		frames[i].Payload = buf[offset : offset : offset+n]
		offset += n
		next++
	}
	return buf, nil
}

func putWorkers(count int) int { return min(4, runtime.GOMAXPROCS(0), 1+count/2048) }

// Workers encode into disjoint spans. The commit goroutine assigns every
// LSN and node ID in order and joins all workers before append.
func encodePutFrames(ctx context.Context, frames []walRecord, ops []storage.TxOperation, puts []pendingPut, owned bool) error {
	workers := putWorkers(len(puts))
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		batch := puts[worker*len(puts)/workers : (worker+1)*len(puts)/workers]
		wg.Add(1)
		go func() {
			defer wg.Done()
			// If the batch exceeds the write arena, use worker-local blocks.
			// Neither kind of shared buffer belongs in the per-record pool.
			var enc util.BinaryEncoder
			for j := range batch {
				p := &batch[j]
				if err := ctx.Err(); err != nil {
					errs[worker] = err
					return
				}
				op := &ops[p.op]
				if span := frames[p.frame].Payload; span != nil {
					enc.Buf = span
				} else if cap(enc.Buf) < 256 {
					enc.Buf = make([]byte, 0, 64<<10)
				}
				if p.repeat != nil {
					if p.size != 0 && p.size < repeatPutSize(op) {
						prefix := 5 + len(op.ID) + repeatTrailerSize - p.size
						enc.AppendByte(prefixPutVersion)
						enc.WriteUint32(uint32(prefix))
						enc.Buf = append(enc.Buf, op.ID[prefix:]...)
						writeRepeatTrailer(&enc, p.repeat)
					} else {
						writeRepeatPut(&enc, op, p.repeat)
					}
				} else {
					err := writeRecordPut(&enc, recordPutPayload{Collection: op.Collection, ID: op.ID, Ordinal: op.Ordinal, Vector: op.Vector, Packed: op.Packed, Metadata: op.Metadata, GraphNodeID: p.node})
					if err != nil {
						errs[worker] = err
						return
					}
				}
				// Prepare an isolated copy for publication after durable sync.
				if !owned {
					p.metadata = cloneMetadata(op.Metadata)
				}
				n := len(enc.Buf)
				payload := encodedPayload{bytes: enc.Buf[:n:n]}
				enc.Buf = enc.Buf[n:n]
				h := frames[p.frame].Header
				frames[p.frame] = newFrame(recordTypeRecordPut, h.LSN, h.TxID, h.PrevLSN, payload)
			}
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return ctx.Err()
}

func (e *Engine) commitTx(ctx context.Context, ops []storage.TxOperation, receipt *storage.CommitReceipt, owned bool, check *RepeatCheck) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(ops) == 0 {
		return nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.writesAvailable(); err != nil {
		return err
	}
	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}

	// The commit lock covers the LSN allocation and the append that go
	// with it. The transaction's work is outside it.
	if err := e.beginRowCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	if err := e.seedOps(ops); err != nil {
		return err
	}
	var err error
	ops, err = e.validateGraphEdgeChecks(ops)
	if err != nil || len(ops) == 0 {
		return err
	}

	checked := check.matches(e, ops)
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	var edgeBuffers checkpointBuffers
	defer edgeBuffers.release()
	logicalCount := len(ops)
	capacity := len(ops) + 2
	if ops[0].Type == storage.TxOperationGraphEdgeAdd {
		capacity = min(capacity, 8)
	}
	// The writer lock protects reusable GC-visible slice headers. Clear
	// references before unlocking, including on an aborted commit.
	reuse := owned && ops[0].Packed != nil && len(ops) <= 8192
	var frames []walRecord
	if reuse {
		e.packedFrames = slices.Grow(e.packedFrames[:0], capacity)[:capacity]
		defer clear(e.packedFrames)
		frames = e.packedFrames[:1]
	} else {
		frames = make([]walRecord, 1, capacity)
	}
	frames[0] = newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload())
	prevLSN := beginLSN

	type recordKey struct{ collection, id string }
	assignedIDs := make(map[recordKey]uint64)
	nextID := e.state.NextGraphNodeID
	numAllocated := uint64(0)

	// Keep only lengths from bulk put frames. The WAL arena is reused as
	// soon as the append completes, so no record may retain a slice into it.
	var sizes []uint32
	if reuse && len(ops) >= 128 {
		e.packedSizes = slices.Grow(e.packedSizes[:0], len(ops))[:len(ops)]
		sizes = e.packedSizes
		clear(sizes)
	} else if len(ops) >= 128 {
		sizes = reserveColumn[uint32](&edgeBuffers, len(ops))[:len(ops)]
		clear(sizes)
	}
	var puts []pendingPut
	if len(ops) >= 4096 && runtime.GOMAXPROCS(0) > 1 && ops[0].Type == storage.TxOperationPut {
		if reuse {
			e.packedPuts = slices.Grow(e.packedPuts[:0], len(ops))[:len(ops)]
			defer clear(e.packedPuts)
			puts = e.packedPuts[:0]
		} else {
			puts = make([]pendingPut, 0, len(ops))
		}
	}
	var compare sync.WaitGroup
	var refs []*recordValue
	serialPrefix := 0
	if owned && puts == nil {
		serialPrefix = sortedPutPrefix(ops)
	} else if checked {
		refs = check.refs
	} else if owned && ops[0].Packed == nil {
		refs = e.comparePuts(ops, &compare, nil)
		defer compare.Wait()
	}
	var labelNodes map[recordKey]uint64
	var labelPayloads map[int]graphVertexLabelPayload
	for _, op := range ops {
		if op.Type == storage.TxOperationGraphVertexLabel {
			labelNodes = make(map[recordKey]uint64)
			labelPayloads = make(map[int]graphVertexLabelPayload)
			break
		}
	}
	for i := 0; i < len(ops); i++ {
		op := ops[i]
		if err := ctx.Err(); err != nil {
			return err
		}

		collection := e.state.Collections[op.Collection]
		if collection == nil || collection.Deleted {
			// A sharded graph's logical owner is a registered WAL replay
			// target. Its records live in physical shard collections.
			graphOwner := op.Type == storage.TxOperationGraphEdgeBatch || op.Type == storage.TxOperationGraphEdgeAdd ||
				op.Type == storage.TxOperationGraphEdgeRemove || op.Type == storage.TxOperationGraphNodeDrop
			if !graphOwner || e.graphRecoveryTargets[op.Collection] == nil {
				return fmt.Errorf("collection %s not found", op.Collection)
			}
		}

		lsn := e.nextLSN()
		var frame walRecord
		switch op.Type {
		case storage.TxOperationPut:
			var graphNodeID uint64

			mapKey := recordKey{collection: op.Collection, id: op.ID}
			if op.GraphNodeID != 0 {
				graphNodeID = op.GraphNodeID
			} else if assigned, ok := assignedIDs[mapKey]; ok {
				graphNodeID = assigned
			} else if current := collection.record(op.ID, &recordValue{}); current != nil && !current.Deleted && current.GraphNodeID != 0 {
				graphNodeID = current.GraphNodeID
			} else {
				if nextID == math.MaxUint64 {
					return fmt.Errorf("GraphNodeID overflow")
				}
				graphNodeID = nextID
				nextID++
				numAllocated++
				assignedIDs[mapKey] = graphNodeID
			}

			if labelNodes != nil {
				labelNodes[mapKey] = graphNodeID
			}
			if puts != nil {
				puts = append(puts, pendingPut{frame: len(frames), op: i, node: graphNodeID})
				frame.Header = walFrameHeader{LSN: lsn, TxID: txID, PrevLSN: prevLSN}
				break
			}
			if i < serialPrefix {
				if base := e.repeatBase(&op); base != nil {
					enc := util.AcquireBinaryEncoder(repeatPutSize(&op))
					writeRepeatPut(enc, &op, base)
					frame = newFrame(recordTypeRecordPut, lsn, txID, prevLSN, detachPayload(enc))
					break
				}
			}
			payload, err := encodeRecordPutPayloadBinary(recordPutPayload{
				Collection:  op.Collection,
				ID:          op.ID,
				Ordinal:     op.Ordinal,
				Vector:      op.Vector,
				Metadata:    op.Metadata,
				Packed:      op.Packed,
				GraphNodeID: graphNodeID,
			})
			if err != nil {
				return err
			}
			if sizes != nil {
				sizes[i] = putPayloadSize(&op, len(payload.bytes))
			}
			frame = newFrame(recordTypeRecordPut, lsn, txID, prevLSN, payload)
		case storage.TxOperationDelete:
			payload, err := encodeRecordDeletePayloadBinary(recordDeletePayload{
				Collection: op.Collection,
				ID:         op.ID,
			})
			if err != nil {
				return err
			}
			frame = newFrame(recordTypeRecordDelete, lsn, txID, prevLSN, payload)
		case storage.TxOperationGraphEdgeBatch:
			if op.EdgeBatch == nil || len(*op.EdgeBatch) == 0 {
				releaseWALFramePayloads(frames)
				return fmt.Errorf("empty edge batch")
			}
			adds := *op.EdgeBatch
			logicalCount += len(adds) - 1
			for len(adds) > 0 {
				if err := ctx.Err(); err != nil {
					releaseWALFramePayloads(frames)
					return err
				}
				if adds[0].Collection != op.Collection {
					releaseWALFramePayloads(frames)
					return fmt.Errorf("mixed edge batch collections")
				}
				var n int
				frame, n = e.edgeFrame(edgeRun{adds: adds, buffers: &edgeBuffers}, lsn, txID, prevLSN)
				adds = adds[n:]
				if len(adds) == 0 {
					break
				}
				frames = append(frames, frame)
				prevLSN, lsn = lsn, e.nextLSN()
			}
		case storage.TxOperationGraphEdgeAdd:
			var n int
			frame, n = e.edgeFrame(edgeRun{ops: ops[i:]}, lsn, txID, prevLSN)
			i += n - 1
		case storage.TxOperationGraphEdgeRemove:
			payload := encodeGraphEdgeRemovePayload(graphEdgeRemovePayload{
				Collection: op.Collection, Src: op.EdgeSrc, Tgt: op.EdgeTgt, Kind: op.EdgeKind,
			})
			frame = newFrame(recordTypeGraphEdgeRemove, lsn, txID, prevLSN, payload)
		case storage.TxOperationGraphNodeDrop:
			payload := encodeGraphNodeDropPayload(graphNodeDropPayload{
				Collection: op.Collection, NodeID: op.EdgeSrc,
			})
			frame = newFrame(recordTypeGraphNodeDrop, lsn, txID, prevLSN, payload)
		case storage.TxOperationGraphVertexLabel:
			node := labelNodes[recordKey{collection: op.Collection, id: op.ID}]
			if node == 0 {
				if current := collection.record(op.ID, &recordValue{}); current != nil && !current.Deleted {
					node = current.GraphNodeID
				}
			}
			if node == 0 || op.VertexLabel == "" {
				return fmt.Errorf("invalid graph label for record %s/%s", op.Collection, op.ID)
			}
			owner := op.GraphCollection
			if owner == "" {
				owner = op.Collection
			}
			labelPayloads[i] = graphVertexLabelPayload{Collection: owner, NodeID: node, Label: op.VertexLabel}
			payload := encodeGraphVertexLabelPayload(labelPayloads[i])
			frame = newFrame(recordTypeGraphVertexLabel, lsn, txID, prevLSN, payload)
		default:
			return fmt.Errorf("unsupported transaction operation type %d", op.Type)
		}
		frames = append(frames, frame)
		prevLSN = lsn
	}

	var reserved []byte
	if len(puts) > 0 {
		compare.Wait()
		for i, ref := range refs {
			puts[i].repeat = ref
		}
		reserved, err = e.reservePutSpans(frames, ops, puts)
		if err != nil {
			releaseWALFramePayloads(frames)
			return err
		}
		if err := encodePutFrames(ctx, frames, ops, puts, owned); err != nil {
			releaseWALFramePayloads(frames)
			return err
		}
	}

	// Pre-admission: reserve reverse directory capacity before any WAL bytes.
	var reservedPtrs []unsafe.Pointer
	if e.reverseDir != nil && numAllocated > 0 {
		var rerr error
		reservedPtrs, rerr = e.reverseDir.reserve(int(numAllocated))
		if rerr != nil {
			releaseWALFramePayloads(frames)
			return rerr
		}
	}

	commitLSN := e.nextLSN()
	frames = append(frames, e.makeTxCommitFrame(commitLSN, txID, prevLSN))

	// Test-only failpoint: if set, return an error after building frames
	// but before writing the commit marker. Used by epoch atomicity tests.
	if testCommitFailpoint != nil {
		releaseWALFramePayloads(frames)
		return testCommitFailpoint()
	}

	// The estimator can overcount truncated strings. If any offset
	// changed, detach all put payloads before reusing the write arena.
	if reserved != nil {
		for _, p := range puts {
			if len(frames[p.frame].Payload) != p.size {
				for _, p := range puts {
					frames[p.frame].Payload = bytes.Clone(frames[p.frame].Payload)
				}
				reserved = nil
				break
			}
		}
	}
	for _, p := range puts {
		if p.repeat == nil {
			sizes[p.op] = putPayloadSize(&ops[p.op], len(frames[p.frame].Payload))
		}
	}
	var feedPuts []pendingPut
	if owned {
		feedPuts = puts
	}
	written, err := e.appendTransactionBufferLocked(frames, reserved, ops, feedPuts)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		// Post-WAL-write sync failure: transaction may replay after restart.
		// Refuse all further writes on this instance.
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()

	if numAllocated > 0 {
		e.state.NextGraphNodeID += numAllocated
		e.nextGraphNodeID.Store(e.state.NextGraphNodeID)
	}
	// Publish reverse-directory mappings after durable sync.
	if e.reverseDir != nil && numAllocated > 0 {
		ptrIdx := 0
		seenGIDs := make(map[uint64]bool, int(numAllocated))
		for _, op := range ops {
			if op.Type != storage.TxOperationPut {
				continue
			}
			mapKey := recordKey{collection: op.Collection, id: op.ID}
			gid, ok := assignedIDs[mapKey]
			if !ok || seenGIDs[gid] {
				continue
			}
			seenGIDs[gid] = true
			col := e.state.Collections[op.Collection]
			e.reverseDir.commitEntry(gid, reservedPtrs[ptrIdx], reverseEntry{
				collectionID: uint64(col.ID),
				ordinal:      op.Ordinal,
				tombstone:    false,
			})
			ptrIdx++
		}
	}
	for i, op := range ops {
		if op.Type == storage.TxOperationPut {
			mapKey := recordKey{collection: op.Collection, id: op.ID}
			if assigned, ok := assignedIDs[mapKey]; ok {
				ops[i].GraphNodeID = assigned
			} else if current := e.state.Collections[op.Collection].record(op.ID, &recordValue{}); current != nil && current.GraphNodeID != 0 {
				ops[i].GraphNodeID = current.GraphNodeID
			}
		}
	}

	// A validated repeat is known to create a history entry. Reserve
	// that lower bound only after the commit has reached stable storage.
	for i := 0; i < len(refs); {
		name := ops[i].Collection
		n := 0
		for i < len(refs) && ops[i].Collection == name {
			if refs[i] != nil {
				n++
			}
			i++
		}
		if col := e.state.Collections[name]; n >= 128 && len(col.HistoricalVersions) == 0 {
			col.HistoricalVersions = make(map[string][]recordVersion, n)
		}
	}
	putIndex := 0
	publish := ops
	if owned && e.publishRecordRun(ops, sizes, commitLSN) {
		publish = nil
	}
	for i, op := range publish {
		switch op.Type {
		case storage.TxOperationPut:
			var metadata map[string]interface{}
			if owned {
				metadata = op.Metadata
			} else if puts != nil {
				// Pending puts follow the same order as put operations in the log.
				metadata = puts[putIndex].metadata
				putIndex++
			} else {
				metadata = cloneMetadata(op.Metadata)
			}
			packed, _ := op.Packed.(*PackedRow)
			if packed != nil {
				col := e.state.Collections[op.Collection]
				if len(col.recordTail) == 0 {
					col.recordTail = make([]recordValue, min(256, len(ops)-i))
				}
			}
			if op.Packed != nil && (packed == nil || len(e.state.Collections[op.Collection].textIndexes) != 0) {
				metadata = op.Packed.Fields()
				packed = nil
			}
			if err := e.applyRecordPutFields(op.Collection, op.ID, op.Ordinal, ops[i].GraphNodeID, op.Vector, metadata, commitLSN, false); err != nil {
				return err
			}
			if packed != nil {
				col := e.state.Collections[op.Collection]
				rec := col.Records[op.ID]
				rec.pages, rec.pageOffset = packed.region, packed.offset
				col.complexGraphRows = true
			}
			if sizes != nil {
				e.state.Collections[op.Collection].Records[op.ID].payloadSize = sizes[i]
			}
		case storage.TxOperationDelete:
			e.applyRecordDelete(op.Collection, op.ID, commitLSN)
		case storage.TxOperationGraphVertexLabel:
			label := labelPayloads[i]
			if target := e.graphRecoveryTargets[label.Collection]; target != nil {
				if err := target.ReplayVertexLabel(label.NodeID, label.Label, commitLSN); err != nil {
					return err
				}
			}
		}
	}

	e.markDirtyLocked(written, logicalCount)
	if receipt != nil {
		receipt.CommitLSN = commitLSN
	}
	// Bulk metadata commits can checkpoint independently of the optional
	// parallel repeat comparison. A serial batch also has a synced WAL.
	bulk := owned && len(ops) >= 1024 && ops[0].Type == storage.TxOperationPut
	if bulk && ops[0].Packed != nil {
		e.packedIngest = true
		// Byte-bounded publication under the writer lock borrows the live
		// directory. WAL sync and explicit checkpoints remain unchanged.
		if e.dirtyBytes < checkpointThresholdBytes {
			return nil
		}
		return e.checkpointLocked()
	}
	if bulk {
		e.bulkGeneration++
	}
	if (check != nil || bulk) && e.scheduleCheckpointLocked() {
		return nil
	}
	return e.maybeCheckpointLocked()
}

func (e *Engine) validateGraphEdgeChecks(ops []storage.TxOperation) ([]storage.TxOperation, error) {
	var mutations []storage.TxOperation
	for i, op := range ops {
		if op.Type != storage.TxOperationGraphEdgeCheck {
			if mutations != nil {
				mutations = append(mutations, op)
			}
			continue
		}
		if mutations == nil {
			mutations = make([]storage.TxOperation, 0, len(ops)-1)
			mutations = append(mutations, ops[:i]...)
		}
		reader, ok := e.graphRecoveryTargets[op.Collection].(storage.GraphEdgeSnapshotReader)
		if !ok {
			return nil, fmt.Errorf("graph %q does not support relationship validation", op.Collection)
		}
		present, weight, props, err := reader.GraphEdgeSnapshot(op.EdgeSrc, op.EdgeTgt, op.EdgeKind)
		if err != nil {
			return nil, err
		}
		if present != op.GraphEdgeExpectedPresent || present &&
			(math.Float32bits(weight) != math.Float32bits(op.EdgeWeight) || !bytes.Equal(props, op.EdgeProperties)) {
			return nil, fmt.Errorf("%w: %s %d->%d kind %d", storage.ErrGraphWriteConflict, op.Collection, op.EdgeSrc, op.EdgeTgt, op.EdgeKind)
		}
	}
	if mutations != nil {
		return mutations, nil
	}
	return ops, nil
}

// CreateCollection creates a new collection with persisted config.
func (e *Engine) CreateCollection(name string, config interface{}) (storage.Collection, error) {
	cfg, ok := config.(*storage.CollectionConfig)
	if !ok || cfg == nil {
		return nil, fmt.Errorf("collection config must be *storage.CollectionConfig")
	}
	if err := e.createCollection(name, *cfg); err != nil {
		return nil, err
	}
	return e.GetCollection(name)
}

// GetCollection retrieves an existing collection.
func (e *Engine) GetCollection(name string) (storage.Collection, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.closed.Load() {
		return nil, fmt.Errorf("database is closed")
	}
	persisted := e.state.Collections[name]
	if persisted == nil || persisted.Deleted {
		return nil, fmt.Errorf("collection %s not found", name)
	}
	if collection, ok := e.collections[name]; ok && !collection.closed.Load() {
		return collection, nil
	}
	collection := &Collection{engine: e, name: name}
	e.collections[name] = collection
	return collection, nil
}

// GetCollectionWithConfig retrieves an existing collection and its configuration.
func (e *Engine) GetCollectionWithConfig(name string) (storage.Collection, *storage.CollectionConfig, error) {
	e.mu.RLock()
	persisted := e.state.Collections[name]
	e.mu.RUnlock()
	if persisted == nil || persisted.Deleted {
		return nil, nil, fmt.Errorf("collection %s not found", name)
	}
	collection, err := e.GetCollection(name)
	if err != nil {
		return nil, nil, err
	}
	configCopy := persisted.Config
	// DataLSN is a live watermark, not a persisted configuration field. The
	// optimizer compares it with the watermark embedded in its statistics to
	// reject stats produced before a committed row mutation.
	configCopy.DataLSN = persisted.UpdatedLSN
	return collection, &configCopy, nil
}

// SetCollectionCostModelStats durably replaces the opaque, versioned
// optimizer-statistics payload for one collection. It is deliberately a WAL
// transaction rather than an in-place config mutation so a crash can never
// leave a snapshot and its statistics generation disagreeing.
func (e *Engine) SetCollectionCostModelStats(ctx context.Context, name string, stats []byte) error {
	_, err := e.setCollectionCostModelStats(ctx, name, stats, nil)
	return err
}

// UpdateCollectionConfig durably replaces logical collection declarations.
// It uses the same WAL transaction framing as collection creation so a crash
// cannot leave metadata/index declarations half-published.
func (e *Engine) UpdateCollectionConfig(ctx context.Context, name string, config *storage.CollectionConfig) error {
	if config == nil {
		return fmt.Errorf("collection config must not be nil")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.writesAvailable(); err != nil {
		return err
	}
	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	if collection := e.state.Collections[name]; collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found", name)
	}
	payload, err := encodeCollectionCreatePayloadBinary(collectionCreatePayload{Name: name, Config: *config})
	if err != nil {
		return err
	}
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	opLSN := e.nextLSN()
	commitLSN := e.nextLSN()
	frames := []walRecord{
		newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()),
		newFrame(recordTypeCollectionConfig, opLSN, txID, beginLSN, payload),
		e.makeTxCommitFrame(commitLSN, txID, opLSN),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()
	e.applyCollectionConfig(name, *config, opLSN)
	e.markDirtyLocked(written, 1)
	return e.maybeCheckpointLocked()
}

// SetCollectionCostModelStatsIfDataLSN publishes statistics only when no base
// row mutation occurred since expectedDataLSN. This is the atomic handoff used
// by AnalyzeCollection after it scans the collection.
func (e *Engine) SetCollectionCostModelStatsIfDataLSN(ctx context.Context, name string, expectedDataLSN uint64, stats []byte) (bool, error) {
	return e.setCollectionCostModelStats(ctx, name, stats, &expectedDataLSN)
}

func (e *Engine) setCollectionCostModelStats(ctx context.Context, name string, stats []byte, expectedDataLSN *uint64) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.writesAvailable(); err != nil {
		return false, err
	}
	if e.closed.Load() {
		return false, fmt.Errorf("database is closed")
	}
	if err := e.beginCommit(); err != nil {
		return false, err
	}
	defer e.endCommit()

	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return false, fmt.Errorf("collection %s not found", name)
	}
	if expectedDataLSN != nil && collection.UpdatedLSN != *expectedDataLSN {
		return false, nil
	}
	payload, err := encodeCollectionStatsPayloadBinary(collectionStatsPayload{
		Name:  name,
		Stats: append([]byte(nil), stats...),
	})
	if err != nil {
		return false, err
	}
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	opLSN := e.nextLSN()
	commitLSN := e.nextLSN()
	frames := []walRecord{
		newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()),
		newFrame(recordTypeCollectionStats, opLSN, txID, beginLSN, payload),
		e.makeTxCommitFrame(commitLSN, txID, opLSN),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return false, err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return false, err
	}
	e.recordPendingCommitLocked()
	e.applyCollectionCostModelStats(name, stats)
	e.markDirtyLocked(written, 1)
	if err := e.maybeCheckpointLocked(); err != nil {
		return false, err
	}
	return true, nil
}

// CollectionDataLSN returns the latest committed base-row mutation LSN.
// Statistics writes intentionally do not advance this data watermark.
func (e *Engine) CollectionDataLSN(name string) (uint64, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return 0, fmt.Errorf("database is closed")
	}
	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return 0, fmt.Errorf("collection %s not found", name)
	}
	return collection.UpdatedLSN, nil
}

// ListCollections returns live persisted collections.
// SetCatalogData stores catalog bytes to be persisted at the next checkpoint.
// Called by the Database layer when the catalog is updated.
// Marks the engine dirty so that the catalog page is written during the next
// checkpoint and survives Close/Reopen.
func (e *Engine) SetCatalogData(data []byte) {
	if err := e.materialize(); err != nil {
		e.fail(err)
		return
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.stageCatalogDataLocked(data); err != nil {
		e.fail(err)
	}
}

func (e *Engine) stageCatalogDataLocked(data []byte) error {
	if len(data) > 0 {
		if err := e.relocateLegacyChunksPastCatalogLocked(); err != nil {
			return fmt.Errorf("reserve catalog page: %w", err)
		}
	}
	e.catalogData = data
	e.catalogDirty = true
	e.markDirtyLocked(0, 0) // ensure checkpoint fires before close
	return nil
}

// CatalogData returns the catalog bytes loaded during recovery.
func (e *Engine) CatalogData() []byte {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.catalogData
}

// readCatalogPageLocked reads the catalog from page 3 (RootCatalog).
// Returns nil if the file is not large enough or page 3 is empty.
func (e *Engine) readCatalogPageLocked() []byte {
	stat, err := e.file.Stat()
	if err != nil {
		return nil
	}
	catalogOffset := int64(3 * pageSize)
	if stat.Size() < catalogOffset+pageSize {
		return nil
	}
	buf := make([]byte, pageSize)
	if _, err := e.file.ReadAt(buf, catalogOffset); err != nil {
		return nil
	}
	// Check if the page has any data
	for _, b := range buf {
		if b != 0 {
			return buf
		}
	}
	return nil
}

func (e *Engine) ListCollections() ([]string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return nil, fmt.Errorf("database is closed")
	}
	names := make([]string, 0, len(e.state.Collections))
	for name, collection := range e.state.Collections {
		if collection != nil && !collection.Deleted {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	return names, nil
}

// DeleteCollection logically deletes a collection.
func (e *Engine) DeleteCollection(name string) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.writesAvailable(); err != nil {
		return err
	}
	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()

	collection := e.state.Collections[name]
	if collection == nil || collection.Deleted {
		return fmt.Errorf("collection %s not found", name)
	}
	payload, err := encodeCollectionDeletePayloadBinary(collectionDeletePayload{Name: name})
	if err != nil {
		return err
	}
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	opLSN := e.nextLSN()
	commitLSN := e.nextLSN()
	frames := []walRecord{
		newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload()),
		newFrame(recordTypeCollectionDelete, opLSN, txID, beginLSN, payload),
		e.makeTxCommitFrame(commitLSN, txID, opLSN),
	}
	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}
	e.recordPendingCommitLocked()
	e.applyDeleteCollection(name, opLSN)
	if collectionObj := e.collections[name]; collectionObj != nil {
		collectionObj.closed.Store(true)
		delete(e.collections, name)
	}
	e.markDirtyLocked(written, 1)
	return e.maybeCheckpointLocked()
}

// Close checkpoints and closes the database file.
func (e *Engine) Close() error { return e.CloseWithIndexes(nil) }

// CloseWithIndexes accepts frozen primary images captured before collection teardown.
func (e *Engine) CloseWithIndexes(images map[string]CloseImage) error {
	return e.CloseRetaining(images, 0, 0)
}

// CloseRetaining uses the caller's stable pin floor for automatic pruning.
func (e *Engine) CloseRetaining(images map[string]CloseImage, retention time.Duration, pin uint64) error {
	// Cancel the engine context to stop the batch flusher.
	e.cancel()
	e.mu.RLock()
	done := e.checkpointDone
	e.mu.RUnlock()
	if done != nil {
		<-done
	}

	// Flush any remaining buffered entries before close.
	_ = e.flushBatch()

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed.Load() {
		return nil
	}

	// The caller owns the database write lock. Only frozen images are
	// safe here, since the live provider would re-enter that lock.
	var checkpointErr error
	if e.reclaimDueLocked() || ((e.dirty || e.catalogDirty) && !e.keepPagedWAL()) {
		saved := e.indexProvider
		e.indexProvider = nil
		e.closeImages = images
		if e.reclaimDueLocked() {
			checkpointErr = e.reclaimLocked(retention, pin)
		} else if e.packedIngest && len(images) > 0 && e.walAppliedOffset >= 4*checkpointThresholdBytes && len(e.pendingCommunityChunk) == 0 && e.walSync && e.pagedBaseEnd == 0 {
			// A large bulk load followed by a final index build would
			// otherwise append the same directory and rebuild it again
			// for compaction. Publish the synced replacement directly.
			checkpointErr = e.compactFile()
		} else {
			checkpointErr = e.checkpointLocked()
		}
		e.closeImages = nil
		e.indexProvider = saved
	}

	return errors.Join(checkpointErr, e.releaseOnClose())
}

func (e *Engine) closeWALBuffers() error {
	if e.walWriteArena != nil {
		if err := e.walWriteArena.Free(); err != nil {
			return err
		}
		e.walWriteArena = nil
	}
	if e.walRequests != nil {
		if err := e.walRequests.close(); err != nil {
			return err
		}
		e.walRequests = nil
	}
	return nil
}

func (e *Engine) releaseOnClose() error {
	e.leavePeers()
	e.historyImage.release()
	// Free all off-heap vector storage. Individual slot deallocation is
	// unnecessary: Free() releases all mmap'd slabs at once.
	// Give the users lock back: nobody else has the store open because of
	// this process any more, so a compaction may now replace the file.

	for _, collection := range e.state.Collections {
		collection.freeVectorSFLs()
	}
	if err := e.closeWALBuffers(); err != nil {
		return err
	}
	// Synchronous paged commits have already flushed the directory and WAL.
	// Keep the close barrier for deferred writes and changed generations.
	if e.dirty && (!e.keepPagedWAL() || e.syncedFile != e.file || e.syncedEnd != e.walAppliedOffset) {
		if err := e.file.Sync(); err != nil {
			return err
		}
	}
	e.closed.Store(true)
	var closeErr error
	if e.reverseDir != nil {
		closeErr = e.reverseDir.close()
		e.reverseDir = nil
	}
	return errors.Join(closeErr, e.file.Close())
}

func (e *Engine) markDirtyLocked(walBytes uint64, ops int) {
	e.changeGeneration++
	e.dirty = true
	e.dirtyBytes += walBytes
	e.dirtyOps += ops
}

func (e *Engine) maybeCheckpointLocked() error {
	if e.checkpointDone != nil && e.backgroundEligibleLocked() {
		return nil
	}
	if e.dirtyBytes < checkpointThresholdBytes && e.dirtyOps < checkpointThresholdOps {
		return nil
	}
	return e.checkpointLocked()
}

// RecoveryStats returns WAL replay/discard counters observed during open.
func (e *Engine) RecoveryStats() RecoveryStats {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return RecoveryStats{
		Paged:                 e.demand != nil,
		ReplayedTransactions:  e.replayedTxs,
		DiscardedTransactions: e.discardedTxs,
		RestoredIndexes:       e.restoredIndexes,
		RebuiltIndexes:        e.rebuiltIndexes,
		ReplayedIndexPuts:     e.replayedIndexPuts,
		ReplayedIndexDeletes:  e.replayedIndexDeletes,
	}
}

// WriteStats returns coarse write-path counters for benchmarking and profiling.
func (e *Engine) WriteStats() storage.WriteStats {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return storage.WriteStats{
		WALTransactions:       e.walTransactions,
		WALBytes:              e.walBytes,
		BatchFlushes:          e.batchFlushes,
		BufferedVectorEntries: e.batchedEntries,
		Checkpoints:           e.checkpoints,
	}
}

func (e *Engine) visibleCollectionCountLocked() int {
	count := 0
	for _, collection := range e.state.Collections {
		if collection != nil && !collection.Deleted {
			count++
		}
	}
	return count
}

func cloneMetadata(metadata map[string]interface{}) map[string]interface{} {
	if metadata == nil {
		return nil
	}
	// A singleton needs no second iterator step to discover the end.
	if len(metadata) == 1 {
		for k, v := range metadata {
			return map[string]interface{}{k: cloneMetadataValue(v)}
		}
	}
	cloned := make(map[string]interface{}, len(metadata))
	for k, v := range metadata {
		cloned[k] = cloneMetadataValue(v)
	}
	return cloned
}

func cloneMetadataValue(value interface{}) interface{} {
	switch v := value.(type) {
	case map[string]interface{}:
		out := make(map[string]interface{}, len(v))
		for key, item := range v {
			out[key] = cloneMetadataValue(item)
		}
		return out
	case []interface{}:
		out := make([]interface{}, len(v))
		for i := range v {
			out[i] = cloneMetadataValue(v[i])
		}
		return out
	case []string:
		return append([]string(nil), v...)
	case []byte:
		return append([]byte(nil), v...)
	default:
		return value
	}
}

func cloneProjectedEntry(record *recordValue, columns []string) *index.VectorEntry {
	if columns == nil {
		return cloneEntry(record)
	}
	entry := &index.VectorEntry{Ordinal: record.Ordinal, Version: record.Version, GraphNodeID: record.GraphNodeID}
	for _, column := range columns {
		value, ok := record.readMetadata()[column]
		if !ok {
			// SQL identifiers are case insensitive. Match joinRecordValue's lookup.
			for name, v := range record.readMetadata() {
				if strings.EqualFold(name, column) {
					value, ok = v, true
					break
				}
			}
		}
		if !ok {
			continue
		}
		if entry.Metadata == nil {
			entry.Metadata = make(map[string]any, len(columns))
		}
		entry.Metadata[column] = cloneMetadataValue(value)
	}
	return entry
}

func cloneEntry(record *recordValue) *index.VectorEntry {
	entry := new(index.VectorEntry)
	cloneEntryInto(record, entry)
	return entry
}

func cloneEntryInto(record *recordValue, dst *index.VectorEntry) {
	*dst = index.VectorEntry{
		ID:          "",
		Ordinal:     record.Ordinal,
		Vector:      cloneVector(record.readVector()),
		Metadata:    cloneMetadata(record.readMetadata()),
		Version:     record.Version,
		GraphNodeID: record.GraphNodeID,
	}
}

// AssignOrdinals durably reserves ordinals before indexes or hooks use them.
// Reservations survive restart; failed inserts may leave gaps. Private storage
// writes use speculative reservations reconciled by the WAL batch writer.
func (c *Collection) AssignOrdinals(ctx context.Context, entries []*index.VectorEntry) error {
	_ = ctx
	c.engine.mu.Lock()
	defer c.engine.mu.Unlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return fmt.Errorf("collection %s is closed", c.name)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := c.engine.writesAvailable(); err != nil {
		return err
	}

	if err := c.engine.beginRowCommit(); err != nil {
		return err
	}
	defer c.engine.endCommit()

	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return fmt.Errorf("collection %s not found", c.name)
	}
	frontier := uint32(0)
	var newlyReserved []*index.VectorEntry
	for _, entry := range entries {
		if entry == nil {
			continue
		}
		if err := c.engine.seedRow(c.name, entry.ID); err != nil {
			return err
		}
		if current := persisted.record(entry.ID, &recordValue{}); current != nil {
			entry.Ordinal = current.Ordinal
			entry.OrdinalReserved = false
			continue
		}
		ordinal, err := reserveOrdinal(persisted)
		if err != nil {
			return err
		}
		entry.Ordinal = ordinal
		frontier = ordinal + 1
		entry.OrdinalReserved = false
		newlyReserved = append(newlyReserved, entry)
	}
	if frontier > 0 {
		if err := c.engine.persistOrdinalReservationsLocked(map[string]uint32{c.name: frontier}); err != nil {
			return err
		}
		for _, entry := range newlyReserved {
			entry.OrdinalReserved = true
		}
	}
	return nil
}

// Insert persists a single vector entry.
// It ensures immediate durability by forcing a flush before returning.
func (c *Collection) Insert(ctx context.Context, entry *index.VectorEntry) error {
	_, err := c.InsertDurable(ctx, entry)
	return err
}

func (c *Collection) InsertDurable(ctx context.Context, entry *index.VectorEntry) (uint64, error) {
	durable, err := c.InsertDurableRange(ctx, entry)
	return durable.CommitLSN, err
}

func (c *Collection) InsertDurableRange(ctx context.Context, entry *index.VectorEntry) (storage.DurableRange, error) {
	_ = ctx
	if err := c.assignOrdinal(entry); err != nil {
		return storage.DurableRange{}, err
	}
	request, err := c.engine.putRecord(ctx, c.name, entry)
	if err != nil {
		return storage.DurableRange{}, err
	}
	return c.engine.waitForWALFlush(ctx, request)
}

func (c *Collection) assignOrdinal(entry *index.VectorEntry) error {

	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return fmt.Errorf("collection %s not found", c.name)
	}
	if entry == nil {
		return nil
	}
	if d := persisted.demand; d != nil && persisted.record(entry.ID, &recordValue{}) == nil {
		row, err := d.primary(c.name, entry.ID)
		if err == nil {
			entry.Ordinal = row.ordinal
			entry.OrdinalReserved = false
			return nil
		}
		if !errors.Is(err, storage.ErrRecordNotFound) {
			return err
		}
	}
	if current := persisted.record(entry.ID, &recordValue{}); current != nil {
		entry.Ordinal = current.Ordinal
		entry.OrdinalReserved = false
		return nil
	}
	if entry.OrdinalReserved {
		// AssignOrdinals durably reserved this slot. Keep the handoff tagged
		// so the WAL batch writer does not treat it as speculative.
		return nil
	}
	ordinal, err := reserveOrdinal(persisted)
	if err != nil {
		return err
	}
	entry.Ordinal = ordinal
	return nil
}

// InsertBatch persists multiple vector entries.
// It uses buffered batching for better throughput, but ensures data is flushed
// before returning so callers can immediately see the inserted data.
func (c *Collection) InsertBatch(ctx context.Context, entries []*index.VectorEntry) error {
	_, err := c.InsertBatchDurable(ctx, entries)
	return err
}

func (c *Collection) InsertBatchDurable(ctx context.Context, entries []*index.VectorEntry) (uint64, error) {
	durable, err := c.InsertBatchDurableRange(ctx, entries)
	return durable.CommitLSN, err
}

func (c *Collection) InsertBatchDurableRange(ctx context.Context, entries []*index.VectorEntry) (storage.DurableRange, error) {
	_ = ctx
	if err := c.assignOrdinals(entries); err != nil {
		return storage.DurableRange{}, err
	}
	request, err := c.engine.putRecords(ctx, c.name, entries)
	if err != nil {
		return storage.DurableRange{}, err
	}
	return c.engine.waitForWALFlush(ctx, request)
}

// DurableFrontier returns the latest transaction LSN represented by the
// collection's recovered storage view. The async derived-index tracker starts
// from this boundary after an index has been restored or rebuilt.
func (c *Collection) DurableFrontier() uint64 {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	return c.engine.lastLSN.Load()
}

// Get returns a persisted entry by ID.
func (c *Collection) Get(ctx context.Context, id string) (*index.VectorEntry, error) {
	return c.GetForMerge(ctx, id, nil)
}

// GetForMerge copies a current row except for fields the transaction is
// about to overwrite. Keep the ordinal and version for normal CAS checks.
func (c *Collection) GetForMerge(ctx context.Context, id string, updates map[string]interface{}) (*index.VectorEntry, error) {
	return c.GetForMergeInto(ctx, id, updates, nil)
}

// GetForMergeInto can use transaction-owned header storage for partial reads.
func (c *Collection) GetForMergeInto(ctx context.Context, id string, updates map[string]interface{}, dst *index.VectorEntry) (*index.VectorEntry, error) {
	return c.readInto(id, updates, dst, nil)
}

// GetIfEqual checks the predicate and copies matching data under one read
// lock. A rejected hit retains its identity and version for ranking only.
func (c *Collection) GetIfEqual(id string, eq *filter.EqualityFilter, dst *index.VectorEntry) (*index.VectorEntry, error) {
	return c.readInto(id, nil, dst, eq)
}

func (c *Collection) readInto(id string, updates map[string]any, dst *index.VectorEntry, eq *filter.EqualityFilter) (*index.VectorEntry, error) {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return nil, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return nil, fmt.Errorf("collection %s not found", c.name)
	}
	record := persisted.record(id, &recordValue{})
	if d := persisted.demand; d != nil && record == nil {
		var err error
		record, err = d.lookup(c.name, id)
		if err != nil {
			return nil, err
		}
	}
	if record == nil || record.Deleted {
		return nil, fmt.Errorf("entry %s not found", id)
	}
	if dst == nil {
		dst = new(index.VectorEntry)
	}
	if eq != nil && !eq.Matches(record.readMetadata()) {
		*dst = index.VectorEntry{ID: id, Version: record.Version}
		return dst, nil
	}
	if updates != nil && record.readMetadata() != nil {
		var retained map[string]interface{}
		for k, v := range record.readMetadata() {
			if _, replaced := updates[k]; replaced {
				continue
			}
			if retained == nil {
				retained = make(map[string]interface{})
			}
			retained[k] = cloneMetadataValue(v)
		}
		*dst = index.VectorEntry{ID: id, Ordinal: record.Ordinal, Version: record.Version, GraphNodeID: record.GraphNodeID, Vector: cloneVector(record.readVector()), Metadata: retained}
		return dst, nil
	}
	if slot := record.labelSlot; slot != 0 {
		label := &persisted.labels.entries[slot-1]
		*dst = index.VectorEntry{
			ID: id, Ordinal: record.Ordinal, Version: record.Version, GraphNodeID: record.GraphNodeID,
			Vector: cloneVector(record.readVector()), Metadata: map[string]any{label.field: label.value},
		}
		return dst, nil
	}
	cloneEntryInto(record, dst)
	dst.ID = id
	return dst, nil
}

// GetOrdinal resolves an ID to its local collection ordinal without cloning
// its vector or metadata. It is intentionally a narrow optional fast path for
// query-time candidate bitmap construction.
func (c *Collection) GetOrdinal(ctx context.Context, id string) (uint32, error) {
	_ = ctx
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return 0, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return 0, fmt.Errorf("collection %s not found", c.name)
	}
	record := persisted.record(id, &recordValue{})
	if d := persisted.demand; d != nil && record == nil {
		row, err := d.primary(c.name, id)
		return row.ordinal, err
	}
	if record == nil || record.Deleted {
		return 0, fmt.Errorf("entry %s not found", id)
	}
	return record.Ordinal, nil
}

func (c *Collection) Exists(ctx context.Context, id string) (bool, error) {
	_ = ctx
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return false, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return false, fmt.Errorf("collection %s not found", c.name)
	}
	record := persisted.record(id, &recordValue{})
	if d := persisted.demand; d != nil && record == nil {
		_, err := d.primary(c.name, id)
		if errors.Is(err, storage.ErrRecordNotFound) {
			return false, nil
		}
		return err == nil, err
	}
	return record != nil && !record.Deleted, nil
}

// WithRecoveryVectors lends a lookup only during checkpoint recovery.
// Records decoded by the storage codec own immutable Go arrays. Live
// writes and WAL replay can replace them with recyclable off-heap slots.
// The callback must not reenter storage or retain the lookup itself.
func (c *Collection) WithRecoveryVectors(restore func(func(string) []float32) error) error {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	col := c.engine.state.Collections[c.name]
	if c.engine.status.Load() != int32(storage.StatusRecoveringIndexes) || col == nil || col.Deleted || len(col.vectorSlots) != 0 {
		return restore(nil)
	}
	return restore(func(id string) []float32 {
		r := col.Records[id]
		if r == nil || r.Deleted {
			return nil
		}
		return r.readVector()
	})
}

func (c *Collection) GetByOrdinal(ordinal uint32) ([]float32, error) {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return nil, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return nil, fmt.Errorf("collection %s not found", c.name)
	}
	if d := persisted.demand; d != nil {
		id, err := persisted.pagedID(ordinal)
		if err != nil {
			return nil, err
		}
		if r := persisted.Records[id]; r != nil {
			return r.readVector(), nil
		}
		row, err := d.lookup(c.name, id)
		if err != nil {
			return nil, err
		}
		return row.readVector(), nil
	}
	if int(ordinal) >= persisted.ordinalLimit() {
		return nil, fmt.Errorf("ordinal %d not found", ordinal)
	}
	id := persisted.ordinalID(ordinal)
	if id == "" {
		return nil, fmt.Errorf("ordinal %d not found", ordinal)
	}
	record := persisted.record(id, &recordValue{})
	if record == nil || record.Deleted {
		return nil, fmt.Errorf("ordinal %d not found", ordinal)
	}
	return record.readVector(), nil
}

func (c *Collection) Distance(query []float32, ordinal uint32) (float32, error) {
	vector, err := c.GetByOrdinal(ordinal)
	if err != nil {
		return 0, err
	}
	if len(query) != len(vector) {
		return 0, fmt.Errorf("query dimension %d does not match stored dimension %d", len(query), len(vector))
	}
	var sum float32
	for i := range query {
		diff := query[i] - vector[i]
		sum += diff * diff
	}
	return sum, nil
}

func (c *Collection) GetIDByOrdinal(ctx context.Context, ordinal uint32) (string, error) {
	_ = ctx
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return "", fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return "", fmt.Errorf("collection %s not found", c.name)
	}
	if persisted.demand != nil {
		return persisted.pagedID(ordinal)
	}
	if int(ordinal) >= persisted.ordinalLimit() {
		return "", fmt.Errorf("ordinal %d not found", ordinal)
	}
	id := persisted.ordinalID(ordinal)
	if id == "" {
		return "", fmt.Errorf("ordinal %d not found", ordinal)
	}
	record := persisted.record(id, &recordValue{})
	if record == nil || record.Deleted {
		return "", fmt.Errorf("ordinal %d not found", ordinal)
	}
	return id, nil
}

func (c *Collection) MemoryUsage(ctx context.Context) (int64, error) {
	_ = ctx
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return 0, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return 0, fmt.Errorf("collection %s not found", c.name)
	}
	var usage int64
	for id, record := range persisted.allRecords {
		if record == nil || record.Deleted {
			continue
		}
		usage += int64(len(id))
		if record.pending != nil || record.pages != nil {
			usage += int64(record.encodedSize())
			continue
		}
		usage += int64(len(record.Vector) * 4)
		for key, value := range record.readMetadata() {
			usage += int64(len(key))
			usage += util.EstimateMetadataValueSize(value)
		}
	}
	return usage, nil
}

// Delete marks a record deleted durably.
func (c *Collection) Delete(ctx context.Context, id string) error {
	_ = ctx
	return c.engine.deleteRecord(c.name, id)
}

// Iterate walks all live records.
func (c *Collection) Iterate(ctx context.Context, fn func(*index.VectorEntry) error) error {
	return c.IterateProjected(ctx, nil, fn)
}

// IterateProjected copies only the requested metadata fields and omits vectors.
// A nil projection preserves full Iterate semantics. Callbacks run unlocked.
func (c *Collection) IterateProjected(ctx context.Context, columns []string, fn func(*index.VectorEntry) error) error {
	return c.iterateEntries(ctx, columns, nil, nil, fn)
}

// IterateOwned copies selected metadata under the read lock and transfers
// the result to the callback. Keep original spelling and vectors for SQL.
// A nil field set selects every field.
func (c *Collection) IterateOwned(ctx context.Context, fields map[string]struct{}, fn func(*index.VectorEntry) error) error {
	return c.iterateEntries(ctx, nil, fields, nil, fn)
}

// IterateEqual copies only matching rows. The caller receives owned data
// after the chunk's read lock has been released.
func (c *Collection) IterateEqual(ctx context.Context, eq *filter.EqualityFilter, fn func(*index.VectorEntry) error) error {
	return c.iterateEntries(ctx, nil, nil, eq, fn)
}

func (c *Collection) iterateEntries(ctx context.Context, columns []string, fields map[string]struct{}, eq *filter.EqualityFilter, fn func(*index.VectorEntry) error) error {
	if err := c.engine.materialize(); err != nil {
		return err
	}

	if fn == nil {
		return fmt.Errorf("iterate callback cannot be nil")
	}

	c.engine.mu.RLock()
	if c.closed.Load() || c.engine.closed.Load() {
		c.engine.mu.RUnlock()
		return fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		c.engine.mu.RUnlock()
		return fmt.Errorf("collection %s not found", c.name)
	}

	// Snapshot the ordinal frontier. Inserts committed after iteration begins
	// receive ordinals at or beyond this boundary and are excluded.
	ordinalLimit := persisted.NextOrdinal
	c.engine.mu.RUnlock()

	// Process fixed ordinal windows. Each window re-acquires RLock only while
	// resolving and cloning records, then invokes callbacks without holding it.
	// Memory remains O(chunkSize), independent of collection cardinality.
	const chunkSize uint32 = 1024
	for start := uint32(0); start < ordinalLimit; {
		end := start + min(chunkSize, ordinalLimit-start)

		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		chunk := make([]*index.VectorEntry, 0, int(end-start))
		c.engine.mu.RLock()
		// Refetch persisted — a concurrent DeleteCollection may have replaced
		// the pointer since the initial RLock acquisition above.
		persisted := c.engine.state.Collections[c.name]
		if persisted == nil || persisted.Deleted {
			c.engine.mu.RUnlock()
			return fmt.Errorf("collection %s was deleted during iteration", c.name)
		}
		ordinalEnd := min(end, uint32(persisted.ordinalLimit()))
		for ordinal := start; ordinal < ordinalEnd; ordinal++ {
			id := persisted.ordinalID(ordinal)
			if id == "" {
				continue
			}
			record := persisted.record(id, &recordValue{})
			if record == nil || record.Deleted || record.Ordinal != ordinal {
				continue
			}
			if eq != nil && !eq.Matches(record.readMetadata()) {
				continue
			}
			var entry *index.VectorEntry
			if fields == nil {
				entry = cloneProjectedEntry(record, columns)
			} else {
				entry = &index.VectorEntry{Ordinal: record.Ordinal, Version: record.Version, GraphNodeID: record.GraphNodeID, Vector: cloneVector(record.readVector()), Metadata: make(map[string]any, len(fields)+1)}
				for k, v := range record.readMetadata() {
					if _, ok := fields[strings.ToLower(k)]; ok {
						entry.Metadata[k] = cloneMetadataValue(v)
					}
				}
			}
			entry.ID = id
			chunk = append(chunk, entry)
		}
		c.engine.mu.RUnlock()

		for _, entry := range chunk {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := fn(entry); err != nil {
				return err
			}
		}
		start = end
	}
	return nil
}

// Count returns the exact number of live records.
func (c *Collection) Count(ctx context.Context) (int, error) {
	_ = ctx
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return 0, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return 0, fmt.Errorf("collection %s not found", c.name)
	}
	return int(persisted.LiveCount), nil
}

// initReservedOrdinals seeds each collection's atomic ordinal pre-reservation
// counter from the committed NextOrdinal. Called after recovery so the first
// insert doesn't collide with ordinals already assigned to committed records.
func (e *Engine) initReservedOrdinals() {
	for _, coll := range e.state.Collections {
		if coll != nil && !coll.Deleted {
			coll.reservedNextOrdinal.Store(coll.NextOrdinal)
		}
	}
}

// NextOrdinal returns the next ordinal that would be assigned to a new record.
func (c *Collection) NextOrdinal(ctx context.Context) (uint32, error) {
	_ = ctx
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return 0, fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return 0, fmt.Errorf("collection %s not found", c.name)
	}
	return persisted.NextOrdinal, nil
}

// Close releases the collection handle.
func (c *Collection) Close() error {
	c.closed.Store(true)
	return nil
}

func (c *Collection) assignOrdinals(entries []*index.VectorEntry) error {

	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	if c.closed.Load() || c.engine.closed.Load() {
		return fmt.Errorf("collection %s is closed", c.name)
	}
	persisted := c.engine.state.Collections[c.name]
	if persisted == nil || persisted.Deleted {
		return fmt.Errorf("collection %s not found", c.name)
	}
	for _, entry := range entries {
		if entry == nil {
			continue
		}
		if d := persisted.demand; d != nil && persisted.record(entry.ID, &recordValue{}) == nil {
			row, err := d.primary(c.name, entry.ID)
			if err == nil {
				entry.Ordinal = row.ordinal
				entry.OrdinalReserved = false
				continue
			}
			if !errors.Is(err, storage.ErrRecordNotFound) {
				return err
			}
		}
		if current := persisted.record(entry.ID, &recordValue{}); current != nil {
			entry.Ordinal = current.Ordinal
			continue
		}
		if entry.OrdinalReserved {
			continue
		}
		ordinal, err := reserveOrdinal(persisted)
		if err != nil {
			return err
		}
		entry.Ordinal = ordinal
	}
	return nil
}

// traceEnabled reports whether the engine should log what it is doing.
//
// The trace is off unless it is asked for, because the engine traces paths
// that run on every write, and a store that logs by default is a store
// nobody can run.
func traceEnabled() bool {
	return os.Getenv("LIBRAVDB_TRACE") != ""
}
