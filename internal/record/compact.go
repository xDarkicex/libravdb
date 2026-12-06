package record

import (
	"fmt"
	"unsafe"

	"github.com/xDarkicex/memory"
)

const (
	compactMinRun    = 16
	compactSizeRatio = 2
)

type compactionItem struct {
	ref         RecordRef
	winsOrdinal bool
}

type compactionPlan struct {
	kept       []compactionItem
	arenaBytes uint64
	keyBytes   uint64
}

// SelectCompactionAnchor chooses an LSM-style geometric compaction boundary for
// head. It walks from head toward the root while each ancestor is either a
// small uncompacted run (< compactMinRun) or within compactSizeRatio of the
// accumulated prefix size, returning the first unmerged ancestor (possibly nil)
// and whether compacting [head .. anchor) is warranted.
func SelectCompactionAnchor(head *Generation) (*Generation, bool) {
	if head == nil || head.parent == nil {
		return nil, false
	}
	prefixGens := 1
	prefixRecs := head.SegmentLen()
	nonEmpty := 0
	if prefixRecs > 0 {
		nonEmpty = 1
	}
	cur := head.parent
	for cur != nil {
		curLen := cur.SegmentLen()
		if curLen >= compactMinRun && curLen > prefixRecs*compactSizeRatio {
			break
		}
		prefixGens++
		if curLen > 0 {
			nonEmpty++
		}
		prefixRecs += curLen
		cur = cur.parent
	}
	return cur, shouldCompactPrefix(prefixGens, nonEmpty, prefixRecs)
}

func shouldCompactPrefix(prefixGens, nonEmpty, prefixRecs int) bool {
	if prefixGens < 2 {
		return false
	}
	if nonEmpty >= 2 && (prefixGens >= compactMinRun || prefixRecs >= compactMinRun) {
		return true
	}
	if nonEmpty < 2 && prefixGens >= compactMinRun {
		return true
	}
	return false
}

// CompactPrefix consolidates the generations in [head .. anchor) into a single
// immutable Generation whose parent is anchor (or nil for a full root
// compaction). Existing generations are never mutated so concurrent snapshot
// readers remain isolated.
func CompactPrefix(head, anchor *Generation) (*Generation, error) {
	if head == nil {
		return nil, fmt.Errorf("record: cannot compact nil generation")
	}
	if head == anchor {
		return head.Acquire(), nil
	}
	totalEntries, totalKeyBytes, err := countPrefixEntries(head, anchor)
	if err != nil {
		return nil, err
	}
	plan, err := collectCompactionPlan(head, anchor, totalEntries, totalKeyBytes)
	if err != nil {
		return nil, err
	}
	if len(plan.kept) == 0 {
		if anchor != nil {
			return anchor.Acquire(), nil
		}
		return newEmptyGeneration()
	}
	return buildCompactedGeneration(anchor, plan)
}

func countPrefixEntries(head, anchor *Generation) (uint64, uint64, error) {
	var totalEntries uint64
	var totalKeyBytes uint64
	for cur := head; cur != anchor; cur = cur.parent {
		if cur == nil {
			return 0, 0, fmt.Errorf("record: compaction anchor is not an ancestor of head")
		}
		for i := 0; i < len(cur.segment); i++ {
			ref := RecordRef{ptr: cur.segment[i]}
			totalEntries++
			addKeyAllocation(&totalKeyBytes, uint64(ref.ID().Len()))
		}
	}
	return totalEntries, totalKeyBytes, nil
}

func collectCompactionPlan(head, anchor *Generation, totalEntries, totalKeyBytes uint64) (*compactionPlan, error) {
	if totalEntries == 0 {
		return &compactionPlan{}, nil
	}
	seen, err := NewDirectory(maxUint64(totalEntries*2, 8), maxUint64(totalKeyBytes, 1))
	if err != nil {
		return nil, err
	}
	defer func() {
		// best-effort cleanup of temporary dedupe directory
		_ = seen.Free()
	}()

	acc := compactionAccumulator{
		head:     head,
		anchor:   anchor,
		seen:     seen,
		kept:     make([]compactionItem, 0, totalEntries),
		prefixes: make(map[uint64]struct{}, totalEntries),
	}
	for cur := head; cur != anchor; cur = cur.parent {
		if err := acc.scanSegment(cur.segment); err != nil {
			return nil, err
		}
	}
	arenaBytes := computeCompactedArenaBytes(uint64(len(acc.kept)), acc.recordBytes, uint64(len(acc.prefixes)))
	return &compactionPlan{
		kept:       acc.kept,
		arenaBytes: arenaBytes,
		keyBytes:   maxUint64(acc.keyBytes, 1),
	}, nil
}

type compactionAccumulator struct {
	head        *Generation
	anchor      *Generation
	seen        *Directory
	kept        []compactionItem
	prefixes    map[uint64]struct{}
	recordBytes uint64
	keyBytes    uint64
}

func (a *compactionAccumulator) scanSegment(segment []unsafe.Pointer) error {
	for i := 0; i < len(segment); i++ {
		if err := a.visitRecord(RecordRef{ptr: segment[i]}); err != nil {
			return err
		}
	}
	return nil
}

func (a *compactionAccumulator) visitRecord(ref RecordRef) error {
	id := ref.ID()
	if _, exists := a.seen.Get(id); exists {
		return nil
	}
	if err := a.seen.Put(id, ref); err != nil {
		return err
	}
	if ref.Tombstone() && a.anchor == nil {
		return nil
	}
	winsOrdinal := a.head.ByOrdinal(ref.Ordinal()).ptr == ref.ptr
	a.kept = append(a.kept, compactionItem{ref: ref, winsOrdinal: winsOrdinal})
	addKeyAllocation(&a.keyBytes, uint64(id.Len()))
	addArenaAllocation(&a.recordBytes, ref.Footprint())
	if winsOrdinal {
		addOrdinalPrefixes(a.prefixes, ref.Ordinal())
	}
	return nil
}

func addOrdinalPrefixes(prefixes map[uint64]struct{}, ordinal uint32) {
	for level := uint64(1); level <= ordinalPathLevels; level++ {
		addPrefix(prefixes, level, ordinal)
	}
}

func computeCompactedArenaBytes(keptCount, recordBytes, radixPages uint64) uint64 {
	var arena uint64
	addArenaAllocation(&arena, uint64(unsafe.Sizeof(ordinalNode{})))
	addArenaAllocation(&arena, mulCapacity(keptCount, uint64(unsafe.Sizeof(unsafe.Pointer(nil)))))
	addArenaAllocation(&arena, alignCapacity(recordBytes, deltaArenaAlignment))
	for i := uint64(0); i < radixPages; i++ {
		addArenaAllocation(&arena, uint64(unsafe.Sizeof(ordinalNode{})))
	}
	return alignCapacity(maxUint64(arena, 4096), deltaArenaAlignment)
}

func newEmptyGeneration() (*Generation, error) {
	delta, err := NewDelta(DeltaConfig{
		ArenaBytes:   4096,
		MaxMutations: 1,
		IDCapacity:   8,
		IDKeyBytes:   64,
	})
	if err != nil {
		return nil, err
	}
	gen, err := NewGeneration(nil, delta)
	if err != nil {
		_ = delta.Close() // best-effort cleanup on construction error
		return nil, err
	}
	return gen, nil
}

func buildCompactedGeneration(anchor *Generation, plan *compactionPlan) (*Generation, error) {
	arena, err := memory.NewArena(plan.arenaBytes, 64)
	if err != nil {
		return nil, err
	}
	ids, err := NewDirectory(maxUint64(uint64(len(plan.kept))*2, 8), plan.keyBytes)
	if err != nil {
		_ = arena.Free() // best-effort cleanup on directory allocation error
		return nil, err
	}
	gen := &Generation{arena: arena, ids: ids, id: nextGenerationID.Add(1), depth: 1}
	gen.refs.Store(1)
	if anchor != nil {
		gen.parent = anchor.Acquire()
		gen.depth = anchor.depth + 1
	}
	if err := populateCompactedGeneration(gen, anchor, plan.kept); err != nil {
		gen.Release()
		return nil, err
	}
	return gen, nil
}

func populateCompactedGeneration(gen, anchor *Generation, kept []compactionItem) error {
	var parentRoot *ordinalNode
	if anchor != nil {
		parentRoot = anchor.root
	}
	root, err := cloneOrdinalNode(gen.arena, gen.id, parentRoot)
	if err != nil {
		return err
	}
	gen.root = root
	segment, err := memory.ArenaSlice[unsafe.Pointer](gen.arena, len(kept))
	if err != nil {
		return err
	}
	gen.segment = segment

	// Seal all records before allocating radix pages so runtime allocations
	// match computeCompactedArenaBytes's exact layout order.
	if err := sealCompactedRecords(gen, kept); err != nil {
		return err
	}
	return indexCompactedOrdinals(gen, kept)
}

func sealCompactedRecords(gen *Generation, kept []compactionItem) error {
	for i := range kept {
		copied, err := sealRecordCopy(gen.arena, kept[i].ref)
		if err != nil {
			return err
		}
		gen.segment = gen.segment[:len(gen.segment)+1]
		gen.segment[len(gen.segment)-1] = copied.ptr
		if err := gen.ids.Put(copied.ID(), copied); err != nil {
			return err
		}
	}
	return nil
}

func indexCompactedOrdinals(gen *Generation, kept []compactionItem) error {
	for i := range kept {
		if !kept[i].winsOrdinal {
			continue
		}
		copied := RecordRef{ptr: gen.segment[i]}
		if err := gen.setOrdinal(copied.Ordinal(), copied); err != nil {
			return fmt.Errorf("record: compact ordinal %d: %w", copied.Ordinal(), err)
		}
	}
	return nil
}

func sealRecordCopy(arena *memory.Arena, ref RecordRef) (RecordRef, error) {
	if ref.Tombstone() {
		return SealTombstone(arena, ref.ID(), ref.Ordinal(), ref.Version())
	}
	return (RecordBuilder{
		ID:       ref.ID(),
		Vector:   ref.Vector(),
		Metadata: ref.Metadata(),
		Version:  ref.Version(),
		Ordinal:  ref.Ordinal(),
	}).Seal(arena)
}
