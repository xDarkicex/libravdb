package btree

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/xDarkicex/memory"
)

// Config holds B-tree creation parameters.
type Config struct {
	PageSlots  int
	PageShards int
}

// DefaultConfig returns a Config with sensible defaults (~512MB page pool).
func DefaultConfig() Config {
	return Config{
		PageSlots:  131072,
		PageShards: 64,
	}
}

// BTree is an off-heap, lock-free-read B-link tree backed by ShardedFreeList pages.
// Pages are allocated from segmented pools that grow on demand — each segment is
// a modestly-sized ShardedFreeList. When one segment is exhausted, a new one is
// created and appended. This avoids pre-allocating large pools for small tables.
type BTree struct {
	cfg            Config
	pageReg        *pageRegistry
	pagePools      []*memory.ShardedFreeList
	pageSegments   map[uint32]uint8 // slot ID → pool segment index
	pageOwners     map[*BTreePage]*memory.ShardedFreeList
	poolsMu        sync.RWMutex
	allocationHint int
	rootID         atomic.Uint32
	gen            atomic.Uint32
	mu             sync.Mutex
	closed         bool
	nodeCount      atomic.Int64
}

const segmentPages = 1024 // 4MB per segment (1024 × 4096)

// New creates a B-tree with a segmented off-heap page pool.
func New(cfg Config) (*BTree, error) {
	if cfg.PageSlots <= 0 {
		cfg = DefaultConfig()
	}
	if cfg.PageShards <= 0 {
		cfg.PageShards = 64
	}

	reg := newPageRegistry()

	// Create initial segment
	pool, err := newSegment(cfg.PageShards)
	if err != nil {
		return nil, err
	}

	rootPage, rootID, err := allocPageFromPool(pool, reg, P_LEAF, 0)
	if err != nil {
		return nil, errors.Join(err, pool.Free())
	}

	t := &BTree{
		cfg:          cfg,
		pageReg:      reg,
		pagePools:    []*memory.ShardedFreeList{pool},
		pageSegments: make(map[uint32]uint8),
		pageOwners:   make(map[*BTreePage]*memory.ShardedFreeList),
	}
	t.pageSegments[rootID] = 0
	t.pageOwners[rootPage] = pool
	t.rootID.Store(rootID)
	return t, nil
}

func newSegment(pageShards int) (*memory.ShardedFreeList, error) {
	return memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  uint64(segmentPages) * PageSize,
		SlotSize:  PageSize,
		SlabSize:  2 * 1024 * 1024,
		SlabCount: 1, // start with 2MB, grows lazily via Prealloc=false
		Prealloc:  false,
	}, 64, pageShards)
}

// allocateSlot gets a page slot from the segmented pools, growing if needed.
func (t *BTree) allocateSlot() (*memory.ShardedFreeList, int, []byte, error) {
	t.poolsMu.Lock()
	defer t.poolsMu.Unlock()

	// Exhaustion triggers a full reclamation pass in each pool. Keep
	// allocating from the last successful segment until it runs out.
	for probe := 0; probe < len(t.pagePools); probe++ {
		i := (t.allocationHint + probe) % len(t.pagePools)
		slot, err := t.pagePools[i].Allocate()
		if err == nil {
			t.allocationHint = i
			return t.pagePools[i], i, slot, nil
		}
		if err != memory.ErrFreelistExhausted {
			return nil, 0, nil, err
		}
	}
	// Grow: create new segment
	pool, err := newSegment(t.cfg.PageShards)
	if err != nil {
		return nil, 0, nil, err
	}
	t.pagePools = append(t.pagePools, pool)
	idx := len(t.pagePools) - 1
	slot, err := pool.Allocate()
	if err != nil {
		return nil, 0, nil, err
	}
	t.allocationHint = idx
	return pool, idx, slot, nil
}

func allocPageFromPool(pool *memory.ShardedFreeList, reg *pageRegistry, flags uint16, shard int) (*BTreePage, uint32, error) {
	slot, err := pool.Allocate()
	if err != nil {
		return nil, 0, err
	}
	page := (*BTreePage)(unsafe.Pointer(&slot[UserDataOffset]))
	slotID := reg.register(page)
	page.initPage(flags, slotID, shard)
	return page, slotID, nil
}

func allocPage(t *BTree, reg *pageRegistry, flags uint16, shard int) (*BTreePage, uint32, error) {
	pool, segIdx, slot, err := t.allocateSlot()
	if err != nil {
		return nil, 0, err
	}
	page := (*BTreePage)(unsafe.Pointer(&slot[UserDataOffset]))
	slotID := reg.register(page)
	page.initPage(flags, slotID, shard)
	t.pageSegments[slotID] = uint8(segIdx)
	t.pageOwners[page] = pool
	return page, slotID, nil
}

func freePage(t *BTree, reg *pageRegistry, slotID uint32) {
	if slotID == 0 {
		return
	}
	page := reg.get(slotID)
	reg.unregister(slotID)
	if page != nil {
		slotBytes := pageSlotBytes(page)
		if pool := t.pageOwners[page]; pool != nil {
			_ = pool.Deallocate(slotBytes)
		}
		delete(t.pageOwners, page)
		delete(t.pageSegments, slotID)
	}
}

func (t *BTree) retireSlot(slotID uint32) {
	page := t.pageReg.get(slotID)
	if page == nil {
		return
	}
	t.retirePage(page)
	delete(t.pageSegments, slotID)
}

func (t *BTree) retirePage(page *BTreePage) {
	if page == nil {
		return
	}
	if pool := t.pageOwners[page]; pool != nil {
		_ = pool.Retire(pageSlotBytes(page))
	}
	delete(t.pageOwners, page)
}

func (t *BTree) deallocatePage(page *BTreePage) {
	if page == nil {
		return
	}
	slotBytes := pageSlotBytes(page)
	if pool := t.pageOwners[page]; pool != nil {
		_ = pool.Deallocate(slotBytes)
	}
	delete(t.pageOwners, page)
}

// Insert inserts or replaces a key-value pair using COW semantics.
// Pattern: LMDB _mdb_cursor_put (line 8556) — walk root→leaf, copy pages, bubble splits.
func (t *BTree) Insert(ctx context.Context, key, value []byte) error {
	if len(key) > MaxKeyLen {
		return errKeyTooLarge
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	rootID := t.rootID.Load()
	root := t.pageReg.get(rootID)
	if root == nil {
		// Tree was emptied by deleting the last entry.  Rebuild a fresh
		// root so the insertion can proceed.
		var err error
		root, _, err = allocPage(t, t.pageReg, P_LEAF, 0)
		if err != nil {
			return err
		}
		t.rootID.Store(root.Header.PageSlot)
		rootID = root.Header.PageSlot
	}

	txn := &writeTxn{
		tree:       t,
		dirtyPages: make(map[uint32]*BTreePage),
		oldRoot:    rootID,
	}

	newChildID, splitKey, err := t.insertRecursiveCOW(ctx, txn, root, key, value)
	if err != nil {
		txn.abort()
		return err
	}

	if newChildID != 0 {
		if err := txn.newRootCOW(rootID, newChildID, splitKey); err != nil {
			txn.abort()
			return err
		}
	}

	txn.commit()
	t.nodeCount.Add(1)
	return nil
}

// waitStableGen spins briefly while a writer holds the odd generation bit
// during COW publication, returning an even generation number.
func (t *BTree) waitStableGen() uint32 {
	for {
		gen := t.gen.Load()
		if gen&1 == 0 {
			return gen
		}
		runtime.Gosched()
	}
}

// Search finds the value for an exact key. Lock-free read with generation check.
func (t *BTree) Search(ctx context.Context, key []byte) (result []byte, err error) {
	if len(key) > MaxKeyLen {
		return nil, errKeyTooLarge
	}
	guard, err := t.enterRead()
	if err != nil {
		return nil, err
	}
	defer func() {
		leaveErr := guard.leave()
		if err == nil {
			err = leaveErr
		} else if leaveErr != nil {
			err = errors.Join(err, leaveErr)
		}
	}()

	for {
		gen := t.waitStableGen()
		val, retry, searchErr := t.searchOnce(key, gen)
		if retry {
			continue
		}
		return val, searchErr
	}
}

func (t *BTree) searchOnce(key []byte, gen uint32) ([]byte, bool, error) {
	page := t.pageReg.get(t.rootID.Load())
	if page == nil {
		return nil, t.gen.Load() != gen, errTreeClosed
	}

	for {
		val, childID, idx, found := searchPage(page, key)
		if page.IsLeaf() {
			return t.finishLeafSearch(page, key, val, idx, found, gen)
		}
		page = t.pageReg.get(childID)
		if page == nil {
			return nil, t.gen.Load() != gen, errTreeCorrupt
		}
	}
}

func (t *BTree) finishLeafSearch(page *BTreePage, key, val []byte, idx int, found bool, gen uint32) ([]byte, bool, error) {
	if !found {
		var retry bool
		var sibErr error
		val, found, retry, sibErr = t.searchRightSiblings(page, key, idx, gen)
		if retry || sibErr != nil {
			return nil, retry, sibErr
		}
	}
	if found {
		return cloneBytes(val), t.gen.Load() != gen, nil
	}
	return nil, t.gen.Load() != gen, errKeyNotFound
}

func (t *BTree) searchRightSiblings(page *BTreePage, key []byte, idx int, gen uint32) ([]byte, bool, bool, error) {
	for idx >= int(page.Header.Count) && page.Header.RightSibling != 0 {
		page = t.pageReg.get(page.Header.RightSibling)
		if page == nil {
			return nil, false, t.gen.Load() != gen, errTreeCorrupt
		}
		val, _, nextIdx, found := searchPage(page, key)
		if found {
			return val, true, false, nil
		}
		idx = nextIdx
	}
	return nil, false, false, nil
}

// searchPage searches within a single page. Returns:
//   - value if found in leaf
//   - childPageID if this is a branch and we need to descend
//   - idx = insertion/found index
//   - found = exact match found
func searchPage(page *BTreePage, key []byte) (value []byte, childPageID uint32, idx int, found bool) {
	if page.IsLeaf() {
		i, ok := page.findKey(key)
		if ok {
			return page.NodeAt(i).Value(), 0, i, true
		}
		return nil, 0, i, false
	}

	// Branch page
	i, childID := page.findChild(key)
	return nil, childID, i, false
}

// findChild returns the child page ID for a key in a branch page.
// Uses the convention:
//   - FirstChild for keys < first key
//   - Node[i].Child for keys >= Node[i].Key and < Node[i+1].Key
func (p *BTreePage) findChild(key []byte) (idx int, childID uint32) {
	i, found := p.findKey(key)
	if found {
		i++
	}
	if i == 0 {
		return 0, p.Header.FirstChild
	}
	// Child pointer is on node[i-1].Child
	// (node[i-1] is the last node with key <= search key)
	return i, p.NodeAt(i - 1).Child
}

// Close frees all pages.
func (t *BTree) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil
	}
	t.closed = true
	t.poolsMu.Lock()
	defer t.poolsMu.Unlock()
	for _, id := range t.pageReg.snapshotIDs() {
		freePage(t, t.pageReg, id)
	}
	for _, p := range t.pagePools {
		_ = p.Free()
	}
	return nil
}

// BatchInsert inserts multiple key-value pairs within a single COW transaction.
// Pages freed by early splits are reused by later inserts in the same batch.
// This avoids the per-insert overhead of root copies and commit cycles.
func (t *BTree) BatchInsert(ctx context.Context, pairs []KVPair) error {
	t.mu.Lock()
	defer t.mu.Unlock()

	rootID := t.rootID.Load()
	root := t.pageReg.get(rootID)
	if root == nil {
		return errTreeClosed
	}

	txn := &writeTxn{
		tree:       t,
		dirtyPages: make(map[uint32]*BTreePage),
		oldRoot:    rootID,
	}

	var err error
	inserted := 0
	effectiveRootID := rootID
	effectiveRoot := root
	for _, p := range pairs {
		if len(p.Key) > MaxKeyLen {
			err = errKeyTooLarge
			break
		}
		if p.Key == nil {
			continue
		}

		// Resolve effective root: if a previous split created a new root, use it
		if txn.newRoot != nil {
			effectiveRoot = txn.newRoot
			effectiveRootID = effectiveRoot.Header.PageSlot
		}

		newChildID, splitKey, e := t.insertRecursiveCOW(ctx, txn, effectiveRoot, p.Key, p.Value)
		if e != nil {
			if e == errKeyExists {
				continue
			}
			err = e
			break
		}

		if newChildID != 0 {
			if e := txn.newRootCOW(effectiveRootID, newChildID, splitKey); e != nil {
				err = e
				break
			}
		}
		inserted++
	}

	if err != nil {
		txn.abort()
		return err
	}

	txn.commit()
	t.nodeCount.Add(int64(inserted))
	return nil
}

// KVPair is a key-value pair for batch operations.
type KVPair struct {
	Key, Value []byte
}

// Delete removes a key from the tree. COW path: copies leaf, removes key.
// Phase 1: leaf deletion only, no page merge (underflow deferred per Lehman-Yao).
func (t *BTree) Delete(ctx context.Context, key []byte) error {
	if len(key) > MaxKeyLen {
		return errKeyTooLarge
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	rootID := t.rootID.Load()
	root := t.pageReg.get(rootID)
	if root == nil {
		return errTreeClosed
	}

	txn := &writeTxn{
		tree:       t,
		dirtyPages: make(map[uint32]*BTreePage),
		oldRoot:    rootID,
	}

	empty, err := t.deleteCOW(ctx, txn, root, key)
	if err != nil {
		txn.abort()
		return err
	}

	txn.commit()
	t.nodeCount.Add(-1)
	if empty {
		t.rootID.Store(0)
	}
	return nil
}

// deleteCOW removes key and returns whether the subtree became empty. Branch
// pages are rebuilt along the path so separator keys continue to describe the
// first key in each child after a delete. Keeping that invariant is required
// for later replayed replacements to find and remove their prior index entry.
func (t *BTree) deleteCOW(ctx context.Context, txn *writeTxn, page *BTreePage, key []byte) (bool, error) {
	_ = ctx
	page = resolveChild(t, txn, page.Header.PageSlot)
	if page.IsLeaf() {
		idx, found := page.findKey(key)
		if !found {
			return false, errKeyNotFound
		}
		dirty := txn.copyPage(page)
		deleteCell(dirty, idx)
		if dirty.Header.Count == 0 {
			loosePage(txn, page)
			return true, nil
		}
		return false, nil
	}

	_, childID := page.findChild(key)
	child := resolveChild(t, txn, childID)
	if child == nil {
		return false, errTreeCorrupt
	}
	childEmpty, err := t.deleteCOW(ctx, txn, child, key)
	if err != nil {
		return false, err
	}

	children := make([]uint32, 0, int(page.Header.Count)+1)
	children = append(children, page.Header.FirstChild)
	for i := 0; i < int(page.Header.Count); i++ {
		children = append(children, page.NodeAt(i).Child)
	}
	// A child can become empty after the delete. Remove empty children from
	// this branch instead of leaving a stale route to an empty leaf.
	kept := children[:0]
	for _, id := range children {
		if id == childID && childEmpty {
			continue
		}
		kept = append(kept, id)
	}
	children = kept
	if len(children) == 0 {
		loosePage(txn, page)
		return true, nil
	}

	// A root with one remaining child can collapse back to that child. This
	// also avoids retaining an empty separator-only branch after deletes.
	if page.Header.PageSlot == t.rootID.Load() && len(children) == 1 {
		t.rootID.Store(children[0])
		loosePage(txn, page)
		return false, nil
	}

	branch := ensureDirty(txn, page)
	rightSibling := page.Header.RightSibling
	leftSibling := page.Header.LeftSibling
	branch.resetPage(P_BRANCH)
	branch.Header.RightSibling = rightSibling
	branch.Header.LeftSibling = leftSibling
	branch.Header.FirstChild = children[0]
	for i := 1; i < len(children); i++ {
		childPage := resolveChild(t, txn, children[i])
		firstKey := subtreeFirstKey(t, txn, childPage)
		if len(firstKey) == 0 {
			return false, errTreeCorrupt
		}
		insertCell(branch, i-1, firstKey, nil, children[i])
	}
	return false, nil
}

func subtreeFirstKey(t *BTree, txn *writeTxn, page *BTreePage) []byte {
	for page != nil && page.IsBranch() {
		page = resolveChild(t, txn, page.Header.FirstChild)
	}
	if page == nil || page.Header.Count == 0 {
		return nil
	}
	return cloneBytes(page.NodeAt(0).Key())
}

// deleteCell removes a node at index idx from a page.
func deleteCell(page *BTreePage, idx int) {
	n := int(page.Header.Count)
	if idx < 0 || idx >= n {
		return
	}

	// Ptrs grow downward starting at Lower. Removing a cell advances Lower by
	// two bytes, so the surviving pointers must be written beginning at the
	// new base (the old position 1). Copy from right to left because the
	// destination overlaps the old pointer array and the removed cell may be
	// anywhere in it.
	ptrs := page.Ptrs()
	for i := n - 2; i >= 0; i-- {
		src := i
		if i >= idx {
			src++
		}
		ptrs[i+1] = ptrs[src]
	}
	page.Header.Lower += 2
	page.Header.Count--
}

// loosePage adds a page to the txn's loose list for deferred reclamation.
// Pattern: LMDB mdb_page_loose (mdb.c:2417).
func loosePage(txn *writeTxn, page *BTreePage) {
	txn.loosePages = append(txn.loosePages, page.Header.PageSlot)
}

// Len returns the approximate key count.
func (t *BTree) Len() int { return int(t.nodeCount.Load()) }

// --- Internal helpers ---

type kvPair struct {
	key, value []byte
}

type branchEntry struct {
	key     []byte
	childID uint32
}

// A split overwrites its source page. Keep a bounded scratch copy of the
// cells and borrow the incoming pair until both output pages are written.
type leafScratch struct {
	data  [maxPagePayload]byte
	pairs [maxPagePayload/(nodeHeaderSize+2) + 1]kvPair
}

func (s *leafScratch) collect(page *BTreePage, insertIdx int, key, value []byte) []kvPair {
	n := int(page.Header.Count)
	all := s.pairs[:n+1]
	tail := s.data[:]
	j := 0
	for i := 0; i < n; i++ {
		if i == insertIdx {
			all[j] = kvPair{key, value}
			j++
		}
		node := page.NodeAt(i)
		k, v := node.Key(), node.Value()
		nk := copy(tail, k)
		end := nk + copy(tail[nk:], v)
		all[j] = kvPair{tail[:nk:nk], tail[nk:end:end]}
		tail = tail[end:]
		j++
	}
	if insertIdx == n {
		all[j] = kvPair{key, value}
	}
	return all
}

func collectBranchEntries(page *BTreePage, insertIdx int, sepKey []byte, newChildID uint32) []branchEntry {
	n := int(page.Header.Count)
	// Collect n existing entries + FirstChild + 1 inserted separator = n + 2 entries
	total := n + 2

	all := make([]branchEntry, total)
	all[0] = branchEntry{childID: page.Header.FirstChild}

	j := 1 // index in all
	for i := 0; i < n; i++ {
		if i == insertIdx {
			all[j] = branchEntry{key: cloneBytes(sepKey), childID: newChildID}
			j++
		}
		node := page.NodeAt(i)
		all[j] = branchEntry{key: cloneBytes(node.Key()), childID: node.Child}
		j++
	}
	if insertIdx == n {
		all[j] = branchEntry{key: cloneBytes(sepKey), childID: newChildID}
	}
	return all
}

// insertCell writes a key-value pair (or key+child for branch) into a page at index idx.
func insertCell(page *BTreePage, idx int, key, value []byte, child uint32) {
	nodeOff := int(page.Header.Upper)
	page.Header.Lower -= 2 // grow ptr array downward (makes room at low end)
	page.Header.Count++

	ptrs := page.Ptrs()

	// Lower decreased by 2 bytes — the ptr array now starts 2 bytes earlier.
	// The old ptr values are still at the SAME byte positions, but their slice
	// indices shifted up by 1 (ptrs[i+1] = old ptrs[i]).
	// For insertion at idx, we need to shift old ptrs[0..idx-1] from positions
	// [1..idx] down to [0..idx-1]. We shift right-to-left to avoid overwrites.
	if idx > 0 {
		// Shift old ptrs[0..idx-1] from positions [1..idx] down to [0..idx-1].
		// Iterate LEFT-TO-RIGHT so each source is read before its destination is written.
		for i := 0; i < idx; i++ {
			ptrs[i] = ptrs[i+1]
		}
	}
	ptrs[idx] = uint16(nodeOff)

	writeNodeAt(page, nodeOff, key, value, child)
	page.Header.Upper += uint16(nodeSize(len(key), len(value)))
}

func writeNodeAt(page *BTreePage, offset int, key, value []byte, child uint32) {
	n := (*BTreeNode)(unsafe.Pointer(uintptr(unsafe.Pointer(page)) + uintptr(offset)))
	n.KeyLen = uint16(len(key))
	n.ValLen = uint16(len(value))
	n.Child = child
	copy(n.Key(), key)
	if value != nil {
		copy(n.Value(), value)
	}
}

func cloneBytes(b []byte) []byte {
	if b == nil {
		return nil
	}
	out := make([]byte, len(b))
	copy(out, b)
	return out
}
