package btree

import (
	"bytes"
	"context"
	"errors"
	"unsafe"

	"github.com/xDarkicex/memory"
)

const (
	maxPagePayload  = UserDataSize - int(unsafe.Sizeof(BTreeHeader{}))
	maxEntryPayload = maxPagePayload / 2
)

type ownedPage struct {
	page   *BTreePage
	pool   *memory.ShardedFreeList
	segIdx uint8
}

// PreparedMutation is a fully materialized, unpublished copy-on-write B-tree
// delta. PrepareMutations builds all dirty and newly allocated pages privately
// without modifying the live tree's page registry, root, or node count.
//
// Commit publishes the pages atomically after durable storage/WAL commit;
// Abort deallocates all unpublished pages cleanly without affecting live state.
type PreparedMutation struct {
	leaf         *leafScratch
	tree         *BTree
	nextLeaf     *BTreePage
	nextSlot     int
	baseGen      uint32
	rootID       uint32
	newPages     map[uint32]ownedPage
	dirtyPages   map[uint32]ownedPage
	retiredIDs   map[uint32]struct{}
	abandonedNew []ownedPage
	countDelta   int64
	done         bool
}

// PrepareMutations builds an unpublished COW delta applying puts (insert or
// overwrite) followed by deletes (idempotent for absent keys).
//
// t.mu is held only while preparing the delta and released before returning, so
// concurrent readers and checkpoint serialization (SerializeToBytes) remain
// unblocked while the caller commits storage/WAL.
func (t *BTree) PrepareMutations(ctx context.Context, puts []KVPair, deletes [][]byte) (*PreparedMutation, error) {
	return t.prepareDelta(ctx, func(p *PreparedMutation) error { return p.applyPuts(ctx, puts) }, deletes)
}

// PrepareOrdinalInserts streams fresh metadata IDs directly from the
// transaction directory. Each private page copies its key and value before
// the scratch space is reused. Fresh entries have zero version and graph
// fields in the primary index, just like the ordinary VectorEntry path.
func (t *BTree) PrepareOrdinalInserts(ctx context.Context, n int, at func(int) (string, uint32)) (*PreparedMutation, error) {
	return t.prepareDelta(ctx, func(p *PreparedMutation) error {
		var key [MaxKeyLen]byte
		var value [ValueEncodedLen]byte
		for i := range n {
			if err := ctx.Err(); err != nil {
				return err
			}
			id, ord := at(i)
			if len(id) > len(key) {
				return errKeyTooLarge
			}
			k := key[:copy(key[:], id)]
			v := AppendValue(value[:0], ord, 0, 0)
			if err := validateKV(k, v); err != nil {
				return err
			}
			if err := p.applyPut(k, v); err != nil {
				return err
			}
		}
		p.nextLeaf = nil
		return nil
	}, nil)
}

func (t *BTree) prepareDelta(ctx context.Context, apply func(*PreparedMutation) error, deletes [][]byte) (*PreparedMutation, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	if t.closed {
		return nil, errTreeClosed
	}

	p := &PreparedMutation{
		tree:       t,
		baseGen:    t.gen.Load(),
		rootID:     t.rootID.Load(),
		newPages:   make(map[uint32]ownedPage),
		dirtyPages: make(map[uint32]ownedPage),
		retiredIDs: make(map[uint32]struct{}),
	}

	if err := p.ensureRootPage(); err != nil {
		return nil, errors.Join(err, p.abortUnlocked())
	}
	if err := apply(p); err != nil {
		return nil, p.abortAfterPrepareError(err)
	}
	p.leaf = nil
	if err := p.applyDeletes(ctx, deletes); err != nil {
		return nil, p.abortAfterPrepareError(err)
	}
	return p, nil
}

func (p *PreparedMutation) abortAfterPrepareError(cause error) error {
	if err := p.abortUnlocked(); err != nil {
		return errors.Join(cause, err)
	}
	if errors.Is(cause, errValueTooLarge) {
		return errors.Join(cause, ErrDeltaNeedsRebuild)
	}
	return cause
}

// Commit publishes the prepared COW pages into the live B-tree. It performs no
// searches or page allocations and fails with ErrGenerationChanged if another
// writer committed after PrepareMutations captured baseGen.
func (p *PreparedMutation) Commit() error {
	if p == nil {
		return errPreparedClosed
	}
	t := p.tree
	t.mu.Lock()
	defer t.mu.Unlock()

	if p.done {
		return errPreparedClosed
	}
	if t.closed {
		return errTreeClosed
	}
	if t.gen.Load() != p.baseGen {
		return ErrGenerationChanged
	}

	t.gen.Add(1) // odd = publication in progress
	p.publishPagesLocked()
	t.rootID.Store(p.rootID)
	t.nodeCount.Add(p.countDelta)
	p.retirePagesLocked()
	t.gen.Add(1) // even = quiescent

	cleanupErr := deallocateOwnedPages(p.abandonedNew)
	p.clearState()
	return cleanupErr
}

// Abort releases all unpublished pages owned by this mutation. Calling Abort
// after a successful Commit or calling Abort more than once is a no-op.
func (p *PreparedMutation) Abort() error {
	if p == nil {
		return nil
	}
	t := p.tree
	t.mu.Lock()
	defer t.mu.Unlock()

	if p.done {
		return nil
	}
	if !t.closed {
		return p.abortUnlocked()
	}
	p.clearState()
	return nil
}

func (p *PreparedMutation) publishPagesLocked() {
	t := p.tree
	for id, op := range p.newPages {
		t.pageOwners[op.page] = op.pool
		t.pageSegments[id] = op.segIdx
		t.pageReg.registerWithID(id, op.page)
	}
	for id, op := range p.dirtyPages {
		old := t.pageReg.get(id)
		t.pageOwners[op.page] = op.pool
		t.pageSegments[id] = op.segIdx
		t.pageReg.replace(id, op.page)
		if old != nil {
			t.retirePage(old)
		}
	}
}

func (p *PreparedMutation) retirePagesLocked() {
	t := p.tree
	for id := range p.retiredIDs {
		old := t.pageReg.get(id)
		t.pageReg.unregister(id)
		if old != nil {
			t.retirePage(old)
		}
		delete(t.pageSegments, id)
	}
}

func (p *PreparedMutation) abortUnlocked() error {
	var err error
	for _, op := range p.newPages {
		err = errors.Join(err, op.pool.Deallocate(pageSlotBytes(op.page)))
	}
	for _, op := range p.dirtyPages {
		err = errors.Join(err, op.pool.Deallocate(pageSlotBytes(op.page)))
	}
	err = errors.Join(err, deallocateOwnedPages(p.abandonedNew))
	p.clearState()
	return err
}

func (p *PreparedMutation) clearState() {
	p.newPages = nil
	p.dirtyPages = nil
	p.retiredIDs = nil
	p.abandonedNew = nil
	p.done = true
}

func deallocateOwnedPages(pages []ownedPage) error {
	var err error
	for _, op := range pages {
		err = errors.Join(err, op.pool.Deallocate(pageSlotBytes(op.page)))
	}
	return err
}

func (p *PreparedMutation) ensureRootPage() error {
	if p.resolvePage(p.rootID) != nil {
		return nil
	}
	_, id, err := p.allocNewPage(P_LEAF)
	if err != nil {
		return err
	}
	p.rootID = id
	return nil
}

func (p *PreparedMutation) applyPuts(ctx context.Context, puts []KVPair) error {
	defer func() { p.nextLeaf = nil }()
	for _, pair := range puts {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := validateKV(pair.Key, pair.Value); err != nil {
			return err
		}
		// Adjacent overwrites can stay on the private leaf. Invalidate the
		// hint before any operation that might insert, compact or split.
		if leaf := p.nextLeaf; leaf != nil {
			node := leaf.NodeAt(p.nextSlot)
			if len(pair.Value) == int(node.ValLen) && bytes.Equal(node.Key(), pair.Key) {
				copy(node.Value(), pair.Value)
				p.advanceOverwrite(leaf, p.nextSlot)
				continue
			}
			p.nextLeaf = nil
		}
		if err := p.applyPut(pair.Key, pair.Value); err != nil {
			return err
		}
	}
	return nil
}

func (p *PreparedMutation) applyDeletes(ctx context.Context, deletes [][]byte) error {
	for _, key := range deletes {
		if err := ctx.Err(); err != nil {
			return err
		}
		if len(key) > MaxKeyLen {
			return errKeyTooLarge
		}
		if len(key) == 0 {
			continue
		}
		if err := p.applyDelete(key); err != nil {
			return err
		}
	}
	return nil
}

func validateKV(key, value []byte) error {
	if len(key) > MaxKeyLen {
		return errKeyTooLarge
	}
	// Every entry (and every branch separator key) must fit within half a page
	// so any overflowing leaf or branch always admits a valid 2-way split.
	if 2+nodeSize(len(key), len(value)) > maxEntryPayload {
		return errValueTooLarge
	}
	return nil
}

func (p *PreparedMutation) resolvePage(id uint32) *BTreePage {
	if id == 0 {
		return nil
	}
	if _, retired := p.retiredIDs[id]; retired {
		return nil
	}
	if op, ok := p.newPages[id]; ok {
		return op.page
	}
	if op, ok := p.dirtyPages[id]; ok {
		return op.page
	}
	return p.tree.pageReg.get(id)
}

func (p *PreparedMutation) allocNewPage(flags uint16) (*BTreePage, uint32, error) {
	pool, segIdx, slot, err := p.tree.allocateSlot()
	if err != nil {
		return nil, 0, err
	}
	page := (*BTreePage)(unsafe.Pointer(&slot[UserDataOffset]))
	id := p.tree.pageReg.reserveID()
	page.initPage(flags, id, 0)
	p.newPages[id] = ownedPage{page: page, pool: pool, segIdx: uint8(segIdx)}
	return page, id, nil
}

func (p *PreparedMutation) ensureWritable(src *BTreePage) (*BTreePage, error) {
	id := src.Header.PageSlot
	if op, ok := p.newPages[id]; ok {
		return op.page, nil
	}
	if op, ok := p.dirtyPages[id]; ok {
		return op.page, nil
	}
	pool, segIdx, slot, err := p.tree.allocateSlot()
	if err != nil {
		return nil, err
	}
	dst := (*BTreePage)(unsafe.Pointer(&slot[UserDataOffset]))
	copyPageContents(dst, src)
	p.dirtyPages[id] = ownedPage{page: dst, pool: pool, segIdx: uint8(segIdx)}
	return dst, nil
}

func copyPageContents(dst, src *BTreePage) {
	srcData := src.pageData()
	dstData := dst.pageData()
	copy(dstData[:src.Header.Upper], srcData[:src.Header.Upper])
	copy(dstData[src.Header.Lower:], srcData[src.Header.Lower:])
	dst.Header.RightSibling = src.Header.RightSibling
	dst.Header.LeftSibling = src.Header.LeftSibling
	dst.Header.FirstChild = src.Header.FirstChild
	dst.Header.PageSlot = src.Header.PageSlot
	dst.Header.Generation = src.Header.Generation + 1
	dst.Header.HyalineSlot = src.Header.HyalineSlot
}

func (p *PreparedMutation) removePage(id uint32) {
	if op, ok := p.newPages[id]; ok {
		delete(p.newPages, id)
		p.abandonedNew = append(p.abandonedNew, op)
		return
	}
	if op, ok := p.dirtyPages[id]; ok {
		delete(p.dirtyPages, id)
		p.abandonedNew = append(p.abandonedNew, op)
		p.retiredIDs[id] = struct{}{}
		return
	}
	if _, retired := p.retiredIDs[id]; retired {
		return
	}
	p.retiredIDs[id] = struct{}{}
}

func (p *PreparedMutation) applyPut(key, value []byte) error {
	if len(key) == 0 {
		return nil
	}
	root := p.resolvePage(p.rootID)
	if root == nil {
		return errTreeCorrupt
	}
	newChildID, splitKey, inserted, err := p.upsertRecursive(root, key, value)
	if err != nil {
		return err
	}
	if newChildID != 0 {
		if err := p.newRoot(p.rootID, newChildID, splitKey); err != nil {
			return err
		}
	}
	if inserted {
		p.countDelta++
	}
	return nil
}

func (p *PreparedMutation) upsertRecursive(page *BTreePage, key, value []byte) (uint32, []byte, bool, error) {
	page = p.resolvePage(page.Header.PageSlot)
	if page == nil {
		return 0, nil, false, errTreeCorrupt
	}
	if page.IsLeaf() {
		return p.upsertLeaf(page, key, value)
	}
	return p.upsertBranch(page, key, value)
}

func (p *PreparedMutation) advanceOverwrite(leaf *BTreePage, idx int) {
	p.nextLeaf = nil
	if idx+1 < int(leaf.Header.Count) {
		p.nextLeaf, p.nextSlot = leaf, idx+1
	}
}

func (p *PreparedMutation) upsertLeaf(page *BTreePage, key, value []byte) (uint32, []byte, bool, error) {
	idx, found := leafSearchOrAppend(page, key)
	if found {
		dirty, err := p.ensureWritable(page)
		if err != nil {
			return 0, nil, false, err
		}
		node := dirty.NodeAt(idx)
		if len(value) == int(node.ValLen) {
			copy(node.Value(), value)
			p.advanceOverwrite(dirty, idx)
			return 0, nil, false, nil
		}
		rightID, sepKey, err := p.replaceLeafValue(dirty, idx, key, value)
		return rightID, sepKey, false, err
	}
	if page.SpaceNeeded(len(key), len(value)) <= page.FreeSpace() {
		dirty, err := p.ensureWritable(page)
		if err != nil {
			return 0, nil, false, err
		}
		insertCell(dirty, idx, key, value, 0)
		return 0, nil, true, nil
	}
	rightID, sepKey, err := p.splitLeaf(page, idx, key, value)
	return rightID, sepKey, err == nil, err
}

func leafSearchOrAppend(page *BTreePage, key []byte) (int, bool) {
	if page.Header.Count > 0 && bytes.Compare(key, page.MaxKey()) > 0 {
		return int(page.Header.Count), false
	}
	return page.findKey(key)
}

func (p *PreparedMutation) replaceLeafValue(dirty *BTreePage, idx int, key, value []byte) (uint32, []byte, error) {
	all := collectLeafWithReplacement(dirty, idx, key, value)
	return p.compactOrSplitLeaf(dirty, all)
}

func collectLeafWithReplacement(page *BTreePage, idx int, key, value []byte) []kvPair {
	n := int(page.Header.Count)
	all := make([]kvPair, n)
	for i := 0; i < n; i++ {
		if i == idx {
			all[i] = kvPair{key: cloneBytes(key), value: cloneBytes(value)}
			continue
		}
		node := page.NodeAt(i)
		all[i] = kvPair{key: cloneBytes(node.Key()), value: cloneBytes(node.Value())}
	}
	return all
}

func leafPairsSpace(pairs []kvPair) int {
	total := 0
	for _, kv := range pairs {
		total += 2 + nodeSize(len(kv.key), len(kv.value))
	}
	return total
}

func branchEntriesSpace(entries []branchEntry) int {
	total := 0
	for i := 1; i < len(entries); i++ {
		total += 2 + nodeSize(len(entries[i].key), 0)
	}
	return total
}

func chooseLeafSplitPoint(pairs []kvPair) (int, bool) {
	n := len(pairs)
	if n < 2 {
		return 0, false
	}
	total := leafPairsSpace(pairs)
	bestIdx := -1
	bestDiff := total + 1
	leftBytes := 0
	for i := 1; i < n; i++ {
		leftBytes += 2 + nodeSize(len(pairs[i-1].key), len(pairs[i-1].value))
		rightBytes := total - leftBytes
		if leftBytes > maxPagePayload || rightBytes > maxPagePayload {
			continue
		}
		diff := absInt(leftBytes - rightBytes)
		if diff < bestDiff {
			bestDiff = diff
			bestIdx = i
		}
	}
	return bestIdx, bestIdx > 0
}

func chooseBranchSplitPoint(entries []branchEntry) (int, bool) {
	n := len(entries)
	if n < 3 {
		return 0, false
	}
	total := branchEntriesSpace(entries)
	bestIdx := -1
	bestDiff := total + 1
	leftBytes := 0
	for i := 1; i < n; i++ {
		sepBytes := 2 + nodeSize(len(entries[i].key), 0)
		rightBytes := total - leftBytes - sepBytes
		if leftBytes <= maxPagePayload && rightBytes <= maxPagePayload {
			diff := absInt(leftBytes - rightBytes)
			if diff < bestDiff {
				bestDiff = diff
				bestIdx = i
			}
		}
		leftBytes += sepBytes
	}
	return bestIdx, bestIdx > 0
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func (p *PreparedMutation) splitLeaf(page *BTreePage, insertIdx int, key, value []byte) (uint32, []byte, error) {
	left, err := p.ensureWritable(page)
	if err != nil {
		return 0, nil, err
	}
	if p.leaf == nil {
		p.leaf = new(leafScratch)
	}
	all := p.leaf.collect(left, insertIdx, key, value)
	id, sep, err := p.compactOrSplitLeaf(left, all)
	clear(all)
	return id, sep, err
}

func (p *PreparedMutation) compactOrSplitLeaf(left *BTreePage, all []kvPair) (uint32, []byte, error) {
	if leafPairsSpace(all) <= maxPagePayload {
		leftSibling := left.Header.LeftSibling
		rightSibling := left.Header.RightSibling
		left.resetPage(P_LEAF)
		left.Header.LeftSibling = leftSibling
		left.Header.RightSibling = rightSibling
		for i, kv := range all {
			insertCell(left, i, kv.key, kv.value, 0)
		}
		return 0, nil, nil
	}
	return p.splitLeafPairs(left, all)
}

func (p *PreparedMutation) splitLeafPairs(left *BTreePage, all []kvPair) (uint32, []byte, error) {
	splitPoint, ok := chooseLeafSplitPoint(all)
	if !ok {
		return 0, nil, errValueTooLarge
	}
	rightPage, rightID, err := p.allocNewPage(P_LEAF)
	if err != nil {
		return 0, nil, err
	}
	leftSibling := left.Header.LeftSibling
	rightSibling := left.Header.RightSibling

	left.resetPage(P_LEAF)
	left.Header.LeftSibling = leftSibling
	for i := 0; i < splitPoint; i++ {
		insertCell(left, i, all[i].key, all[i].value, 0)
	}
	for i := splitPoint; i < len(all); i++ {
		insertCell(rightPage, i-splitPoint, all[i].key, all[i].value, 0)
	}

	if err := p.linkSplitPages(left, rightPage, rightID, rightSibling); err != nil {
		return 0, nil, err
	}
	return rightID, cloneBytes(rightPage.HighKey()), nil
}

func (p *PreparedMutation) upsertBranch(page *BTreePage, key, value []byte) (uint32, []byte, bool, error) {
	idx, childID := page.findChild(key)
	child := p.resolvePage(childID)
	if child == nil {
		return 0, nil, false, errTreeCorrupt
	}
	newChildID, splitKey, inserted, err := p.upsertRecursive(child, key, value)
	if err != nil || newChildID == 0 {
		return 0, nil, inserted, err
	}
	branchDirty, err := p.ensureWritable(page)
	if err != nil {
		return 0, nil, false, err
	}
	if branchDirty.SpaceNeeded(len(splitKey), 0) <= branchDirty.FreeSpace() {
		insertCell(branchDirty, idx, splitKey, nil, newChildID)
		return 0, nil, inserted, nil
	}
	rightID, promotedKey, err := p.splitBranch(branchDirty, idx, splitKey, newChildID)
	return rightID, promotedKey, inserted, err
}

func (p *PreparedMutation) splitBranch(left *BTreePage, insertIdx int, sepKey []byte, newChildID uint32) (uint32, []byte, error) {
	all := collectBranchEntries(left, insertIdx, sepKey, newChildID)
	if branchEntriesSpace(all) <= maxPagePayload {
		rewriteBranchPage(left, all)
		return 0, nil, nil
	}
	splitPoint, ok := chooseBranchSplitPoint(all)
	if !ok {
		return 0, nil, errValueTooLarge
	}
	rightPage, rightID, err := p.allocNewPage(P_BRANCH)
	if err != nil {
		return 0, nil, err
	}
	leftSibling := left.Header.LeftSibling
	rightSibling := left.Header.RightSibling
	promotedKey := cloneBytes(all[splitPoint].key)

	left.resetPage(P_BRANCH)
	left.Header.LeftSibling = leftSibling
	left.Header.FirstChild = all[0].childID
	for i := 0; i < splitPoint-1; i++ {
		insertCell(left, i, all[i+1].key, nil, all[i+1].childID)
	}

	rightPage.Header.FirstChild = all[splitPoint].childID
	rightCount := len(all) - splitPoint - 1
	for i := 0; i < rightCount; i++ {
		insertCell(rightPage, i, all[splitPoint+1+i].key, nil, all[splitPoint+1+i].childID)
	}

	if err := p.linkSplitPages(left, rightPage, rightID, rightSibling); err != nil {
		return 0, nil, err
	}
	return rightID, promotedKey, nil
}

func rewriteBranchPage(branch *BTreePage, all []branchEntry) {
	leftSibling := branch.Header.LeftSibling
	rightSibling := branch.Header.RightSibling
	branch.resetPage(P_BRANCH)
	branch.Header.LeftSibling = leftSibling
	branch.Header.RightSibling = rightSibling
	branch.Header.FirstChild = all[0].childID
	for i := 1; i < len(all); i++ {
		insertCell(branch, i-1, all[i].key, nil, all[i].childID)
	}
}

func (p *PreparedMutation) linkSplitPages(left, rightPage *BTreePage, rightID, rightSibling uint32) error {
	rightPage.Header.RightSibling = rightSibling
	left.Header.RightSibling = rightID
	rightPage.Header.LeftSibling = left.Header.PageSlot
	if rightSibling == 0 {
		return nil
	}
	neighbor := p.resolvePage(rightSibling)
	if neighbor == nil {
		return nil
	}
	neighborDirty, err := p.ensureWritable(neighbor)
	if err != nil {
		return err
	}
	neighborDirty.Header.LeftSibling = rightID
	return nil
}

func (p *PreparedMutation) newRoot(leftID, rightID uint32, sepKey []byte) error {
	root, id, err := p.allocNewPage(P_BRANCH)
	if err != nil {
		return err
	}
	root.Header.FirstChild = leftID
	insertCell(root, 0, sepKey, nil, rightID)
	p.rootID = id
	return nil
}

func (p *PreparedMutation) applyDelete(key []byte) error {
	root := p.resolvePage(p.rootID)
	if root == nil {
		return errTreeCorrupt
	}
	removed, _, err := p.deleteRecursive(root, key)
	if err != nil {
		return err
	}
	if removed {
		p.countDelta--
	}
	return nil
}

func (p *PreparedMutation) deleteRecursive(page *BTreePage, key []byte) (bool, bool, error) {
	page = p.resolvePage(page.Header.PageSlot)
	if page == nil {
		return false, false, errTreeCorrupt
	}
	if page.IsLeaf() {
		return p.deleteLeaf(page, key)
	}
	return p.deleteBranch(page, key)
}

func (p *PreparedMutation) deleteLeaf(page *BTreePage, key []byte) (bool, bool, error) {
	idx, found := page.findKey(key)
	if !found {
		return false, false, nil
	}
	dirty, err := p.ensureWritable(page)
	if err != nil {
		return false, false, err
	}
	deleteCell(dirty, idx)
	if dirty.Header.Count > 0 {
		return true, false, nil
	}
	if dirty.Header.PageSlot == p.rootID {
		dirty.resetPage(P_LEAF)
		return true, false, nil
	}
	if err := p.unlinkSiblings(dirty); err != nil {
		return false, false, err
	}
	p.removePage(dirty.Header.PageSlot)
	return true, true, nil
}

func (p *PreparedMutation) deleteBranch(page *BTreePage, key []byte) (bool, bool, error) {
	idx, childID := page.findChild(key)
	child := p.resolvePage(childID)
	if child == nil {
		return false, false, errTreeCorrupt
	}
	removed, childEmpty, err := p.deleteRecursive(child, key)
	if err != nil || !removed || !childEmpty {
		return removed, false, err
	}
	return p.pruneBranchChild(page, idx)
}

func (p *PreparedMutation) pruneBranchChild(page *BTreePage, childIdx int) (bool, bool, error) {
	isRoot := page.Header.PageSlot == p.rootID
	count := int(page.Header.Count)
	if count == 0 {
		return p.emptyBranchPage(page, isRoot)
	}
	if count == 1 && isRoot {
		surviving := page.Header.FirstChild
		if childIdx == 0 {
			surviving = page.NodeAt(0).Child
		}
		p.removePage(page.Header.PageSlot)
		return p.collapseRoot(surviving)
	}
	branch, err := p.ensureWritable(page)
	if err != nil {
		return false, false, err
	}
	if childIdx == 0 {
		branch.Header.FirstChild = branch.NodeAt(0).Child
		deleteCell(branch, 0)
		return true, false, nil
	}
	deleteCell(branch, childIdx-1)
	return true, false, nil
}

func (p *PreparedMutation) collapseRoot(surviving uint32) (bool, bool, error) {
	for {
		page := p.resolvePage(surviving)
		if page == nil || page.IsLeaf() || page.Header.Count > 0 {
			p.rootID = surviving
			return true, false, nil
		}
		if err := p.unlinkSiblings(page); err != nil {
			return false, false, err
		}
		next := page.Header.FirstChild
		p.removePage(surviving)
		surviving = next
	}
}

func (p *PreparedMutation) emptyBranchPage(page *BTreePage, isRoot bool) (bool, bool, error) {
	if err := p.unlinkSiblings(page); err != nil {
		return false, false, err
	}
	p.removePage(page.Header.PageSlot)
	if isRoot {
		_, id, err := p.allocNewPage(P_LEAF)
		if err != nil {
			return false, false, err
		}
		p.rootID = id
		return true, false, nil
	}
	return true, true, nil
}

func (p *PreparedMutation) unlinkSiblings(page *BTreePage) error {
	leftID := page.Header.LeftSibling
	rightID := page.Header.RightSibling
	if leftID != 0 {
		if leftPage := p.resolvePage(leftID); leftPage != nil {
			leftDirty, err := p.ensureWritable(leftPage)
			if err != nil {
				return err
			}
			leftDirty.Header.RightSibling = rightID
		}
	}
	if rightID != 0 {
		if rightPage := p.resolvePage(rightID); rightPage != nil {
			rightDirty, err := p.ensureWritable(rightPage)
			if err != nil {
				return err
			}
			rightDirty.Header.LeftSibling = leftID
		}
	}
	return nil
}
