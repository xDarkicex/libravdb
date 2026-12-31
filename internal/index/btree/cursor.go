package btree

import "bytes"

// Cursor provides ordered iteration over B-tree keys.
// Intra-page advance is O(1). Page-boundary crossing re-descents from root.
//
// Read safety: the cursor validates page pointers against the registry on every
// access. If commit() replaced a page via COW, the stale pointer is detected
// and the cursor re-descents from root using lastKey as pivot.
type Cursor struct {
	tree    *BTree
	stack   []cursorLevel
	valid   bool
	lastKey []byte
}

type cursorLevel struct {
	pageID uint32
	page   *BTreePage
	index  int
}

// Seek positions the cursor at the first key >= target.
func (t *BTree) Seek(target []byte) *Cursor {
	c := &Cursor{tree: t, stack: make([]cursorLevel, 0, 8)}
	guard, err := t.enterRead()
	if err != nil {
		return c
	}
	c.descend(target)
	if err := guard.leave(); err != nil {
		c.valid = false
	}
	return c
}

// SeekFirst positions the cursor at the smallest key.
func (t *BTree) SeekFirst() *Cursor {
	return t.Seek(nil)
}

func (c *Cursor) descend(target []byte) {
	for {
		gen := c.tree.waitStableGen()
		c.descendOnce(target)
		if c.tree.gen.Load() == gen {
			return
		}
	}
}

func isEmptyRoot(page *BTreePage) bool {
	return page == nil || (page.IsLeaf() && page.Header.Count == 0)
}

func (c *Cursor) descendOnce(target []byte) {
	c.stack = c.stack[:0]
	c.valid = false

	rootID := c.tree.rootID.Load()
	page := c.tree.pageReg.get(rootID)
	if isEmptyRoot(page) {
		return
	}

	pageID := rootID
	for page.IsBranch() {
		idx, childID := cursorBranchChild(page, target)
		c.stack = append(c.stack, cursorLevel{pageID: pageID, page: page, index: idx})
		page = c.tree.pageReg.get(childID)
		pageID = childID
		if page == nil {
			return
		}
	}

	idx := cursorLeafIndex(page, target)
	page, pageID, idx = c.advanceRightSiblings(page, pageID, target, idx)
	if page == nil {
		return
	}

	c.stack = append(c.stack, cursorLevel{pageID: pageID, page: page, index: idx})
	c.valid = idx < int(page.Header.Count)
	if c.valid {
		c.lastKey = cloneBytes(page.NodeAt(idx).Key())
	}
}

func cursorBranchChild(page *BTreePage, target []byte) (int, uint32) {
	if target != nil {
		return page.findChild(target)
	}
	return 0, page.Header.FirstChild
}

func cursorLeafIndex(page *BTreePage, target []byte) int {
	if target == nil {
		return 0
	}
	idx, _ := page.findKey(target)
	return idx
}

func (c *Cursor) advanceRightSiblings(page *BTreePage, pageID uint32, target []byte, idx int) (*BTreePage, uint32, int) {
	for idx >= int(page.Header.Count) && page.Header.RightSibling != 0 {
		nextID := page.Header.RightSibling
		page = c.tree.pageReg.get(nextID)
		pageID = nextID
		if page == nil {
			c.valid = false
			return nil, 0, 0
		}
		idx = cursorLeafIndex(page, target)
	}
	return page, pageID, idx
}

// Valid returns true if the cursor points to a valid key.
func (c *Cursor) Valid() bool { return c.valid }

// Key returns the owned pivot selected by the last movement. A concurrent
// deletion must not silently move a reverse cursor to its successor.
func (c *Cursor) Key() []byte {
	if !c.valid {
		return nil
	}
	return cloneBytes(c.lastKey)
}

// Value returns the current value. Validates page pointer safety first.
func (c *Cursor) Value() []byte {
	if !c.valid {
		return nil
	}
	guard, err := c.tree.enterRead()
	if err != nil {
		c.valid = false
		return nil
	}
	if !c.checkPage() {
		// Resolve the value without changing the pivot if it disappeared.
		fresh := Cursor{tree: c.tree}
		fresh.descend(c.lastKey)
		if !fresh.valid || !bytes.Equal(fresh.lastKey, c.lastKey) {
			_ = guard.leave()
			return nil
		}
		c.stack = fresh.stack
	}
	if c.stack[len(c.stack)-1].index >= int(c.stack[len(c.stack)-1].page.Header.Count) {
		_ = guard.leave()
		return nil
	}
	top := &c.stack[len(c.stack)-1]
	value := cloneBytes(top.page.NodeAt(top.index).Value())
	if err := guard.leave(); err != nil {
		c.valid = false
		return nil
	}
	return value
}

// Next advances to the next key in order.
func (c *Cursor) Next() (ok bool) {
	if !c.valid {
		return false
	}
	guard, err := c.tree.enterRead()
	if err != nil {
		c.valid = false
		return false
	}
	defer func() {
		if err := guard.leave(); err != nil {
			c.valid = false
			ok = false
		}
	}()

	// Validate leaf hasn't been replaced by COW commit
	if !c.checkPage() {
		c.descend(append(c.lastKey, 0))
		return c.valid
	}
	top := &c.stack[len(c.stack)-1]

	top.index++
	if top.index < int(top.page.Header.Count) {
		c.lastKey = append(c.lastKey[:0], top.page.NodeAt(top.index).Key()...)
		return true
	}

	// Past end of page — try right sibling (B-link) before giving up
	return c.stepNextLeaf(top)
}

func (c *Cursor) stepNextLeaf(top *cursorLevel) bool {
	if nextID := top.page.Header.RightSibling; nextID != 0 {
		if sib := c.tree.pageReg.get(nextID); sib != nil && sib.Header.Count > 0 {
			firstKey := sib.NodeAt(0).Key()
			if c.lastKey == nil || bytes.Compare(firstKey, c.lastKey) > 0 {
				top.page = sib
				top.pageID = nextID
				top.index = 0
				c.lastKey = cloneBytes(firstKey)
				return true
			}
		}
	}
	// Re-descent from root for next key
	nextKey := make([]byte, len(c.lastKey)+1)
	copy(nextKey, c.lastKey)
	c.descend(nextKey)
	return c.valid
}

// Page slots can be reused between read guards. Verify the key as well
// as the address before trusting the saved index.
func (c *Cursor) checkPage() bool {
	if len(c.stack) == 0 {
		return false
	}
	top := &c.stack[len(c.stack)-1]
	current := c.tree.pageReg.get(top.pageID)
	return current != nil && current == top.page && current.IsLeaf() && top.index < int(current.Header.Count) && bytes.Equal(current.NodeAt(top.index).Key(), c.lastKey)
}

// SeekLast positions the cursor at the largest key.
func (t *BTree) SeekLast() *Cursor {
	c := &Cursor{tree: t, stack: make([]cursorLevel, 0, 8)}
	guard, err := t.enterRead()
	if err != nil {
		return c
	}
	c.descendLast()
	if err := guard.leave(); err != nil {
		c.valid = false
	}
	return c
}

func (c *Cursor) descendLast() {
	for {
		gen := c.tree.waitStableGen()
		c.descendLastOnce()
		if c.tree.gen.Load() == gen {
			return
		}
	}
}

func (c *Cursor) descendLastOnce() {
	c.stack = c.stack[:0]
	c.valid = false

	rootID := c.tree.rootID.Load()
	page := c.tree.pageReg.get(rootID)
	if isEmptyRoot(page) {
		return
	}

	pageID := rootID
	for page.IsBranch() {
		idx := int(page.Header.Count)
		childID := page.Header.FirstChild
		if idx > 0 {
			childID = page.NodeAt(idx - 1).Child
		}
		c.stack = append(c.stack, cursorLevel{pageID: pageID, page: page, index: idx})
		page = c.tree.pageReg.get(childID)
		pageID = childID
		if page == nil {
			return
		}
	}

	lastIdx := int(page.Header.Count) - 1
	if lastIdx < 0 {
		return
	}
	c.stack = append(c.stack, cursorLevel{pageID: pageID, page: page, index: lastIdx})
	c.valid = true
	c.lastKey = cloneBytes(page.NodeAt(lastIdx).Key())
}

// Prev moves to the previous key in order.
func (c *Cursor) Prev() (ok bool) {
	if !c.valid {
		return false
	}
	guard, err := c.tree.enterRead()
	if err != nil {
		c.valid = false
		return false
	}
	defer func() {
		if err := guard.leave(); err != nil {
			c.valid = false
			ok = false
		}
	}()

	if !c.checkPage() {
		c.descendPrev(c.lastKey)
		return c.valid
	}
	top := &c.stack[len(c.stack)-1]

	top.index--
	if top.index >= 0 {
		c.lastKey = append(c.lastKey[:0], top.page.NodeAt(top.index).Key()...)
		return true
	}
	return c.stepPrevLeaf(top)
}

func (c *Cursor) stepPrevLeaf(top *cursorLevel) bool {
	if prevID := top.page.Header.LeftSibling; prevID != 0 {
		if sib := c.tree.pageReg.get(prevID); sib != nil && sib.Header.Count > 0 {
			lastIdx := int(sib.Header.Count) - 1
			lastKey := sib.NodeAt(lastIdx).Key()
			if c.lastKey == nil || bytes.Compare(lastKey, c.lastKey) < 0 {
				top.page = sib
				top.pageID = prevID
				top.index = lastIdx
				c.lastKey = cloneBytes(lastKey)
				return true
			}
		}
	}
	if c.lastKey != nil {
		c.descendPrev(c.lastKey)
		return c.valid
	}
	c.valid = false
	return false
}

// descendPrev descends to the leaf containing the largest key < target.
func (c *Cursor) descendPrev(target []byte) {
	for {
		gen := c.tree.waitStableGen()
		c.descendPrevOnce(target)
		if c.tree.gen.Load() == gen {
			return
		}
	}
}

func (c *Cursor) descendPrevOnce(target []byte) {
	c.stack = c.stack[:0]
	c.valid = false

	if target == nil {
		return
	}

	rootID := c.tree.rootID.Load()
	page := c.tree.pageReg.get(rootID)
	if isEmptyRoot(page) {
		return
	}
	if c.atOrBeforeFirstKey(page, target) {
		return
	}

	page, pageID := c.descendBranchForTarget(page, rootID, target)
	if page == nil {
		return
	}
	idx, _ := page.findKey(target)
	page, pageID, idx = c.rewindLeftSiblings(page, pageID, idx-1)
	if page == nil {
		return
	}

	c.stack = append(c.stack, cursorLevel{pageID: pageID, page: page, index: idx})
	c.valid = idx >= 0 && idx < int(page.Header.Count)
	if c.valid {
		c.lastKey = cloneBytes(page.NodeAt(idx).Key())
	}
}

func (c *Cursor) descendBranchForTarget(page *BTreePage, pageID uint32, target []byte) (*BTreePage, uint32) {
	for page.IsBranch() {
		idx, childID := page.findChild(target)
		c.stack = append(c.stack, cursorLevel{pageID: pageID, page: page, index: idx})
		page = c.tree.pageReg.get(childID)
		pageID = childID
		if page == nil {
			return nil, 0
		}
	}
	return page, pageID
}

func (c *Cursor) rewindLeftSiblings(page *BTreePage, pageID uint32, idx int) (*BTreePage, uint32, int) {
	for idx < 0 && page.Header.LeftSibling != 0 {
		previousID := page.Header.LeftSibling
		page = c.tree.pageReg.get(previousID)
		pageID = previousID
		if page == nil {
			return nil, 0, -1
		}
		idx = int(page.Header.Count) - 1
	}
	return page, pageID, idx
}

func (c *Cursor) atOrBeforeFirstKey(root *BTreePage, target []byte) bool {
	leaf := root
	for leaf != nil && leaf.IsBranch() {
		leaf = c.tree.pageReg.get(leaf.Header.FirstChild)
	}
	if leaf == nil || leaf.Header.Count == 0 {
		return false
	}
	return bytes.Compare(target, leaf.NodeAt(0).Key()) <= 0
}

// Close releases the cursor.
func (c *Cursor) Close() {
	c.stack = nil
	c.valid = false
	c.lastKey = nil
}
