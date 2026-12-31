package graph

import (
	"encoding/binary"
	"fmt"
	"unsafe"

	"github.com/xDarkicex/memory"
)

// EdgeView is a materialized edge plus its immutable property envelope. The
// ordinary Edge API remains allocation-light and preserves compatibility;
// traversal paths that need arbitrary properties use EdgeView.
type EdgeView struct {
	Edge       Edge
	Properties []byte
}

func makePropertyRef(root, offset uint32) uint64 {
	return uint64(root)<<32 | uint64(offset)
}

func propertyRefRoot(ref uint64) uint32   { return uint32(ref >> 32) }
func propertyRefOffset(ref uint64) uint32 { return uint32(ref) }

func (g *graphStore) newPropertyPage(pool *memory.ShardedFreeList, shard int) (*EdgePropertyPage, uint32, error) {
	actualPool, slotBytes, err := g.allocatePageSlot(pool, shard)
	if err != nil {
		return nil, 0, err
	}
	page := (*EdgePropertyPage)(unsafe.Pointer(&slotBytes[64]))
	*page = EdgePropertyPage{}
	g.rememberPropertyOwner(page, actualPool)
	id := g.propertyReg.Register(page)
	return page, id, nil
}

func propertyPageSlot(page *EdgePropertyPage) []byte {
	return unsafe.Slice((*byte)(unsafe.Add(unsafe.Pointer(page), -64)), 4096)
}

// References start at the page containing the length prefix, with a local
// offset. Both the prefix and payload may straddle property pages. The head
// owns the full chain for retirement, independent of individual references.
func (g *graphStore) appendPropertyBytes(head *EdgeTablePage, properties []byte, pool *memory.ShardedFreeList, shard int) (uint64, error) {
	if len(properties) == 0 {
		return 0, nil
	}
	if uint64(len(properties)) > uint64(^uint32(0))-4 {
		return 0, fmt.Errorf("edge properties exceed uint32 storage limit")
	}

	last := g.propertyReg.Get(head.PropertyTail)
	if head.PropertyTail != 0 && last == nil {
		return 0, fmt.Errorf("missing edge property tail page %d", head.PropertyTail)
	}
	if last != nil && len(properties)+4 <= EdgePropertyPageDataSize-int(last.Used) {
		ref := makePropertyRef(head.PropertyTail, last.Used)
		dst := last.Data[last.Used:]
		binary.LittleEndian.PutUint32(dst, uint32(len(properties)))
		copy(dst[4:], properties)
		last.Used += uint32(4 + len(properties))
		return ref, nil
	}
	return g.appendSpanningProperty(head, last, properties, pool, shard)
}

func (g *graphStore) appendSpanningProperty(head *EdgeTablePage, last *EdgePropertyPage, properties []byte, pool *memory.ShardedFreeList, shard int) (uint64, error) {
	var prefix [4]byte
	binary.LittleEndian.PutUint32(prefix[:], uint32(len(properties)))
	var ref uint64
	for _, part := range [2][]byte{prefix[:], properties} {
		for len(part) > 0 {
			if last == nil || int(last.Used) == EdgePropertyPageDataSize {
				next, id, err := g.newPropertyPage(pool, shard)
				if err != nil {
					return 0, err
				}
				if last == nil {
					head.Header.PropertyRoot = id
				} else {
					last.Next = id
				}
				head.PropertyTail = id
				last = next
			}
			if ref == 0 {
				ref = makePropertyRef(head.PropertyTail, last.Used)
			}
			n := copy(last.Data[last.Used:], part)
			last.Used += uint32(n)
			part = part[n:]
		}
	}
	return ref, nil
}

func (g *graphStore) readPropertyStream(root, offset uint32, length int) ([]byte, error) {
	if root == 0 {
		return nil, nil
	}
	page := g.propertyReg.Get(root)
	if page == nil {
		return nil, fmt.Errorf("missing edge property root page %d", root)
	}
	skip := uint64(offset)
	for page != nil && skip >= uint64(page.Used) {
		skip -= uint64(page.Used)
		if page.Next == 0 {
			page = nil
			break
		}
		page = g.propertyReg.Get(page.Next)
	}
	if page == nil {
		return nil, fmt.Errorf("edge property offset %d is outside property chain", offset)
	}
	out := make([]byte, 0, length)
	for len(out) < length && page != nil {
		available := int(page.Used) - int(skip)
		if available > 0 {
			n := length - len(out)
			if n > available {
				n = available
			}
			out = append(out, page.Data[int(skip):int(skip)+n]...)
		}
		skip = 0
		if len(out) < length {
			if page.Next == 0 {
				return nil, fmt.Errorf("short edge property payload")
			}
			page = g.propertyReg.Get(page.Next)
		}
	}
	return out, nil
}

func (g *graphStore) propertyBytes(ref uint64) ([]byte, error) {
	if ref == 0 {
		return nil, nil
	}
	root, offset := propertyRefRoot(ref), propertyRefOffset(ref)
	header, err := g.readPropertyStream(root, offset, 4)
	if err != nil {
		return nil, err
	}
	length := binary.LittleEndian.Uint32(header)
	return g.readPropertyStream(root, offset+4, int(length))
}

func (g *graphStore) retirePropertyChain(root uint32) error {
	for root != 0 {
		page := g.propertyReg.Get(root)
		if page == nil {
			return fmt.Errorf("missing edge property page %d", root)
		}
		next := page.Next
		g.propertyReg.Unregister(root)
		owner := g.forgetPropertyOwner(page)
		if owner == nil {
			return fmt.Errorf("missing owner for edge property page %d", root)
		}
		if err := owner.Retire(propertyPageSlot(page)); err != nil {
			return fmt.Errorf("retire edge property page %d: %w", root, err)
		}
		root = next
	}
	return nil
}
