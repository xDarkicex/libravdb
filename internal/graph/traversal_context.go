package graph

import (
	"errors"
	"sync"
)

// Traversal scratch has two independently leasable components so existing
// callers can reuse either one. The graph owns idle contexts and their primary
// slots. Spill slots return to their originating segment on every Put.
type traversalContexts struct {
	mu      sync.Mutex
	bits    *Bitset
	queues  *FrontierBuf
	active  int
	closing bool
}

// closeScratch runs under the exclusive lifecycle lock. Never wait for
// a callback to return its own lease. The last Put completes teardown.
func (g *graphStore) closeScratch() error {
	c := &g.contexts
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closing {
		return nil
	}
	c.closing = true
	c.bits = nil
	c.queues = nil
	if c.active == 0 {
		return g.freeScratch()
	}
	return nil
}
func (g *graphStore) freeScratch() error {
	var err error
	if g.bitsetPool != nil {
		err = g.bitsetPool.free()
	}
	if g.frontierPool != nil {
		err = errors.Join(err, g.frontierPool.free())
	}
	return err
}

func (g *graphStore) GetBitset() (*Bitset, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	c := &g.contexts
	c.mu.Lock()
	if c.closing || g.bitsetPool == nil {
		c.mu.Unlock()
		return nil, ErrGraphClosed
	}
	if b := c.bits; b != nil {
		c.bits = b.next
		b.next = nil
		b.leased = true
		c.active++
		c.mu.Unlock()
		return b, nil
	}
	c.mu.Unlock()
	seg, slot, grew, err := g.bitsetPool.allocate()
	if err != nil {
		return nil, err
	}
	if grew {
		g.metrics.bitsetPoolGrows.Add(1)
	}
	b := newBitset(slot, seg)
	b.owner = g
	b.leased = true
	c.mu.Lock()
	c.active++
	c.mu.Unlock()
	return b, nil
}
func (g *graphStore) PutBitset(b *Bitset) {
	if g == nil || b == nil || b.owner != g {
		return
	}
	b.Clear()
	c := &g.contexts
	c.mu.Lock()
	defer c.mu.Unlock()
	if !b.leased {
		return
	}
	b.leased = false
	c.active--
	if !c.closing {
		b.next = c.bits
		c.bits = b
	} else if c.active == 0 {
		_ = g.freeScratch()
	}
}

func (g *graphStore) GetFrontierBuf() (*FrontierBuf, error) {
	if g == nil {
		return nil, ErrGraphClosed
	}
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	c := &g.contexts
	c.mu.Lock()
	if c.closing || g.frontierPool == nil {
		c.mu.Unlock()
		return nil, ErrGraphClosed
	}
	if f := c.queues; f != nil {
		c.queues = f.next
		f.next = nil
		f.leased = true
		c.active++
		c.mu.Unlock()
		return f, nil
	}
	c.mu.Unlock()
	seg, slot, grew, err := g.frontierPool.allocate()
	if err != nil {
		return nil, err
	}
	if grew {
		g.metrics.frontierPoolGrows.Add(1)
	}
	f := newFrontierBuf(slot, seg)
	f.owner = g
	f.leased = true
	c.mu.Lock()
	c.active++
	c.mu.Unlock()
	return f, nil
}
func (g *graphStore) PutFrontierBuf(f *FrontierBuf) {
	if g == nil || f == nil || f.owner != g {
		return
	}
	f.releasePages()
	c := &g.contexts
	c.mu.Lock()
	defer c.mu.Unlock()
	if !f.leased {
		return
	}
	f.leased = false
	c.active--
	if !c.closing {
		f.next = c.queues
		c.queues = f
	} else if c.active == 0 {
		_ = g.freeScratch()
	}
}
