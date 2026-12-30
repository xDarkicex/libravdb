package singlefile

import (
	"sync"
	"sync/atomic"
)

// Peers share only a notification counter. File IDs survive compaction and
// path aliases. A copied file with the same ID can cause an extra stat but
// never shares data or a replay position. The file lock still orders commits.
type peerGroup struct {
	generation atomic.Uint64
	refs       int
}

var localPeers = struct {
	sync.Mutex
	groups map[uint64]*peerGroup
}{groups: make(map[uint64]*peerGroup)}

// Join before releasing the open lock so no commit can escape notification.
func (e *Engine) joinPeers() {
	localPeers.Lock()
	defer localPeers.Unlock()
	g := localPeers.groups[e.fileID]
	if g == nil {
		g = &peerGroup{}
		localPeers.groups[e.fileID] = g
	}
	g.refs++
	e.peers = g
	e.seenGeneration.Store(g.generation.Load())
}

func (e *Engine) leavePeers() {
	if e.peers == nil {
		return
	}
	localPeers.Lock()
	defer localPeers.Unlock()
	e.peers.refs--
	if e.peers.refs == 0 {
		delete(localPeers.groups, e.fileID)
	}
}

// RefreshLocalCommits avoids filesystem calls and locking on unchanged
// reads. Capture the generation before replay so a racing commit remains
// visible to the next reader. Never acknowledge a failed refresh.
func (e *Engine) RefreshLocalCommits() error {
	if e.peers == nil {
		return nil
	}
	generation := e.peers.generation.Load()
	if generation == e.seenGeneration.Load() {
		return nil
	}
	if err := e.refreshIfBehind(); err != nil {
		return err
	}
	e.seenGeneration.Store(generation)
	return nil
}
