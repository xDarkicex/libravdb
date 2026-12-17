package singlefile

import (
	"log"

	"github.com/xDarkicex/memory"
)

// historySpan covers complete append-only versions for one ID. The
// snapshot still contains ordinary, self-contained v9 history bytes.
type historySpan struct {
	data  []byte
	count int
}

type historyImage struct {
	arena            *memory.Arena
	identity         *byte
	generation, bulk uint64
	spans            map[string]map[string]historySpan
}

func (h *historyImage) release() {
	if h.arena != nil {
		if err := h.arena.Free(); err != nil {
			log.Printf("singlefile: free history image: %v", err)
		}
	}
	*h = historyImage{}
}

func (h *historyImage) prepare(s *persistedState, p checkpointPoint) {
	// Retention, peer refresh, schema writes and loads must invalidate reuse.
	// Only a contiguous sequence of owned bulk commits can append to history.
	valid := h.identity != nil && h.identity == s.checkpointIdentity && p.generation >= h.generation &&
		p.generation-h.generation == p.bulk-h.bulk
	for name, c := range s.Collections {
		if len(c.HistoricalVersions) == 0 {
			continue
		}
		c.encodedHistory = make(map[string]historySpan, len(c.HistoricalVersions))
		if valid {
			for id, span := range h.spans[name] {
				if span.count <= len(c.HistoricalVersions[id]) {
					c.encodedHistory[id] = span
				}
			}
		}
	}
}

func (h *historyImage) retain(s *persistedState, p checkpointPoint, a *memory.Arena) {
	h.arena = a
	h.identity = s.checkpointIdentity
	h.generation, h.bulk = p.generation, p.bulk
	h.spans = make(map[string]map[string]historySpan)
	for name, c := range s.Collections {
		if c.encodedHistory != nil {
			h.spans[name] = c.encodedHistory
		}
	}
}
