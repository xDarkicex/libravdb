package singlefile

import (
	"fmt"
	"log"

	"github.com/xDarkicex/libravdb/internal/util"
	"github.com/xDarkicex/memory"
)

// Only WAL-synced bulk metadata epochs may defer threshold checkpoints.
// Explicit checkpoints, catalog changes and close remain synchronous.
// Bound a slow or invalidated worker to one extra threshold of WAL.
func (e *Engine) scheduleCheckpointLocked() bool {
	if e.dirtyOps < checkpointThresholdOps && e.dirtyBytes < checkpointThresholdBytes {
		return false
	}
	if !e.backgroundEligibleLocked() {
		return false
	}
	if e.checkpointDone != nil {
		return true
	}
	done := make(chan struct{})
	e.checkpointDone = done
	go e.backgroundCheckpoint(done)
	return true
}

type checkpointPoint struct {
	state                  *persistedState
	generation, lsn, epoch uint64
	offset                 int64
}

func (e *Engine) checkpointPointLocked() checkpointPoint {
	return checkpointPoint{e.state, e.changeGeneration, e.lastLSN.Load(), e.metaEpoch, e.walAppliedOffset}
}

func (e *Engine) backgroundCheckpoint(done chan struct{}) {
	defer func() {
		e.mu.Lock()
		e.checkpointDone = nil
		close(done)
		e.mu.Unlock()
	}()
	// A small follow-up write can invalidate an in-flight image. Retry
	// once at the new frontier instead of forcing that write to checkpoint.
	for range 2 {
		e.mu.Lock()
		if !e.backgroundEligibleLocked() || !e.dirty || e.closed.Load() || e.writesDisabled.Load() {
			e.mu.Unlock()
			return
		}
		point := e.checkpointPointLocked()
		snapshot := captureSnapshot(e, true)
		hook := e.checkpointCapturedFn
		e.mu.Unlock()
		if hook != nil {
			hook()
		}
		if err := e.encodeAndPublish(point, snapshot); err != nil {
			log.Printf("singlefile: background checkpoint failed: %v", err)
			return
		}
		e.mu.RLock()
		retry := e.dirty && e.changeGeneration != point.generation && (e.dirtyOps >= checkpointThresholdOps || e.dirtyBytes >= checkpointThresholdBytes)
		e.mu.RUnlock()
		if !retry {
			return
		}
	}
}

func (e *Engine) encodeAndPublish(point checkpointPoint, snapshot *persistedState) error {
	size := estimateStateSize(snapshot)
	if size <= 0 || uint64(size) > maxChunkSize {
		return fmt.Errorf("invalid background snapshot estimate %d", size)
	}
	arena, err := memory.NewArena(uint64(size), 64)
	if err != nil {
		return err
	}
	defer func() {
		if err := arena.Free(); err != nil {
			log.Printf("singlefile: free checkpoint arena: %v", err)
		}
	}()
	buf, err := memory.ArenaSlice[byte](arena, size)
	if err != nil {
		return err
	}
	data, err := encodeStateInto(snapshot, &util.BinaryEncoder{Buf: buf[:0]})
	if err != nil {
		return err
	}
	if uint64(len(data)) > maxChunkSize {
		return fmt.Errorf("background snapshot too large")
	}
	return e.publishIfCurrent(point, data)
}

// Never advance a checkpoint across a competing local or external write.
// Leave the dirty counters intact when the image has become obsolete.
func (e *Engine) publishIfCurrent(point checkpointPoint, data []byte) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if point != e.checkpointPointLocked() || e.ctx.Err() != nil || e.closed.Load() || e.fileChanged || e.writesDisabled.Load() || !e.dirty {
		return nil
	}
	if err := lockFileExclusive(e.file); err != nil {
		return err
	}
	defer e.unlockFile()
	size, same, err := storeFileIdentity(e.file, e.path)
	if err != nil {
		return err
	}
	if !same || size != point.offset {
		return nil
	}
	if err := e.publishCheckpointLocked(data); err != nil {
		// A partial append or publication must not be followed by new writes.
		e.disableWrites()
		return err
	}
	return nil
}

func (e *Engine) backgroundEligibleLocked() bool {
	if !e.walSync || e.catalogDirty || len(e.pendingCommunityChunk) > 0 || e.ctx.Err() != nil ||
		e.dirtyOps >= 2*checkpointThresholdOps || e.dirtyBytes >= 2*checkpointThresholdBytes {
		return false
	}

	for _, col := range e.state.Collections {
		if col.Config.Dimension != 0 {
			return false
		}
	}
	return true
}
