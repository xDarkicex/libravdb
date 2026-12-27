package singlefile

import (
	"fmt"
	"log"
	"os"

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
	bulk, bytes            uint64
	ops                    int
}

func (e *Engine) checkpointPointLocked() checkpointPoint {
	return checkpointPoint{e.state, e.changeGeneration, e.lastLSN.Load(), e.metaEpoch, e.walAppliedOffset, e.bulkGeneration, e.dirtyBytes, e.dirtyOps}
}

// Every generation since capture must be a local, WAL-backed bulk commit.
// Exact byte accounting excludes interleaved peer appends or file relocation.
func (p checkpointPoint) extends(base checkpointPoint) bool {
	return p.state == base.state && p.epoch == base.epoch &&
		p.generation > base.generation && p.generation-base.generation == p.bulk-base.bulk &&
		p.lsn > base.lsn && p.ops > base.ops && p.bytes > base.bytes &&
		p.offset > base.offset && uint64(p.offset-base.offset) == p.bytes-base.bytes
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
		if e.state.checkpointIdentity == nil {
			e.state.checkpointIdentity = new(byte)
		}
		snapshot := captureSnapshot(e, true)
		snapshot.checkpointIdentity = e.state.checkpointIdentity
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
	e.historyImage.prepare(snapshot, point)
	size := estimateStateSize(snapshot)
	if size <= 0 || uint64(size) > maxSnapshotSize {
		return fmt.Errorf("invalid background snapshot estimate %d", size)
	}
	if size >= streamThreshold {
		image, err := streamSnapshot(e.path, snapshot)
		if err != nil {
			return err
		}
		defer image.close()
		e.historyImage.release()
		return e.publishIfCurrent(point, image)
	}
	arena, err := memory.NewArena(uint64(size), 64)
	if err != nil {
		return err
	}
	defer func() {
		if arena == nil {
			return
		}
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
	if err := checkChunkSize(chunkTypeSnapshot, uint64(len(data))); err != nil {
		return fmt.Errorf("background snapshot: %w", err)
	}
	// Encoding has finished reading the previous image. Only keep native
	// buffers that did not spill to the Go heap during encoding.
	e.historyImage.release()
	if size <= 128<<20 && len(data) > 0 && &data[0] == &buf[:cap(buf)][0] {
		e.historyImage.retain(snapshot, point, arena)
		arena = nil
	}
	return e.publishIfCurrent(point, memorySnapshot(data))
}

// Publish through the captured LSN only. A peer write still invalidates it.
func (e *Engine) publishIfCurrent(point checkpointPoint, data *snapshotImage) error {
	// Stage the largest write in a private file before taking the commit
	// lock. Only the fully validated, synced replacement can become live.
	var staged *os.File
	if point.offset > 2*(int64(data.size)+4*pageSize+16) {
		e.mu.RLock()
		canStage := e.checkpointPointLocked().extends(point) && e.backgroundEligibleLocked() && !e.closed.Load()
		if canStage {
			var err error
			staged, err = createCompactionFile(e.file, e.path)
			e.mu.RUnlock()
			if err != nil {
				return err
			}
			if err := data.writePayload(staged, 4*pageSize+16); err != nil {
				staged.Close()
				os.Remove(staged.Name())
				return err
			}
		} else {
			e.mu.RUnlock()
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	defer func() {
		if staged != nil && e.file != staged {
			staged.Close()
			os.Remove(staged.Name())
		}
	}()
	if e.ctx.Err() != nil || e.closed.Load() || e.fileChanged || e.writesDisabled.Load() || !e.dirty {
		return nil
	}
	current := e.checkpointPointLocked()
	var prefix *checkpointPoint
	if current != point {
		if !current.extends(point) || !e.backgroundEligibleLocked() {
			return nil
		}
		prefix = &point
	}
	if err := lockFileExclusive(e.file); err != nil {
		return err
	}
	defer e.unlockFile()
	size, same, err := storeFileIdentity(e.file, e.path)
	if err != nil {
		return err
	}
	if !same || size != current.offset {
		return nil
	}
	// Bound obsolete snapshot space even under continuous writes. A
	// compact image replaces the append, avoiding a second snapshot write.
	if prefix != nil && point.offset > 2*(int64(data.size)+4*pageSize+16) {
		if err := e.compactThroughLocked(data, prefix, staged); err != nil {
			e.compactionErrors++
			return err
		}
		return nil
	}
	if err := e.publishCheckpointLocked(data, prefix); err != nil {
		// A partial append or publication must not be followed by new writes.
		e.disableWrites()
		return err
	}
	return nil
}

func (e *Engine) backgroundEligibleLocked() bool {
	if e.demand != nil || !e.walSync || e.catalogDirty || len(e.pendingCommunityChunk) > 0 || e.ctx.Err() != nil ||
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
