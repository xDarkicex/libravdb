package libravdb

import (
	"sync/atomic"
	"time"
)

type operationMetrics struct {
	VectorInserts    atomic.Uint64
	VectorUpdates    atomic.Uint64
	VectorUpserts    atomic.Uint64
	VectorDeletes    atomic.Uint64
	TxBegins         atomic.Uint64
	TxCommits        atomic.Uint64
	TxRollbacks      atomic.Uint64
	TxConflicts      atomic.Uint64
	CASSuccesses     atomic.Uint64
	CASConflicts     atomic.Uint64
	CASAborts        atomic.Uint64
	TxCommitOps      atomic.Uint64
	SearchQueries    atomic.Uint64
	SearchErrors     atomic.Uint64
	SearchDuration   atomic.Uint64
	TxCommitDuration atomic.Uint64
}

// MetricsSnapshot contains cumulative totals since Open. Durations cover
// successful searches and commits. TxCommitOps counts staged mutations.
type MetricsSnapshot struct {
	VectorInserts    uint64
	VectorUpdates    uint64
	VectorUpserts    uint64
	VectorDeletes    uint64
	TxBegins         uint64
	TxCommits        uint64
	TxRollbacks      uint64
	TxConflicts      uint64
	CASSuccesses     uint64
	CASConflicts     uint64
	CASAborts        uint64
	TxCommitOps      uint64
	SearchQueries    uint64
	SearchErrors     uint64
	SearchDuration   time.Duration
	TxCommitDuration time.Duration
}

// Metrics returns a snapshot of this database's operation counters.
// Disabled metrics return zero values. Each field is read independently,
// so concurrent operations may appear in only some fields.
func (db *Database) Metrics() MetricsSnapshot {
	m := db.metrics
	if m == nil {
		return MetricsSnapshot{}
	}
	return MetricsSnapshot{
		VectorInserts:    m.VectorInserts.Load(),
		VectorUpdates:    m.VectorUpdates.Load(),
		VectorUpserts:    m.VectorUpserts.Load(),
		VectorDeletes:    m.VectorDeletes.Load(),
		TxBegins:         m.TxBegins.Load(),
		TxCommits:        m.TxCommits.Load(),
		TxRollbacks:      m.TxRollbacks.Load(),
		TxConflicts:      m.TxConflicts.Load(),
		CASSuccesses:     m.CASSuccesses.Load(),
		CASConflicts:     m.CASConflicts.Load(),
		CASAborts:        m.CASAborts.Load(),
		TxCommitOps:      m.TxCommitOps.Load(),
		SearchQueries:    m.SearchQueries.Load(),
		SearchErrors:     m.SearchErrors.Load(),
		SearchDuration:   time.Duration(m.SearchDuration.Load()),
		TxCommitDuration: time.Duration(m.TxCommitDuration.Load()),
	}
}
