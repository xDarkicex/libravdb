package libravdb

import (
	"context"
	"errors"
	"sync/atomic"

	"github.com/xDarkicex/libravdb/internal/graph"
)

// ErrStatementExpired means a session handle was closed or its epoch ended.
var ErrStatementExpired = errors.New("transaction-bound prepared statement is closed")

// SessionStatement belongs to exactly one SQLSession epoch. Its plan lives in
// the session, so retaining an expired handle cannot retain the DB or plan.
type SessionStatement struct {
	owner atomic.Pointer[SQLSession]
}

// Prepare validates one query or DML statement without executing it. Use the
// session itself for transaction control, session settings and DDL.
func (s *SQLSession) Prepare(sql string) (*SessionStatement, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, ErrSessionClosed
	}
	if s.epoch == nil {
		return nil, ErrNoActiveEpoch
	}
	s.db.mu.RLock()
	closed := s.db.closed
	s.db.mu.RUnlock()
	if closed {
		return nil, ErrDatabaseClosed
	}
	sql = rewriteNativePgCatalogPrefix(sql)
	doc, err := parseSQL(sql)
	if err != nil {
		return nil, normalizeSQLError(err)
	}
	if len(doc.SelectStmts)+len(doc.InsertStmts)+len(doc.InsertGraphEdgeStmts)+len(doc.UpdateStmts)+len(doc.DeleteStmts) == 0 ||
		len(doc.TransactionStmts)+len(doc.PrepareStmts)+len(doc.ExecuteStmts)+len(doc.SessionSettingStmts)+len(doc.MergeStmts) > 0 {
		return nil, errors.New("session prepare requires a query or DML statement")
	}
	if s.handles == nil {
		s.handles = make(map[*SessionStatement]*PreparedStatement)
	}
	h := new(SessionStatement)
	h.owner.Store(s)
	stmt := &PreparedStatement{db: s.db, sql: sql, src: []byte(sql)}
	for _, id := range doc.Identifiers {
		if id.Start < id.End && (sql[id.Start] == '$' || sql[id.Start] == '@') {
			stmt.required = append(stmt.required, id)
		}
	}
	s.handles[h] = stmt
	return h, nil
}

// Execute binds fresh parameters against the original transaction's view.
func (h *SessionStatement) Execute(params QueryParams) (*SearchResults, error) {
	return h.ExecuteContext(context.Background(), params)
}

// ExecuteContext also honors caller cancellation and the session timeout.
func (h *SessionStatement) ExecuteContext(ctx context.Context, params QueryParams) (*SearchResults, error) {
	s := h.owner.Load()
	if s == nil {
		return nil, ErrStatementExpired
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// Commit, rollback or Close may have won the race for s.mu.
	stmt := s.handles[h]
	if stmt == nil || s.epoch == nil {
		return nil, ErrStatementExpired
	}
	if ctx == nil || ctx == context.Background() {
		ctx = &s.epoch.sessionCtx
	} else {
		ctx = &sessionEpochContext{Context: ctx, epoch: s.epoch}
	}
	ctx, cancel := s.withStatementTimeout(ctx)
	defer cancel()
	return stmt.execute(ctx, params, &s.config)
}

// Closed reports explicit close or invalidation by the owning session.
func (h *SessionStatement) Closed() bool { return h.owner.Load() == nil }

// Close releases the plan without ending the transaction.
func (h *SessionStatement) Close() error {
	if s := h.owner.Load(); s != nil {
		s.mu.Lock()
		delete(s.handles, h)
		h.owner.Store(nil)
		s.mu.Unlock()
	}
	return nil
}

// All plan access is serialized by s.mu. Dropping the map releases private
// plans without touching session-level SQL PREPARE names.
func (s *SQLSession) invalidateHandles() {
	for h := range s.handles {
		h.owner.Store(nil)
	}
	s.handles = nil
}

// Commit and Rollback close EpochTx even when publication or cleanup fails.
// Discard its scratch state rather than recycling partially applied buffers.
func (s *SQLSession) discardFailedEpoch() {
	s.batchScratch.rows = nil
	s.epoch = nil
	s.graphBuffer = graph.TxnBuffer{}
}
