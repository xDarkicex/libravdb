package libravdb

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

// PreparedStatement belongs to one database. Concurrent executions bind
// independently. Close releases the private plan and waits for active calls.
type PreparedStatement struct {
	mu       sync.RWMutex
	db       *Database
	sql      string
	src      []byte
	plan     atomic.Pointer[sqlPlanCacheEntry]
	required []parser.Identifier
}

// Prepare checks SQL syntax without executing it. Binding and optimization
// occur on first execution, when typed parameters and the catalog are known.
// Only shapes eligible for the normal SQL plan cache retain a physical plan.
func (db *Database) Prepare(sql string) (*PreparedStatement, error) {
	db.mu.RLock()
	closed := db.closed
	db.mu.RUnlock()
	if closed {
		return nil, ErrDatabaseClosed
	}
	if strings.TrimSpace(sql) == "" {
		return nil, errors.New("empty statement")
	}
	sql = rewriteNativePgCatalogPrefix(sql)
	src := []byte(sql)
	if _, err := sqlparse.ParseExtended(src, new(parser.QueryDoc)); err != nil {
		lowered, histories := sqlparse.LowerGraphQuery(src)
		if len(histories) == 0 {
			if len(lowered) != len(src) {
				_, err = sqlparse.ParseExtended(lowered, new(parser.QueryDoc))
			}
			if err != nil {
				return nil, normalizeSQLError(fmt.Errorf("parse error: %w", err))
			}
		}
	}
	return &PreparedStatement{db: db, sql: sql, src: src}, nil
}

// Execute runs the statement with fresh bindings and the current database view.
func (s *PreparedStatement) Execute(ctx context.Context, params QueryParams) (*SearchResults, error) {
	return s.execute(ctx, params, nil)
}

func (s *PreparedStatement) execute(ctx context.Context, params QueryParams, config *SessionConfig) (*SearchResults, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.db == nil {
		return nil, errors.New("prepared statement is closed")
	}
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	s.db.mu.RLock()
	closed := s.db.closed
	s.db.mu.RUnlock()
	if closed {
		return nil, ErrDatabaseClosed
	}
	bound := optimizer.NewParameterSet(params)
	for _, id := range s.required {
		if _, ok := bound.Lookup(s.src, id.Start, id.End); !ok {
			return nil, newSQLError(SQLErrorInvalidParameter, "22023", fmt.Errorf("missing parameter %s", s.src[id.Start:id.End]))
		}
	}
	return s.db.runSQL(ctx, s.sql, bound, params, config, s)
}

// Close is idempotent.
func (s *PreparedStatement) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.db, s.sql, s.src = nil, "", nil
	s.plan.Store(nil)
	return nil
}
