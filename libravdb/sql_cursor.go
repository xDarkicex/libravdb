package libravdb

import (
	"context"
	"errors"
	"io"
	"strings"
	"sync"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

type sqlCursorKey struct{}

// SQLCursor is a pull-based SELECT reader. Cancel may run concurrently with Next.
type SQLCursor struct {
	mu              sync.Mutex
	ctx             context.Context
	cancel          context.CancelFunc
	db              *Database
	sql             string
	params          QueryParams
	batch           int
	eligible        bool
	buffer          *SearchResults
	col             *Collection
	scan            *singlefile.ReadScan
	plan            optimizer.PhysicalPlan
	skip, remaining int
	done            bool
}

// QueryCursor validates a single SELECT. Execution starts at the first Next.
// Simple live scans resume by ordinal. Blocking plans buffer their result once.
func (db *Database) QueryCursor(ctx context.Context, sql string, params QueryParams, batchSize int) (*SQLCursor, error) {
	if batchSize < 1 || batchSize > 65536 {
		return nil, errors.New("cursor batch size must be between 1 and 65536")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	db.mu.RLock()
	closed := db.closed
	db.mu.RUnlock()
	if closed {
		return nil, ErrDatabaseClosed
	}
	src := []byte(sql)
	doc := new(parser.QueryDoc)
	if _, err := sqlparse.ParseExtended(src, doc); err != nil {
		return nil, normalizeSQLError(err)
	}
	if !strings.HasPrefix(strings.ToUpper(strings.TrimSpace(sql)), "SELECT") || doc.Explain || len(doc.SelectStmts) != 1 ||
		len(doc.InsertStmts)+len(doc.InsertGraphEdgeStmts)+len(doc.UpdateStmts)+len(doc.DeleteStmts)+len(doc.MergeStmts)+
			len(doc.TransactionStmts)+len(doc.CreateTableStmts)+len(doc.CreateEdgeTypeStmts)+len(doc.DropTableStmts)+
			len(doc.CreateIndexStmts)+len(doc.DropIndexStmts)+len(doc.AlterTableStmts)+len(doc.ComputeLeidenStmts)+
			len(doc.PrepareStmts)+len(doc.ExecuteStmts)+len(doc.SessionSettingStmts) != 0 {
		return nil, errors.New("cursor requires a single SELECT")
	}
	eligible, _ := sqlPlanCacheEligible(src, doc)
	ctx, cancel := context.WithCancel(ctx)
	return &SQLCursor{ctx: ctx, cancel: cancel, db: db, sql: sql, params: cloneMetadata(params), batch: batchSize, eligible: eligible}, nil
}

// Next returns an owned batch, or io.EOF after the last row.
func (c *SQLCursor) Next() (*SearchResults, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.done {
		return nil, io.EOF
	}
	out, err := c.next()
	if cause := c.ctx.Err(); cause != nil {
		err = cause
	}
	if err != nil || out == nil || len(out.Results) == 0 {
		c.release()
		if err == nil {
			err = io.EOF
		}
		return nil, err
	}
	if c.scan != nil && (c.scan.Done() || c.remaining == 0) || c.buffer != nil && len(c.buffer.Results) == 0 {
		c.release()
	}
	return out, nil
}

func (c *SQLCursor) next() (*SearchResults, error) {
	if err := c.ctx.Err(); err != nil {
		return nil, err
	}
	c.db.mu.RLock()
	closed := c.db.closed
	c.db.mu.RUnlock()
	if closed {
		return nil, ErrDatabaseClosed
	}
	if c.scan != nil {
		return c.readScan()
	}
	if c.buffer == nil {
		ctx := c.ctx
		if c.eligible {
			ctx = context.WithValue(ctx, sqlCursorKey{}, c)
		}
		out, err := c.db.QueryWithParams(ctx, c.sql, c.params)
		c.sql, c.params = "", nil
		if err != nil || c.scan != nil || out == nil {
			return out, err
		}
		c.buffer = out
	}
	page := *c.buffer
	n := min(len(page.Results), c.batch)
	page.Results = append([]*SearchResult(nil), page.Results[:n]...)
	page.Total = n
	page.Columns = append([]string(nil), page.Columns...)
	page.ColumnTypes = append([]uint16(nil), page.ColumnTypes...)
	clear(c.buffer.Results[:n])
	c.buffer.Results = c.buffer.Results[n:]
	return &page, nil
}

func (c *SQLCursor) startScan(col *Collection, p *optimizer.PhysicalPlan) (bool, error) {
	col.mu.RLock()
	defer col.mu.RUnlock()
	if col.closed {
		return false, ErrCollectionClosed
	}
	native, ok := col.storage.(*singlefile.Collection)
	if !ok || col.shards != nil {
		return false, nil
	}
	scan, err := native.OpenReadScan()
	if err != nil {
		return false, err
	}
	c.scan, c.col, c.plan = scan, col, *p
	c.skip, c.remaining = p.Offset, -1
	if p.HasLimit {
		c.remaining = p.Limit
	}
	c.plan.Offset, c.plan.Limit = 0, -1
	return true, nil
}

func (c *SQLCursor) readScan() (*SearchResults, error) {
	var rows []*SearchResult
	predicates := prepareFTSPredicates(c.plan.FTSPredicates)
	c.col.mu.RLock()
	if c.col.closed {
		c.col.mu.RUnlock()
		return nil, ErrCollectionClosed
	}
	err := c.scan.Read(c.ctx, func(id string, ord uint32, version uint64, v []float32, m map[string]interface{}) bool {
		rec := Record{ID: id, Ordinal: ord, Version: version, Vector: v, Metadata: m}
		if !planMatchesRecord(&c.plan, rec) || !matchesPreparedFTS(rec, predicates) {
			return true
		}
		if c.skip > 0 {
			c.skip--
			return true
		}
		rows = append(rows, &SearchResult{ID: id, Ordinal: ord, Version: version, Score: 1, Vector: cloneVector(v), Metadata: cloneMetadata(m)})
		if c.remaining > 0 {
			c.remaining--
		}
		return len(rows) < c.batch && c.remaining != 0
	})
	c.col.mu.RUnlock()
	if err != nil {
		return nil, err
	}
	e := Executor{db: c.db}
	out := e.projectLiveScan(c.col, rows, &c.plan)
	out.Columns = append([]string(nil), out.Columns...)
	return out, nil
}

// Cancel interrupts active execution or the next fetch.
func (c *SQLCursor) Cancel() { c.cancel() }

func (c *SQLCursor) release() {
	c.cancel()
	c.done = true
	c.db, c.params, c.buffer, c.col, c.scan = nil, nil, nil, nil, nil
	c.sql, c.plan = "", optimizer.PhysicalPlan{}
}

// Close interrupts execution and releases outstanding rows. It is idempotent.
func (c *SQLCursor) Close() error {
	c.cancel()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.release()
	return nil
}
