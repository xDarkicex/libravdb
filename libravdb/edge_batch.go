package libravdb

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// GraphEdgeBatch has one entry per edge in each column. Omit both table
// columns for unambiguous IDs. Properties is optional and contains JSON objects.
type GraphEdgeBatch = optimizer.GraphEdgeBatch

type edgeInput struct {
	GraphEdgeBatch
	fanout *edgeFields
}

type edgeFields struct{ st, src, kind, tt string }

func (b edgeInput) fields(i int) edgeFields {
	if b.fanout != nil {
		return *b.fanout
	}
	f := edgeFields{src: b.Sources[i], kind: b.Kinds[i]}
	if b.SourceTables != nil {
		f.st = b.SourceTables[i]
		f.tt = b.TargetTables[i]
	}
	return f
}

func (b edgeInput) validate() error {
	if b.fanout != nil {
		return nil
	}
	n := len(b.Targets)
	if len(b.Sources) != n || len(b.Kinds) != n || b.Properties != nil && len(b.Properties) != n {
		return fmt.Errorf("graph edge columns differ in length")
	}
	return b.validateTables(n)
}

func (b edgeInput) validateTables(n int) error {
	if b.SourceTables != nil || b.TargetTables != nil {
		if len(b.SourceTables) != n || len(b.TargetTables) != n {
			return fmt.Errorf("graph edges require both table columns")
		}
	}
	return nil
}

// AddGraphEdges stages one ordered batch in the current epoch.
func (s *SQLSession) AddGraphEdges(b GraphEdgeBatch) error {
	return s.addEdges(edgeInput{GraphEdgeBatch: b})
}

// AddOutgoingEdges broadcasts a single source and kind without expanding columns.
func (s *SQLSession) AddOutgoingEdges(st, src, kind, tt string, targets []string) error {
	if st == "" || tt == "" {
		return fmt.Errorf("edge batch requires explicit tables")
	}
	return s.addEdges(edgeInput{GraphEdgeBatch: GraphEdgeBatch{Targets: targets}, fanout: &edgeFields{st, src, kind, tt}})
}

func (s *SQLSession) addEdges(b edgeInput) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return ErrSessionClosed
	}
	if s.epoch == nil {
		return fmt.Errorf("edge batch requires an active epoch")
	}
	return s.stageEdges(b)
}

func (s *SQLSession) stageEdges(b edgeInput) error {
	ctx, cancel := s.withStatementTimeout(&s.epoch.sessionCtx)
	defer cancel()
	return (&Executor{db: s.db}).insertEdges(ctx, b)
}

type edgeEndpoint struct {
	col *Collection
	id  uint64
}

type edgeScratch struct {
	cache      *endpointCache
	mu         sync.Mutex
	nodes      map[endpointKey]edgeEndpoint
	single     map[string]edgeEndpoint
	kinds      map[string]uint8
	rows       []storage.GraphEdgeOp
	names      []string
	owner      *Collection
	lastSource endpointKey
	source     edgeEndpoint
}

// SQLSession holds its lock while transferring empty buffers at epoch
// boundaries. Never transfer the mutex, graph handles or oversized batches.
func (w *edgeScratch) moveBuffers(dst *edgeScratch) {
	if cap(w.rows) <= 1024 {
		dst.nodes, dst.kinds, dst.rows = w.nodes, w.kinds, w.rows
	}
	w.nodes, w.kinds, w.rows = nil, nil, nil
}

func (w *edgeScratch) reset() {
	if w.cache != nil {
		_ = w.cache.arena.Free()
		w.cache = nil
	}
	w.single = nil
	if len(w.nodes) > 65536 {
		w.nodes = nil
	}
	w.lastSource = endpointKey{}
	w.source = edgeEndpoint{}
	clear(w.nodes)
	clear(w.kinds)
	if cap(w.rows) > 1024 {
		w.rows = nil
	} else {
		clear(w.rows)
		w.rows = w.rows[:0]
	}
	w.owner = nil
	w.names = nil
	w.mu.Unlock()
}

func (e *Executor) insertEdges(ctx context.Context, b edgeInput) error {
	if err := b.validate(); err != nil {
		return err
	}
	if len(b.Targets) == 0 {
		return nil
	}
	ep := epochFromContext(ctx)
	var w *edgeScratch
	if ep != nil {
		w = &ep.edgeScratch
	} else {
		w = new(edgeScratch)
	}
	w.mu.Lock()
	defer w.reset()
	w.initLookup(e.db, b)
	if err := w.prepare(ctx, e.db, b); err != nil {
		return err
	}
	return w.publish(ctx, ep)
}

func (w *edgeScratch) initLookup(db *Database, b edgeInput) {
	if w.kinds == nil {
		w.kinds = make(map[string]uint8)
	}
	if b.SourceTables == nil && b.fanout == nil {
		w.names = db.graphCollectionNames("")
	}
	// A single candidate table makes the ID alone an unambiguous key.
	if len(w.names) == 1 && len(b.Targets) >= 1024 {
		w.single = make(map[string]edgeEndpoint, min(len(b.Targets), 65536))
		return
	}
	if w.cache = newEndpointCache(b); w.cache != nil {
		return
	}
	if w.nodes == nil {
		w.nodes = make(map[endpointKey]edgeEndpoint, min(len(b.Targets)+1, 1024))
	}
}

func (w *edgeScratch) prepare(ctx context.Context, db *Database, b edgeInput) error {
	n := len(b.Targets)
	w.rows = slices.Grow(w.rows, n)[:n]
	if len(b.Properties) >= parallelPropertyThreshold {
		return w.prepareLarge(ctx, db, b)
	}
	for i := range b.Targets {
		if err := ctx.Err(); err != nil {
			return err
		}
		if w.cache != nil {
			w.cache.row = i
		}
		row, err := w.resolveRow(ctx, db, b.fields(i), b.Targets[i])
		if err == nil && b.Properties != nil {
			row.Properties, err = graph.NormalizeEdgeProperties(b.Properties[i])
		}
		if err != nil {
			return fmt.Errorf("GRAPH_EDGES row %d: %w", i+1, err)
		}
		w.rows[i] = row
	}
	return ctx.Err()
}

func (w *edgeScratch) resolveRow(ctx context.Context, db *Database, f edgeFields, target string) (storage.GraphEdgeOp, error) {
	var r storage.GraphEdgeOp
	if !f.valid(target, w.names != nil) {
		return r, fmt.Errorf("empty graph endpoint or table")
	}
	r.Kind = w.edgeKind(f.kind)
	if r.Kind == 0 {
		return r, fmt.Errorf("unknown edge kind %q", f.kind)
	}
	a, err := w.lookupSource(ctx, db, endpointKey{f.st, f.src})
	if err != nil {
		return r, fmt.Errorf("resolving source node %q: %w", f.src, err)
	}
	z, err := w.lookup(ctx, db, endpointKey{f.tt, target})
	if err != nil {
		return r, fmt.Errorf("resolving target node %q: %w", target, err)
	}
	if w.owner == nil {
		w.owner = a.col
	}
	if !sameEdgeGraph(w.owner, a.col) || !sameEdgeGraph(w.owner, z.col) {
		return r, fmt.Errorf("graph endpoints must share a graph namespace")
	}
	r.Collection = a.col.name
	r.Src = a.id
	r.Tgt = z.id
	r.Weight = 1
	return r, nil
}

func (w *edgeScratch) lookupSource(ctx context.Context, db *Database, key endpointKey) (edgeEndpoint, error) {
	if w.lastSource == key {
		return w.source, nil
	}
	v, err := w.lookup(ctx, db, key)
	if err == nil {
		w.lastSource, w.source = key, v
	}
	return v, err
}

func sameEdgeGraph(a, b *Collection) bool {
	if a == b {
		return true
	}
	l, ok := a.GetGraph().(*collectionGraph)
	r, ok2 := b.GetGraph().(*collectionGraph)
	return ok && ok2 && l.Graph == r.Graph
}

func (w *edgeScratch) lookup(ctx context.Context, db *Database, key endpointKey) (edgeEndpoint, error) {
	if w.cache != nil {
		return w.cache.lookup(ctx, db, key)
	}
	if w.single != nil {
		if v, ok := w.single[key.id]; ok {
			return v, nil
		}
		v, err := lookupEdgeNode(ctx, db, w.names[0], key.id)
		if errors.Is(err, ErrRecordNotFound) {
			return edgeEndpoint{}, fmt.Errorf("%w: %s", ErrRecordNotFound, key.id)
		}
		if err == nil {
			w.single[key.id] = v
		}
		return v, err
	}
	return w.lookupQualified(ctx, db, key)
}

func (w *edgeScratch) lookupQualified(ctx context.Context, db *Database, key endpointKey) (edgeEndpoint, error) {
	if v, ok := w.nodes[key]; ok {
		return v, nil
	}
	var result edgeEndpoint
	names := w.names
	if key.collection != "" {
		names = []string{key.collection}
	}
	for _, name := range names {
		v, err := lookupEdgeNode(ctx, db, name, key.id)
		if errors.Is(err, ErrRecordNotFound) {
			continue
		}
		if err != nil {
			return result, err
		}
		if result.col != nil {
			return result, fmt.Errorf("ambiguous record ID %q, specify source_table and target_table", key.id)
		}
		result = v
	}
	if result.col == nil {
		return result, fmt.Errorf("%w: %s", ErrRecordNotFound, key.id)
	}
	w.nodes[key] = result
	return result, nil
}

func lookupEdgeNode(ctx context.Context, db *Database, name, id string) (edgeEndpoint, error) {
	// Packed C names are borrowed. Only a cold load can retain the key.
	db.mu.RLock()
	col := db.collections[name]
	closed := db.closed
	db.mu.RUnlock()
	if closed {
		return edgeEndpoint{}, ErrDatabaseClosed
	}
	var err error
	if col == nil {
		col, err = db.GetCollection(strings.Clone(name))
	}
	if err != nil {
		return edgeEndpoint{}, err
	}
	if col.GetGraph() == nil {
		return edgeEndpoint{}, fmt.Errorf("collection %q has no graph", name)
	}
	var node uint64
	if ep := epochFromContext(ctx); ep != nil {
		node, err = ep.lookupCollectionNode(ctx, col, id)
	} else {
		node, err = col.LookupNodeID(ctx, id)
	}
	if err == nil && node == 0 {
		err = ErrRecordNotFound
	}
	return edgeEndpoint{col, node}, err
}

func (w *edgeScratch) publish(ctx context.Context, ep *EpochTx) error {
	if ep != nil {
		tx, err := ep.GraphTxn(w.owner.name)
		if err != nil {
			return err
		}
		n := len(w.rows)
		if n > 1024 {
			err = tx.TakePreparedEdges(w.rows)
			if err == nil {
				w.rows = nil
			}
		} else {
			err = tx.AppendPreparedEdges(w.rows)
		}
		if err != nil {
			return err
		}
		ep.generation += uint64(n)
		return nil
	}
	tx := w.owner.GetGraph().BeginTxn()
	if err := tx.AppendPreparedEdges(w.rows); err != nil {
		return errors.Join(err, tx.Rollback())
	}
	return tx.Commit(ctx)
}

func (w *edgeScratch) edgeKind(name string) uint8 {
	if k := w.kinds[name]; k != 0 {
		return k
	}
	k := ResolveEdgeKind(name)
	w.kinds[name] = k
	return k
}

func (f edgeFields) valid(target string, unqualified bool) bool {
	return f.src != "" && target != "" && (unqualified || f.st != "" && f.tt != "")
}

// tryLiteralEdges returns zero only when the normal SQL path should run.
// Both Exec and Query hold the session lock. Validate the entire statement
// before staging any rows, and count it once in SQL metrics.
func (s *SQLSession) tryLiteralEdges(sql string, params QueryParams) (int, error) {
	if s.epoch == nil || len(params) != 0 || !looksLikeEdgeInsert(sql) {
		return 0, nil
	}
	start := time.Now()
	l := &s.literals
	defer l.Reset()
	if !l.Parse(sql) {
		return 0, nil
	}
	b := GraphEdgeBatch{SourceTables: l.SourceTables, Sources: l.Sources, Kinds: l.Kinds, TargetTables: l.TargetTables, Targets: l.Targets}
	if len(l.Properties) > 0 {
		b.Properties = l.Properties
	}
	n := len(b.Targets)
	err := s.stageEdges(edgeInput{GraphEdgeBatch: b})
	if err != nil {
		s.db.recordSQLQuery(time.Since(start), nil, err, nil)
		return n, normalizeSQLError(err)
	}
	s.db.recordSQLQuery(time.Since(start), &SearchResults{Total: n}, nil, nil)
	return n, nil
}

// Avoid copying unrelated INSERTs into the session lexer buffer.
func looksLikeEdgeInsert(sql string) bool {
	for _, word := range [...]string{"INSERT", "INTO", "GRAPH_EDGES"} {
		sql = strings.TrimLeft(sql, " \t\n\r")
		if len(sql) < len(word) || !strings.EqualFold(sql[:len(word)], word) {
			return false
		}
		sql = sql[len(word):]
	}
	return true
}
