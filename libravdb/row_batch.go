package libravdb

import (
	"bytes"
	"context"
	"fmt"
	"slices"
	"strings"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// UpsertRowsJSON stages a JSON array of uniform objects in an active epoch.
// Each object must contain a string id. Null means SQL NULL. On conflict,
// only supplied fields are assigned. Roll back the epoch on any error.
func (s *SQLSession) UpsertRowsJSON(table string, data []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return ErrSessionClosed
	}
	if s.epoch == nil {
		return fmt.Errorf("row batch requires an active epoch")
	}
	ctx, cancel := s.withStatementTimeout(&s.epoch.sessionCtx)
	defer cancel()
	col, err := s.db.GetCollection(table)
	if err != nil {
		return err
	}
	exec := newExecutor(s.db)
	cfg := col.Config()
	if col.Dimension() != 0 || !physicalIDTarget(exec.compositePrimaryKeyColumns(table, []string{"id"})) || autoIncrementID(col) || isSystemTableName(table) {
		return fmt.Errorf("row batch requires a metadata table with an explicit id primary key")
	}
	// s.mu gives this tape a single owner. The insert executor consumes all
	// borrowed spans synchronously and converts retained fields to owned values.
	if s.rowDecoder == nil {
		s.rowDecoder, err = apexjson.NewDecoder()
		if err != nil {
			return err
		}
	}
	defer s.rowDecoder.Reset()
	if err := s.rowDecoder.Parse(data); err != nil {
		return fmt.Errorf("expected row array: %w", err)
	}
	root := s.rowDecoder.Root()
	if root.Type() != apexjson.TypeArray {
		return fmt.Errorf("expected row array")
	}
	plan := &optimizer.PhysicalPlan{CollectionName: table, InsertConflictAction: 2, InsertConflictColumns: []string{"id"}}
	positions := make(map[string]int)
	// Count via subtree skips to size the flat insert plan without a []Value.
	n := countApexJSONArray(root)
	rows := root.ArrayIter()
	for rows.Next() {
		i, row := rows.Index(), rows.Value()
		if row.Type() != apexjson.TypeObject {
			return fmt.Errorf("expected object at row %d", i)
		}
		if i == 0 {
			fields := row.ObjectIter()
			for fields.Next() {
				key := strings.Clone(fields.Key())
				if key != "id" {
					if _, ok := cfg.MetadataSchema[key]; !ok || strings.EqualFold(key, "id") || exec.isVectorColumn(table, key) || !exec.sqlCollectionColumnExists(table, key) {
						return fmt.Errorf("unsupported column %q", key)
					}
					plan.InsertConflictSetColumns = append(plan.InsertConflictSetColumns, key)
					plan.InsertConflictSetExcluded = append(plan.InsertConflictSetExcluded, key)
				}
				if _, dup := positions[key]; dup {
					return fmt.Errorf("duplicate field %q", key)
				}
				positions[key] = len(plan.InsertColumns)
				plan.InsertColumns = append(plan.InsertColumns, key)
			}
			if _, ok := positions["id"]; !ok || len(positions) < 2 {
				return fmt.Errorf("expected id and at least one data column")
			}
			// Bound allocation even for a wide first row followed by empty objects.
			if len(positions) > len(data)/n {
				return fmt.Errorf("missing fields")
			}
			cells := n * len(positions)
			// The tape contains Go pointers into the decoder and must be
			// scanned. Reuse its headers, clearing spans before decoder reset.
			if cells <= 65536 {
				s.rowValues = slices.Grow(s.rowValues[:0], cells)[:cells]
				s.rowNulls = slices.Grow(s.rowNulls[:0], cells)[:cells]
				plan.InsertValues, plan.InsertValueNull = s.rowValues, s.rowNulls
				defer clear(s.rowValues)
				defer clear(s.rowNulls)
			} else {
				plan.InsertValues = make([][]byte, cells)
				plan.InsertValueNull = make([]bool, cells)
			}
		}
		fields := row.ObjectIter()
		count := 0
		for fields.Next() {
			key := fields.Key()
			pos, ok := positions[key]
			idx := i*len(positions) + pos
			if !ok || plan.InsertValues[idx] != nil || plan.InsertValueNull[idx] {
				return fmt.Errorf("unexpected or repeated field %q in row %d", key, i)
			}
			count++
			v := fields.Value()
			if key == "id" && (v.Type() != apexjson.TypeString || len(v.Bytes()) == 0) {
				return fmt.Errorf("invalid id at row %d", i)
			}
			typ := cfg.MetadataSchema[key]
			switch {
			case v.Type() == apexjson.TypeNull:
				plan.InsertValueNull[idx] = true
			case typ == JSONField || typ == JSONBField:
				plan.InsertValues[idx] = v.RawJSON()
			case v.Type() == apexjson.TypeString:
				raw := v.Bytes()
				if bytes.IndexByte(raw, '\\') >= 0 {
					raw = v.AppendString(make([]byte, 0, len(raw)))
				}
				plan.InsertValues[idx] = raw
			case v.Type() == apexjson.TypeNumber || v.Type() == apexjson.TypeBool:
				plan.InsertValues[idx] = v.Bytes()
			default:
				return fmt.Errorf("expected scalar for %q", key)
			}
		}
		if count != len(positions) {
			return fmt.Errorf("missing field in row %d", i)
		}
	}
	if n == 0 {
		return nil
	}
	if tx, ok := s.epoch.record.(*transaction); ok {
		if n >= 1024 && cfg.IndexType == BTree && !cfg.Sharded && !slices.Contains(plan.InsertValueNull, true) {
			if ok, err := s.stagePacked(ctx, tx, col, plan, positions); ok || err != nil {
				return err
			}
		}
		tx.mu.Lock()
		tx.ops = slices.Grow(tx.ops, n)
		tx.mu.Unlock()
	}
	exec.rowBatch = true
	_, err = exec.executeInsert(ctx, plan)
	return err
}

// A complete, non-null batch needs only one schema check. Use the ordinary
// executor for value-dependent constraints, duplicate IDs and overlays.
func (s *SQLSession) stagePacked(ctx context.Context, tx *transaction, c *Collection, p *optimizer.PhysicalPlan, pos map[string]int) (bool, error) {
	native, ok := c.storage.(*singlefile.Collection)
	cfg := c.Config()
	cat := c.catalogSnapshot()
	if !ok || cat == nil || len(cfg.NamedUniqueConstraints)+len(cfg.ForeignKeys)+len(cfg.ColumnDefaults)+len(c.checkExpressions()) != 0 {
		return false, nil
	}
	h := catalog.HashIdentifier(c.name)
	tbl, err := cat.GetTable(h)
	if err != nil || len(cat.ForeignKeyGroupsForTable(h))+len(cat.DefaultValuesForTable(h)) != 0 {
		return false, nil
	}
	shape := make(map[string]any, len(pos))
	order := make([]int, 0, len(pos)-1)
	for key, j := range pos {
		if key == "id" {
			continue
		}
		col, err := cat.GetColumn(tbl, catalog.HashIdentifier(key))
		if err != nil || col.Flags&catalog.ColFlagUnique != 0 {
			return false, nil
		}
		shape[key] = ""
		order = append(order, j)
	}
	if c.validateNotNullConstraints(shape) != nil {
		return false, nil
	}
	slices.SortFunc(order, func(a, b int) int { return strings.Compare(p.InsertColumns[a], p.InsertColumns[b]) })
	n := len(p.InsertValues) / len(pos)
	var ids []string
	var seen map[string]struct{}
	if n <= maxBatchScratch {
		scratch := &s.batchScratch
		scratch.ids = slices.Grow(scratch.ids[:0], n)[:n]
		if scratch.seen == nil {
			scratch.seen = make(map[string]struct{}, n)
		}
		ids, seen = scratch.ids, scratch.seen
		defer clear(ids)
		defer clear(seen)
	} else {
		ids = make([]string, n)
		seen = make(map[string]struct{}, n)
	}
	var keys strings.Builder
	size := len(ids) * (len(p.CollectionName) + 1)
	for i := range ids {
		size += len(p.InsertValues[i*len(pos)+pos["id"]])
	}
	keys.Grow(size)
	for i := range ids {
		keys.WriteString(p.CollectionName)
		keys.WriteByte(0)
		start := keys.Len()
		keys.Write(p.InsertValues[i*len(pos)+pos["id"]])
		id := keys.String()[start:]
		if _, dup := seen[id]; dup || id == "" {
			return false, nil
		}
		seen[id] = struct{}{}
		ids[i] = id
	}
	if !native.FreshIDs(ids) {
		return false, nil
	}
	e := s.epoch
	e.mu.Lock()
	defer e.mu.Unlock()
	tx.mu.Lock()
	defer tx.mu.Unlock()
	if len(tx.ops) != 0 || tx.closed || e.closed {
		return false, nil
	}
	rows := singlefile.PackRowsInto(s.batchScratch.rows, p.InsertColumns, order, p.InsertValues, keys.String(), len(p.CollectionName)+1, pos["id"])
	if rows == nil {
		return false, nil
	}
	if err := ctx.Err(); err != nil {
		clear(rows)
		return false, err
	}
	if len(rows) <= maxBatchScratch {
		s.batchScratch.rows = rows
	}
	if cap(s.batchScratch.mutations) >= len(ids) {
		tx.ops, s.batchScratch.mutations = s.batchScratch.mutations, nil
	}
	tx.ops = slices.Grow(tx.ops, len(ids))
	if len(e.provisionalNodes) == 0 {
		if s.batchScratch.nodes != nil && len(ids) <= maxBatchScratch {
			e.provisionalNodes, s.batchScratch.nodes = s.batchScratch.nodes, nil
		} else {
			e.provisionalNodes = make(map[string]uint64, len(ids))
		}
	}
	start := 0
	for i, id := range ids {
		tx.ops = append(tx.ops, txMutation{kind: txMutationUpsert, collection: p.CollectionName, id: id, packed: &rows[i]})
		end := start + len(p.CollectionName) + 1 + len(id)
		key := keys.String()[start:end]
		start = end
		if _, ok := e.provisionalNodes[key]; !ok {
			e.provisionalNodes[key] = e.nextProvisional
			e.nextProvisional++
		}
		e.generation++
	}
	return true, nil
}

// Recheck under the transaction write lock. Mixed transactions use the
// ordinary overlay and materialize only when needed.
func packedInserts(c *Collection, name string, ops []txMutation) *flatTxCollectionState {
	if len(ops) == 0 || ops[0].packed == nil || c.config.IndexType != BTree {
		return nil
	}
	native, ok := c.storage.(*singlefile.Collection)
	if !ok {
		return nil
	}
	if uint64(len(ops)) > 1<<32 {
		return nil
	}
	for i := range ops {
		op := &ops[i]
		if op.collection != name || op.packed == nil || op.kind != txMutationUpsert {
			return nil
		}
	}
	p := borrowInserts(len(ops))
	for i := range ops {
		p.ids[i] = ops[i].id
	}
	if !native.FreshIDs(p.ids[:len(ops)]) {
		p.release()
		return nil
	}
	return newInsertDirectory(ops, p)
}
