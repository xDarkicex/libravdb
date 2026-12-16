package libravdb

import (
	"bytes"
	"fmt"
	"strings"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/libravdb/internal/optimizer"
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
			plan.InsertValues = make([][]byte, n*len(positions))
			plan.InsertValueNull = make([]bool, len(plan.InsertValues))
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
	_, err = exec.executeInsert(ctx, plan)
	return err
}
