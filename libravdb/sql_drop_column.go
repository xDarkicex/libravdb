package libravdb

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func (e *Executor) dropSQLColumn(ctx context.Context, col *Collection, name string) (*SearchResults, error) {
	e.db.mu.RLock()
	base := e.db.catalog
	e.db.mu.RUnlock()
	cfg := col.Config()
	column, err := resolveDropColumn(base, col.name, name)
	if err != nil {
		return nil, err
	}
	for _, idx := range cfg.SQLIndexes {
		matches := func(c string) bool { return strings.EqualFold(c, column) }
		if idx.compound() && (matches(idx.WhereColumn) || slices.ContainsFunc(idx.Include, matches) || slices.ContainsFunc(idx.Columns, matches)) {
			return nil, fmt.Errorf("drop index %q before dropping column %q", idx.Name, column)
		}
		if len(idx.Columns) == 1 {
			if _, field, ok := expressionField(idx.Columns[0]); ok && strings.EqualFold(field, column) {
				return nil, fmt.Errorf("drop expression index %q before dropping column %q", idx.Name, column)
			}
		}
		if idx.BM25 != nil && slices.Contains(idx.Columns, column) {
			return nil, fmt.Errorf("drop BM25 index %q before dropping column %q", idx.Name, column)
		}
	}
	removeColumnDeclarations(&cfg, column)

	store, ok := e.db.storage.(interface {
		CommitDropColumn(ctx context.Context, collections []string, column string, previous, updated []byte) error
	})
	if !ok {
		return nil, fmt.Errorf("ALTER TABLE: storage engine does not support durable DROP COLUMN")
	}
	builder := catalog.NewBuilderFrom(base)
	builder.DropColumn(col.name, column)
	data := builder.Build()
	updated, err := catalog.Load(data, e.db.quantRegistry)
	if err != nil {
		return nil, fmt.Errorf("build DROP COLUMN catalog: %w", err)
	}

	collections := []string{col.name}
	if cfg.Sharded {
		collections = shardStorageNames(col.name)
	}
	if err := store.CommitDropColumn(ctx, collections, column, base.Data(), data); err != nil {
		return nil, fmt.Errorf("persist DROP COLUMN %s.%s: %w", col.name, column, err)
	}

	col.publishDroppedColumn(cfg)
	e.db.mu.Lock()
	e.db.catalog = updated
	e.db.catalogGeneration.Add(1)
	e.db.mu.Unlock()
	return &SearchResults{}, nil
}

func resolveDropColumn(base *catalog.Catalog, tableName, name string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return "", fmt.Errorf("ALTER TABLE: DROP COLUMN requires a column name")
	}
	if strings.EqualFold(name, "id") {
		return "", fmt.Errorf("ALTER TABLE: cannot drop the primary key column %q", name)
	}
	table, err := base.GetTable(catalog.HashIdentifier(tableName))
	if err != nil {
		return "", fmt.Errorf("ALTER TABLE: table %q: %w", tableName, err)
	}
	column, err := base.GetColumn(table, catalog.HashIdentifier(name))
	if err != nil {
		return "", fmt.Errorf("ALTER TABLE: column %q: %w", name, err)
	}
	if column.Flags&(catalog.ColFlagPrimaryKey|catalog.ColFlagUnique) != 0 {
		return "", fmt.Errorf("ALTER TABLE: cannot drop constrained column %q", name)
	}
	if column.Type == catalog.TypeVector {
		return "", fmt.Errorf("ALTER TABLE: cannot drop the vector column %q", name)
	}
	if dropColumnHasForeignKey(base, table.NameHash, column.NameHash) {
		return "", fmt.Errorf("ALTER TABLE: cannot drop column %q used by a foreign key", name)
	}
	return base.ColumnName(table, column), nil
}

func dropColumnHasForeignKey(cat *catalog.Catalog, tableHash, columnHash uint64) bool {
	for _, fk := range cat.AllForeignKeys() {
		if fk.SourceTableHash == tableHash && fk.SourceColHash == columnHash {
			return true
		}
		if fk.TargetTableHash == tableHash && fk.TargetColHash == columnHash {
			return true
		}
	}
	return false
}

func removeColumnDeclarations(cfg *CollectionConfig, column string) {
	delete(cfg.MetadataSchema, column)
	cfg.ColumnConstraints = maps.Clone(cfg.ColumnConstraints)
	delete(cfg.ColumnConstraints, column)
	cfg.ColumnDefaults = maps.Clone(cfg.ColumnDefaults)
	delete(cfg.ColumnDefaults, column)
	for name, columns := range cfg.NamedUniqueConstraints {
		if slices.ContainsFunc(columns, func(name string) bool { return strings.EqualFold(name, column) }) {
			delete(cfg.NamedUniqueConstraints, name)
		}
	}
	cfg.ForeignKeys = slices.DeleteFunc(slices.Clone(cfg.ForeignKeys), func(key catalog.ForeignKeyInfo) bool {
		return strings.EqualFold(key.SourceColumn, column)
	})
	cfg.CheckConstraints = slices.DeleteFunc(slices.Clone(cfg.CheckConstraints), func(check optimizer.DDLCheckConstraint) bool {
		return strings.EqualFold(check.ColumnName, column)
	})
	cfg.JSONIndexes = slices.DeleteFunc(cfg.JSONIndexes, func(index JSONIndexDefinition) bool {
		return strings.EqualFold(index.Column, column)
	})
	cfg.PrimaryKeyColumns = slices.DeleteFunc(cfg.PrimaryKeyColumns, func(name string) bool {
		return strings.EqualFold(name, column)
	})
}

func (col *Collection) publishDroppedColumn(cfg CollectionConfig) {
	col.mu.Lock()
	defer col.mu.Unlock()
	col.config.MetadataSchema = cfg.MetadataSchema
	col.config.ColumnConstraints = cfg.ColumnConstraints
	col.config.ColumnDefaults = cfg.ColumnDefaults
	col.config.NamedUniqueConstraints = cfg.NamedUniqueConstraints
	col.config.ForeignKeys = cfg.ForeignKeys
	col.config.CheckConstraints = cfg.CheckConstraints
	col.config.JSONIndexes = cfg.JSONIndexes
	col.config.PrimaryKeyColumns = cfg.PrimaryKeyColumns
}
