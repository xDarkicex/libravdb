package singlefile

import (
	"bytes"
	"context"
	"fmt"
	"maps"
)

// CheckSQLCatalog refreshes the durable schema before a caller performs DDL.
func (e *Engine) CheckSQLCatalog(expected []byte) error {
	if err := e.refreshIfBehind(); err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.checkSQLCatalogLocked(expected)
}

// StageSQLCatalogData guards checkpoint-only catalog publishers against a
// newer durable schema observed since their DDL preflight.
func (e *Engine) StageSQLCatalogData(expected, data []byte) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.checkSQLCatalogLocked(expected); err != nil {
		return err
	}
	return e.stageCatalogDataLocked(data)
}

func (e *Engine) checkSQLCatalogLocked(expected []byte) error {
	if e.state.SQLCatalogLSN != 0 && !bytes.Equal(expected, e.catalogData) {
		return fmt.Errorf("SQL catalog changed in another database handle; reopen before issuing DDL")
	}
	return nil
}

// CommitDropColumn publishes the collection declarations and SQL catalog in one
// WAL transaction. A refreshed catalog must still match the one used to bind
// the DDL, otherwise a stale handle could overwrite another writer's schema.
func (e *Engine) CommitDropColumn(ctx context.Context, collections []string, column string, previous, updated []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(updated) == 0 || len(updated) > maxChunkSize-40 {
		return fmt.Errorf("invalid SQL catalog size %d", len(updated))
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.writesAvailable(); err != nil {
		return err
	}
	if e.closed.Load() {
		return fmt.Errorf("database is closed")
	}
	if err := e.beginCommit(); err != nil {
		return err
	}
	defer e.endCommit()
	if !bytes.Equal(previous, e.catalogData) {
		return fmt.Errorf("SQL catalog changed while preparing DROP COLUMN; reopen the database")
	}

	configs, err := e.dropColumnConfigs(collections, column)
	if err != nil {
		return err
	}
	return e.commitDropColumnLocked(configs, updated)
}

func (e *Engine) dropColumnConfigs(collections []string, column string) ([]collectionCreatePayload, error) {
	configs := make([]collectionCreatePayload, 0, len(collections))
	for _, name := range collections {
		collection := e.state.Collections[name]
		if collection == nil || collection.Deleted {
			return nil, fmt.Errorf("collection %s not found", name)
		}
		config := collection.Config
		config.MetadataSchema = maps.Clone(config.MetadataSchema)
		delete(config.MetadataSchema, column)
		configs = append(configs, collectionCreatePayload{Name: name, Config: config})
	}
	return configs, nil
}

func (e *Engine) commitDropColumnLocked(configs []collectionCreatePayload, catalog []byte) error {
	catalog = bytes.Clone(catalog)
	txID := e.nextTxID()
	beginLSN := e.nextLSN()
	frames := make([]walRecord, 1, len(configs)+3)
	frames[0] = newFrame(recordTypeTxBegin, beginLSN, txID, 0, emptyPayload())
	previousLSN := beginLSN
	for _, config := range configs {
		payload, err := encodeCollectionCreatePayloadBinary(config)
		if err != nil {
			releaseWALFramePayloads(frames)
			return err
		}
		lsn := e.nextLSN()
		frames = append(frames, newFrame(recordTypeCollectionConfig, lsn, txID, previousLSN, payload))
		previousLSN = lsn
	}
	catalogLSN := e.nextLSN()
	frames = append(frames, newFrame(recordTypeSQLCatalog, catalogLSN, txID, previousLSN, encodedPayload{bytes: catalog}))
	commitLSN := e.nextLSN()
	frames = append(frames, e.makeTxCommitFrame(commitLSN, txID, catalogLSN))

	written, err := e.appendTransactionLocked(frames)
	if err != nil {
		if isAmbiguousWriteError(err) {
			e.disableWrites()
		}
		return err
	}
	if err := e.syncWALLocked(); err != nil {
		e.disableWrites()
		return err
	}

	e.recordPendingCommitLocked()
	for i, config := range configs {
		e.applyCollectionConfig(config.Name, config.Config, frames[i+1].Header.LSN)
	}
	e.applySQLCatalog(catalog, commitLSN)
	e.markDirtyLocked(written, len(configs)+1)
	return nil
}

func (e *Engine) applySQLCatalog(data []byte, lsn uint64) {
	e.catalogData = data
	e.catalogDirty = false
	e.state.SQLCatalogData = data
	e.state.SQLCatalogLSN = lsn
}
