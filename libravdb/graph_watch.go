package libravdb

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

// WatchGraph runs a read-only MATCH body against committed snapshots after
// baseline. The callback receives a checkpoint and a batch of projected
// additions/removals, including empty batches for unrelated commits.
// It runs synchronously, outside storage locks. Persist the checkpoint after
// handling the entire batch. Cancel ctx or return an error to stop.
func (db *Database) WatchGraph(ctx context.Context, baseline uint64, query string, params QueryParams, config *SessionConfig, poll time.Duration, emit func(uint64, *SearchResults) error) error {
	if baseline == 0 || poll <= 0 || emit == nil {
		return fmt.Errorf("expected a baseline, positive poll interval and callback")
	}
	if _, pinned := querySnapshotLSN(ctx); pinned || epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil {
		return ErrEpochSnapshotMismatch
	}
	if db.config.cypherMultiPathWork <= 0 {
		return catalog.ErrMultiPathSourceUnsupported
	}
	if config != nil && config.GraphTraversalFilter != nil {
		ctx = context.WithValue(ctx, graphTraversalFilterKey{}, config.GraphTraversalFilter)
	}
	src, ok := sqlparse.GraphSelect([]byte(strings.TrimSuffix(strings.TrimSpace(query), ";")), "")
	if !ok {
		return fmt.Errorf("expected a read-only MATCH with named projections")
	}
	h := sqlparse.GraphHistory{Select: src, Changes: true}
	reader, err := db.changeReader()
	if err != nil {
		return err
	}
	bound := optimizer.NewParameterSet(params)
	ticker := time.NewTicker(poll)
	defer ticker.Stop()
	for initial := true; ; initial = false {
		if err := ctx.Err(); err != nil {
			return err
		}
		latest, err := db.LatestCommitLSN(ctx)
		if err != nil {
			return err
		}
		if latest < baseline {
			return fmt.Errorf("checkpoint is ahead of database")
		}
		if initial || latest > baseline {
			work := db.config.cypherMultiPathWork
			rows, err := db.readGraphHistory(ctx, h, baseline, latest, &work, bound, params, config, reader)
			if err != nil {
				return err
			}
			if latest > baseline {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := emit(latest, rows); err != nil {
					return err
				}
				baseline = latest
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}
