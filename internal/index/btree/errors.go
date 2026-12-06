package btree

import "errors"

var (
	errKeyTooLarge       = errors.New("btree: key exceeds maximum size")
	errValueTooLarge     = errors.New("btree: entry exceeds page capacity")
	errKeyNotFound       = errors.New("btree: key not found")
	errKeyExists         = errors.New("btree: key already exists")
	errTreeClosed        = errors.New("btree: tree is closed")
	errTreeCorrupt       = errors.New("btree: tree structure is corrupt")
	errPreparedClosed    = errors.New("btree: prepared mutation is closed")
	ErrGenerationChanged = errors.New("btree: generation changed before commit")
	// ErrDeltaNeedsRebuild means the delta was discarded cleanly because its
	// page layout could not represent the mutation.
	ErrDeltaNeedsRebuild = errors.New("btree: index rebuild required")
)
