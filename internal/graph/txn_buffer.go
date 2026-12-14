package graph

import "github.com/xDarkicex/libravdb/internal/storage"

// TxnBuffer belongs to one serialized session. No Txn, collection view or
// staged slice from it may escape that session or survive Reset.
type TxnBuffer struct {
	primary Txn
	log     txnMutations
}

// Reset is called only after rollback or synchronous commit (including WAL
// publication). Keep the flat add buffer, dropping every reference in it.
func (b *TxnBuffer) Reset() {
	var adds []storage.GraphEdgeOp
	if cap(b.log.adds) <= 4096 {
		adds = b.log.adds[:0]
		clear(adds[:cap(adds)])
	}
	b.primary = Txn{}
	b.log = txnMutations{adds: adds}
}

// BeginBufferedTxn uses a fresh transaction identity even when reusing space.
// A savepoint rewind can replace the active handle before the epoch ends.
func (g *graphStore) BeginBufferedTxn(collection string, b *TxnBuffer) *Txn {
	if b.primary.txnMutations != nil {
		return g.BeginTxnFor(collection)
	}
	return g.beginTxnFor(collection, b, true)
}
