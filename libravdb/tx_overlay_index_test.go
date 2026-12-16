package libravdb

import (
	"reflect"
	"testing"
)

func TestIndexedOverlayMatchesShortLog(t *testing.T) {
	indexed := &transaction{}
	short := &transaction{}
	for i := 0; i < 62; i++ {
		indexed.ops = append(indexed.ops, txMutation{collection: "other", id: "a", kind: txMutationDelete})
	}
	for step, op := range []txMutation{
		{collection: "c", id: "a", kind: txMutationInsert, metadata: map[string]interface{}{"x": "first"}},
		{collection: "c", id: "a", kind: txMutationUpdate, metadata: map[string]interface{}{"y": "second"}},
		{collection: "c", oldID: "a", id: "b", kind: txMutationRename},
		{collection: "c", id: "a", kind: txMutationUpsert},
		{collection: "c", id: "b", kind: txMutationDelete},
	} {
		indexed.ops = append(indexed.ops, op)
		short.ops = append(short.ops, op)
		for _, id := range []string{"a", "b", "missing"} {
			base := Record{ID: id}
			got, want := indexed.overlayRecord("c", id, base), short.overlayRecord("c", id, base)
			rows := map[string]Record{id: base}
			indexed.overlayConflictIDs("c", rows)
			if !reflect.DeepEqual(rows[id], want) {
				t.Fatalf("batch step %d key %s: got %#v, want %#v", step, id, rows[id], want)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("step %d key %s: got %#v, want %#v", step, id, got, want)
			}
		}
	}
}
