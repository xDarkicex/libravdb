package btree

import "testing"

func TestCursorDeletedPivot(t *testing.T) {
	tree := newTestTree(t)
	_, seed := makeSequentialPairs("k", 5, 1)
	commitDelta(t, tree, seed, nil)
	forward, reverse := tree.Seek(seed[2].Key), tree.SeekLast()
	defer forward.Close()
	defer reverse.Close()
	reverse.Prev()
	prior := string(reverse.Key())
	reverse.Prev()
	commitDelta(t, tree, nil, [][]byte{seed[2].Key})
	if got := string(reverse.Key()); got == prior {
		t.Fatalf("reverse cursor repeated %q after deletion", got)
	}
	if !reverse.Prev() || string(reverse.Key()) != string(seed[1].Key) {
		t.Fatal("lost predecessor")
	}
	if !forward.Next() || string(forward.Key()) != string(seed[3].Key) {
		t.Fatal("lost successor")
	}
}
