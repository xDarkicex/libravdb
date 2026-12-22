package singlefile

import (
	"errors"
	"hash/crc32"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestDemandPageChecksums(t *testing.T) {
	for _, kind := range []string{"primary", "ordinal", "reverse", "graph"} {
		t.Run(kind, func(t *testing.T) {
			data := make([]byte, 256)
			span := extent{Size: 256, CRC: crc32.Checksum(data, castagnoli)}
			d := &demandView{index: &pageRegion{data: data}}
			d.Collections = map[string]*pagedCollection{"c": {Primary: []leaf{{"a", span}}, Ordinals: []extent{span}}}
			d.Nodes = []extent{span}
			g := adjacencyPages{d, &graphDirectory{Count: 1}}
			g.dir.Lists[0] = []graphLeaf{{1, 2, span}}
			data[32] = 1
			var err error
			switch kind {
			case "primary":
				_, err = d.lookup("c", "a")
			case "ordinal":
				_, _, err = d.identify(d.Collections["c"].Ordinals, 0)
			case "reverse":
				_, _, err = d.identify(d.Nodes, 1)
			case "graph":
				err = g.VisitEdges(1, false, false, func(uint32, storage.GraphRow) error { t.Fatal("bad edge published"); return nil })
			}
			if !errors.Is(err, ErrPageCorrupt) {
				t.Fatalf("got %v", err)
			}
		})
	}
}
