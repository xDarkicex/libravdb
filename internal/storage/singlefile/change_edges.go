package singlefile

import (
	"runtime"

	"github.com/xDarkicex/memory"
)

// Change snapshots, including backups, can outlive the engine. As with
// mapped snapshot pages the last reader owns the backing memory. Only
// fixed-width columns go into the arena, never strings or Go pointers.
type edgeChanges struct {
	src, dst []uint64
	kind     []byte
}

func newEdgeChanges(n int) *edgeChanges {
	if n < 4096 {
		return nil
	}
	a, err := memory.NewArena(17*uint64(n)+192, 64)
	if err != nil {
		return nil
	}
	p := new(edgeChanges)
	p.src, err = memory.ArenaSliceUninitialized[uint64](a, n)
	if err == nil {
		p.dst, err = memory.ArenaSliceUninitialized[uint64](a, n)
	}
	if err == nil {
		p.kind, err = memory.ArenaSliceUninitialized[byte](a, n)
	}
	if err != nil {
		_ = a.Free()
		return nil
	}
	runtime.AddCleanup(p, func(a *memory.Arena) { _ = a.Free() }, a)
	return p
}

// before counts scalar mutations preceding this run. Frame LSNs are
// consecutive within a block, including when the block spans feed pages.
type changeRun struct {
	columns          *edgeChanges
	name             string
	first            uint64
	before, start, n int
}

func (r changeRun) at(j int) changeMutation {
	p := r.columns
	i := r.start + j
	m := changeMutation{LSN: r.first + uint64(j), Collection: r.name, Operation: "edge_add", Source: p.src[i], Target: p.dst[i], Kind: p.kind[i]}
	runtime.KeepAlive(p)
	return m
}
func (s *stagedChangeCommit) addRun(p *edgeChanges, b edgeColumns, lsn uint64) {
	s.runs = append(s.runs, changeRun{p, b.name, lsn, len(s.Rows), len(p.src), b.n})
	for i := 0; i < b.n; i++ {
		row := b.row(i)
		p.src = append(p.src, row.Src)
		p.dst = append(p.dst, row.Tgt)
		p.kind = append(p.kind, row.Kind)
	}
	s.edgeCount += b.n
}

func (rows *changeColumns) appendStaged(s stagedChangeCommit) {
	if s.puts != nil {
		rows.appendPuts(s.puts)
		return
	}
	pos := 0
	for _, r := range s.runs {
		rows.appendMutations(s.Rows[pos:r.before])
		pos = r.before
		// Only full blocks are immutable. Complete the preceding partial
		// block and leave a writable suffix for the next commit.
		for r.n > 0 {
			n := min(r.n, changeBlockRows-rows.tail%changeBlockRows)
			if n == changeBlockRows {
				block := r
				block.n = n
				rows.blocks = append(rows.blocks, &changeBlock{edges: &block})
				rows.tail += n
			} else {
				for i := 0; i < n; i++ {
					rows.appendMutations([]changeMutation{r.at(i)})
				}
			}
			r.start += n
			r.first += uint64(n)
			r.n -= n
		}
	}
	rows.appendMutations(s.Rows[pos:])
}
