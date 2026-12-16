package libravdb

import (
	"context"
	"math/bits"
)

type packedGraph struct {
	ids             []uint64
	out             [][]int
	in              [][]int
	measured, dense bool
}

func (e *Executor) packGraph(ctx context.Context, g Graph, name string, rows []Record, p EdgePlan) *packedGraph {
	b := &packedGraph{ids: make([]uint64, len(rows)), out: make([][]int, len(rows))}
	idx := make(map[uint64]int, len(rows))
	for i, r := range rows {
		id, err := e.db.GetNodeID(ctx, name, r.ID)
		if err != nil {
			return nil
		}
		idx[id] = i
		b.ids[i] = id
	}
	if len(idx) != len(rows) {
		return nil
	}
	count := 0
	for i, id := range b.ids {
		views, err := graphPatternNeighbors(g, id, p.Dir)
		if err != nil {
			return nil
		}
		for _, v := range views {
			if !p.MatchesWithProperties(v.Edge, v.Properties) {
				continue
			}
			j, ok := idx[v.Edge.Target]
			if !ok {
				return nil
			}
			count++
			if count > 1<<20 {
				return nil
			}
			b.out[i] = append(b.out[i], j)
		}
	}
	// Building a transpose costs several full scans. Amortize across batches.
	b.measured = len(rows) < 1024
	return b
}

// One bit per origin. Before min, a later walk to the same vertex can still
// change acceptance. From min onward the earliest arrival dominates.
func (b *packedGraph) walk(ctx context.Context, start, end, lower, upper int, visit func(int, int, uint64)) ([]uint64, error) {
	n := len(b.out)
	cur, next, seen := make([]uint64, n), make([]uint64, n), make([]uint64, n)
	for i := start; i < end; i++ {
		cur[i] = 1 << uint(i-start)
	}
	for d := 0; d <= upper; d++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		count, active := 0, 0
		for i, m := range cur {
			if d >= lower {
				m &^= seen[i]
				seen[i] |= m
				cur[i] = m
			}
			if m == 0 {
				continue
			}
			count += bits.OnesCount64(m)
			if visit != nil && d >= lower {
				visit(d, i, m)
			}
			active++
		}
		if count == 0 {
			break
		}
		trackSQLGraphExpansion(ctx, count)
		if d == upper {
			break
		}
		if active > n/2 && n >= 64 && !b.measured {
			b.measured = true
			total := 0
			for _, row := range b.out {
				total += len(row)
			}
			b.dense = total >= n*16
			if b.dense {
				b.in = make([][]int, n)
				indices := make([]int, n)
				for _, row := range b.out {
					for _, j := range row {
						indices[j]++
					}
				}
				data := make([]int, total)
				for i, k := range indices {
					b.in[i] = data[:0:k]
					data = data[k:]
				}
				for i, row := range b.out {
					for _, j := range row {
						b.in[j] = append(b.in[j], i)
					}
				}
			}
		}
		if b.dense && active > n/2 {
			full := uint64(1)<<uint(end-start) - 1
			for j, row := range b.in {
				m := seen[j]
				for _, i := range row {
					if m == full {
						break
					}
					m |= cur[i]
				}
				next[j] = m &^ seen[j]
			}
		} else {
			for i, m := range cur {
				if m != 0 {
					for _, j := range b.out[i] {
						next[j] |= m
					}
				}
			}
		}
		clear(cur)
		cur, next = next, cur
	}
	return seen, nil
}
