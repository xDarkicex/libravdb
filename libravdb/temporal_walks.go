package libravdb

import (
	"context"
	"fmt"
	"math"
)

func addWalkCount(a, b int64) (int64, error) {
	if b > math.MaxInt64-a {
		return 0, fmt.Errorf("walk count exceeds BIGINT")
	}
	return a + b, nil
}

// At the start of each tick counts contains only nonempty walks ending
// strictly earlier. Every edge from the origin also starts one new walk.
// Delaying writes until the tick ends prevents same-time chaining.
func aggregateWalks(ctx context.Context, rows []virtualSQLRow, origin string, b *mixedGraphRead, reach bool) ([]virtualSQLRow, error) {
	links, err := timedLinks(ctx, rows, b, false)
	if err != nil {
		return nil, err
	}
	counts := make(map[string]int64)
	pending := make(map[string]int64)
	var touched, targets []string
	for i := 0; i < len(links); {
		tick := links[i].at
		for i < len(links) && links[i].at == tick {
			if err := b.charge(ctx, 1); err != nil {
				return nil, err
			}
			e := links[i]
			i++
			if reach {
				if (e.src == origin || counts[e.src] != 0) && counts[e.dst] == 0 && pending[e.dst] == 0 {
					touched = append(touched, e.dst)
					pending[e.dst] = 1
				}
				continue
			}
			n := counts[e.src]
			if e.src == origin {
				n, err = addWalkCount(n, 1)
				if err != nil {
					return nil, err
				}
			}
			if n == 0 {
				continue
			}
			if pending[e.dst] == 0 {
				touched = append(touched, e.dst)
			}
			pending[e.dst], err = addWalkCount(pending[e.dst], n)
			if err != nil {
				return nil, err
			}
		}
		for _, id := range touched {
			if counts[id] == 0 {
				targets = append(targets, id)
			}
			counts[id], err = addWalkCount(counts[id], pending[id])
			if err != nil {
				return nil, err
			}
			delete(pending, id)
		}
		touched = touched[:0]
	}
	out := make([]virtualSQLRow, 0, len(targets))
	for _, id := range targets {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		values := map[string]any{"target": id}
		if !reach {
			values["walk_count"] = counts[id]
		}
		out = append(out, virtualSQLRow{ID: id, Values: values})
	}
	return out, nil
}

// Track only nonzero coefficients of the truncated walk polynomial.
// The degree-zero seed never appears in the result.
type walkTerm struct {
	target string
	hops   int64
}

func hopCounts(ctx context.Context, rows []virtualSQLRow, origin string, depth int64, b *mixedGraphRead) ([]virtualSQLRow, error) {
	links, err := timedLinks(ctx, rows, b, false)
	if err != nil {
		return nil, err
	}
	seed := walkTerm{origin, 0}
	counts := map[walkTerm]int64{seed: 1}
	terms := map[string][]walkTerm{origin: {seed}}
	pending := make(map[walkTerm]int64)
	var touched, order []walkTerm
	for i := 0; i < len(links); {
		tick := links[i].at
		for i < len(links) && links[i].at == tick {
			e := links[i]
			i++
			if err := b.charge(ctx, 1); err != nil {
				return nil, err
			}
			for _, prev := range terms[e.src] {
				if err := b.charge(ctx, 1); err != nil {
					return nil, err
				}
				next := walkTerm{e.dst, prev.hops + 1}
				if pending[next] == 0 {
					touched = append(touched, next)
				}
				pending[next], err = addWalkCount(pending[next], counts[prev])
				if err != nil {
					return nil, err
				}
			}
		}
		for _, key := range touched {
			if counts[key] == 0 {
				order = append(order, key)
				if key.hops < depth {
					terms[key.target] = append(terms[key.target], key)
				}
			}
			counts[key], err = addWalkCount(counts[key], pending[key])
			if err != nil {
				return nil, err
			}
			delete(pending, key)
		}
		touched = touched[:0]
	}
	out := make([]virtualSQLRow, 0, len(order))
	for _, key := range order {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		out = append(out, virtualSQLRow{ID: key.target, Values: map[string]any{"target": key.target, "hops": key.hops, "walk_count": counts[key]}})
	}
	return out, nil
}
