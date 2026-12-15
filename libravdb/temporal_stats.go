package libravdb

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strconv"
)

type observation struct {
	tick     int64
	instant  any
	metric   float64
	integer  int64
	integral bool
}

func (s observation) measurement() any {
	if s.integral {
		return s.integer
	}
	return s.metric
}

func elapsedTicks(start, end int64) (int64, error) {
	if end < start || (start < 0 && end > math.MaxInt64+start) {
		return 0, fmt.Errorf("invalid or overflowing temporal interval")
	}
	return end - start, nil
}

func temporalNumber(value any) (float64, error) {
	n, ok := scalarNumber(value)
	if s, isString := value.(string); isString {
		var err error
		n, err = strconv.ParseFloat(s, 64)
		ok = err == nil
	}
	if !ok || math.IsNaN(n) || math.IsInf(n, 0) {
		return 0, fmt.Errorf("expected finite metric")
	}
	return n, nil
}

// Observations are grouped by entity. Matched state is held until the next
// sample or the explicit horizon. Missing before/after observations stay null.
func summarizeObservations(ctx context.Context, rows []virtualSQLRow, bound any, impact bool) ([]virtualSQLRow, error) {
	var axis temporalAxis
	point, err := axis.tick(bound)
	if err != nil {
		return nil, err
	}
	groups := map[string][]observation{}
	var ids []string
	for _, r := range rows {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		key, _ := r.lookup("", "entity")
		id, _ := key.(string)
		if id == "" {
			return nil, fmt.Errorf("expected nonempty entity")
		}
		instant, _ := r.lookup("", "event_time")
		tick, err := axis.tick(instant)
		if err != nil {
			return nil, err
		}
		if !impact && tick > point {
			continue
		}
		sample := observation{tick: tick, instant: instant}
		if impact {
			v, _ := r.lookup("", "metric")
			if _, floating := v.(float64); !floating {
				sample.integer, sample.integral = toInt64(v)
			}
			sample.metric, err = temporalNumber(v)
			if err != nil {
				return nil, err
			}
		} else {
			v, _ := r.lookup("", "matched")
			if flag, ok := v.(bool); ok {
				if flag {
					sample.metric = 1
				}
			} else {
				sample.metric, err = temporalNumber(v)
				if err != nil || (sample.metric != 0 && sample.metric != 1) {
					return nil, fmt.Errorf("matched must be boolean or 0/1")
				}
			}
		}
		if _, ok := groups[id]; !ok {
			ids = append(ids, id)
		}
		groups[id] = append(groups[id], sample)
	}
	out := make([]virtualSQLRow, 0, len(ids))
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		g := groups[id]
		sort.Slice(g, func(i, j int) bool { return g[i].tick < g[j].tick })
		values := map[string]any{"entity": id}
		var first, last any
		var duration, changes int64
		var before, after *observation
		for i, s := range g {
			if i > 0 && s.tick == g[i-1].tick {
				return nil, fmt.Errorf("duplicate observation time for %q", id)
			}
			if impact {
				if s.tick < point {
					before = &g[i]
				} else if after == nil {
					after = &g[i]
				}
				continue
			}
			if i > 0 && g[i-1].metric != s.metric {
				changes++
			}
			if s.metric == 1 {
				if first == nil {
					first = s.instant
				}
				last = s.instant
				stop := point
				if i+1 < len(g) {
					stop = g[i+1].tick
				}
				span, err := elapsedTicks(s.tick, stop)
				if err != nil || duration > math.MaxInt64-span {
					return nil, fmt.Errorf("state duration overflow")
				}
				duration += span
			}
		}
		if impact {
			values["before_value"], values["after_value"], values["delta"] = nil, nil, nil
			if before != nil {
				values["before_value"] = before.measurement()
			}
			if after != nil {
				values["after_value"] = after.measurement()
			}
			if before != nil && after != nil {
				if before.integral && after.integral {
					a, b := after.integer, before.integer
					if b < 0 && a > math.MaxInt64+b || b > 0 && a < math.MinInt64+b {
						return nil, fmt.Errorf("integer impact delta overflow")
					}
					values["delta"] = a - b
				} else {
					delta := after.metric - before.metric
					if math.IsInf(delta, 0) {
						return nil, fmt.Errorf("impact delta overflow")
					}
					values["delta"] = delta
				}
			}
		} else {
			values["first_matched_at"], values["last_matched_at"] = first, last
			values["time_in_state"], values["change_count"] = duration, changes
			values["stability_score"] = 1 - float64(changes)/float64(max(1, len(g)-1))
		}
		out = append(out, virtualSQLRow{ID: id, Values: values})
	}
	return out, nil
}
