package singlefile

import (
	"maps"
	"slices"
	"sort"
)

// Consolidate into one immutable root. Existing extents are addressed by
// their original data-region base, independent of the new chunk location.
// A legacy chain can have overlapping ranges, so merge it once, newest first.
func (d *demandView) consolidate(r *pagedRun) error {
	dirs := d.directories
	if len(dirs) == 0 {
		return nil
	}
	r.Start, r.Base = d.end(), d.LSN
	var graph []runGraph
	var tombstones []uint64
	for i := len(dirs) - 1; i >= 0; i-- {
		prev := dirs[i]
		if len(prev.GraphPages) > 0 {
			r.GraphPages = append(r.GraphPages, prev.GraphPages...)
		} else {
			graph = append(graph, prev.Graph...)
		}
		tombstones = append(tombstones, prev.Tombstones...)
	}
	r.Graph = append(graph, r.Graph...)
	r.Tombstones = append(tombstones, r.Tombstones...)
	for name, c := range r.Collections {
		holes := make(map[uint32]bool)
		for i := len(dirs) - 1; i >= 0; i-- {
			prev := dirs[i].Collections[name]
			for _, ord := range prev.Holes {
				holes[ord] = true
			}
		}
		if len(dirs) == 1 {
			old := dirs[0]
			keys := slices.Sorted(maps.Keys(c.Rows))
			for _, p := range old.Collections[name].Pages {
				i := sort.SearchStrings(keys, p.First)
				if i == len(keys) || keys[i] > p.Last {
					c.Pages = append(c.Pages, p)
					continue
				}
				rows, err := old.page(d, p)
				if err != nil {
					return err
				}
				for id, v := range rows {
					if _, changed := c.Rows[id]; !changed {
						c.Rows[id] = v
					}
				}
			}
		} else {
			rows, err := d.changedRows(name)
			if err != nil {
				return err
			}
			maps.Copy(rows, c.Rows)
			c.Rows = rows
		}
		for _, ord := range c.Holes {
			holes[ord] = true
		}
		for _, v := range c.Rows {
			if !v.Deleted {
				delete(holes, v.Ordinal)
			}
		}
		c.Holes = slices.Sorted(maps.Keys(holes))
		r.Collections[name] = c
	}
	return nil
}
