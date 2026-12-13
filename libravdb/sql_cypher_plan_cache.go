package libravdb

import (
	"bytes"
	"slices"

	"github.com/xDarkicex/lexer/parser"
)

type cypherCachedPlan struct {
	generation      uint64
	stages          []cypherMultiPathStage
	pathColumns     []int
	vertices, edges []parser.NodeRef
	keys            map[string]struct{}
}

// Parameterized MATCH properties are lowered to concrete traversal values.
// They stay outside this cache until those slots can be rebound per execution.
func (q *cypherMultiPathQuery) cypherPlanCacheKey() (string, bool) {
	if q.mixedRead != nil || q.db.sqlPlanCache == nil || q.doc.Explain || len(q.doc.MergeStmts) != 0 || len(q.src) > 4096 || bytes.IndexAny(q.src, "$@?") != -1 {
		return "", false
	}
	return string(q.src), true
}

func cloneCypherStages(stages []cypherMultiPathStage) []cypherMultiPathStage {
	// Only the optional row marker is mutated during execution.
	out := slices.Clone(stages)
	for i := range out {
		if match := out[i].match; match != nil {
			copy := *match
			out[i].match = &copy
		}
	}
	return out
}

func (c *sqlPlanCache) findCypher(key string, generation uint64) (cypherCachedPlan, bool) {
	c.mu.RLock()
	plan, ok := c.cypherEntries[key]
	c.mu.RUnlock()
	return plan, ok && plan.generation == generation
}

func (c *sqlPlanCache) storeCypher(key string, plan cypherCachedPlan) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cypherEntries == nil {
		c.cypherEntries = make(map[string]cypherCachedPlan)
	}
	if _, exists := c.cypherEntries[key]; !exists && len(c.cypherEntries) >= min(c.maxEntries, 64) {
		for oldKey := range c.cypherEntries {
			delete(c.cypherEntries, oldKey)
			break
		}
	}
	c.cypherEntries[key] = plan
}
