package libravdb

import "strconv"

// SQL row writes can retain integer columns as decimal strings. Restore
// their declared type on the query's private binding, never on the shared
// record. The same key in an adjacent table can have a different type.
func (q *cypherMultiPathQuery) integerColumns(owner string) []string {
	if keys, ok := q.integerKeys[owner]; ok {
		return keys
	}
	var keys []string
	if c, err := q.db.GetCollection(owner); err == nil {
		keys = graphIntegerColumns(c)
	}
	if q.integerKeys == nil {
		q.integerKeys = make(map[string][]string)
	}
	q.integerKeys[owner] = keys
	return keys
}

func graphIntegerColumns(c *Collection) []string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	var keys []string
	if c.config == nil {
		return nil
	}
	for key, typ := range c.config.MetadataSchema {
		if key != "id" && (typ == IntField || typ == BigIntField) {
			keys = append(keys, key)
		}
	}
	return keys
}

func (q *cypherMultiPathQuery) bindIntegers(row *virtualSQLRow, base int) {
	if q.tableLabels == nil {
		return
	}
	for i := base; i < len(row.Scopes); i++ {
		s := &row.Scopes[i]
		if s.CypherNode != 0 {
			q.restoreIntegers(s.CypherNode, s.Values)
		}
	}
}

func (q *cypherMultiPathQuery) restoreIntegers(node uint64, values map[string]any) {
	for _, key := range q.integerColumns(q.graphOwnerName(node)) {
		if text, ok := values[key].(string); ok {
			if n, err := strconv.ParseInt(text, 10, 64); err == nil {
				values[key] = n
			}
		}
	}
}

func (q *cypherMultiPathQuery) integerKey(key string) bool {
	for _, name := range q.integerColumns(q.collectionName) {
		if name == key {
			return true
		}
	}
	return false
}
