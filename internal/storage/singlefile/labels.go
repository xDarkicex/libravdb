package singlefile

import "strings"

// Repeated labels are common on vector rows. Bound both the number and
// size of retained strings, even for high-cardinality or deleted data.
const maxLabels = 256

type labelKey struct{ field, value string }
type labelCache map[labelKey]map[string]any

// intern is called only during private recovery or under the engine write
// lock. Committed maps are immutable, just like archived versions. Updates
// replace the map and public reads still receive their own mutable copies.
func (cache *labelCache) intern(metadata map[string]any) map[string]any {
	if len(metadata) != 1 {
		return metadata
	}
	for field, v := range metadata {
		value, ok := v.(string)
		if !ok || len(field) > 64 || len(value) > 128 {
			return metadata
		}
		if hit := (*cache)[labelKey{field, value}]; hit != nil {
			return hit
		}
		if len(*cache) == maxLabels {
			return metadata
		}
		if *cache == nil {
			*cache = make(labelCache)
		}
		// Never share a caller's map or pin a large backing string.
		key := labelKey{strings.Clone(field), strings.Clone(value)}
		private := map[string]any{key.field: key.value}
		(*cache)[key] = private
		return private
	}
	return metadata
}
