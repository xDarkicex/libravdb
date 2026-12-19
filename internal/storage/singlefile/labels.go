package singlefile

import "strings"

// Repeated labels are common on vector rows. Bound both the number and
// size of retained strings, even for high-cardinality or deleted data.
const maxLabels = 256

type labelKey struct{ field, value string }
type labelCache struct {
	ids     map[labelKey]uint16
	entries []cachedLabel
}

// A one-based slot fits in the record header padding. Retain the boxed
// string once per label so reads need neither map iteration nor reboxing.
type cachedLabel struct {
	field    string
	value    any
	metadata map[string]any
}

// intern is called only during private recovery or under the engine write
// lock. Committed maps are immutable, just like archived versions. Updates
// replace the map and public reads still receive their own mutable copies.
func (cache *labelCache) intern(metadata map[string]any) (map[string]any, uint16) {
	if len(metadata) != 1 {
		return metadata, 0
	}
	for field, v := range metadata {
		value, ok := v.(string)
		if !ok || len(field) > 64 || len(value) > 128 {
			return metadata, 0
		}
		if hit := cache.ids[labelKey{field, value}]; hit != 0 {
			return cache.entries[hit-1].metadata, hit
		}
		if len(cache.entries) == maxLabels {
			return metadata, 0
		}
		if cache.ids == nil {
			cache.ids = make(map[labelKey]uint16)
		}
		// Never share a caller's map or pin a large backing string.
		key := labelKey{strings.Clone(field), strings.Clone(value)}
		entry := cachedLabel{field: key.field, value: key.value}
		entry.metadata = map[string]any{entry.field: entry.value}
		cache.entries = append(cache.entries, entry)
		slot := uint16(len(cache.entries))
		cache.ids[key] = slot
		return entry.metadata, slot
	}
	return metadata, 0
}
