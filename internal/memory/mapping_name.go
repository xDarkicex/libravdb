package memory

import (
	"fmt"
	"path/filepath"
	"strings"
)

// validateMappingName rejects names that would escape basePath via path
// traversal. Names must be non-empty, single path components, and free of
// reserved names and ".." sequences.
func validateMappingName(name string) error {
	if name == "" {
		return fmt.Errorf("mapping name must not be empty")
	}
	if name == "." || name == ".." {
		return fmt.Errorf("mapping name %q is reserved", name)
	}
	if strings.ContainsAny(name, `/\`) {
		return fmt.Errorf("mapping name %q must not contain path separators", name)
	}
	if filepath.Clean(name) != name {
		return fmt.Errorf("mapping name %q must not contain traversal sequences", name)
	}
	return nil
}
