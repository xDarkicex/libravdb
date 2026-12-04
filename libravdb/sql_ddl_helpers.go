package libravdb

import (
	"fmt"
	"strings"

	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func validateDDLUniqueColumns(tableName string, uc optimizer.DDLUniqueConstraint, cols []struct {
	Name            string
	Type            string
	VectorDimension uint32
	Flags           uint16
}) error {
	if len(uc.Columns) == 0 {
		return fmt.Errorf("UNIQUE constraint %q requires at least one column", uc.Name)
	}
	seen := make(map[string]struct{}, len(uc.Columns))
	for _, name := range uc.Columns {
		lower := strings.ToLower(name)
		if _, dup := seen[lower]; dup {
			return fmt.Errorf("duplicate column %q in UNIQUE constraint %q", name, uc.Name)
		}
		seen[lower] = struct{}{}
		if !ddlColumnExistsNonVector(name, cols) {
			return fmt.Errorf("UNIQUE constraint column %q does not exist or is VECTOR in table %q", name, tableName)
		}
	}
	return nil
}

func ddlColumnExistsNonVector(name string, cols []struct {
	Name            string
	Type            string
	VectorDimension uint32
	Flags           uint16
}) bool {
	for _, c := range cols {
		if strings.EqualFold(c.Name, name) {
			return c.VectorDimension == 0 && !strings.EqualFold(c.Type, "VECTOR")
		}
	}
	return false
}
