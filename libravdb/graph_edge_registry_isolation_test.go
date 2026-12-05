package libravdb

import "testing"

// Separate databases may allocate the same numeric edge kind for different
// names; a temporal path must use the queried database's name.
func TestTemporalPathEdgeNameAcrossDatabases(t *testing.T) {
	t.Run("register prior database edge", TestBetaSQLDDLStableEndpointAndEdgeProjectionsNative)
	t.Run("query another database", TestQueryAtLSNGraphTraversalFilterIsolatesIntermediateVertices)
}
