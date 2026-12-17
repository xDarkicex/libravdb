package storage

// GraphNumbers is caller-owned. No borrowed storage survives the read lock.
// Float lanes contain IEEE-754 binary64 bits, integer lanes are exact int64.
type GraphNumbers struct {
	IDs           [8]string
	Nodes         [8]uint64
	Values        [8]int64
	Valid, Floats uint8
}

type GraphNumberReader interface {
	ReadGraphNumbers(collection, key string, snapshot uint64, dst *GraphNumbers, n int)
}
