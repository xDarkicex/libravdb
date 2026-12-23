package storage

// PrimaryPages exposes point probes on the latest checkpoint without
// reconstructing the tree. Full tree restoration first reconciles the base
// image, then applies checkpoint changes and finally the live WAL overlay.
type PrimaryPages struct {
	BaseCount, Count   int
	Image              func() ([]byte, error)
	BaseLookup, Lookup func(string) (ordinal, version uint32, node uint64, err error)
	VisitChanges       func(func(id string, ordinal, version uint32, node uint64, deleted bool)) error
}
