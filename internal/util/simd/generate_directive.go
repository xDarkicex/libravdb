package simd

//go:generate go run generate.go -out distance_amd64.s -stubs stub_amd64.go
//go:generate go run generate_masks.go -out masks_amd64.s -stubs masks_stub_amd64.go
