package simd

//go:generate go -C gen run generate.go -pkg simd -out ../distance_amd64.s -stubs ../stub_amd64.go
//go:generate go -C gen run generate_masks.go -pkg simd -out ../masks_amd64.s -stubs ../masks_stub_amd64.go
