//go:build darwin || freebsd || netbsd || openbsd

package memory

func tryGrowMapping([]byte, int) []byte { return nil }
