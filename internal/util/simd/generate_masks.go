//go:build ignore

package main

import (
	. "github.com/mmcloughlin/avo/build"
	"github.com/mmcloughlin/avo/operand"
)

func main() {
	TEXT("compareInt64AVX2", NOSPLIT, "func(values *[8]int64, threshold int64) (gt, eq uint32)")
	Pragma("noescape")
	base := Load(Param("values"), GP64())
	threshold := Load(Param("threshold"), GP64())
	t := YMM()
	VMOVQ(threshold, t.AsX())
	VPBROADCASTQ(t.AsX(), t)
	var lo [2]operand.Op
	for lane := 0; lane < 2; lane++ {
		x, g, e := YMM(), YMM(), YMM()
		VMOVDQU(operand.Mem{Base: base, Disp: lane * 32}, x)
		VPCMPGTQ(t, x, g)
		VPCMPEQQ(t, x, e)
		for j, v := range []operand.Op{g, e} {
			m := GP32()
			VMOVMSKPD(v, m)
			if lane == 0 {
				lo[j] = m
				continue
			}
			SHLL(operand.Imm(4), m)
			ORL(lo[j], m)
			Store(m, ReturnIndex(j))
		}
	}
	VZEROUPPER()
	RET()
	Generate()
}
