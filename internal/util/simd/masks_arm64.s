#include "textflag.h"

// func compareInt64NEON(values *[8]int64, threshold int64) (masks uint16)
TEXT ·compareInt64NEON(SB), NOSPLIT, $0-18
	MOVD	values+0(FP), R0
	MOVD	threshold+8(FP), R1
	VLD1	(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VDUP	R1, V4.D2
	MOVD	$0x8040201008040201, R2
	VDUP	R2, V5.D2

	// Go's assembler lacks vector CMGT. Compare signed lanes against V4.
	WORD	$0x4ee43406 // CMGT V6.2D, V0.2D, V4.2D
	WORD	$0x4ee43427 // CMGT V7.2D, V1.2D, V4.2D
	WORD	$0x4ee43448 // CMGT V8.2D, V2.2D, V4.2D
	WORD	$0x4ee43469 // CMGT V9.2D, V3.2D, V4.2D
	VCMEQ	V4.D2, V0.D2, V0.D2
	VCMEQ	V4.D2, V1.D2, V1.D2
	VCMEQ	V4.D2, V2.D2, V2.D2
	VCMEQ	V4.D2, V3.D2, V3.D2

	// Each comparison is all ones or zeros. Keep the low half at
	// each step until V0 holds eight GT bytes followed by eight EQ bytes.
	VUZP1	V7.S4, V6.S4, V6.S4
	VUZP1	V9.S4, V8.S4, V8.S4
	VUZP1	V1.S4, V0.S4, V0.S4
	VUZP1	V3.S4, V2.S4, V2.S4
	VUZP1	V8.H8, V6.H8, V6.H8
	VUZP1	V2.H8, V0.H8, V0.H8
	VUZP1	V0.B16, V6.B16, V0.B16

	// Weight lane i by 1<<i and sum each group of eight separately.
	VAND	V5.B16, V0.B16, V0.B16
	VADDP	V0.B16, V0.B16, V0.B16
	VADDP	V0.B16, V0.B16, V0.B16
	VADDP	V0.B16, V0.B16, V0.B16
	VMOV	V0.H[0], R0
	MOVH	R0, masks+16(FP)
	RET
