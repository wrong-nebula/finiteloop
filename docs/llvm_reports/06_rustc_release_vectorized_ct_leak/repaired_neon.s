.text
.p2align 2
.globl _ct_cmov_xor32_repaired_neon
_ct_cmov_xor32_repaired_neon:
    and     w8, w2, #0x1
    neg     w8, w8
    dup.16b v4, w8
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x1]
    bsl.16b v4, v2, v0
    dup.16b v5, w8
    bsl.16b v5, v3, v1
    stp     q4, q5, [x0]
    ret
