.text
.p2align 2
.globl _ct_cmov_buf32_repaired
_ct_cmov_buf32_repaired:
    mov x8, #0
1:
    add x9, x0, x8
    add x10, x1, x8
    ldrb w11, [x9]
    ldrb w12, [x10]
    tst x2, #1
    csel w11, w11, w12, eq
    strb w11, [x9]
    add x8, x8, #1
    cmp x8, #32
    b.ne 1b
    ret
