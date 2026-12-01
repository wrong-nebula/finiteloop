#include <stdint.h>

/* 32-byte conditional swap (two 32B halves of a 64B buffer).
 * Apple Clang 16 -O2 compiles this with secret-independent `csel` / NEON `bsl.16b` (148B).
 * Upgrading to -O3 triggers LoopUnswitch, inserting `tbnz w2, #0` (secret-dependent branch!)
 * AND bloating the function 7.1x to 1,052B of unrolled scalar byte copies.
 */
uint64_t cswap32(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x3;
    int swap = (int)(x2 & 1ULL);
    for (int i = 0; i < 32; i++) {
        uint8_t a = in_buf[i], b = in_buf[32 + i];
        out_buf[i] = swap ? b : a;
        out_buf[32 + i] = swap ? a : b;
    }
    return (uint64_t)swap;
}
