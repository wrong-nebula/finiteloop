#include <arm_neon.h>
#include <stdint.h>

/* Apple Silicon M1/M2/M3/M4 all implement ARMv8.2-A FEAT_SHA3 (`xar.2d`, `eor3.16b`,
 * `bcax.16b`, `rax1.2d`). Even under `-mcpu=apple-m1 -O2`, Apple Clang 16 fails to lower
 * standard 64-bit XOR+rotate and Keccak theta/chi patterns into FEAT_SHA3 instructions.
 */
void keccak_theta_chi_x2(const uint64_t in[8], uint64_t out[8]) {
    uint64x2_t v0 = vld1q_u64(in + 0);
    uint64x2_t v1 = vld1q_u64(in + 2);
    uint64x2_t v2 = vld1q_u64(in + 4);
    uint64x2_t v3 = vld1q_u64(in + 6);

    uint64x2_t rot1 = vsliq_n_u64(vshrq_n_u64(v1, 63), v1, 1);
    uint64x2_t d0 = veorq_u64(v0, rot1);
    uint64x2_t c0 = veorq_u64(v3, vbicq_u64(v2, d0));

    uint64x2_t rot2 = vsliq_n_u64(vshrq_n_u64(v2, 63), v2, 1);
    uint64x2_t d1 = veorq_u64(v1, rot2);
    uint64x2_t c1 = veorq_u64(v0, vbicq_u64(v3, d1));

    vst1q_u64(out + 0, d0);
    vst1q_u64(out + 2, c0);
    vst1q_u64(out + 4, d1);
    vst1q_u64(out + 6, c1);
}
