/*
 * Constant-Time ARM64 NEON FP16 -> Int64 Ozaki Tile Recombination & Barrett mod 3329 Kernel.
 *
 * Consumes exact integer-valued `fp16` (`_Float16`) outputs from Apple Silicon ANE grouped
 * `conv1x1` (`shape = [num_tiles=8, num_slices=3, n_out, n_pos]`, all values proved exact
 * integers in [-2048, +2048] by `verifier/ane_numerics_z3.py`), sums across the 8 tiles using
 * native ARMv8.2-A FP16 NEON `vcvtq_s32_f16` (`fcvtzs`), applies exact base-16 slice weights
 * `16^(s + t)` into `int64_t acc[n_out * n_pos]`, and optionally reduces `mod 3329` via
 * branchless Barrett reduction.
 */

#include <arm_neon.h>
#include <stdint.h>
#include <stddef.h>

/*
 * Accumulate one input slice `s` (whose ANE grouped conv1x1 output `y` has layout
 * `[8 tiles][3 weight slices][M]` where `M = n_out * n_pos`) into `acc[M]`.
 *
 * Exactness invariant (Z3-proved):
 *   - Every fp16 element in `y` is an EXACT integer in [-2048, +2048].
 *   - Summing 8 tiles fits in signed int16/int32 (`|sum| <= 16384`).
 *   - Multiplying by `16^(s+t)` (<= 65536) fits in signed int32 (`<= 2^30`) and int64.
 */
void ozaki_recombine_slice_fp16_neon(
    const __fp16 *__restrict y,
    int64_t *__restrict acc,
    size_t M,
    int input_slice_s
) {
    /*
     * Layout of y: 8 tiles, each tile has 3 weight slices of length M.
     * Tile g (0..7), weight slice t (0..2) starts at offset `(g * 3 + t) * M`.
     * Weight for (s, t) is `16^(s + t) = 1 << (4 * (s + t))`.
     */
    const int sh0 = 4 * (input_slice_s + 0);
    const int sh1 = 4 * (input_slice_s + 1);
    const int sh2 = 4 * (input_slice_s + 2);

    const size_t stride_tile = 3 * M;
    const __fp16 *t0_base = y + 0 * M;
    const __fp16 *t1_base = y + 1 * M;
    const __fp16 *t2_base = y + 2 * M;

    size_t i = 0;
    for (; i + 8 <= M; i += 8) {
        /* Sum 8 exact integer tiles in int16x8_t (max |sum| = 8 * 2048 = 16384 < 32767!) */
        int16x8_t s0 = vdupq_n_s16(0);
        int16x8_t s1 = vdupq_n_s16(0);
        int16x8_t s2 = vdupq_n_s16(0);

        for (size_t g = 0; g < 8; g++) {
            const size_t off = g * stride_tile + i;
            /* Exact integer fp16 -> s16 via native ARMv8.2-A `fcvtzs.8h` (1 instruction!) */
            s0 = vaddq_s16(s0, vcvtq_s16_f16(vld1q_f16(t0_base + off)));
            s1 = vaddq_s16(s1, vcvtq_s16_f16(vld1q_f16(t1_base + off)));
            s2 = vaddq_s16(s2, vcvtq_s16_f16(vld1q_f16(t2_base + off)));
        }

        /* Widen to s32, apply exact bit-shifts 16^(s+t), widen to s64 and accumulate */
        int32x4_t lo0 = vshlq_s32(vmovl_s16(vget_low_s16(s0)), vdupq_n_s32(sh0));
        int32x4_t hi0 = vshlq_s32(vmovl_s16(vget_high_s16(s0)), vdupq_n_s32(sh0));
        int32x4_t lo1 = vshlq_s32(vmovl_s16(vget_low_s16(s1)), vdupq_n_s32(sh1));
        int32x4_t hi1 = vshlq_s32(vmovl_s16(vget_high_s16(s1)), vdupq_n_s32(sh1));
        int32x4_t lo2 = vshlq_s32(vmovl_s16(vget_low_s16(s2)), vdupq_n_s32(sh2));
        int32x4_t hi2 = vshlq_s32(vmovl_s16(vget_high_s16(s2)), vdupq_n_s32(sh2));

        int32x4_t lo = vaddq_s32(vaddq_s32(lo0, lo1), lo2);
        int32x4_t hi = vaddq_s32(vaddq_s32(hi0, hi1), hi2);

        /* Accumulate into int64_t[8] using 4 NEON `vaddw_s32` pairs */
        int64x2_t a0 = vaddw_s32(vld1q_s64(acc + i + 0), vget_low_s32(lo));
        int64x2_t a1 = vaddw_s32(vld1q_s64(acc + i + 2), vget_high_s32(lo));
        int64x2_t a2 = vaddw_s32(vld1q_s64(acc + i + 4), vget_low_s32(hi));
        int64x2_t a3 = vaddw_s32(vld1q_s64(acc + i + 6), vget_high_s32(hi));

        vst1q_s64(acc + i + 0, a0);
        vst1q_s64(acc + i + 2, a1);
        vst1q_s64(acc + i + 4, a2);
        vst1q_s64(acc + i + 6, a3);
    }

    for (; i < M; i++) {
        int32_t s0 = 0, s1 = 0, s2 = 0;
        for (size_t g = 0; g < 8; g++) {
            const size_t off = g * stride_tile + i;
            s0 += (int32_t)t0_base[off];
            s1 += (int32_t)t1_base[off];
            s2 += (int32_t)t2_base[off];
        }
        acc[i] += ((int64_t)s0 << sh0) + ((int64_t)s1 << sh1) + ((int64_t)s2 << sh2);
    }
}

/*
 * Zero-copy FP32 variant (`vcvtq_s32_f32`) when CoreML runtime returns C-contiguous float32.
 */
void ozaki_recombine_slice_fp32_neon(
    const float *__restrict y,
    int64_t *__restrict acc,
    size_t M,
    int input_slice_s
) {
    const int sh0 = 4 * (input_slice_s + 0);
    const int sh1 = 4 * (input_slice_s + 1);
    const int sh2 = 4 * (input_slice_s + 2);

    const size_t stride_tile = 3 * M;
    const float *t0_base = y + 0 * M;
    const float *t1_base = y + 1 * M;
    const float *t2_base = y + 2 * M;

    const int32x4_t vsh0 = vdupq_n_s32(sh0);
    const int32x4_t vsh1 = vdupq_n_s32(sh1);
    const int32x4_t vsh2 = vdupq_n_s32(sh2);

    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        int32x4_t s0 = vdupq_n_s32(0);
        int32x4_t s1 = vdupq_n_s32(0);
        int32x4_t s2 = vdupq_n_s32(0);
        for (size_t g = 0; g < 8; g++) {
            const size_t off = g * stride_tile + i;
            s0 = vaddq_s32(s0, vcvtq_s32_f32(vld1q_f32(t0_base + off)));
            s1 = vaddq_s32(s1, vcvtq_s32_f32(vld1q_f32(t1_base + off)));
            s2 = vaddq_s32(s2, vcvtq_s32_f32(vld1q_f32(t2_base + off)));
        }
        int32x4_t tot = vaddq_s32(vaddq_s32(vshlq_s32(s0, vsh0), vshlq_s32(s1, vsh1)), vshlq_s32(s2, vsh2));
        int64x2_t a0 = vaddw_s32(vld1q_s64(acc + i + 0), vget_low_s32(tot));
        int64x2_t a1 = vaddw_s32(vld1q_s64(acc + i + 2), vget_high_s32(tot));
        vst1q_s64(acc + i + 0, a0);
        vst1q_s64(acc + i + 2, a1);
    }
    for (; i < M; i++) {
        int32_t s0 = 0, s1 = 0, s2 = 0;
        for (size_t g = 0; g < 8; g++) {
            const size_t off = g * stride_tile + i;
            s0 += (int32_t)t0_base[off];
            s1 += (int32_t)t1_base[off];
            s2 += (int32_t)t2_base[off];
        }
        acc[i] += ((int64_t)s0 << sh0) + ((int64_t)s1 << sh1) + ((int64_t)s2 << sh2);
    }
}

/*
 * Single-element constant-time branchless Euclidean `x mod 3329` (`uint16_t` in `[0, 3328]`).
 * Formally proved bit-exact in Z3 + Bitwuzla (`verifier/ane_numerics_z3.py::prove_barrett_mod_ct_z3`)
 * for all `|x| <= 708,837,376` (and up to `|x| <= 2^30`), with zero branches and zero `sdiv`/`udiv`.
 */
uint16_t ozaki_mod3329_scalar_ct(int64_t x) {
    const int64_t q = 3329;
    const int64_t mu = 1321129871LL; /* floor(2^42 / 3329) */
    int64_t quot = (x * mu) >> 42;
    int64_t r = x - quot * q;
    int64_t neg_mask = r >> 63;
    r += q & neg_mask;
    int64_t ge_mask = ~((r - q) >> 63);
    r -= q & ge_mask;
    neg_mask = r >> 63;
    r += q & neg_mask;
    return (uint16_t)r;
}

/*
 * Constant-time branchless Euclidean `acc[i] mod 3329` into `out[i]` (`uint16_t` in `[0, 3328]`).
 * Exact for all `|acc[i]| <= 2^30` (ML-KEM max `|sum| = 256 * 1664^2 = 708,837,376 < 2^30`).
 */
void ozaki_mod3329_ct(
    const int64_t *__restrict acc,
    uint16_t *__restrict out,
    size_t M
) {
    for (size_t i = 0; i < M; i++) {
        out[i] = ozaki_mod3329_scalar_ct(acc[i]);
    }
}
