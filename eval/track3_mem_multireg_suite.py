"""Track 3 Verification & Superopt Suite: Breaking the Leaf-ABI Ceiling (`eval/track3_mem_multireg_suite.py`).

Validates 3 extended Apple Silicon ABIs end-to-end with native MAP_JIT execution,
PROT_NONE guard-page enforcement, live `dudect` Welch's t-test, and Z3 SMT formal proofs:
  - Suite A (`arm64-u128-pair`):  Multi-register scalar returns `(x0, x1)` (__uint128_t, NSRange, wide mul)
  - Suite B (`arm64-hfa4`):       Multi-register SIMD & HFA4 returns `(v0, v1)` & `CGRect (d0..d3)`
  - Suite C (`arm64-mem64-leaf`): Guard-paged 64B RO `in_buf` + 64B RW `out_buf` + bounded loops
                                  (ct_memcmp_32, ChaCha20 4-col round, bswap32_16, FEAT_SHA3 xar.2d mem64, dynamic-x2 keystream)
  - Suite D (`adversarial`):      OOB guard-page trap, RO in_buf write trap, off-by-one loop bug, missing-carry u128 bug
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import parse_macho_functions, trim_arm64_trailing_nops
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.extended_client import (
    ExtendedVerifierPool,
    default_hfa4_vectors,
    default_mem64_vectors,
    default_u128_vectors,
    is_safe_bounded_mem_arm64,
)
from verifier.mem_lifter import disassemble_with_addrs, prove_mem64_equiv_z3
from verifier.neon_lifter import prove_neon_equiv_z3


def compile_c_fn(c_src: str, fn_name: str = "fn", opt: str = "-O2", extra_flags: tuple[str, ...] = ()) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        c_p = Path(td) / "kernel.c"
        o_p = Path(td) / "kernel.o"
        c_p.write_text(c_src)
        subprocess.check_call(
            [
                "/usr/bin/clang",
                opt,
                "-arch",
                "arm64",
                "-fno-stack-protector",
                "-fno-builtin",
                *extra_flags,
                "-c",
                str(c_p),
                "-o",
                str(o_p),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data = o_p.read_bytes()
        funcs = parse_macho_functions(data, 0, len(data))
        for name, sl in funcs.items():
            if name.lstrip("_") == fn_name:
                return trim_arm64_trailing_nops(sl.raw)
        raise RuntimeError(f"Function {fn_name} not found in {list(funcs.keys())}")


def run_track3_suite(
    run_dudect: bool = True,
    dudect_rounds: int = 180,
    bench_iters: int = 3000,
) -> dict[str, Any]:
    t_start = time.time()
    pool = ExtendedVerifierPool(num_workers=2)
    results: dict[str, Any] = {
        "suite_u128": [],
        "suite_hfa4": [],
        "suite_mem64": [],
        "suite_adversarial": [],
    }

    try:
        # =====================================================================
        # SUITE A: Multi-register scalar returns `(x0, x1)` (`arm64-u128-pair`)
        # =====================================================================
        u128_cases = [
            (
                "u128_add_carry",
                """
                #include <stdint.h>
                __uint128_t fn(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t x4, uint64_t x5) {
                    (void)x4; (void)x5;
                    return (((__uint128_t)a1 << 64) | a0) + (((__uint128_t)b1 << 64) | b0);
                }
                """,
                """
                #include <stdint.h>
                typedef struct { uint64_t lo, hi; } U128;
                U128 fn(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t x4, uint64_t x5) {
                    (void)x4; (void)x5;
                    uint64_t lo = a0 + b0;
                    U128 r = { lo, a1 + b1 + (lo < a0 ? 1ULL : 0ULL) };
                    return r;
                }
                """,
                "-O1",
                "-O2",
            ),
            (
                "u128_sub_borrow",
                """
                #include <stdint.h>
                __uint128_t fn(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t x4, uint64_t x5) {
                    (void)x4; (void)x5;
                    return (((__uint128_t)a1 << 64) | a0) - (((__uint128_t)b1 << 64) | b0);
                }
                """,
                """
                #include <stdint.h>
                typedef struct { uint64_t lo, hi; } U128;
                U128 fn(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t x4, uint64_t x5) {
                    (void)x4; (void)x5;
                    uint64_t borrow = (a0 < b0) ? 1ULL : 0ULL;
                    U128 r = { a0 - b0, a1 - b1 - borrow };
                    return r;
                }
                """,
                "-O1",
                "-O2",
            ),
            (
                "u64_mul_wide_128",
                """
                #include <stdint.h>
                __uint128_t fn(uint64_t a, uint64_t b, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {
                    (void)x2; (void)x3; (void)x4; (void)x5;
                    return (__uint128_t)a * (__uint128_t)b;
                }
                """,
                """
                #include <stdint.h>
                typedef struct { uint64_t lo, hi; } U128;
                U128 fn(uint64_t a, uint64_t b, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {
                    (void)x2; (void)x3; (void)x4; (void)x5;
                    __uint128_t p = (__uint128_t)b * (__uint128_t)a;
                    U128 r = { (uint64_t)p, (uint64_t)(p >> 64) };
                    return r;
                }
                """,
                "-O1",
                "-O2",
            ),
            (
                "nsrange_intersect",
                """
                #include <stdint.h>
                typedef struct { uint64_t loc, len; } NSRange;
                NSRange fn(uint64_t loc1, uint64_t len1, uint64_t loc2, uint64_t len2, uint64_t x4, uint64_t x5) {
                    (void)x4; (void)x5;
                    uint64_t end1 = loc1 + len1;
                    uint64_t end2 = loc2 + len2;
                    uint64_t start = loc1 > loc2 ? loc1 : loc2;
                    uint64_t end = end1 < end2 ? end1 : end2;
                    NSRange r;
                    if (end <= start) { r.loc = 0; r.len = 0; }
                    else { r.loc = start; r.len = end - start; }
                    return r;
                }
                """,
                """
                #include <stdint.h>
                typedef struct { uint64_t loc, len; } NSRange;
                NSRange fn(uint64_t loc1, uint64_t len1, uint64_t loc2, uint64_t len2, uint64_t x4, uint64_t x5) {
                    (void)x4; (void)x5;
                    uint64_t s = loc2 > loc1 ? loc2 : loc1;
                    uint64_t e1 = len1 + loc1;
                    uint64_t e2 = len2 + loc2;
                    uint64_t e = e2 < e1 ? e2 : e1;
                    int valid = e > s;
                    NSRange r = { valid ? s : 0ULL, valid ? (e - s) : 0ULL };
                    return r;
                }
                """,
                "-O1",
                "-O2",
            ),
        ]

        u_vecs = default_u128_vectors(16)
        for name, base_c, cand_c, opt_b, opt_c in u128_cases:
            rb = compile_c_fn(base_c, opt=opt_b)
            rc = compile_c_fn(cand_c, opt=opt_c)
            jit_b = pool.verify_u128(rb.hex(), u_vecs, bench_iters=bench_iters, return_outputs=True)
            jit_c = pool.verify_u128(rc.hex(), u_vecs, expected=jit_b.outputs, bench_iters=bench_iters)
            z3_r = prove_arm64_equiv_z3(rb, rc, timeout_ms=10000, ret_regs=(0, 1))
            results["suite_u128"].append({
                "name": name,
                "base_bytes": len(rb),
                "cand_bytes": len(rc),
                "jit_passed": jit_c.passed,
                "jit_total": jit_c.total,
                "base_ns": round(jit_b.ns_per_call, 3),
                "cand_ns": round(jit_c.ns_per_call, 3),
                "z3_proved": bool(z3_r.get("proved_equiv")),
                "z3_status": z3_r.get("status"),
            })

        # =====================================================================
        # SUITE B: Multi-register SIMD `(v0, v1)` & HFA4 `CGRect (d0..d3)`
        # =====================================================================
        hfa4_cases = [
            (
                "neon_pair256_xar_superopt",
                """
                #include <arm_neon.h>
                typedef struct { uint64x2_t a, b; } P256;
                #define ROT64(x, r) vorrq_u64(vshrq_n_u64((x), (r)), vshlq_n_u64((x), 64 - (r)))
                P256 fn(uint64x2_t v0, uint64x2_t v1, uint64x2_t v2, uint64x2_t v3) {
                    P256 out;
                    out.a = ROT64(veorq_u64(v0, v2), 27);
                    out.b = ROT64(veorq_u64(v1, v3), 39);
                    return out;
                }
                """,
                """
                #include <arm_neon.h>
                typedef struct { uint64x2_t a, b; } P256;
                P256 fn(uint64x2_t v0, uint64x2_t v1, uint64x2_t v2, uint64x2_t v3) {
                    P256 out;
                    out.a = vxarq_u64(v0, v2, 27);
                    out.b = vxarq_u64(v1, v3, 39);
                    return out;
                }
                """,
                (),
                ("-mcpu=apple-m1",),
                (0, 1),
                4,
                128,
                0x0F,
                False,
            ),
            (
                "neon_pair256_rev64_superopt",
                """
                #include <arm_neon.h>
                typedef struct { uint32x4_t a, b; } P256;
                P256 fn(uint32x4_t v0, uint32x4_t v1, uint32x4_t v2, uint32x4_t v3) {
                    (void)v2; (void)v3;
                    P256 out;
                    out.a = vcombine_u32(vrev64_u32(vget_low_u32(v0)), vrev64_u32(vget_high_u32(v0)));
                    out.b = vcombine_u32(vrev64_u32(vget_low_u32(v1)), vrev64_u32(vget_high_u32(v1)));
                    return out;
                }
                """,
                """
                #include <arm_neon.h>
                typedef struct { uint32x4_t a, b; } P256;
                P256 fn(uint32x4_t v0, uint32x4_t v1, uint32x4_t v2, uint32x4_t v3) {
                    (void)v2; (void)v3;
                    P256 out;
                    out.a = vrev64q_u32(v0);
                    out.b = vrev64q_u32(v1);
                    return out;
                }
                """,
                (),
                (),
                (0, 1),
                4,
                128,
                0x0F,
                False,
            ),
            (
                "cgrect_inset_hfa4",
                """
                typedef struct { double x, y, w, h; } CGRect;
                CGRect fn(CGRect r, double dx, double dy) {
                    CGRect out;
                    out.x = r.x + dx;
                    out.y = r.y + dy;
                    out.w = r.w - (dx + dx);
                    out.h = r.h - (dy + dy);
                    return out;
                }
                """,
                """
                typedef struct { double x, y, w, h; } CGRect;
                CGRect fn(CGRect r, double dx, double dy) {
                    CGRect out;
                    double two_dx = dx + dx;
                    double two_dy = dy + dy;
                    out.h = r.h - two_dy;
                    out.w = r.w - two_dx;
                    out.y = dy + r.y;
                    out.x = dx + r.x;
                    return out;
                }
                """,
                (),
                (),
                (0, 1, 2, 3),
                6,
                64,
                0x55,
                True,
            ),
        ]

        for name, base_c, cand_c, eb, ec, ret_regs, n_in, ret_bits, mask, as_dbl in hfa4_cases:
            rb = compile_c_fn(base_c, opt="-O2", extra_flags=eb)
            rc = compile_c_fn(cand_c, opt="-O2", extra_flags=ec)
            vecs = default_hfa4_vectors(12, as_doubles=as_dbl)
            jit_b = pool.verify_hfa4(rb.hex(), vecs, compare_mask_u64=mask, bench_iters=bench_iters, return_outputs=True)
            jit_c = pool.verify_hfa4(rc.hex(), vecs, expected=jit_b.outputs, compare_mask_u64=mask, bench_iters=bench_iters)
            z3_r = prove_neon_equiv_z3(rb, rc, timeout_ms=4000, ret_regs=ret_regs, n_input_regs=n_in, ret_bits=ret_bits)
            size_delta = round((len(rc) - len(rb)) / len(rb) * 100.0, 1)
            results["suite_hfa4"].append({
                "name": name,
                "ret_regs": list(ret_regs),
                "ret_bits": ret_bits,
                "base_bytes": len(rb),
                "cand_bytes": len(rc),
                "size_delta_pct": size_delta,
                "jit_passed": jit_c.passed,
                "jit_total": jit_c.total,
                "base_ns": round(jit_b.ns_per_call, 3),
                "cand_ns": round(jit_c.ns_per_call, 3),
                "z3_proved": bool(z3_r.get("proved_equiv")),
                "z3_status": z3_r.get("status"),
            })

        # =====================================================================
        # SUITE C: Guard-paged 64B Memory + Bounded Loops (`arm64-mem64-leaf`)
        # =====================================================================
        mem64_cases = [
            (
                "ct_memcmp_32",
                """
                #include <stdint.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)out_b; (void)x2; (void)x3;
                    for (int i = 0; i < 32; i++) {
                        if (in_b[i] != in_b[32 + i]) return 1ULL;
                    }
                    return 0ULL;
                }
                """,
                """
                #include <stdint.h>
                #include <arm_neon.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)out_b; (void)x2; (void)x3;
                    uint8x16_t a0 = vld1q_u8(in_b), a1 = vld1q_u8(in_b + 16);
                    uint8x16_t b0 = vld1q_u8(in_b + 32), b1 = vld1q_u8(in_b + 48);
                    uint8x16_t d = vorrq_u8(veorq_u8(a0, b0), veorq_u8(a1, b1));
                    return vmaxvq_u8(d) != 0 ? 1ULL : 0ULL;
                }
                """,
                "-O1", (), "-O2", (), 32, 0,
            ),
            (
                "chacha20_col_round_64",
                """
                #include <stdint.h>
                static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x2; (void)x3;
                    const uint32_t *in = (const uint32_t *)in_b;
                    uint32_t *out = (uint32_t *)out_b;
                    for (int col = 0; col < 4; col++) {
                        uint32_t a = in[col], b = in[col + 4], c = in[col + 8], d = in[col + 12];
                        a += b; d ^= a; d = rotl32(d, 16);
                        c += d; b ^= c; b = rotl32(b, 12);
                        a += b; d ^= a; d = rotl32(d, 8);
                        c += d; b ^= c; b = rotl32(b, 7);
                        out[col] = a; out[col + 4] = b; out[col + 8] = c; out[col + 12] = d;
                    }
                    return out[0];
                }
                """,
                """
                #include <stdint.h>
                #include <arm_neon.h>
                #define VROTL32(v, n) vsriq_n_u32(vshlq_n_u32((v), (n)), (v), 32 - (n))
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x2; (void)x3;
                    uint32x4_t a = vld1q_u32((const uint32_t *)(in_b + 0));
                    uint32x4_t b = vld1q_u32((const uint32_t *)(in_b + 16));
                    uint32x4_t c = vld1q_u32((const uint32_t *)(in_b + 32));
                    uint32x4_t d = vld1q_u32((const uint32_t *)(in_b + 48));
                    a = vaddq_u32(a, b); d = veorq_u32(d, a); d = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(d)));
                    c = vaddq_u32(c, d); b = veorq_u32(b, c); b = VROTL32(b, 12);
                    a = vaddq_u32(a, b); d = veorq_u32(d, a); d = VROTL32(d, 8);
                    c = vaddq_u32(c, d); b = veorq_u32(b, c); b = VROTL32(b, 7);
                    vst1q_u32((uint32_t *)(out_b + 0), a);
                    vst1q_u32((uint32_t *)(out_b + 16), b);
                    vst1q_u32((uint32_t *)(out_b + 32), c);
                    vst1q_u32((uint32_t *)(out_b + 48), d);
                    return (uint64_t)vgetq_lane_u32(a, 0);
                }
                """,
                "-O1", (), "-O2", (), 0, 0,
            ),
            (
                "bswap32_16_loop",
                """
                #include <stdint.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x2; (void)x3;
                    const uint32_t *in = (const uint32_t *)in_b;
                    uint32_t *out = (uint32_t *)out_b;
                    for (int i = 0; i < 16; i++) {
                        uint32_t v = in[i];
                        out[i] = ((v & 0xFFU) << 24) | ((v & 0xFF00U) << 8) | ((v >> 8) & 0xFF00U) | ((v >> 24) & 0xFFU);
                    }
                    return out[15];
                }
                """,
                """
                #include <stdint.h>
                #include <arm_neon.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x2; (void)x3;
                    uint8x16_t v0 = vrev32q_u8(vld1q_u8(in_b + 0));
                    uint8x16_t v1 = vrev32q_u8(vld1q_u8(in_b + 16));
                    uint8x16_t v2 = vrev32q_u8(vld1q_u8(in_b + 32));
                    uint8x16_t v3 = vrev32q_u8(vld1q_u8(in_b + 48));
                    vst1q_u8(out_b + 0, v0);
                    vst1q_u8(out_b + 16, v1);
                    vst1q_u8(out_b + 32, v2);
                    vst1q_u8(out_b + 48, v3);
                    return (uint64_t)vgetq_lane_u32(vreinterpretq_u32_u8(v3), 3);
                }
                """,
                "-O1", (), "-O2", (), 0, 0,
            ),
            (
                "xar_mix64_sha3_superopt",
                """
                #include <stdint.h>
                #include <arm_neon.h>
                #define ROT64(x, r) vorrq_u64(vshrq_n_u64((x), (r)), vshlq_n_u64((x), 64 - (r)))
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x2; (void)x3;
                    uint64x2_t a0 = vld1q_u64((const uint64_t *)(in_b + 0));
                    uint64x2_t a1 = vld1q_u64((const uint64_t *)(in_b + 16));
                    uint64x2_t b0 = vld1q_u64((const uint64_t *)(in_b + 32));
                    uint64x2_t b1 = vld1q_u64((const uint64_t *)(in_b + 48));
                    uint64x2_t r0 = ROT64(veorq_u64(a0, b0), 27);
                    uint64x2_t r1 = ROT64(veorq_u64(a1, b1), 39);
                    vst1q_u64((uint64_t *)(out_b + 0), r0);
                    vst1q_u64((uint64_t *)(out_b + 16), r1);
                    vst1q_u64((uint64_t *)(out_b + 32), veorq_u64(r0, b0));
                    vst1q_u64((uint64_t *)(out_b + 48), veorq_u64(r1, b1));
                    return vgetq_lane_u64(r0, 0);
                }
                """,
                """
                #include <stdint.h>
                #include <arm_neon.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x2; (void)x3;
                    uint64x2_t a0 = vld1q_u64((const uint64_t *)(in_b + 0));
                    uint64x2_t a1 = vld1q_u64((const uint64_t *)(in_b + 16));
                    uint64x2_t b0 = vld1q_u64((const uint64_t *)(in_b + 32));
                    uint64x2_t b1 = vld1q_u64((const uint64_t *)(in_b + 48));
                    uint64x2_t r0 = vxarq_u64(a0, b0, 27);
                    uint64x2_t r1 = vxarq_u64(a1, b1, 39);
                    vst1q_u64((uint64_t *)(out_b + 0), r0);
                    vst1q_u64((uint64_t *)(out_b + 16), r1);
                    vst1q_u64((uint64_t *)(out_b + 32), veorq_u64(r0, b0));
                    vst1q_u64((uint64_t *)(out_b + 48), veorq_u64(r1, b1));
                    return vgetq_lane_u64(r0, 0);
                }
                """,
                "-O2", (), "-O2", ("-mcpu=apple-m1",), 0, 0,
            ),
            (
                "xor_stream64_dynamic_x2",
                """
                #include <stdint.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x3;
                    uint8_t k = (uint8_t)x2;
                    for (int i = 0; i < 64; i++) {
                        out_b[i] = in_b[i] ^ k;
                    }
                    return (uint64_t)out_b[0];
                }
                """,
                """
                #include <stdint.h>
                #include <arm_neon.h>
                uint64_t fn(const uint8_t *in_b, uint8_t *out_b, uint64_t x2, uint64_t x3) {
                    (void)x3;
                    uint8x16_t kv = vdupq_n_u8((uint8_t)x2);
                    uint8x16_t v0 = veorq_u8(vld1q_u8(in_b + 0), kv);
                    uint8x16_t v1 = veorq_u8(vld1q_u8(in_b + 16), kv);
                    uint8x16_t v2 = veorq_u8(vld1q_u8(in_b + 32), kv);
                    uint8x16_t v3 = veorq_u8(vld1q_u8(in_b + 48), kv);
                    vst1q_u8(out_b + 0, v0);
                    vst1q_u8(out_b + 16, v1);
                    vst1q_u8(out_b + 32, v2);
                    vst1q_u8(out_b + 48, v3);
                    return (uint64_t)vgetq_lane_u8(v0, 0);
                }
                """,
                "-O1", (), "-O2", (), None, 0,
            ),
        ]

        for name, base_c, cand_c, opt_b, eb, opt_c, ec, x2_fix, x3_fix in mem64_cases:
            rb = compile_c_fn(base_c, opt=opt_b, extra_flags=eb)
            rc = compile_c_fn(cand_c, opt=opt_c, extra_flags=ec)
            vecs = default_mem64_vectors(12, x2_val=x2_fix, x3_val=x3_fix)
            jit_b = pool.verify_mem64(rb.hex(), vecs, bench_iters=bench_iters, return_outputs=True)
            jit_c = pool.verify_mem64(rc.hex(), vecs, expected=jit_b.outputs, bench_iters=bench_iters)
            z3_r = prove_mem64_equiv_z3(rb, rc, timeout_ms=10000, x2_fixed=x2_fix, x3_fixed=x3_fix)
            d_base = pool.dudect_mem64(rb.hex(), rounds=dudect_rounds, x2=x2_fix or 0x5A) if run_dudect else None
            d_cand = pool.dudect_mem64(rc.hex(), rounds=dudect_rounds, x2=x2_fix or 0x5A) if run_dudect else None
            results["suite_mem64"].append({
                "name": name,
                "base_bytes": len(rb),
                "cand_bytes": len(rc),
                "size_delta_pct": round((len(rc) - len(rb)) / len(rb) * 100.0, 1),
                "jit_passed": jit_c.passed,
                "jit_total": jit_c.total,
                "base_ns": round(jit_b.ns_per_call, 3),
                "cand_ns": round(jit_c.ns_per_call, 3),
                "speedup_x": round(jit_b.ns_per_call / max(jit_c.ns_per_call, 1e-6), 2),
                "z3_proved": bool(z3_r.get("proved_equiv")),
                "bounds_proved": bool(z3_r.get("bounds_proved")),
                "z3_status": z3_r.get("status"),
                "base_paths": z3_r.get("base_paths"),
                "cand_paths": z3_r.get("cand_paths"),
                "base_ct_static": z3_r.get("base_ct_static"),
                "cand_ct_static": z3_r.get("cand_ct_static"),
                "dudect_base": d_base,
                "dudect_cand": d_cand,
            })

        # =====================================================================
        # SUITE D: Adversarial Safety & Soundness Traps (MUST ALL REJECT!)
        # =====================================================================
        # D1: Guard-page OOB read (`in_b[64]`)
        raw_oob = compile_c_fn(
            "#include <stdint.h>\nuint64_t fn(const uint8_t *a, uint8_t *b, uint64_t c, uint64_t d){(void)b;(void)c;(void)d;return a[64];}"
        )
        raw_ok_mem = compile_c_fn(
            "#include <stdint.h>\nuint64_t fn(const uint8_t *a, uint8_t *b, uint64_t c, uint64_t d){(void)b;(void)c;(void)d;return a[0];}"
        )
        jit_oob = pool.verify_mem64(raw_oob.hex(), default_mem64_vectors(2, x2_val=0, x3_val=0))
        z3_oob = prove_mem64_equiv_z3(raw_ok_mem, raw_oob, x2_fixed=0, x3_fixed=0)
        results["suite_adversarial"].append({
            "name": "oob_read_guard_page_trap",
            "expected": "reject_crashed_and_z3_oob",
            "jit_crashed": jit_oob.crashed,
            "jit_sig": jit_oob.sig,
            "z3_status": z3_oob.get("status"),
            "caught_properly": bool(jit_oob.crashed and z3_oob.get("status") == "memory_oob_violation"),
        })

        # D2: Write to read-only `in_buf`
        raw_ro_w = compile_c_fn(
            "#include <stdint.h>\nuint64_t fn(const uint8_t *a, uint8_t *b, uint64_t c, uint64_t d){(void)b;(void)c;(void)d;((uint8_t*)a)[0]=1; return 0;}"
        )
        jit_row = pool.verify_mem64(raw_ro_w.hex(), default_mem64_vectors(2, x2_val=0, x3_val=0))
        z3_row = prove_mem64_equiv_z3(raw_ok_mem, raw_ro_w, x2_fixed=0, x3_fixed=0)
        results["suite_adversarial"].append({
            "name": "ro_inbuf_write_trap",
            "expected": "reject_crashed_and_z3_oob",
            "jit_crashed": jit_row.crashed,
            "jit_sig": jit_row.sig,
            "z3_status": z3_row.get("status"),
            "caught_properly": bool(jit_row.crashed and z3_row.get("status") == "memory_oob_violation"),
        })

        # D3: Subtle off-by-one loop bug (checks 31 bytes instead of 32)
        raw_cmp32 = compile_c_fn(
            "#include <stdint.h>\nuint64_t fn(const uint8_t *a, uint8_t *b, uint64_t c, uint64_t d){uint8_t acc=0; for(int i=0;i<32;i++) acc|=(a[i]^a[32+i]); return acc!=0;}",
            opt="-O1",
        )
        raw_cmp31 = compile_c_fn(
            "#include <stdint.h>\nuint64_t fn(const uint8_t *a, uint8_t *b, uint64_t c, uint64_t d){uint8_t acc=0; for(int i=0;i<31;i++) acc|=(a[i]^a[32+i]); return acc!=0;}",
            opt="-O1",
        )
        z3_obo = prove_mem64_equiv_z3(raw_cmp32, raw_cmp31, x2_fixed=32, x3_fixed=0)
        ce_in = bytes.fromhex(z3_obo["counterexample"]["in_hex"]) if z3_obo.get("counterexample") else b""
        diff_positions = [i for i in range(32) if len(ce_in) == 64 and ce_in[i] != ce_in[32 + i]]
        results["suite_adversarial"].append({
            "name": "off_by_one_loop_31_vs_32",
            "expected": "z3_counterexample_at_byte_31",
            "z3_status": z3_obo.get("status"),
            "counterexample_diff_positions": diff_positions,
            "caught_properly": bool(not z3_obo.get("proved_equiv") and diff_positions == [31]),
        })

        # D4: Multi-reg u128 missing-carry bug (x0 matches for all inputs, x1 wrong on overflow!)
        raw_u128_ok = compile_c_fn(
            "#include <stdint.h>\n__uint128_t fn(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t x4, uint64_t x5){return (((__uint128_t)a1<<64)|a0)+(((__uint128_t)b1<<64)|b0);}"
        )
        raw_u128_bug = compile_c_fn(
            "#include <stdint.h>\ntypedef struct { uint64_t lo, hi; } U128;\nU128 fn(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t x4, uint64_t x5){U128 r={a0+b0, a1+b1}; return r;}"
        )
        z3_u128_single = prove_arm64_equiv_z3(raw_u128_ok, raw_u128_bug, ret_regs=(0,))
        z3_u128_pair = prove_arm64_equiv_z3(raw_u128_ok, raw_u128_bug, ret_regs=(0, 1))
        results["suite_adversarial"].append({
            "name": "u128_missing_carry_in_x1",
            "expected": "single_reg_misses_but_pair_abi_catches",
            "single_reg_x0_only_proved": bool(z3_u128_single.get("proved_equiv")),
            "pair_reg_x0_x1_proved": bool(z3_u128_pair.get("proved_equiv")),
            "z3_pair_status": z3_u128_pair.get("status"),
            "caught_properly": bool(z3_u128_single.get("proved_equiv") and not z3_u128_pair.get("proved_equiv")),
        })
    finally:
        pool.close()

    u_pass = sum(1 for r in results["suite_u128"] if r["jit_passed"] == r["jit_total"] and r["z3_proved"])
    h_pass = sum(1 for r in results["suite_hfa4"] if r["jit_passed"] == r["jit_total"] and r["z3_proved"])
    m_pass = sum(
        1 for r in results["suite_mem64"]
        if r["jit_passed"] == r["jit_total"] and r["z3_proved"] and r["bounds_proved"]
    )
    a_pass = sum(1 for r in results["suite_adversarial"] if r["caught_properly"])

    results["summary"] = {
        "u128_pair_proved": f"{u_pass}/{len(results['suite_u128'])}",
        "hfa4_simd_proved": f"{h_pass}/{len(results['suite_hfa4'])}",
        "mem64_loop_proved": f"{m_pass}/{len(results['suite_mem64'])}",
        "adversarial_traps_caught": f"{a_pass}/{len(results['suite_adversarial'])}",
        "all_passed": (
            u_pass == len(results["suite_u128"])
            and h_pass == len(results["suite_hfa4"])
            and m_pass == len(results["suite_mem64"])
            and a_pass == len(results["suite_adversarial"])
        ),
        "elapsed_s": round(time.time() - t_start, 2),
    }
    return results


def main() -> None:
    report = run_track3_suite(run_dudect=True, dudect_rounds=180, bench_iters=3000)
    out_dir = ROOT / "runs" / "track3_mem_multireg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "track3_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
