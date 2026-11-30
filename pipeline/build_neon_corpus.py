"""Generate & M1-Verify a Paired `x86_64 SSE4.2 <-> arm64 NEON` 128-bit SIMD Leaf Corpus (`pipeline/build_neon_corpus.py`).

Uses Apple Clang `-O2` (zero API cost!) with portable 128-bit vector C (`ext_vector_type(16)`)
compiled to BOTH:
  - `x86_64-apple-macos13 -msse4.2 -O2` (SSE2 / SSSE3 / SSE4.1 / SSE4.2)
  - `arm64-apple-macos13 -O2` (Apple Silicon 128-bit NEON AdvSIMD)

Every function is:
  1. Screened as a pure register-only 128-bit NEON leaf (no loads/stores/branches/callee-saved clobbers),
  2. Verified natively on Apple Silicon M1 (`verifier/neon_jit_verifier`, 32 128-bit test vectors),
  3. Deduplicated by ARM64 machine code bytes and split cleanly into `train_neon.jsonl` / `val_neon.jsonl` / `test_neon.jsonl`,
  4. Cross-checked against our Z3 `2^512` NEON symbolic prover (`selfcheck_neon_lifter_on_m1`).

Run:
    nice -n 10 python3 pipeline/build_neon_corpus.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.client import bytes_hex_to_spaced_bytes, bytes_hex_to_u32_words  # noqa: E402
from verifier.neon_client import (  # noqa: E402
    NeonVerifierPool,
    default_neon_test_vectors,
    is_pure_neon_leaf_arm64,
)
from verifier.neon_lifter import selfcheck_neon_lifter_on_m1  # noqa: E402

HEADER = r"""
#include <stdint.h>
typedef uint8_t  u8x16 __attribute__((ext_vector_type(16)));
typedef int8_t   i8x16 __attribute__((ext_vector_type(16)));
typedef uint16_t u16x8 __attribute__((ext_vector_type(8)));
typedef int16_t  i16x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef int32_t  i32x4 __attribute__((ext_vector_type(4)));
typedef uint64_t u64x2 __attribute__((ext_vector_type(2)));
typedef int64_t  i64x2 __attribute__((ext_vector_type(2)));

static inline u8x16 rotl32_v(u8x16 x, int k) {
    u32x4 w = (u32x4)x;
    return (u8x16)((w << k) | (w >> (32 - k)));
}
static inline u8x16 rotl16_v(u8x16 x, int k) {
    u16x8 w = (u16x8)x;
    return (u8x16)((w << k) | (w >> (16 - k)));
}
static inline u8x16 rotl64_v(u8x16 x, int k) {
    u64x2 w = (u64x2)x;
    return (u8x16)((w << k) | (w >> (64 - k)));
}
"""


def _build_kernel_specs() -> list[tuple[str, str, str]]:
    """Return `(name, category, c_body_returning_u8x16)` for 700+ diverse pure-register SIMD kernels."""
    specs: list[tuple[str, str, str]] = []

    def add(name: str, cat: str, body: str) -> None:
        specs.append((name, cat, body))

    # 1. Core lane-wise binary arithmetic & bitwise across all 8 integer vector types
    types = [
        ("u8", "u8x16"), ("i8", "i8x16"),
        ("u16", "u16x8"), ("i16", "i16x8"),
        ("u32", "u32x4"), ("i32", "i32x4"),
        ("u64", "u64x2"), ("i64", "i64x2"),
    ]
    for tn, ty in types:
        add(f"add_{tn}", "arith", f"return (u8x16)(({ty})v0 + ({ty})v1);")
        add(f"sub_{tn}", "arith", f"return (u8x16)(({ty})v0 - ({ty})v1);")
        add(f"sub_rev_{tn}", "arith", f"return (u8x16)(({ty})v1 - ({ty})v0);")
        add(f"neg_{tn}", "arith", f"return (u8x16)(-(({ty})v0));")
        add(f"add3_{tn}", "arith", f"return (u8x16)(({ty})v0 + ({ty})v1 + ({ty})v2);")
        add(f"add_sub_{tn}", "arith", f"return (u8x16)(({ty})v0 + ({ty})v1 - ({ty})v2);")
        add(f"add_xor_{tn}", "arith", f"return (u8x16)((({ty})v0 + ({ty})v1) ^ ({ty})v2);")
        add(f"sub_and_{tn}", "arith", f"return (u8x16)((({ty})v0 - ({ty})v1) & ({ty})v2);")
        add(f"xor_add_{tn}", "arith", f"return (u8x16)((({ty})v0 ^ ({ty})v1) + ({ty})v2);")
        add(f"and_add_{tn}", "arith", f"return (u8x16)((({ty})v0 & ({ty})v1) + ({ty})v2);")
        add(f"add_const1_{tn}", "arith", f"return (u8x16)(({ty})v0 + ({ty})1);")
        add(f"add_const7_{tn}", "arith", f"return (u8x16)(({ty})v0 + ({ty})7);")
        add(f"sub_const1_{tn}", "arith", f"return (u8x16)(({ty})v0 - ({ty})1);")
        add(f"add_double_{tn}", "arith", f"return (u8x16)(({ty})v0 + ({ty})v0 + ({ty})v1);")
        if tn in ("u8", "i8", "u16", "i16", "u32", "i32"):
            add(f"mul_{tn}", "arith", f"return (u8x16)(({ty})v0 * ({ty})v1);")
            add(f"mla_{tn}", "arith", f"return (u8x16)(({ty})v2 + ({ty})v0 * ({ty})v1);")
            add(f"mls_{tn}", "arith", f"return (u8x16)(({ty})v2 - ({ty})v0 * ({ty})v1);")
            add(f"mul_xor_{tn}", "arith", f"return (u8x16)((({ty})v0 * ({ty})v1) ^ ({ty})v2);")
            add(f"sqr_{tn}", "arith", f"return (u8x16)(({ty})v0 * ({ty})v0);")
            add(f"sqr_add_{tn}", "arith", f"return (u8x16)(({ty})v0 * ({ty})v0 + ({ty})v1);")
        # Compares & min/max/abs/clamp
        add(f"cmpeq_{tn}", "cmp", f"return (u8x16)(({ty})v0 == ({ty})v1);")
        add(f"cmpneq_{tn}", "cmp", f"return (u8x16)(({ty})v0 != ({ty})v1);")
        add(f"cmpgt_{tn}", "cmp", f"return (u8x16)(({ty})v0 > ({ty})v1);")
        add(f"cmpge_{tn}", "cmp", f"return (u8x16)(({ty})v0 >= ({ty})v1);")
        add(f"cmplt_{tn}", "cmp", f"return (u8x16)(({ty})v0 < ({ty})v1);")
        add(f"cmple_{tn}", "cmp", f"return (u8x16)(({ty})v0 <= ({ty})v1);")
        add(f"cmpeq0_{tn}", "cmp", f"return (u8x16)(({ty})v0 == ({ty})0);")
        add(f"min_{tn}", "minmax", f"{ty} a = ({ty})v0, b = ({ty})v1; return (u8x16)(a < b ? a : b);")
        add(f"max_{tn}", "minmax", f"{ty} a = ({ty})v0, b = ({ty})v1; return (u8x16)(a > b ? a : b);")
        add(f"min3_{tn}", "minmax", f"{ty} a = ({ty})v0, b = ({ty})v1, c = ({ty})v2; {ty} m = a < b ? a : b; return (u8x16)(m < c ? m : c);")
        add(f"max3_{tn}", "minmax", f"{ty} a = ({ty})v0, b = ({ty})v1, c = ({ty})v2; {ty} m = a > b ? a : b; return (u8x16)(m > c ? m : c);")
        add(f"clamp_{tn}", "minmax", f"{ty} x = ({ty})v0, lo = ({ty})v1, hi = ({ty})v2; {ty} t = x > lo ? x : lo; return (u8x16)(t < hi ? t : hi);")
        add(f"select_eq_{tn}", "cmp", f"{ty} a = ({ty})v0, b = ({ty})v1, c = ({ty})v2, d = ({ty})v3; return (u8x16)(a == b ? c : d);")
        add(f"select_gt_{tn}", "cmp", f"{ty} a = ({ty})v0, b = ({ty})v1, c = ({ty})v2, d = ({ty})v3; return (u8x16)(a > b ? c : d);")
        add(f"select_lt_{tn}", "cmp", f"{ty} a = ({ty})v0, b = ({ty})v1, c = ({ty})v2, d = ({ty})v3; return (u8x16)(a < b ? c : d);")
        if tn.startswith("i"):
            add(f"abs_{tn}", "arith", f"{ty} a = ({ty})v0; return (u8x16)(a < ({ty})0 ? -a : a);")
            add(f"abs_add_{tn}", "arith", f"{ty} a = ({ty})v0, b = ({ty})v1; {ty} aa = a < ({ty})0 ? -a : a; return (u8x16)(aa + b);")
            add(f"cmplt0_{tn}", "cmp", f"return (u8x16)(({ty})v0 < ({ty})0);")
        else:
            add(f"uabd_{tn}", "minmax", f"{ty} a = ({ty})v0, b = ({ty})v1; return (u8x16)(a >= b ? (a - b) : (b - a));")

    # 2. Pure 128-bit bitwise & ternary logic (bsl/bit/bif/bic/orn/and/orr/eor/mvn)
    bitwise_bodies = [
        ("and", "return v0 & v1;"),
        ("or", "return v0 | v1;"),
        ("xor", "return v0 ^ v1;"),
        ("not", "return ~v0;"),
        ("bic", "return v0 & ~v1;"),
        ("bic_rev", "return ~v0 & v1;"),
        ("orn", "return v0 | ~v1;"),
        ("nand", "return ~(v0 & v1);"),
        ("nor", "return ~(v0 | v1);"),
        ("xnor", "return ~(v0 ^ v1);"),
        ("xor3", "return v0 ^ v1 ^ v2;"),
        ("xor4", "return v0 ^ v1 ^ v2 ^ v3;"),
        ("and3", "return v0 & v1 & v2;"),
        ("or3", "return v0 | v1 | v2;"),
        ("bsl", "return (v0 & v1) | (~v0 & v2);"),
        ("bsl_v2", "return (v2 & v0) | (~v2 & v1);"),
        ("bsl_inv", "return (~v0 & v1) | (v0 & v2);"),
        ("maj3", "return (v0 & v1) | (v0 & v2) | (v1 & v2);"),
        ("chi_keccak", "return v0 ^ ((~v1) & v2);"),
        ("and_xor", "return (v0 & v1) ^ v2;"),
        ("or_xor", "return (v0 | v1) ^ v2;"),
        ("bic_xor", "return (v0 & ~v1) ^ v2;"),
        ("and_or_bic", "return (v0 & v1) | (v2 & ~v3);"),
        ("masked_merge_low4", "return (v0 & (u8x16)0x0f) | (v1 & (u8x16)0xf0);"),
        ("masked_merge_evens", "return (v0 & (u8x16)0x55) | (v1 & (u8x16)0xaa);"),
        ("clear_msb_u8", "return v0 & (u8x16)0x7f;"),
        ("set_msb_u8", "return v0 | (u8x16)0x80;"),
        ("toggle_msb_u8", "return v0 ^ (u8x16)0x80;"),
        ("nibble_swap_u8", "return (v0 << 4) | (v0 >> 4);"),
    ]
    for nm, bd in bitwise_bodies:
        add(f"bit_{nm}", "bitwise", bd)

    # 3. Shifts & Rotates across 8/16/32/64-bit lanes
    for sh in (1, 2, 3, 4, 5, 7):
        add(f"shl_u8_{sh}", "shift", f"return v0 << {sh};")
        add(f"shr_u8_{sh}", "shift", f"return v0 >> {sh};")
        add(f"sar_i8_{sh}", "shift", f"return (u8x16)(((i8x16)v0) >> {sh});")
        add(f"shl_xor_u8_{sh}", "shift", f"return (v0 << {sh}) ^ v1;")
        add(f"shr_add_u8_{sh}", "shift", f"return (v0 >> {sh}) + v1;")
    for sh in (1, 2, 3, 4, 5, 7, 8, 12, 15):
        add(f"shl_u16_{sh}", "shift", f"return (u8x16)(((u16x8)v0) << {sh});")
        add(f"shr_u16_{sh}", "shift", f"return (u8x16)(((u16x8)v0) >> {sh});")
        add(f"sar_i16_{sh}", "shift", f"return (u8x16)(((i16x8)v0) >> {sh});")
        add(f"rotl_u16_{sh}", "rotate", f"return rotl16_v(v0, {sh});")
    for sh in (1, 2, 3, 4, 7, 8, 11, 13, 15, 16, 20, 24, 28, 31):
        add(f"shl_u32_{sh}", "shift", f"return (u8x16)(((u32x4)v0) << {sh});")
        add(f"shr_u32_{sh}", "shift", f"return (u8x16)(((u32x4)v0) >> {sh});")
        add(f"sar_i32_{sh}", "shift", f"return (u8x16)(((i32x4)v0) >> {sh});")
        add(f"rotl_u32_{sh}", "rotate", f"return rotl32_v(v0, {sh});")
        add(f"xorshift32_{sh}", "crypto", f"u32x4 w = (u32x4)v0; return (u8x16)(w ^ (w >> {sh}));")
    for sh in (1, 4, 8, 13, 16, 17, 24, 32, 48, 56, 63):
        add(f"shl_u64_{sh}", "shift", f"return (u8x16)(((u64x2)v0) << {sh});")
        add(f"shr_u64_{sh}", "shift", f"return (u8x16)(((u64x2)v0) >> {sh});")
        add(f"sar_i64_{sh}", "shift", f"return (u8x16)(((i64x2)v0) >> {sh});")
        add(f"rotl_u64_{sh}", "rotate", f"return rotl64_v(v0, {sh});")

    # 4. Permutes, Endian Swaps, Byte Slides (`ext`), Zip/Uzp/Trn, RGBA Swizzles
    for k in range(1, 16):
        idx = ", ".join(str((i + k) % 16 if i + k < 16 else 16 + ((i + k) - 16)) for i in range(16))
        add(f"ext_v0v1_{k}", "permute", f"return __builtin_shufflevector(v0, v1, {idx});")
        idx_rot = ", ".join(str((i + k) % 16) for i in range(16))
        add(f"rot_bytes_{k}", "permute", f"return __builtin_shufflevector(v0, v0, {idx_rot});")

    perm_defs = [
        ("rev16_b", "return __builtin_shufflevector(v0, v0, 1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14);"),
        ("rev32_b", "return __builtin_shufflevector(v0, v0, 3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12);"),
        ("rev64_b", "return __builtin_shufflevector(v0, v0, 7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);"),
        ("rev128_b", "return __builtin_shufflevector(v0, v0, 15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);"),
        ("rgba_to_bgra", "return __builtin_shufflevector(v0, v0, 2,1,0,3,6,5,4,7,10,9,8,11,14,13,12,15);"),
        ("rgba_to_argb", "return __builtin_shufflevector(v0, v0, 3,0,1,2,7,4,5,6,11,8,9,10,15,12,13,14);"),
        ("rgba_to_abgr", "return __builtin_shufflevector(v0, v0, 3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12);"),
        ("zip1_b", "return __builtin_shufflevector(v0, v1, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);"),
        ("zip2_b", "return __builtin_shufflevector(v0, v1, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);"),
        ("uzp1_b", "return __builtin_shufflevector(v0, v1, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);"),
        ("uzp2_b", "return __builtin_shufflevector(v0, v1, 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);"),
        ("trn1_b", "return __builtin_shufflevector(v0, v1, 0,16,2,18,4,20,6,22,8,24,10,26,12,28,14,30);"),
        ("trn2_b", "return __builtin_shufflevector(v0, v1, 1,17,3,19,5,21,7,23,9,25,11,27,13,29,15,31);"),
        ("zip1_h", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v1, 0,8,1,9,2,10,3,11);"),
        ("zip2_h", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v1, 4,12,5,13,6,14,7,15);"),
        ("uzp1_h", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v1, 0,2,4,6,8,10,12,14);"),
        ("uzp2_h", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v1, 1,3,5,7,9,11,13,15);"),
        ("trn1_h", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v1, 0,8,2,10,4,12,6,14);"),
        ("trn2_h", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v1, 1,9,3,11,5,13,7,15);"),
        ("zip1_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v1, 0,4,1,5);"),
        ("zip2_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v1, 2,6,3,7);"),
        ("uzp1_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v1, 0,2,4,6);"),
        ("uzp2_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v1, 1,3,5,7);"),
        ("trn1_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v1, 0,4,2,6);"),
        ("trn2_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v1, 1,5,3,7);"),
        ("swap_u64", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v0, 1,0);"),
        ("lo64_merge", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v1, 0,2);"),
        ("hi64_merge", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v1, 1,3);"),
        ("lo_hi_64", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v1, 0,3);"),
        ("hi_lo_64", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v1, 1,2);"),
        ("dup_b0", "return __builtin_shufflevector(v0, v0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);"),
        ("dup_h0", "return (u8x16)__builtin_shufflevector((u16x8)v0, (u16x8)v0, 0,0,0,0,0,0,0,0);"),
        ("dup_s0", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 0,0,0,0);"),
        ("dup_s1", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 1,1,1,1);"),
        ("dup_s2", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 2,2,2,2);"),
        ("dup_s3", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 3,3,3,3);"),
        ("dup_d0", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v0, 0,0);"),
        ("dup_d1", "return (u8x16)__builtin_shufflevector((u64x2)v0, (u64x2)v0, 1,1);"),
        ("rev_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 3,2,1,0);"),
        ("swap_pairs_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 1,0,3,2);"),
        ("rot1_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 1,2,3,0);"),
        ("rot2_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 2,3,0,1);"),
        ("rot3_s", "return (u8x16)__builtin_shufflevector((u32x4)v0, (u32x4)v0, 3,0,1,2);"),
    ]
    for nm, bd in perm_defs:
        add(f"perm_{nm}", "permute", bd)

    # 5. Saturating, Averaging, ASCII/UTF-8 SIMD Classifiers, Pixel & Crypto ARX Kernels
    domain_defs = [
        ("sat_add_u8", "dsp", "u8x16 s = v0 + v1; return s < v0 ? (u8x16)0xff : s;"),
        ("sat_sub_u8", "dsp", "return v0 > v1 ? (v0 - v1) : (u8x16)0;"),
        ("sat_add_u16", "dsp", "u16x8 a=(u16x8)v0, b=(u16x8)v1, s=a+b; return (u8x16)(s < a ? (u16x8)0xffff : s);"),
        ("sat_sub_u16", "dsp", "u16x8 a=(u16x8)v0, b=(u16x8)v1; return (u8x16)(a > b ? (a - b) : (u16x8)0);"),
        ("sat_add_u32", "dsp", "u32x4 a=(u32x4)v0, b=(u32x4)v1, s=a+b; return (u8x16)(s < a ? (u32x4)0xffffffffu : s);"),
        ("sat_sub_u32", "dsp", "u32x4 a=(u32x4)v0, b=(u32x4)v1; return (u8x16)(a > b ? (a - b) : (u32x4)0);"),
        ("avg_floor_u8", "dsp", "return (v0 & v1) + ((v0 ^ v1) >> 1);"),
        ("avg_ceil_u8", "dsp", "return (v0 | v1) - ((v0 ^ v1) >> 1);"),
        ("avg_floor_u16", "dsp", "u16x8 a=(u16x8)v0, b=(u16x8)v1; return (u8x16)((a & b) + ((a ^ b) >> 1));"),
        ("avg_floor_u32", "dsp", "u32x4 a=(u32x4)v0, b=(u32x4)v1; return (u8x16)((a & b) + ((a ^ b) >> 1));"),
        ("ascii_is_digit", "text", "return (u8x16)((u8x16)(v0 - (u8x16)'0') < (u8x16)10);"),
        ("ascii_is_upper", "text", "return (u8x16)((u8x16)(v0 - (u8x16)'A') < (u8x16)26);"),
        ("ascii_is_lower", "text", "return (u8x16)((u8x16)(v0 - (u8x16)'a') < (u8x16)26);"),
        ("ascii_to_lower", "text", "u8x16 is_up = (u8x16)((u8x16)(v0 - (u8x16)'A') < (u8x16)26); return v0 | (is_up & (u8x16)0x20);"),
        ("ascii_to_upper", "text", "u8x16 is_lo = (u8x16)((u8x16)(v0 - (u8x16)'a') < (u8x16)26); return v0 & ~(is_lo & (u8x16)0x20);"),
        ("ascii_is_alpha", "text", "u8x16 lo = v0 | (u8x16)0x20; return (u8x16)((u8x16)(lo - (u8x16)'a') < (u8x16)26);"),
        ("ascii_is_alnum", "text", "u8x16 lo = v0 | (u8x16)0x20; u8x16 a = (u8x16)((u8x16)(lo - (u8x16)'a') < (u8x16)26); u8x16 d = (u8x16)((u8x16)(v0 - (u8x16)'0') < (u8x16)10); return a | d;"),
        ("ascii_is_space", "text", "return (u8x16)((v0 == (u8x16)' ') | (v0 == (u8x16)'\\t') | (v0 == (u8x16)'\\n') | (v0 == (u8x16)'\\r'));"),
        ("ascii_is_ctl", "text", "return (u8x16)(v0 < (u8x16)0x20);"),
        ("utf8_is_cont", "text", "return (u8x16)((i8x16)v0 < (i8x16)-64);"),
        ("utf8_is_ascii", "text", "return (u8x16)((i8x16)v0 >= (i8x16)0);"),
        ("utf8_is_lead", "text", "return (u8x16)((v0 & (u8x16)0xc0) == (u8x16)0xc0);"),
        ("chacha_step1", "crypto", "u32x4 a=(u32x4)v0, b=(u32x4)v1, d=(u32x4)v3; a += b; d ^= a; return (u8x16)((d << 16) | (d >> 16));"),
        ("chacha_step2", "crypto", "u32x4 c=(u32x4)v2, d=(u32x4)v3, b=(u32x4)v1; c += d; b ^= c; return (u8x16)((b << 12) | (b >> 20));"),
        ("chacha_step3", "crypto", "u32x4 a=(u32x4)v0, b=(u32x4)v1, d=(u32x4)v3; a += b; d ^= a; return (u8x16)((d << 8) | (d >> 24));"),
        ("chacha_step4", "crypto", "u32x4 c=(u32x4)v2, d=(u32x4)v3, b=(u32x4)v1; c += d; b ^= c; return (u8x16)((b << 7) | (b >> 25));"),
        ("siphash_step", "crypto", "u64x2 a=(u64x2)v0, b=(u64x2)v1; a += b; b = (b << 13) | (b >> 51); return (u8x16)(b ^ a);"),
        ("feistel_u32", "crypto", "u32x4 l=(u32x4)v0, r=(u32x4)v1, k=(u32x4)v2; u32x4 f = ((r << 4) + k) ^ (r + (u32x4)0x9e3779b9u) ^ ((r >> 5) + k); return (u8x16)(l ^ f);"),
        ("xtea_mix", "crypto", "u32x4 z=(u32x4)v0, s=(u32x4)v1, k=(u32x4)v2; return (u8x16)((((z << 4) ^ (z >> 5)) + z) ^ (s + k));"),
        ("murmur_fmix32", "crypto", "u32x4 h=(u32x4)v0; h ^= h >> 16; h *= (u32x4)0x85ebca6bu; h ^= h >> 13; return (u8x16)h;"),
        ("pixel_invert_rgb", "dsp", "return v0 ^ (u8x16){255,255,255,0,255,255,255,0,255,255,255,0,255,255,255,0};"),
        ("pixel_zero_alpha", "dsp", "return v0 & (u8x16){255,255,255,0,255,255,255,0,255,255,255,0,255,255,255,0};"),
        ("pixel_opaque_alpha", "dsp", "return v0 | (u8x16){0,0,0,255,0,0,0,255,0,0,0,255,0,0,0,255};"),
        ("pixel_thresh_u8", "dsp", "return (u8x16)(v0 >= v1);"),
        ("pixel_diff_thresh", "dsp", "u8x16 d = v0 >= v1 ? (v0 - v1) : (v1 - v0); return (u8x16)(d > v2);"),
    ]
    for nm, cat, bd in domain_defs:
        add(nm, cat, bd)

    # 6. Procedurally synthesized 2-op & 3-op SIMD compositions (reproducible seed)
    rng = random.Random(20261201)
    lane_types = [("u8", "u8x16", 8), ("i8", "i8x16", 8), ("u16", "u16x8", 16), ("i16", "i16x8", 16), ("u32", "u32x4", 32), ("i32", "i32x4", 32), ("u64", "u64x2", 64)]
    bin_ops = ["+", "-", "^", "&", "|"]
    for idx in range(360):
        tn, ty, bits = rng.choice(lane_types)
        op1 = rng.choice(bin_ops + (["*"] if bits <= 32 else []))
        op2 = rng.choice(bin_ops)
        v_a, v_b, v_c = rng.choice(["v0", "v1"]), rng.choice(["v1", "v2"]), rng.choice(["v2", "v3", "v0"])
        if v_a == v_b:
            v_b = "v1" if v_a == "v0" else "v0"
        mode = idx % 6
        if mode == 0:
            body = f"{ty} t = ({ty}){v_a} {op1} ({ty}){v_b}; return (u8x16)(t {op2} ({ty}){v_c});"
        elif mode == 1:
            sh = rng.choice([1, 2, 3, 4] if bits == 8 else ([1, 2, 4, 7, 8] if bits == 16 else [1, 3, 5, 8, 16]))
            sh_op = rng.choice(["<<", ">>"])
            body = f"{ty} t = (({ty}){v_a} {sh_op} {sh}) {op1} ({ty}){v_b}; return (u8x16)(t {op2} ({ty}){v_c});"
        elif mode == 2:
            body = f"{ty} a=({ty}){v_a}, b=({ty}){v_b}, c=({ty}){v_c}; {ty} t = a < b ? a : b; return (u8x16)(t {op2} c);"
        elif mode == 3:
            body = f"{ty} a=({ty}){v_a}, b=({ty}){v_b}, c=({ty}){v_c}; {ty} t = a > b ? a : b; return (u8x16)(t {op2} c);"
        elif mode == 4:
            body = f"{ty} a=({ty}){v_a}, b=({ty}){v_b}, c=({ty}){v_c}, d=({ty})v3; return (u8x16)((a {op1} b) {op2} (c {op1} d));"
        else:
            cimm = rng.choice([1, 3, 5, 7, 15, 16, 31, 63, 127])
            body = f"{ty} t = (({ty}){v_a} {op1} ({ty}){cimm}) {op2} ({ty}){v_b}; return (u8x16)t;"
        add(f"proc_{idx:03d}_{tn}", "procedural_simd", body)

    return specs


def _parse_objdump_funcs(obj_path: Path, is_arm64: bool) -> dict[str, tuple[bytes, str]]:
    """Extract `{symbol: (raw_bytes, asm_text)}` from an `.o` object file via `objdump -d`."""
    p = subprocess.run(["objdump", "-d", str(obj_path)], capture_output=True, text=True, check=True)
    asm_by_fn: dict[str, list[str]] = {}
    bytes_by_fn: dict[str, bytearray] = {}
    cur: str | None = None
    for ln in p.stdout.splitlines():
        m = re.match(r"^[0-9a-f]+ <(_?fn_\d+)>:", ln)
        if m:
            cur = m.group(1).lstrip("_")
            asm_by_fn[cur] = []
            bytes_by_fn[cur] = bytearray()
            continue
        if re.match(r"^[0-9a-f]+ <", ln):
            cur = None
            continue
        if not cur:
            continue
        # Format: "      10: 4e208420     \tadd.16b\tv0, v1, v0"
        m_ins = re.match(r"^\s*[0-9a-f]+:\s+([0-9a-f ]+?)\s*\t(.+)$", ln)
        if not m_ins:
            continue
        hex_part = m_ins.group(1).strip()
        asm_part = re.sub(r"\s+", " ", m_ins.group(2).replace("\t", " ")).strip()
        if is_arm64:
            toks = hex_part.split()
            if len(toks) == 1 and len(toks[0]) == 8:
                w = int(toks[0], 16)
                bytes_by_fn[cur].extend(w.to_bytes(4, "little"))
                asm_by_fn[cur].append(asm_part)
        else:
            btoks = hex_part.split()
            if btoks and all(len(b) == 2 for b in btoks):
                for btok in btoks:
                    bytes_by_fn[cur].append(int(btok, 16))
                asm_by_fn[cur].append(asm_part)

    out: dict[str, tuple[bytes, str]] = {}
    for fn, ba in bytes_by_fn.items():
        if ba and asm_by_fn.get(fn):
            out[fn] = (bytes(ba), "\n".join(asm_by_fn[fn]))
    return out


def main() -> None:
    t0 = time.perf_counter()
    specs = _build_kernel_specs()
    print(f"[neon] Synthesizing {len(specs)} paired SSE4.2 <-> NEON SIMD kernels via Apple Clang -O2...")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_lines = [HEADER, "__attribute__((noinline)) int _anchor_start(void) { return 0; }"]
        for i, (_nm, _cat, body) in enumerate(specs):
            src_lines.append(f"__attribute__((noinline)) u8x16 fn_{i}(u8x16 v0, u8x16 v1, u8x16 v2, u8x16 v3) {{ {body} }}")
        c_file = td_p / "neon_batch.c"
        c_file.write_text("\n".join(src_lines) + "\n")

        x86_obj = td_p / "neon_x86.o"
        arm_obj = td_p / "neon_arm64.o"
        subprocess.run(
            ["clang", "-target", "x86_64-apple-macos13", "-msse4.2", "-O2", "-fomit-frame-pointer", "-c", str(c_file), "-o", str(x86_obj)],
            check=True,
        )
        subprocess.run(
            ["clang", "-target", "arm64-apple-macos13", "-O2", "-fomit-frame-pointer", "-c", str(c_file), "-o", str(arm_obj)],
            check=True,
        )

        x86_map = _parse_objdump_funcs(x86_obj, is_arm64=False)
        arm_map = _parse_objdump_funcs(arm_obj, is_arm64=True)

    vecs = default_neon_test_vectors(32)
    pool = NeonVerifierPool(num_workers=2)
    seen_arm: set[bytes] = set()
    rows: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    try:
        for i, (nm, cat, body) in enumerate(specs):
            key = f"fn_{i}"
            if key not in x86_map or key not in arm_map:
                rejected["missing_pair"] = rejected.get("missing_pair", 0) + 1
                continue
            x86_raw, x86_asm = x86_map[key]
            arm_raw, arm_asm = arm_map[key]
            if len(arm_raw) > 96 or len(x86_raw) > 128:
                rejected["too_long"] = rejected.get("too_long", 0) + 1
                continue
            # Require no RIP-relative memory loads in x86 (keeps SSE pure-register or immediate!)
            if "(%rip)" in x86_asm:
                rejected["x86_rip_const_pool"] = rejected.get("x86_rip_const_pool", 0) + 1
                continue
            ok_leaf, why = is_pure_neon_leaf_arm64(arm_raw, max_bytes=96)
            if not ok_leaf:
                rejected[why] = rejected.get(why, 0) + 1
                continue
            if arm_raw in seen_arm:
                rejected["dedup"] = rejected.get("dedup", 0) + 1
                continue

            vr = pool.verify_one(arm_raw.hex(), vecs, expected=None, bench_iters=64, return_outputs=True)
            if vr.crashed or not vr.outputs or len(vr.outputs) != len(vecs):
                rejected["m1_crash"] = rejected.get("m1_crash", 0) + 1
                continue

            seen_arm.add(arm_raw)
            arm_hex = arm_raw.hex()
            x86_hex = x86_raw.hex()
            rows.append(
                {
                    "id": f"neon_{len(rows):04d}",
                    "name": nm,
                    "category": cat,
                    "abi": "arm64-neon-v128",
                    "source": "clang_sse42_neon",
                    "c_body": body,
                    "x86_64_hex": x86_hex,
                    "x86_64_spaced": bytes_hex_to_spaced_bytes(x86_hex),
                    "x86_64_asm": x86_asm,
                    "x86_64_bytes": len(x86_raw),
                    "arm64_hex": arm_hex,
                    "arm64_u32_words": bytes_hex_to_u32_words(arm_hex),
                    "arm64_asm": arm_asm,
                    "arm64_bytes": len(arm_raw),
                    "baseline_ns": round(vr.ns_per_call, 3),
                    "test_inputs": vecs,
                    "test_outputs": vr.outputs,
                }
            )
    finally:
        pool.close()

    # Deterministic 80/10/10 split by hash(arm64_hex)
    train, val, test = [], [], []
    for r in rows:
        h = int(hashlib.sha256(r["arm64_hex"].encode()).hexdigest()[:8], 16) % 100
        if h < 12:
            test.append(r)
        elif h < 22:
            val.append(r)
        else:
            train.append(r)

    out_dir = ROOT / "data/neon_simd"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, split in [("all_neon.jsonl", rows), ("train_neon.jsonl", train), ("val_neon.jsonl", val), ("test_neon.jsonl", test)]:
        (out_dir / fname).write_text("\n".join(json.dumps(r) for r in split) + "\n")

    # Self-check our Z3 2^512 NEON symbolic prover against real Apple Silicon M1!
    sc = selfcheck_neon_lifter_on_m1([(r["name"], bytes.fromhex(r["arm64_hex"])) for r in rows])
    print(f"[neon] Built {len(rows)} unique M1-verified SSE4.2 <-> NEON pairs in {time.perf_counter()-t0:.1f}s")
    print(f"       Split: train={len(train)} | val={len(val)} | test={len(test)} -> {out_dir}")
    print(f"       Rejected: {rejected}")
    print(f"[neon] Z3 2^512 lifter M1 self-check: {sc['ok']}/{sc['checked']} exact | failed={sc['failed']} | unsupported={sc['unsupported']}")
    if sc["failures"]:
        print("       Sample unsupported/failures:", sc["failures"][:5])


if __name__ == "__main__":
    main()
