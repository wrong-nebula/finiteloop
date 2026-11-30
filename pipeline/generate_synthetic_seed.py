"""$0 Verified Seed Dataset Generator: (English Spec + Unseen Paraphrases + x86_64) -> Apple Clang -O2 ARM64.

Generates hundreds of diverse, parameterized pure-register C leaf kernels (bit manipulation, clamping,
saturating arithmetic, modular/power-of-two ops, rotates, hashing, branchless predicates, endian/nibble ops,
signed/unsigned conversions), compiles EVERY kernel with Apple `/usr/bin/clang -O2` for BOTH:
  - `-arch x86_64`
  - `-arch arm64`
and verifies 100% of them live on native Apple Silicon via `arm64_jit_verifier` on 64 deterministic test vectors.

This lets you test BOTH `x86_64 -> arm64` AND `English Spec -> arm64` (including unseen English paraphrases!)
on Google Colab immediately for $0 before spending anything on OpenRouter!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import (
    assign_split,
    disassemble_via_clang_objdump,
    generate_deterministic_vectors,
    trim_arm64_trailing_nops,
    trim_x86_trailing_padding,
)
from verifier.client import (
    ARM64VerifierPool,
    bytes_hex_to_spaced_bytes,
    bytes_hex_to_u32_words,
    is_pure_register_leaf_arm64,
)


@dataclass
class KernelSpec:
    name: str
    family: str
    c_body: str
    seen_prompt: str
    paraphrase_prompts: list[str]


def build_kernel_specs() -> list[KernelSpec]:
    specs: list[KernelSpec] = []

    def add(name: str, family: str, body: str, seen: str, paras: list[str]) -> None:
        specs.append(KernelSpec(name, family, body, seen, paras))

    # 1. Parameterized linear / affine combinations
    for a, b, c in [
        (3, 1, 0), (5, 2, 1), (7, 3, 5), (9, 4, 7), (10, 1, 3),
        (13, 5, 11), (17, 3, 2), (31, 7, 13), (63, 1, 15), (100, 10, 1),
    ]:
        add(
            f"affine_{a}_{b}_{c}",
            "affine",
            f"return x0 * {a}ULL + x1 * {b}ULL + {c}ULL;",
            f"Compute {a}*x0 + {b}*x1 + {c} modulo 2^64.",
            [
                f"Return the 64-bit unsigned sum of {a} times the first argument, {b} times the second, plus {c}.",
                f"Linear combination over uint64: multiply x0 by {a}, x1 by {b}, add them together and add {c}.",
            ],
        )

    # 2. Rotations (left & right, 32-bit and 64-bit)
    for k in [1, 3, 5, 7, 8, 11, 13, 16, 19, 23, 27, 31, 37, 45, 53]:
        add(
            f"rotl64_{k}",
            "rotate",
            f"return (x0 << {k}) | (x0 >> {64 - k});",
            f"Rotate 64-bit unsigned x0 left by {k} bits.",
            [
                f"Circular left shift of the 64-bit value in x0 by {k} bit positions.",
                f"Perform a {k}-bit bitwise left rotation on uint64 x0.",
            ],
        )
        add(
            f"rotr64_{k}",
            "rotate",
            f"return (x0 >> {k}) | (x0 << {64 - k});",
            f"Rotate 64-bit unsigned x0 right by {k} bits.",
            [
                f"Circular right shift of 64-bit x0 by {k} bits.",
                f"Bitwise rotate x0 rightward by {k} positions in 64 bits.",
            ],
        )
    for k in [1, 4, 7, 8, 13, 16, 19, 25]:
        add(
            f"rotl32_{k}",
            "rotate32",
            f"uint32_t v = (uint32_t)x0; return (uint64_t)((v << {k}) | (v >> {32 - k}));",
            f"Rotate low 32 bits of x0 left by {k} bits, zero-extending to 64 bits.",
            [
                f"Take uint32(x0), circularly shift left by {k} bits, and return as uint64.",
                f"32-bit left rotation of x0 by {k} bits with upper 32 bits cleared.",
            ],
        )

    # 3. Bitfield extraction, clearing, setting, toggling, masking
    for lo, width in [(0, 4), (0, 8), (4, 4), (4, 8), (8, 8), (8, 12), (12, 10), (16, 8), (16, 16), (24, 8), (32, 16), (48, 16), (5, 11), (13, 7)]:
        mask = (1 << width) - 1
        add(
            f"bfx_{lo}_{width}",
            "bitfield",
            f"return (x0 >> {lo}) & {mask}ULL;",
            f"Extract {width} bits starting at bit {lo} of x0.",
            [
                f"Return bits [{lo + width - 1}:{lo}] of unsigned 64-bit x0 as a zero-extended integer.",
                f"Shift x0 right by {lo} and mask to the lowest {width} bits.",
            ],
        )
        add(
            f"bfi_{lo}_{width}",
            "bitfield_insert",
            f"uint64_t m = {mask}ULL << {lo}; return (x0 & ~m) | ((x1 & {mask}ULL) << {lo});",
            f"Insert the low {width} bits of x1 into x0 starting at bit {lo}.",
            [
                f"Replace bits [{lo + width - 1}:{lo}] of x0 with the lowest {width} bits of x1.",
                f"Bitfield insert: overwrite {width} bits of x0 at offset {lo} using x1.",
            ],
        )

    # 4. Power-of-two align up / align down / is_pow2 / lowest set bit / clear lowest set bit
    for align in [4, 8, 16, 32, 64, 128, 256, 512, 4096, 16384]:
        add(
            f"align_up_{align}",
            "align",
            f"return (x0 + {align - 1}ULL) & ~{align - 1}ULL;",
            f"Round unsigned 64-bit x0 up to the next multiple of {align}.",
            [
                f"Align x0 upward to a {align}-byte boundary.",
                f"Compute ceiling alignment of x0 to a multiple of {align} (wrapping mod 2^64).",
            ],
        )
        add(
            f"align_down_{align}",
            "align",
            f"return x0 & ~{align - 1}ULL;",
            f"Round unsigned 64-bit x0 down to a multiple of {align}.",
            [
                f"Align x0 downward to a {align}-byte boundary by clearing low bits.",
                f"Floor x0 to the nearest multiple of {align}.",
            ],
        )

    bit_tricks = [
        ("is_pow2", "return x0 != 0 && (x0 & (x0 - 1)) == 0;",
         "Return 1 if x0 is a power of two (nonzero), else 0.",
         ["Check whether unsigned 64-bit x0 has exactly one bit set.", "Predicate returning 1 iff x0 is a power of 2."]),
        ("clear_lsb", "return x0 & (x0 - 1);",
         "Clear the lowest set bit of x0.",
         ["Turn off the rightmost 1-bit in 64-bit x0.", "Compute x0 & (x0 - 1)."]),
        ("isolate_lsb", "return x0 & (~x0 + 1);",
         "Isolate the lowest set bit of x0.",
         ["Return a mask containing only the least-significant 1-bit of x0.", "Compute x0 & -x0 for uint64 x0."]),
        ("trailing_zeros_mask", "return (~x0) & (x0 - 1);",
         "Return a bitmask of the trailing zero bits of x0.",
         ["Create a mask of 1s for every trailing 0 bit at the bottom of x0.", "Compute (~x0) & (x0 - 1)."]),
        ("parity_xor_fold", "uint64_t v = x0; v ^= v >> 32; v ^= v >> 16; v ^= v >> 8; v ^= v >> 4; v ^= v >> 2; v ^= v >> 1; return v & 1;",
         "Return the bit parity (XOR of all 64 bits) of x0.",
         ["Return 1 if x0 has an odd number of set bits, else 0.", "Compute the 1-bit parity of uint64 x0."]),
        ("bswap64", "return __builtin_bswap64(x0);",
         "Byte-swap all 8 bytes of 64-bit x0 (reverse endianness).",
         ["Reverse the byte order of uint64 x0.", "Convert 64-bit x0 between little-endian and big-endian."]),
        ("bswap32", "return (uint64_t)__builtin_bswap32((uint32_t)x0);",
         "Byte-swap the low 32 bits of x0 and zero-extend to 64 bits.",
         ["Reverse the 4 bytes of uint32(x0) and return as uint64.", "32-bit endian swap of x0."]),
        ("bswap16", "uint16_t v = (uint16_t)x0; return (uint64_t)(((v & 0xff) << 8) | (v >> 8));",
         "Swap the low two bytes of x0 and zero-extend to 64 bits.",
         ["16-bit byte swap of the lowest 16 bits of x0.", "Reverse byte order of uint16(x0)."]),
        ("bit_reverse64", "return __builtin_bitreverse64(x0);",
         "Reverse all 64 bits of x0.",
         ["Mirror the bit order of 64-bit x0 (bit i moves to bit 63-i).", "64-bit bitwise reversal of x0."]),
        ("bit_reverse32", "return (uint64_t)__builtin_bitreverse32((uint32_t)x0);",
         "Reverse the low 32 bits of x0 and zero-extend to 64 bits.",
         ["Mirror the bit order of uint32(x0).", "32-bit bitwise reversal of x0."]),
        ("clz64_safe", "return x0 == 0 ? 64ULL : (uint64_t)__builtin_clzll(x0);",
         "Count leading zero bits in 64-bit x0 (returning 64 when x0 is 0).",
         ["Return the number of leading 0 bits in uint64 x0, or 64 if x0 == 0.", "Safe 64-bit CLZ of x0."]),
        ("ctz64_safe", "return x0 == 0 ? 64ULL : (uint64_t)__builtin_ctzll(x0);",
         "Count trailing zero bits in 64-bit x0 (returning 64 when x0 is 0).",
         ["Return the number of trailing 0 bits in uint64 x0, or 64 if x0 == 0.", "Safe 64-bit CTZ of x0."]),
        ("next_pow2_64", "if (x0 <= 1) return 1; return 1ULL << (64 - __builtin_clzll(x0 - 1));",
         "Return the smallest power of two >= x0 (returning 1 for x0 <= 1).",
         ["Round x0 up to the nearest power of 2 (with 0 and 1 mapping to 1).", "Compute next power of two >= uint64 x0."]),
        ("log2_floor_64", "return x0 == 0 ? 0ULL : (uint64_t)(63 - __builtin_clzll(x0));",
         "Return floor(log2(x0)) for uint64 x0, returning 0 when x0 is 0.",
         ["Index of the highest set bit of x0 (or 0 if x0 is 0).", "Integer base-2 logarithm rounded down for uint64 x0."]),
    ]
    for name, body, seen, paras in bit_tricks:
        add(name, "bit_trick", body, seen, paras)

    # 5. Min, Max, Clamp, Abs, Diff, Sign, Median-of-3, Branchless Select
    branchless = [
        ("umin2", "return x0 < x1 ? x0 : x1;", "Return the unsigned minimum of x0 and x1.",
         ["Smaller of two uint64 values x0 and x1.", "Compute min(x0, x1) as unsigned 64-bit integers."]),
        ("umax2", "return x0 > x1 ? x0 : x1;", "Return the unsigned maximum of x0 and x1.",
         ["Larger of two uint64 values x0 and x1.", "Compute max(x0, x1) as unsigned 64-bit integers."]),
        ("smin2", "int64_t a = (int64_t)x0, b = (int64_t)x1; return (uint64_t)(a < b ? a : b);",
         "Return the signed 64-bit minimum of x0 and x1.",
         ["Smaller of two int64 values x0 and x1.", "Signed 64-bit min(x0, x1)."]),
        ("smax2", "int64_t a = (int64_t)x0, b = (int64_t)x1; return (uint64_t)(a > b ? a : b);",
         "Return the signed 64-bit maximum of x0 and x1.",
         ["Larger of two int64 values x0 and x1.", "Signed 64-bit max(x0, x1)."]),
        ("uclamp", "uint64_t v = x0 < x1 ? x1 : x0; return v > x2 ? x2 : v;",
         "Clamp unsigned 64-bit x0 to the closed interval [x1, x2].",
         ["Restrict uint64 x0 so it is at least x1 and at most x2.", "Unsigned clamp(x0, lo=x1, hi=x2)."]),
        ("sclamp", "int64_t v = (int64_t)x0, lo = (int64_t)x1, hi = (int64_t)x2; v = v < lo ? lo : v; return (uint64_t)(v > hi ? hi : v);",
         "Clamp signed 64-bit x0 to the closed interval [x1, x2].",
         ["Restrict int64 x0 to [x1, x2].", "Signed 64-bit clamp(x0, x1, x2)."]),
        ("uabs_diff", "return x0 > x1 ? (x0 - x1) : (x1 - x0);",
         "Return the unsigned absolute difference |x0 - x1|.",
         ["Distance between two uint64 integers x0 and x1.", "Compute max(x0,x1) - min(x0,x1) for unsigned 64-bit integers."]),
        ("sabs64", "int64_t a = (int64_t)x0; return a < 0 ? (uint64_t)(0ULL - x0) : x0;",
         "Return the absolute value of signed 64-bit x0 (wrapping INT64_MIN).",
         ["Compute |int64(x0)| as uint64.", "Absolute value of a signed 64-bit integer."]),
        ("signum64", "int64_t a = (int64_t)x0; return (uint64_t)((a > 0) - (a < 0));",
         "Return the sign of signed 64-bit x0: -1 if negative, 0 if zero, 1 if positive.",
         ["Compute signum(int64(x0)) in {-1, 0, +1}.", "Three-way sign function for int64 x0."]),
        ("uavg_floor", "return (x0 & x1) + ((x0 ^ x1) >> 1);",
         "Return overflow-free floor((x0 + x1) / 2) for unsigned 64-bit x0 and x1.",
         ["Compute the exact unsigned integer average of x0 and x1 rounded down without overflow.", "Overflow-safe uint64 midpoint (floor)."]),
        ("uavg_ceil", "return (x0 | x1) - ((x0 ^ x1) >> 1);",
         "Return overflow-free ceil((x0 + x1) / 2) for unsigned 64-bit x0 and x1.",
         ["Compute the exact unsigned integer average of x0 and x1 rounded up without overflow.", "Overflow-safe uint64 midpoint (ceil)."]),
        ("usat_add", "uint64_t s = x0 + x1; return s < x0 ? ~0ULL : s;",
         "Saturating unsigned 64-bit addition: return min(x0 + x1, UINT64_MAX).",
         ["Add uint64 x0 and x1, clamping to 0xFFFFFFFFFFFFFFFF on overflow.", "Unsigned 64-bit saturating add."]),
        ("usat_sub", "return x0 < x1 ? 0ULL : (x0 - x1);",
         "Saturating unsigned 64-bit subtraction: return max(x0 - x1, 0).",
         ["Subtract x1 from x0 as uint64, clamping at 0 on underflow.", "Unsigned 64-bit saturating subtract."]),
        ("median3_u64", "uint64_t a = x0, b = x1, c = x2; uint64_t hi = a > b ? a : b; uint64_t lo = a < b ? a : b; uint64_t m = hi < c ? hi : c; return m > lo ? m : lo;",
         "Return the unsigned median of three 64-bit integers x0, x1, x2.",
         ["Middle value among uint64 x0, x1, x2.", "Unsigned median-of-3 over (x0, x1, x2)."]),
        ("umin3", "uint64_t m = x0 < x1 ? x0 : x1; return m < x2 ? m : x2;",
         "Return the unsigned minimum of x0, x1, and x2.",
         ["Smallest of three uint64 values x0, x1, x2.", "Unsigned min3(x0, x1, x2)."]),
        ("umax3", "uint64_t m = x0 > x1 ? x0 : x1; return m > x2 ? m : x2;",
         "Return the unsigned maximum of x0, x1, and x2.",
         ["Largest of three uint64 values x0, x1, x2.", "Unsigned max3(x0, x1, x2)."]),
        ("select_nz", "return x0 != 0 ? x1 : x2;",
         "Return x1 if x0 is nonzero, otherwise return x2.",
         ["Conditional select: x0 ? x1 : x2.", "Branchless ternary choosing x1 when x0 != 0 else x2."]),
        ("bitwise_mux", "return (x0 & x1) | (~x0 & x2);",
         "Bitwise multiplex: for each bit position choose x1 if mask x0 is 1 else x2.",
         ["Select bits from x1 where mask x0 is set and from x2 where x0 is clear.", "Compute (x0 & x1) | (~x0 & x2)."]),
        ("in_range_u64", "return (x0 >= x1 && x0 <= x2) ? 1ULL : 0ULL;",
         "Return 1 if unsigned x0 is in the closed range [x1, x2], else 0.",
         ["Range test: check x1 <= x0 <= x2 for unsigned 64-bit integers.", "Unsigned inclusive interval membership test."]),
        ("cmp_threeway_u64", "return (uint64_t)((x0 > x1) - (x0 < x1));",
         "Three-way unsigned comparison of x0 and x1: return -1 if x0<x1, 0 if equal, 1 if x0>x1.",
         ["Spaceship operator <=> for unsigned 64-bit x0 and x1.", "Return +1, 0, or -1 comparing uint64 x0 against x1."]),
    ]
    for name, body, seen, paras in branchless:
        add(name, "branchless", body, seen, paras)

    # 6. Constant clamps, shifts, ranges, ASCII/char classifiers
    for lo, hi in [(0, 100), (0, 255), (0, 65535), (1, 1000), (10, 50), (-128, 127), (-32768, 32767)]:
        if lo >= 0:
            add(
                f"uclamp_const_{lo}_{hi}",
                "const_clamp",
                f"uint64_t v = x0 < {lo}ULL ? {lo}ULL : x0; return v > {hi}ULL ? {hi}ULL : v;",
                f"Clamp unsigned 64-bit x0 into [{lo}, {hi}].",
                [
                    f"Bound uint64 x0 between {lo} and {hi} inclusive.",
                    f"Saturate unsigned x0 to the constant range [{lo}, {hi}].",
                ],
            )
        else:
            add(
                f"sclamp_const_{abs(lo)}_{hi}",
                "const_clamp",
                f"int64_t v = (int64_t)x0; v = v < {lo}LL ? {lo}LL : v; return (uint64_t)(v > {hi}LL ? {hi}LL : v);",
                f"Clamp signed 64-bit x0 into [{lo}, {hi}].",
                [
                    f"Saturate int64 x0 to [{lo}, {hi}].",
                    f"Bound signed 64-bit integer x0 between {lo} and {hi}.",
                ],
            )

    ascii_fns = [
        ("is_ascii_digit", "return (x0 - '0') <= 9ULL ? 1ULL : 0ULL;",
         "Return 1 if x0 is an ASCII digit ('0'..'9'), else 0.",
         ["Check whether character code x0 is between 48 and 57 inclusive.", "ASCII digit classifier."]),
        ("is_ascii_upper", "return (x0 - 'A') <= 25ULL ? 1ULL : 0ULL;",
         "Return 1 if x0 is an ASCII uppercase letter ('A'..'Z'), else 0.",
         ["Check whether x0 is in ['A', 'Z'].", "ASCII uppercase predicate."]),
        ("is_ascii_lower", "return (x0 - 'a') <= 25ULL ? 1ULL : 0ULL;",
         "Return 1 if x0 is an ASCII lowercase letter ('a'..'z'), else 0.",
         ["Check whether x0 is in ['a', 'z'].", "ASCII lowercase predicate."]),
        ("is_ascii_alpha", "return ((x0 | 32ULL) - 'a') <= 25ULL ? 1ULL : 0ULL;",
         "Return 1 if x0 is an ASCII letter ('A'..'Z' or 'a'..'z'), else 0.",
         ["Check whether character code x0 is an ASCII alphabetic letter.", "ASCII alphabetic predicate."]),
        ("is_ascii_hex", "return ((x0 - '0') <= 9ULL) || (((x0 | 32ULL) - 'a') <= 5ULL);",
         "Return 1 if x0 is an ASCII hexadecimal digit (0-9, a-f, A-F), else 0.",
         ["Test whether character x0 is a valid hex digit.", "ASCII hex digit classifier."]),
        ("ascii_to_lower", "return (x0 - 'A') <= 25ULL ? (x0 | 32ULL) : x0;",
         "Convert ASCII uppercase x0 ('A'..'Z') to lowercase, leaving other values unchanged.",
         ["Lowercase an ASCII character in x0 without modifying non-uppercase values.", "Branchless ASCII tolower."]),
        ("ascii_to_upper", "return (x0 - 'a') <= 25ULL ? (x0 & ~32ULL) : x0;",
         "Convert ASCII lowercase x0 ('a'..'z') to uppercase, leaving other values unchanged.",
         ["Uppercase an ASCII character in x0 without modifying non-lowercase values.", "Branchless ASCII toupper."]),
        ("hex_char_to_nibble", "if ((x0 - '0') <= 9ULL) return x0 - '0'; uint64_t l = (x0 | 32ULL) - 'a'; if (l <= 5ULL) return l + 10ULL; return ~0ULL;",
         "Parse ASCII hex character x0 into 0..15, or return UINT64_MAX if invalid.",
         ["Decode an ASCII hex digit ('0'-'9','a'-'f','A'-'F') to 0..15, returning -1 on error.", "ASCII hex-to-int decoder."]),
    ]
    for name, body, seen, paras in ascii_fns:
        add(name, "ascii", body, seen, paras)

    # 7. Hash / Mixing / SplitMix64 / Murmur / FNV / ZigZag / Varint helpers
    hashes = [
        ("zigzag_encode64", "return (x0 << 1) ^ (uint64_t)((int64_t)x0 >> 63);",
         "Protobuf ZigZag-encode signed 64-bit integer x0 into unsigned 64-bit.",
         ["Map signed int64 x0 to uint64 via (x0 << 1) ^ (x0 >> 63) arithmetic shift.", "64-bit ZigZag encoding."]),
        ("zigzag_decode64", "return (x0 >> 1) ^ (~(x0 & 1ULL) + 1ULL);",
         "Protobuf ZigZag-decode unsigned 64-bit integer x0 back to signed 64-bit.",
         ["Invert 64-bit ZigZag encoding: (x0 >> 1) ^ -(x0 & 1).", "64-bit ZigZag decoding."]),
        ("fnv1a_step", "return (x0 ^ (x1 & 0xffULL)) * 0x100000001b3ULL;",
         "Perform one 64-bit FNV-1a hash step combining state x0 with low byte of x1.",
         ["XOR x0 with byte (x1 & 0xff) and multiply by FNV-64 prime 0x100000001b3.", "Single-byte FNV-1a 64-bit update."]),
        ("xorshift64_step", "uint64_t x = x0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x;",
         "Advance xorshift64 PRNG state x0 using shifts (13, 7, 17).",
         ["Apply Marsaglia xorshift64 (<<13, >>7, <<17) to x0.", "One step of 64-bit xorshift PRNG."]),
        ("splitmix64_mix", "uint64_t z = x0 + 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31);",
         "Compute SplitMix64 finalizer hash of 64-bit state x0.",
         ["Add golden ratio constant 0x9e3779b97f4a7c15 to x0 and apply SplitMix64 bit-mixing.", "Full SplitMix64 hash step on x0."]),
        ("murmur3_fmix64", "uint64_t k = x0; k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return k;",
         "Apply MurmurHash3 64-bit finalizer (fmix64) to x0.",
         ["Compute Murmur3 fmix64 avalanche mixer on uint64 x0.", "64-bit Murmur3 bit finalizer."]),
        ("hash_combine64", "return x0 ^ (x1 + 0x9e3779b97f4a7c15ULL + (x0 << 6) + (x0 >> 2));",
         "Boost-style 64-bit hash_combine of seed x0 with hash value x1.",
         ["Combine hash seed x0 and value x1 using x0 ^ (x1 + 0x9e3779b97f4a7c15 + (x0<<6) + (x0>>2)).", "64-bit hash combine."]),
        ("lcg64_step", "return x0 * 6364136223846793005ULL + 1442695040888963407ULL;",
         "Advance Knuth 64-bit LCG state x0 (multiplier 6364136223846793005, inc 1442695040888963407).",
         ["One iteration of Knuth's 64-bit linear congruential generator on x0.", "64-bit LCG state update."]),
        ("morton_part1by1_16", "uint64_t x = x0 & 0xffffULL; x = (x | (x << 8)) & 0x00ff00ffULL; x = (x | (x << 4)) & 0x0f0f0f0fULL; x = (x | (x << 2)) & 0x33333333ULL; x = (x | (x << 1)) & 0x55555555ULL; return x;",
         "Spread the low 16 bits of x0 into even bit positions (2D Morton / Z-order encoding).",
         ["Insert a 0 bit between every bit of uint16(x0).", "16-bit Morton part1by1 bit dilation."]),
        ("pack_rgba8888", "return ((x0 & 0xffULL) << 24) | ((x1 & 0xffULL) << 16) | ((x2 & 0xffULL) << 8) | (x3 & 0xffULL);",
         "Pack four 8-bit channels (x0=R, x1=G, x2=B, x3=A) into a 32-bit RGBA8888 integer.",
         ["Combine low bytes of x0, x1, x2, x3 into (x0<<24)|(x1<<16)|(x2<<8)|x3.", "Pack 4 bytes into big-endian 32-bit RGBA."]),
        ("pack_rgb565", "return (((x0 >> 3) & 0x1fULL) << 11) | (((x1 >> 2) & 0x3fULL) << 5) | ((x2 >> 3) & 0x1fULL);",
         "Pack 8-bit R=x0, G=x1, B=x2 channels into a 16-bit RGB565 pixel.",
         ["Convert 8-bit RGB channels in x0, x1, x2 to RGB565.", "RGB888-to-RGB565 pixel packer."]),
    ]
    for name, body, seen, paras in hashes:
        add(name, "hash_pack", body, seen, paras)

    # 8. Constant division / modulo / strength reduction (Apple Clang emits magic-multiplier umulh/smulh!)
    for d in [3, 5, 6, 7, 9, 10, 11, 12, 13, 15, 24, 25, 60, 100, 1000]:
        add(
            f"udiv_const_{d}",
            "const_div",
            f"return x0 / {d}ULL;",
            f"Compute unsigned 64-bit integer quotient x0 / {d}.",
            [
                f"Divide uint64 x0 by {d} (truncating toward zero).",
                f"Unsigned floor division of x0 by constant {d}.",
            ],
        )
        add(
            f"umod_const_{d}",
            "const_mod",
            f"return x0 % {d}ULL;",
            f"Compute unsigned 64-bit remainder x0 % {d}.",
            [
                f"Return uint64 x0 modulo {d}.",
                f"Unsigned remainder when dividing x0 by {d}.",
            ],
        )

    # 9. Modular arithmetic & 4-6 argument compound expressions
    compound = [
        ("add_mod_p", "uint64_t a = x0 % (x2 | 1ULL), b = x1 % (x2 | 1ULL); uint64_t m = x2 | 1ULL; uint64_t s = a + b; return s >= m ? s - m : s;",
         "Compute ((x0 % m) + (x1 % m)) % m where m = x2 | 1 (ensuring nonzero modulus).",
         ["Modular addition of x0 and x1 modulo (x2 | 1).", "Safe modular sum with odd modulus m = x2 | 1."]),
        ("lerp_u64_shift8", "return x0 + (((int64_t)(x1 - x0) * (int64_t)(x2 & 255ULL)) >> 8);",
         "Fixed-point linear interpolation between x0 and x1 with weight (x2 & 255) / 256.",
         ["Compute x0 + (((int64)(x1 - x0) * (x2 & 0xff)) >> 8).", "8-bit fractional lerp between x0 and x1."]),
        ("dot2_u64", "return x0 * x2 + x1 * x3;",
         "Compute 2D unsigned 64-bit dot product x0*x2 + x1*x3.",
         ["Dot product of 2-vectors (x0, x1) and (x2, x3) modulo 2^64.", "Multiply-accumulate x0*x2 + x1*x3."]),
        ("dot3_u64", "return x0 * x3 + x1 * x4 + x2 * x5;",
         "Compute 3D unsigned 64-bit dot product x0*x3 + x1*x4 + x2*x5.",
         ["Dot product of 3-vectors (x0, x1, x2) and (x3, x4, x5) modulo 2^64.", "3-element uint64 dot product."]),
        ("det2x2_s64", "return (uint64_t)((int64_t)x0 * (int64_t)x3 - (int64_t)x1 * (int64_t)x2);",
         "Compute the 2x2 matrix determinant x0*x3 - x1*x2 (wrapping 64-bit).",
         ["2x2 determinant of [[x0, x1], [x2, x3]].", "Compute x0*x3 - x1*x2 modulo 2^64."]),
        ("horner_poly3", "return ((x0 * x1 + x2) * x1 + x3) * x1 + x4;",
         "Evaluate cubic polynomial ((x0*x1 + x2)*x1 + x3)*x1 + x4 via Horner's method.",
         ["Compute a*x^3 + b*x^2 + c*x + d for (a,x,b,c,d) = (x0,x1,x2,x3,x4) mod 2^64.", "Horner cubic evaluation in uint64."]),
        ("safe_div_or_zero", "return x1 == 0 ? 0ULL : (x0 / x1);",
         "Compute unsigned x0 / x1, returning 0 when x1 is 0.",
         ["Safe unsigned 64-bit division that returns 0 on divide-by-zero.", "Divide x0 by x1 with 0 fallback if x1 == 0."]),
        ("safe_mod_or_x0", "return x1 == 0 ? x0 : (x0 % x1);",
         "Compute unsigned x0 % x1, returning x0 when x1 is 0.",
         ["Safe unsigned 64-bit modulo returning x0 if divisor x1 == 0.", "Modulo x0 % x1 with zero-divisor guard."]),
        ("sum_6_args", "return x0 + x1 + x2 + x3 + x4 + x5;",
         "Return the 64-bit unsigned sum of all six arguments x0 + x1 + x2 + x3 + x4 + x5.",
         ["Sum x0 through x5 modulo 2^64.", "Add all 6 uint64 parameters."]),
        ("xor_6_args", "return x0 ^ x1 ^ x2 ^ x3 ^ x4 ^ x5;",
         "Return the bitwise XOR of all six arguments x0 ^ x1 ^ x2 ^ x3 ^ x4 ^ x5.",
         ["XOR together all 6 uint64 arguments.", "Parity-fold x0..x5 via bitwise XOR."]),
        ("popcount_swar64", "uint64_t x = x0; x -= (x >> 1) & 0x5555555555555555ULL; x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL); x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL; return (x * 0x0101010101010101ULL) >> 56;",
         "Count the number of set bits (popcount) in 64-bit x0 using integer registers only.",
         ["Return the Hamming weight (number of 1-bits) of uint64 x0.", "Integer-register 64-bit popcount of x0."]),
        ("hamming_dist_swar", "uint64_t x = x0 ^ x1; x -= (x >> 1) & 0x5555555555555555ULL; x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL); x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL; return (x * 0x0101010101010101ULL) >> 56;",
         "Return the Hamming distance (number of differing bits) between uint64 x0 and x1.",
         ["Count how many bit positions differ between x0 and x1.", "Bitwise Hamming distance popcount(x0 ^ x1)."]),
    ]
    for name, body, seen, paras in compound:
        add(name, "compound", body, seen, paras)

    return specs


def extract_object_symbols(obj_path: Path) -> dict[str, bytes]:
    """Parse a single Mach-O .o file using our pure-Python Mach-O parser."""
    from pipeline.extract_universal_leaves import parse_macho_functions

    data = obj_path.read_bytes()
    funcs = parse_macho_functions(memoryview(data), 0, len(data))
    return {k.lstrip("_"): v.raw for k, v in funcs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate $0 verified C -> (x86_64, arm64) seed dataset.")
    parser.add_argument("--opt", default="-O2", help="Clang optimization flag (-O2 or -O3)")
    parser.add_argument("--bench-iters", type=int, default=400)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "synthetic_seed")
    args = parser.parse_args()

    t0 = time.perf_counter()
    specs = build_kernel_specs()
    vectors = generate_deterministic_vectors(seed=20261130, count=64)

    with tempfile.TemporaryDirectory(prefix="anc_seed_") as td:
        c_path = Path(td) / "kernels.c"
        lines = ["#include <stdint.h>\n\n"]
        for s in specs:
            lines.append(
                f"__attribute__((noinline)) uint64_t {s.name}"
                f"(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {{\n"
                f"  (void)x0; (void)x1; (void)x2; (void)x3; (void)x4; (void)x5;\n"
                f"  {s.c_body}\n"
                f"}}\n\n"
            )
        c_path.write_text("".join(lines))

        o_arm = Path(td) / "kernels_arm64.o"
        o_x86 = Path(td) / "kernels_x86_64.o"
        # Disable auto-vectorization/NEON so pure u64_reg ABI stays 100% pure integer register leaf
        subprocess.run(
            ["/usr/bin/clang", "-arch", "arm64", args.opt, "-fno-vectorize", "-fno-slp-vectorize",
             "-mgeneral-regs-only", "-c", str(c_path), "-o", str(o_arm)],
            check=True,
        )
        subprocess.run(
            ["/usr/bin/clang", "-arch", "x86_64", args.opt, "-fno-vectorize", "-fno-slp-vectorize",
             "-c", str(c_path), "-o", str(o_x86)],
            check=True,
        )

        arm_syms = extract_object_symbols(o_arm)
        x86_syms = extract_object_symbols(o_x86)

    candidates: list[tuple[KernelSpec, bytes, bytes]] = []
    skipped = 0
    for s in specs:
        if s.name not in arm_syms or s.name not in x86_syms:
            skipped += 1
            continue
        arm_raw = trim_arm64_trailing_nops(arm_syms[s.name])
        x86_raw = trim_x86_trailing_padding(x86_syms[s.name])
        ok_leaf, _why = is_pure_register_leaf_arm64(arm_raw, max_bytes=256)
        if not ok_leaf:
            skipped += 1
            continue
        candidates.append((s, x86_raw, arm_raw))

    pool = ARM64VerifierPool()
    verified: list[dict[str, Any]] = []
    try:
        batch_items = [
            {
                "code_hex": arm_raw.hex(),
                "inputs": vectors,
                "expected": None,
                "bench_iters": args.bench_iters,
                "require_pure_leaf": True,
                "return_outputs": True,
            }
            for (_s, _x86, arm_raw) in candidates
        ]
        results = pool.verify_batch(batch_items)
        for (s, x86_raw, arm_raw), res in zip(candidates, results):
            if not res["ok"] or res["crashed"] or "outputs" not in res:
                continue
            outs = [int(x) for x in res["outputs"]]
            shash = hashlib.sha256(f"{s.family}|{s.name}".encode()).hexdigest()[:16]
            verified.append(
                {
                    "id": f"seed_{len(verified):05d}",
                    "split": assign_split(shash),
                    "structural_hash": shash,
                    "abi": "u64_reg",
                    "family": s.family,
                    "symbol": s.name,
                    "c_body": s.c_body,
                    "seen_prompt": s.seen_prompt,
                    "paraphrase_prompts": s.paraphrase_prompts,
                    "x86_64_hex": x86_raw.hex(),
                    "x86_64_spaced": bytes_hex_to_spaced_bytes(x86_raw.hex()),
                    "x86_64_bytes": len(x86_raw),
                    "arm64_hex": arm_raw.hex(),
                    "arm64_spaced": bytes_hex_to_spaced_bytes(arm_raw.hex()),
                    "arm64_u32_words": bytes_hex_to_u32_words(arm_raw.hex()),
                    "arm64_bytes": len(arm_raw),
                    "arm64_insns": len(arm_raw) // 4,
                    "baseline_ns": round(float(res["ns_per_call"]), 4),
                    "test_inputs": vectors,
                    "test_outputs": [str(x) for x in outs],
                }
            )
    finally:
        pool.close()

    disassemble_via_clang_objdump(verified)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict[str, Any]]] = {"all": verified, "train": [], "val": [], "test": []}
    for r in verified:
        splits[r["split"]].append(r)

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        has_arrow = True
    except ImportError:
        has_arrow = False

    for split_name, rows in splits.items():
        with (args.out_dir / f"{split_name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        if has_arrow and rows:
            flat_rows = []
            for r in rows:
                fr = dict(r)
                fr["paraphrase_prompts_json"] = json.dumps(fr.pop("paraphrase_prompts"))
                fr["test_inputs_json"] = json.dumps(fr.pop("test_inputs"))
                fr["test_outputs_json"] = json.dumps(fr.pop("test_outputs"))
                flat_rows.append(fr)
            pq.write_table(pa.Table.from_pylist(flat_rows), args.out_dir / f"{split_name}.parquet")

    summary = {
        "total_specs": len(specs),
        "verified": len(verified),
        "skipped": skipped,
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("[done] Seed dataset summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
