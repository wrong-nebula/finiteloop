#!/usr/bin/env python3
"""Cross-Library & Cross-Language Formal Binary Equivalence Matrix (`eval/rosetta_crypto_equiv_matrix.py`).

Formally proves bit-exact ARM64 machine-code equivalence (or extracts exact diverging
counterexamples) across independent C (Clang 16), Rust (rustc 1.93), Swift (swiftc 6.0),
hand-written NEON, and bundled open-source Monocypher & TweetNaCl binaries using:
  - `verifier/mem_lifter.py` (`alias_mode="same_or_disjoint"` & `"any"`)
  - `verifier/arm64_lifter.py` (`prove_arm64_equiv_z3`)
  - `verifier/recheck_obj.py` (`replay_smt2_certificate` on Z3 + Bitwuzla `--strict-cert`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.arm64_asm_encoder import encode_arm64_asm
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.mem_lifter import prove_mem64_equiv_z3
from verifier.recheck_obj import parse_obj_cleanroom, replay_smt2_certificate


C_SRC = r"""
#include <stdint.h>

int verify16_c(const uint8_t *a, const uint8_t *b) {
    uint32_t d = 0;
    for (int i = 0; i < 16; i++) d |= (uint32_t)(a[i] ^ b[i]);
    return (int)((1ULL & ((d - 1ULL) >> 8)) - 1ULL);
}

int verify32_c(const uint8_t *a, const uint8_t *b) {
    uint32_t d = 0;
    for (int i = 0; i < 32; i++) d |= (uint32_t)(a[i] ^ b[i]);
    return (int)((1ULL & ((d - 1ULL) >> 8)) - 1ULL);
}

// Divergent convention: returns +1 on mismatch instead of -1
int verify16_pos1(const uint8_t *a, const uint8_t *b) {
    uint32_t d = 0;
    for (int i = 0; i < 16; i++) d |= (uint32_t)(a[i] ^ b[i]);
    return d != 0 ? 1 : 0;
}

void cswap32_c(uint8_t *a, uint8_t *b, uint64_t swap) {
    uint8_t mask = (uint8_t)(0ULL - (swap & 1ULL));
    for (int i = 0; i < 32; i++) {
        uint8_t t = mask & (a[i] ^ b[i]);
        a[i] ^= t;
        b[i] ^= t;
    }
}

uint64_t ct_lt_c(uint64_t a, uint64_t b) {
    return (a ^ ((a ^ b) | ((a - b) ^ b))) >> 63;
}

uint64_t ct_mod_sub_c(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t diff = a - b;
    uint64_t borrow = (a < b) ? 1ULL : 0ULL;
    return diff + (p & (0ULL - borrow));
}
"""

RUST_SRC = r"""
#![no_std]
#![crate_type = "lib"]

#[no_mangle]
pub unsafe extern "C" fn verify16_rs(a: *const u8, b: *const u8) -> i32 {
    let mut d = 0u32;
    let mut i = 0usize;
    while i < 16 {
        d |= (*a.add(i) ^ *b.add(i)) as u32;
        i += 1;
    }
    (((1u64 & ((d as u64).wrapping_sub(1) >> 8)).wrapping_sub(1)) as u32) as i32
}

#[no_mangle]
pub unsafe extern "C" fn verify32_rs(a: *const u8, b: *const u8) -> i32 {
    let mut d = 0u32;
    let mut i = 0usize;
    while i < 32 {
        d |= (*a.add(i) ^ *b.add(i)) as u32;
        i += 1;
    }
    (((1u64 & ((d as u64).wrapping_sub(1) >> 8)).wrapping_sub(1)) as u32) as i32
}

#[no_mangle]
pub unsafe extern "C" fn cswap32_rs(a: *mut u8, b: *mut u8, swap: u64) {
    let mask = 0u64.wrapping_sub(swap & 1) as u8;
    let mut i = 0usize;
    while i < 32 {
        let av = *a.add(i);
        let bv = *b.add(i);
        let t = mask & (av ^ bv);
        *a.add(i) = av ^ t;
        *b.add(i) = bv ^ t;
        i += 1;
    }
}

#[no_mangle]
pub extern "C" fn ct_lt_rs(a: u64, b: u64) -> u64 {
    (a < b) as u64
}

#[no_mangle]
pub extern "C" fn ct_mod_sub_rs(a: u64, b: u64, p: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    diff.wrapping_add(p & 0u64.wrapping_sub(borrow as u64))
}
"""

SWIFT_SRC = r"""
@_cdecl("verify16_sw")
public func verify16_sw(_ a: UnsafePointer<UInt8>, _ b: UnsafePointer<UInt8>) -> Int32 {
    var d: UInt32 = 0
    for i in 0..<16 {
        d |= UInt32(a[i] ^ b[i])
    }
    let eq: UInt64 = 1 & ((UInt64(d) &- 1) >> 8)
    return Int32(truncatingIfNeeded: eq &- 1)
}

@_cdecl("verify32_sw")
public func verify32_sw(_ a: UnsafePointer<UInt8>, _ b: UnsafePointer<UInt8>) -> Int32 {
    var d: UInt32 = 0
    for i in 0..<32 {
        d |= UInt32(a[i] ^ b[i])
    }
    let eq: UInt64 = 1 & ((UInt64(d) &- 1) >> 8)
    return Int32(truncatingIfNeeded: eq &- 1)
}

@_cdecl("cswap32_sw")
public func cswap32_sw(_ a: UnsafeMutablePointer<UInt8>, _ b: UnsafeMutablePointer<UInt8>, _ swap: UInt64) {
    let mask = UInt8(truncatingIfNeeded: 0 &- (swap & 1))
    for i in 0..<32 {
        let av = a[i]
        let bv = b[i]
        let t = mask & (av ^ bv)
        a[i] = av ^ t
        b[i] = bv ^ t
    }
}

@_cdecl("ct_lt_sw")
public func ct_lt_sw(_ a: UInt64, _ b: UInt64) -> UInt64 {
    return a < b ? 1 : 0
}

@_cdecl("ct_mod_sub_sw")
public func ct_mod_sub_sw(_ a: UInt64, _ b: UInt64, _ p: UInt64) -> UInt64 {
    let diff = a &- b
    let borrow: UInt64 = a < b ? 1 : 0
    return diff &+ (p & (0 &- borrow))
}
"""

NEON_CSWAP32_ASM = """
and w8, w2, #1
neg w8, w8
dup.4s v4, w8
ldp q0, q1, [x0]
ldp q2, q3, [x1]
eor.16b v5, v0, v2
eor.16b v6, v1, v3
and.16b v5, v5, v4
and.16b v6, v6, v4
eor.16b v0, v0, v5
eor.16b v2, v2, v5
eor.16b v1, v1, v6
eor.16b v3, v3, v6
stp q0, q1, [x0]
stp q2, q3, [x1]
ret
"""


def _env() -> dict[str, str]:
    e = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        e.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    e.setdefault("TMPDIR", "/tmp")
    return e


def _load_sym_map(obj: Path) -> dict[str, bytes]:
    _, _, syms = parse_obj_cleanroom(obj)
    return {s.name: s.active_raw for s in syms}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-language & cross-library ARM64 equivalence matrix")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/rosetta_crypto_equiv_matrix.json")
    args = ap.parse_args()

    has_bw = bool(shutil.which("bitwuzla"))
    env = _env()

    with tempfile.TemporaryDirectory(prefix="anc_rosetta_", dir="/tmp") as td_s:
        td = Path(td_s)
        c_p = td / "ref.c"
        rs_p = td / "ref.rs"
        sw_p = td / "ref.swift"
        c_p.write_text(C_SRC, encoding="utf-8")
        rs_p.write_text(RUST_SRC, encoding="utf-8")
        sw_p.write_text(SWIFT_SRC, encoding="utf-8")

        c_o = td / "c_O2.o"
        rs_o = td / "rs_O3.o"
        sw_o = td / "sw_O.o"
        subprocess.check_call(["/usr/bin/clang", "-arch", "arm64", "-O2", "-c", str(c_p), "-o", str(c_o)], env=env)
        subprocess.check_call(
            [shutil.which("rustc") or "rustc", "--edition=2021", "--crate-type=lib", "-C", "opt-level=3",
             "-C", "panic=abort", "--emit=obj", str(rs_p), "-o", str(rs_o)],
            env=env,
        )
        subprocess.check_call(
            ["/usr/bin/swiftc", "-target", "arm64-apple-macos15.0", "-module-cache-path", str(td / "sw_mc"),
             "-O", "-parse-as-library", "-c", str(sw_p), "-o", str(sw_o)],
            env=env,
        )

        c_syms = _load_sym_map(c_o)
        rs_syms = _load_sym_map(rs_o)
        sw_syms = _load_sym_map(sw_o)
        mono_syms = _load_sym_map(ROOT / "studio/public/samples/monocypher_O2.o")
        tweet_syms = _load_sym_map(ROOT / "studio/public/samples/tweetnacl_O2.o")
        neon_cswap = encode_arm64_asm(NEON_CSWAP32_ASM, require_ret=True).raw

        families: list[tuple[str, str, dict[str, bytes], dict[str, Any]]] = [
            (
                "verify16",
                "mem64",
                {
                    "Monocypher_C": mono_syms["_crypto_verify16"],
                    "TweetNaCl_C": tweet_syms["_crypto_verify_16_tweet"],
                    "Clang16_C": c_syms["_verify16_c"],
                    "Rust193": rs_syms["_verify16_rs"],
                    "Swift6": sw_syms["_verify16_sw"],
                    "Divergent_pos1": c_syms["_verify16_pos1"],
                },
                {"in_rw": False, "alias_mode": "any"},
            ),
            (
                "verify32",
                "mem64",
                {
                    "Monocypher_C": mono_syms["_crypto_verify32"],
                    "TweetNaCl_C": tweet_syms["_crypto_verify_32_tweet"],
                    "Clang16_C": c_syms["_verify32_c"],
                    "Rust193": rs_syms["_verify32_rs"],
                    "Swift6": sw_syms["_verify32_sw"],
                },
                {"in_rw": False, "alias_mode": "any"},
            ),
            (
                "cswap32",
                "mem64",
                {
                    "Clang16_C": c_syms["_cswap32_c"],
                    "Rust193": rs_syms["_cswap32_rs"],
                    "Swift6": sw_syms["_cswap32_sw"],
                    "Hand_NEON": neon_cswap,
                },
                {"in_rw": True, "alias_mode": "same_or_disjoint"},
            ),
            (
                "ct_lt_u64",
                "scalar",
                {
                    "Clang16_C": c_syms["_ct_lt_c"],
                    "Rust193": rs_syms["_ct_lt_rs"],
                    "Swift6": sw_syms["_ct_lt_sw"],
                },
                {},
            ),
            (
                "ct_mod_sub",
                "scalar",
                {
                    "Clang16_C": c_syms["_ct_mod_sub_c"],
                    "Rust193": rs_syms["_ct_mod_sub_rs"],
                    "Swift6": sw_syms["_ct_mod_sub_sw"],
                },
                {},
            ),
        ]

        report: dict[str, Any] = {}
        print("\n=== ROSETTA STONE CROSS-LANGUAGE / CROSS-LIBRARY EQUIVALENCE MATRIX ===")
        for fam, kind, impls, kw in families:
            names = list(impls.keys())
            ref_name = names[0]
            ref_raw = impls[ref_name]
            edges = []
            print(f"\n[{fam}] Reference: {ref_name} ({len(ref_raw)}B) | mode={kw.get('alias_mode', 'scalar_2^384')}")
            for other in names[1:]:
                cand_raw = impls[other]
                if kind == "mem64":
                    res = prove_mem64_equiv_z3(
                        ref_raw, cand_raw, timeout_ms=8000, return_smt2=True, **kw
                    )
                else:
                    res = prove_arm64_equiv_z3(ref_raw, cand_raw, timeout_ms=5000, return_smt2=True)
                bw_ok = None
                if res.get("proved_equiv") and res.get("smt2") and has_bw:
                    bw_ok = bool(replay_smt2_certificate(res["smt2"], secondary_solver="bitwuzla", strict_cert=True).get("ok"))
                edge = {
                    "ref": ref_name,
                    "cand": other,
                    "ref_bytes": len(ref_raw),
                    "cand_bytes": len(cand_raw),
                    "proved_equiv": bool(res.get("proved_equiv")),
                    "bitwuzla_ok": bw_ok,
                    "status": res.get("status"),
                    "counterexample": res.get("counterexample"),
                }
                edges.append(edge)
                mark = "EQUIV (Z3+Bitwuzla)" if (edge["proved_equiv"] and bw_ok) else ("EQUIV" if edge["proved_equiv"] else "DIVERGES")
                print(f"  {ref_name:14s} vs {other:14s} ({len(ref_raw):3d}B vs {len(cand_raw):3d}B): {mark:20s} [{edge['status']}]")
            report[fam] = edges

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
