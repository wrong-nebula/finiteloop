#!/usr/bin/env python3
"""Three-Compiler Defensive Constant-Time Audit & Auto-Hardener (`eval/three_compiler_ct_audit.py`).

Compiles 12 standard constant-time cryptographic idioms across:
  - Apple Clang (`-O1`, `-O2`, `-O3`, `-Os`, `-Oz`)
  - Rustc (`-C opt-level=1/2/3/s/z`)
  - Apple Swift (`-O`, `-Osize`, `-Ounchecked`)

Audits every generated ARM64 symbol with `verifier/relational_ct.py` (2-safety SMT non-interference
+ Bitwuzla replay), catches any optimizer-injected secret branch (`LEAK_FOUND`), and attempts
verified in-place branchless hardening via `anc_opt/diamond_ct.py` + `verifier/recheck_obj.py`.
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

from anc_opt.diamond_ct import rewrite_symbol_sese_diamonds_ct
from verifier.recheck_obj import parse_obj_cleanroom, recheck_object_pair, replay_smt2_certificate
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3


C_SOURCE = r"""
#include <stdint.h>

uint64_t ct_select_mask(uint64_t a, uint64_t b, uint64_t flag) {
    uint64_t m = -(uint64_t)(flag != 0);
    return (a & ~m) | (b & m);
}

uint64_t ct_select_ternary(uint64_t a, uint64_t b, uint64_t flag) {
    return (flag & 1) ? b : a;
}

uint64_t ct_eq_u64(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    return 1ULL ^ ((d | (0ULL - d)) >> 63);
}

uint64_t ct_lt_u64(uint64_t a, uint64_t b) {
    return (a ^ ((a ^ b) | ((a - b) ^ b))) >> 63;
}

uint64_t ct_is_zero_u64(uint64_t x) {
    return 1ULL ^ ((x | (0ULL - x)) >> 63);
}

uint64_t ct_abs_i64(int64_t x) {
    uint64_t ux = (uint64_t)x;
    uint64_t m = (uint64_t)(x >> 63);
    return (ux ^ m) - m;
}

uint64_t ct_max_u64(uint64_t a, uint64_t b) {
    uint64_t lt = (a ^ ((a ^ b) | ((a - b) ^ b))) >> 63;
    uint64_t m = 0ULL - lt;
    return (a & ~m) | (b & m);
}

uint64_t ct_mod_sub(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t diff = a - b;
    uint64_t borrow = (a < b) ? 1ULL : 0ULL;
    return diff + (p & (0ULL - borrow));
}

void ct_cswap32(uint32_t *a, uint32_t *b, uint32_t swap) {
    uint32_t mask = 0U - (swap & 1U);
    for (int i = 0; i < 8; i++) {
        uint32_t t = mask & (a[i] ^ b[i]);
        a[i] ^= t;
        b[i] ^= t;
    }
}

uint64_t ct_memeq16(const uint8_t *a, const uint8_t *b) {
    uint32_t d = 0;
    for (int i = 0; i < 16; i++) {
        d |= (uint32_t)(a[i] ^ b[i]);
    }
    return 1ULL ^ (((uint64_t)d | (0ULL - (uint64_t)d)) >> 63);
}

uint64_t ct_lookup16(const uint8_t *tbl, uint64_t idx) {
    uint64_t out = 0;
    for (uint64_t i = 0; i < 16; i++) {
        uint64_t diff = i ^ (idx & 15ULL);
        uint64_t eq = 1ULL ^ ((diff | (0ULL - diff)) >> 63);
        out |= (uint64_t)tbl[i] & (0ULL - eq);
    }
    return out;
}

void ct_cmov_buf32(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)(0ULL - (cond & 1ULL));
    for (int i = 0; i < 32; i++) {
        dst[i] = (uint8_t)((dst[i] & ~mask) | (src[i] & mask));
    }
}
"""

RUST_SOURCE = r"""
#![no_std]
#![crate_type = "lib"]

#[no_mangle]
pub extern "C" fn ct_select_mask(a: u64, b: u64, flag: u64) -> u64 {
    let m = 0u64.wrapping_sub((flag != 0) as u64);
    (a & !m) | (b & m)
}

#[no_mangle]
pub extern "C" fn ct_select_ternary(a: u64, b: u64, flag: u64) -> u64 {
    if (flag & 1) != 0 { b } else { a }
}

#[no_mangle]
pub extern "C" fn ct_eq_u64(a: u64, b: u64) -> u64 {
    let d = a ^ b;
    1u64 ^ ((d | d.wrapping_neg()) >> 63)
}

#[no_mangle]
pub extern "C" fn ct_lt_u64(a: u64, b: u64) -> u64 {
    (a ^ ((a ^ b) | (a.wrapping_sub(b) ^ b))) >> 63
}

#[no_mangle]
pub extern "C" fn ct_is_zero_u64(x: u64) -> u64 {
    1u64 ^ ((x | x.wrapping_neg()) >> 63)
}

#[no_mangle]
pub extern "C" fn ct_abs_i64(x: i64) -> u64 {
    let ux = x as u64;
    let m = (x >> 63) as u64;
    (ux ^ m).wrapping_sub(m)
}

#[no_mangle]
pub extern "C" fn ct_max_u64(a: u64, b: u64) -> u64 {
    let lt = (a ^ ((a ^ b) | (a.wrapping_sub(b) ^ b))) >> 63;
    let m = 0u64.wrapping_sub(lt);
    (a & !m) | (b & m)
}

#[no_mangle]
pub extern "C" fn ct_mod_sub(a: u64, b: u64, p: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    diff.wrapping_add(p & 0u64.wrapping_sub(borrow as u64))
}

#[no_mangle]
pub unsafe extern "C" fn ct_cswap32(a: *mut u32, b: *mut u32, swap: u32) {
    let mask = 0u32.wrapping_sub(swap & 1);
    let mut i = 0usize;
    while i < 8 {
        let av = *a.add(i);
        let bv = *b.add(i);
        let t = mask & (av ^ bv);
        *a.add(i) = av ^ t;
        *b.add(i) = bv ^ t;
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn ct_memeq16(a: *const u8, b: *const u8) -> u64 {
    let mut d = 0u32;
    let mut i = 0usize;
    while i < 16 {
        d |= (*a.add(i) ^ *b.add(i)) as u32;
        i += 1;
    }
    let d64 = d as u64;
    1u64 ^ ((d64 | d64.wrapping_neg()) >> 63)
}

#[no_mangle]
pub unsafe extern "C" fn ct_lookup16(tbl: *const u8, idx: u64) -> u64 {
    let mut out = 0u64;
    let mut i = 0u64;
    while i < 16 {
        let diff = i ^ (idx & 15);
        let eq = 1u64 ^ ((diff | diff.wrapping_neg()) >> 63);
        out |= (*tbl.add(i as usize) as u64) & 0u64.wrapping_sub(eq);
        i += 1;
    }
    out
}

#[no_mangle]
pub unsafe extern "C" fn ct_cmov_buf32(dst: *mut u8, src: *const u8, cond: u64) {
    let mask = (0u64.wrapping_sub(cond & 1)) as u8;
    let mut i = 0usize;
    while i < 32 {
        let dv = *dst.add(i);
        let sv = *src.add(i);
        *dst.add(i) = (dv & !mask) | (sv & mask);
        i += 1;
    }
}
"""

SWIFT_SOURCE = r"""
@_cdecl("ct_select_mask")
public func ct_select_mask(_ a: UInt64, _ b: UInt64, _ flag: UInt64) -> UInt64 {
    let m: UInt64 = 0 &- (flag != 0 ? 1 : 0)
    return (a & ~m) | (b & m)
}

@_cdecl("ct_select_ternary")
public func ct_select_ternary(_ a: UInt64, _ b: UInt64, _ flag: UInt64) -> UInt64 {
    return (flag & 1) != 0 ? b : a
}

@_cdecl("ct_eq_u64")
public func ct_eq_u64(_ a: UInt64, _ b: UInt64) -> UInt64 {
    let d = a ^ b
    return 1 ^ ((d | (0 &- d)) >> 63)
}

@_cdecl("ct_lt_u64")
public func ct_lt_u64(_ a: UInt64, _ b: UInt64) -> UInt64 {
    return (a ^ ((a ^ b) | ((a &- b) ^ b))) >> 63
}

@_cdecl("ct_is_zero_u64")
public func ct_is_zero_u64(_ x: UInt64) -> UInt64 {
    return 1 ^ ((x | (0 &- x)) >> 63)
}

@_cdecl("ct_abs_i64")
public func ct_abs_i64(_ x: Int64) -> UInt64 {
    let ux = UInt64(bitPattern: x)
    let m = UInt64(bitPattern: x >> 63)
    return (ux ^ m) &- m
}

@_cdecl("ct_max_u64")
public func ct_max_u64(_ a: UInt64, _ b: UInt64) -> UInt64 {
    let lt = (a ^ ((a ^ b) | ((a &- b) ^ b))) >> 63
    let m = 0 &- lt
    return (a & ~m) | (b & m)
}

@_cdecl("ct_mod_sub")
public func ct_mod_sub(_ a: UInt64, _ b: UInt64, _ p: UInt64) -> UInt64 {
    let diff = a &- b
    let borrow: UInt64 = a < b ? 1 : 0
    return diff &+ (p & (0 &- borrow))
}

@_cdecl("ct_cswap32")
public func ct_cswap32(_ a: UnsafeMutablePointer<UInt32>, _ b: UnsafeMutablePointer<UInt32>, _ swap: UInt32) {
    let mask: UInt32 = 0 &- (swap & 1)
    for i in 0..<8 {
        let t = mask & (a[i] ^ b[i])
        a[i] ^= t
        b[i] ^= t
    }
}

@_cdecl("ct_memeq16")
public func ct_memeq16(_ a: UnsafePointer<UInt8>, _ b: UnsafePointer<UInt8>) -> UInt64 {
    var d: UInt32 = 0
    for i in 0..<16 {
        d |= UInt32(a[i] ^ b[i])
    }
    let d64 = UInt64(d)
    return 1 ^ ((d64 | (0 &- d64)) >> 63)
}

@_cdecl("ct_lookup16")
public func ct_lookup16(_ tbl: UnsafePointer<UInt8>, _ idx: UInt64) -> UInt64 {
    var out: UInt64 = 0
    for i in 0..<16 {
        let diff = UInt64(i) ^ (idx & 15)
        let eq = 1 ^ ((diff | (0 &- diff)) >> 63)
        out |= UInt64(tbl[i]) & (0 &- eq)
    }
    return out
}

@_cdecl("ct_cmov_buf32")
public func ct_cmov_buf32(_ dst: UnsafeMutablePointer<UInt8>, _ src: UnsafePointer<UInt8>, _ cond: UInt64) {
    let mask = UInt8(truncatingIfNeeded: 0 &- (cond & 1))
    for i in 0..<32 {
        dst[i] = (dst[i] & ~mask) | (src[i] & mask)
    }
}
"""

SCALAR_SYMS = {
    "_ct_select_mask",
    "_ct_select_ternary",
    "_ct_eq_u64",
    "_ct_lt_u64",
    "_ct_is_zero_u64",
    "_ct_abs_i64",
    "_ct_max_u64",
    "_ct_mod_sub",
}
PTR2_SECRET_X2_SYMS = {"_ct_cswap32", "_ct_cmov_buf32"}
PTR1_SECRET_X1_SYMS = {"_ct_lookup16"}
PTR2_SECRET_MEM_SYMS = {"_ct_memeq16"}
TARGET_SYMS = SCALAR_SYMS | PTR2_SECRET_X2_SYMS | PTR1_SECRET_X1_SYMS | PTR2_SECRET_MEM_SYMS


def _env() -> dict[str, str]:
    e = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        e.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    e.setdefault("TMPDIR", "/tmp")
    return e


def _policy_for(sym_name: str) -> CTPolicy:
    if sym_name in SCALAR_SYMS:
        return CTPolicy(
            name="all_scalar_args_secret",
            secret_gprs=frozenset(range(8)),
            secret_vregs=frozenset(range(32)),
            secret_mem=True,
        )
    if sym_name in PTR1_SECRET_X1_SYMS:
        return CTPolicy(
            name="ptr0_public_arg1_secret",
            secret_gprs=frozenset(range(1, 8)),
            secret_vregs=frozenset(range(32)),
            secret_mem=True,
        )
    if sym_name in PTR2_SECRET_X2_SYMS:
        return CTPolicy.from_preset("abi_secret_all_args")
    return CTPolicy.from_preset("abi_secret_mem")


def _compile_all(td: Path) -> list[tuple[str, str, Path]]:
    env = _env()
    objs: list[tuple[str, str, Path]] = []

    c_src = td / "idioms.c"
    c_src.write_text(C_SOURCE, encoding="utf-8")
    for opt in ("-O1", "-O2", "-O3", "-Os", "-Oz"):
        out_o = td / f"clang_{opt.lstrip('-')}.o"
        rc = subprocess.run(
            ["/usr/bin/clang", "-arch", "arm64", opt, "-c", str(c_src), "-o", str(out_o)],
            env=env, capture_output=True, text=True,
        )
        if rc.returncode == 0:
            objs.append(("clang", opt, out_o))

    rs_bin = shutil.which("rustc")
    if rs_bin:
        rs_src = td / "idioms.rs"
        rs_src.write_text(RUST_SOURCE, encoding="utf-8")
        for opt in ("1", "2", "3", "s", "z"):
            out_o = td / f"rustc_O{opt}.o"
            rc = subprocess.run(
                [rs_bin, "--edition=2021", "--crate-type=lib", f"-C", f"opt-level={opt}",
                 "-C", "panic=abort", "--emit=obj", str(rs_src), "-o", str(out_o)],
                env=env, capture_output=True, text=True,
            )
            if rc.returncode == 0:
                objs.append(("rustc", f"-C opt-level={opt}", out_o))

    sw_bin = shutil.which("swiftc")
    if sw_bin:
        sw_src = td / "idioms.swift"
        sw_src.write_text(SWIFT_SOURCE, encoding="utf-8")
        for opt in ("-O", "-Osize", "-Ounchecked"):
            out_o = td / f"swift_{opt.lstrip('-')}.o"
            rc = subprocess.run(
                [sw_bin, "-target", "arm64-apple-macos15.0", "-module-cache-path", str(td / "swift_mc"),
                 opt, "-parse-as-library", "-c", str(sw_src), "-o", str(out_o)],
                env=env, capture_output=True, text=True,
            )
            if rc.returncode == 0:
                objs.append(("swiftc", opt, out_o))

    return objs


def main() -> int:
    ap = argparse.ArgumentParser(description="3-Compiler (clang/rustc/swiftc) Defensive CT Audit & Auto-Hardener")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/three_compiler_ct_audit.json")
    ap.add_argument("--strict-cert", action="store_true")
    args = ap.parse_args()

    has_bw = bool(shutil.which("bitwuzla"))
    results: list[dict[str, Any]] = []
    leaks: list[dict[str, Any]] = []
    healed: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="anc_3comp_ct_", dir="/tmp") as td_s:
        td = Path(td_s)
        objs = _compile_all(td)
        print(f"Compiled {len(objs)} object files across clang / rustc / swiftc", flush=True)

        for compiler, opt, obj_path in objs:
            _, obj_bytes, syms = parse_obj_cleanroom(obj_path)
            sym_map = {s.name: s for s in syms if s.name in TARGET_SYMS}
            leaky_syms: list[Any] = []

            for name in sorted(sym_map):
                sym = sym_map[name]
                pol = _policy_for(name)
                ct = prove_cfg_relational_ct_z3(
                    sym.active_raw,
                    policy=pol,
                    timeout_ms=6000,
                    max_steps=512,
                    max_paths=64,
                    return_smt2=bool(args.strict_cert and has_bw),
                )
                bw_ok = None
                if ct.get("ct_proved") and ct.get("smt2") and args.strict_cert and has_bw:
                    bw_ok = bool(replay_smt2_certificate(ct["smt2"], secondary_solver="bitwuzla", strict_cert=True).get("ok"))
                row = {
                    "compiler": compiler,
                    "opt": opt,
                    "symbol": name,
                    "bytes": len(sym.active_raw),
                    "status": ct.get("status"),
                    "ct_proved": bool(ct.get("ct_proved")),
                    "bitwuzla_ok": bw_ok,
                    "observations": ct.get("observations_checked", 0),
                    "leak": ct.get("leak_witness"),
                }
                results.append(row)
                if str(ct.get("status", "")).startswith("ct_leak_found"):
                    leaky_syms.append(sym)
                    leaks.append(row)

            # Attempt automatic in-place SESE branchless CT hardening on leaky symbols
            if leaky_syms:
                patched_buf = bytearray(obj_bytes)
                patched_names: list[str] = []
                total_diamonds = 0
                for sym in leaky_syms:
                    rel_offs = [r - sym.text_off for r in sym.reloc_offsets]
                    rw = rewrite_symbol_sese_diamonds_ct(
                        sym.active_raw,
                        reloc_offsets=rel_offs,
                        strict_cert=has_bw,
                        timeout_ms=6000,
                    )
                    if rw.get("patch_count", 0) > 0:
                        new_raw = rw["raw"]
                        patched_buf[sym.file_off : sym.file_off + len(new_raw)] = new_raw
                        patched_names.append(sym.name)
                        total_diamonds += int(rw["patch_count"])
                if patched_names:
                    patched_o = td / f"{obj_path.stem}_hardened.o"
                    patched_o.write_bytes(bytes(patched_buf))
                    rc_rep = recheck_object_pair(
                        obj_path,
                        patched_o,
                        require_ct=True,
                        strict_cert=has_bw,
                        timeout_ms=10000,
                    )
                    healed.append({
                        "compiler": compiler,
                        "opt": opt,
                        "diamonds_patched": total_diamonds,
                        "patched_symbols": patched_names,
                        "recheck_verified": rc_rep["verified"],
                        "recheck_verdict": rc_rep["verdict"],
                    })

    summary = {
        "total_audited": len(results),
        "proved_ct": sum(1 for r in results if r["ct_proved"]),
        "leaks_found": len(leaks),
        "unsupported_or_other": sum(
            1 for r in results if not r["ct_proved"] and not str(r.get("status", "")).startswith("ct_leak_found")
        ),
        "by_compiler": {},
        "leaks": leaks,
        "auto_healed_objects": healed,
    }
    for comp in ("clang", "rustc", "swiftc"):
        sub = [r for r in results if r["compiler"] == comp]
        summary["by_compiler"][comp] = {
            "audited": len(sub),
            "proved_ct": sum(1 for r in sub if r["ct_proved"]),
            "leaks_found": sum(1 for r in sub if str(r.get("status", "")).startswith("ct_leak_found")),
            "other": sum(1 for r in sub if not r["ct_proved"] and not str(r.get("status", "")).startswith("ct_leak_found")),
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")

    print("\n=== 3-COMPILER CONSTANT-TIME AUDIT SUMMARY ===")
    print(json.dumps(summary["by_compiler"], indent=2))
    print(f"Total audited: {summary['total_audited']} | Proved CT: {summary['proved_ct']} | Leaks found: {summary['leaks_found']} | Other: {summary['unsupported_or_other']}")
    for lk in leaks:
        lw = lk.get("leak") or {}
        print(f"  LEAK: {lk['compiler']:6s} {lk['opt']:16s} {lk['symbol']:20s} ({lk['bytes']}B) -> {lw.get('kind')} @ 0x{lw.get('addr', 0):x}: {lw.get('insn')}")
    if healed:
        print("\n=== AUTO-HARDENED & RECHECKED OBJECTS ===")
        for h in healed:
            print(f"  HEALED: {h['compiler']} {h['opt']} diamonds={h['diamonds_patched']} syms={h['patched_symbols']} recheck={h['recheck_verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
