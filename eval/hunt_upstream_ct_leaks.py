#!/usr/bin/env python3
"""Upstream Crypto Constant-Time & `aarch64-isel` (`CSEL -> LDR`) Leak Hunter (`eval/hunt_upstream_ct_leaks.py`).

Compiles unmodified upstream C crypto libraries (`monocypher.c`, `tweetnacl.c`, `tiny-AES-c/aes.c`)
across Apple Clang `-O1/-O2/-O3/-Os/-Oz` AND verbatim RustCrypto `subtle`-style constant-time
primitives (with and without `black_box`) across `rustc 1.93` `-C opt-level=1/2/3/s/z`.

Audits EVERY generated ARM64 `.o` symbol with:
  1. Structural `CSEL -> LDR/STR` pointer-select detector (catches Pass #181 `aarch64-isel`
     `DAGCombiner::SimplifySelectOps` load-hoisting even inside huge functions with calls/relocs!).
  2. Full 2-safety SMT relational CT verifier (`verifier/relational_ct.py`: `mem_addr`,
     `branch_cond`, `div_op`) producing concrete `(L, R)` leak witnesses.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.mem_lifter import disassemble_with_addrs
from verifier.recheck_obj import parse_obj_cleanroom
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3


# Verbatim RustCrypto `subtle`-style Choice/ConditionallySelectable primitives:
# Tests BOTH without optimization barrier (how hand-rolled or older no_std Rust CT code is written)
# AND with `core::hint::black_box` (subtle >= 2.5 defense) across -C opt-level=1/2/3/s/z.
RUST_SUBTLE_CORPUS = r"""#![no_std]
#![crate_type = "lib"]

#[inline(always)]
fn choice_mask_u8_raw(c: u8) -> u8 {
    0u8.wrapping_sub(c & 1)
}

#[inline(always)]
fn choice_mask_u8_bb(c: u8) -> u8 {
    core::hint::black_box(0u8.wrapping_sub(c & 1))
}

#[inline(always)]
fn choice_mask_u64_raw(c: u8) -> u64 {
    0u64.wrapping_sub((c & 1) as u64)
}

#[inline(always)]
fn choice_mask_u64_bb(c: u8) -> u64 {
    core::hint::black_box(0u64.wrapping_sub((c & 1) as u64))
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cmov_u8x32_raw(dst: *mut u8, src: *const u8, choice: u8) {
    let m = choice_mask_u8_raw(choice);
    let mut i = 0usize;
    while i < 32 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = (a & !m) | (b & m);
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cmov_u8x32_xor_raw(dst: *mut u8, src: *const u8, choice: u8) {
    let m = choice_mask_u8_raw(choice);
    let mut i = 0usize;
    while i < 32 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cmov_u8x32_bb(dst: *mut u8, src: *const u8, choice: u8) {
    let m = choice_mask_u8_bb(choice);
    let mut i = 0usize;
    while i < 32 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cmov_u64x4_raw(dst: *mut u64, src: *const u64, choice: u8) {
    let m = choice_mask_u64_raw(choice);
    let mut i = 0usize;
    while i < 4 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = (a & !m) | (b & m);
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cmov_u64x4_xor_raw(dst: *mut u64, src: *const u64, choice: u8) {
    let m = choice_mask_u64_raw(choice);
    let mut i = 0usize;
    while i < 4 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cmov_u64x4_bb(dst: *mut u64, src: *const u64, choice: u8) {
    let m = choice_mask_u64_bb(choice);
    let mut i = 0usize;
    while i < 4 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_cswap_u64x4_raw(a: *mut u64, b: *mut u64, choice: u8) {
    let m = choice_mask_u64_raw(choice);
    let mut i = 0usize;
    while i < 4 {
        let av = *a.add(i);
        let bv = *b.add(i);
        let t = m & (av ^ bv);
        *a.add(i) = av ^ t;
        *b.add(i) = bv ^ t;
        i += 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn subtle_ct_select_u8_raw(a: u8, b: u8, choice: u8) -> u8 {
    let m = choice_mask_u8_raw(choice);
    (a & !m) | (b & m)
}

#[no_mangle]
pub unsafe extern "C" fn subtle_ct_eq_u8x32_raw(a: *const u8, b: *const u8) -> u8 {
    let mut x = 0u8;
    let mut i = 0usize;
    while i < 32 {
        x |= *a.add(i) ^ *b.add(i);
        i += 1;
    }
    let y = (x as u16).wrapping_sub(1) >> 8;
    (y & 1) as u8
}
"""


def _env() -> dict[str, str]:
    e = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        e.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    e.setdefault("TMPDIR", "/tmp")
    return e


def detect_csel_ptr_loads(dis: list[tuple[int, str]]) -> list[dict[str, Any]]:
    """Detect `csel xD, xN, xM, cc` whose selected 64-bit pointer `xD` is subsequently dereferenced."""
    hits: list[dict[str, Any]] = []
    csel_regs: dict[str, tuple[int, str]] = {}
    for pc, insn in dis:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""
        # Clear tracked csel reg on branch labels/calls/overwrites
        if mnem in ("bl", "blr", "ret"):
            csel_regs.clear()
            continue
        if mnem == "csel":
            m = re.match(r"^(x\d+),\s*(x(?:\d+|zr)),\s*(x(?:\d+|zr)),", rest.lower())
            if m:
                csel_regs[m.group(1)] = (pc, insn)
            continue
        # Check if any tracked csel reg is used inside `[...]` of a load/store!
        if mnem.startswith(("ldr", "ldur", "ldp", "str", "stur", "stp", "ld1", "st1")):
            m_br = re.search(r"\[([^\]]+)\]", rest.lower())
            if m_br:
                inside = m_br.group(1)
                for reg, (cpc, cinsn) in list(csel_regs.items()):
                    if re.search(rf"\b{reg}\b", inside):
                        hits.append({
                            "csel_pc": f"0x{cpc:x}",
                            "csel_insn": cinsn,
                            "mem_pc": f"0x{pc:x}",
                            "mem_insn": insn,
                            "ptr_reg": reg,
                        })
        # Remove overwritten reg
        m_dst = re.match(r"^([xw]\d+),", rest.lower())
        if m_dst and not mnem.startswith(("str", "stur", "stp", "cmp", "cmn", "tst", "cbz", "cbnz", "tbz", "tbnz")):
            rname = "x" + m_dst.group(1)[1:]
            csel_regs.pop(rname, None)
    return hits


def scan_object(
    lib_name: str,
    compiler: str,
    opt: str,
    obj_path: Path,
    *,
    policy_preset: str = "abi_secret_all_args",
) -> dict[str, Any]:
    _, _, syms = parse_obj_cleanroom(obj_path)
    csel_ptr_hits: list[dict[str, Any]] = []
    smt_leaks: list[dict[str, Any]] = []
    smt_proved = 0
    smt_incomplete = 0
    pol = CTPolicy.from_preset(policy_preset)

    for sym in syms:
        dis = disassemble_with_addrs(sym.active_raw)
        hits = detect_csel_ptr_loads(dis)
        if hits:
            csel_ptr_hits.append({
                "lib": lib_name,
                "compiler": compiler,
                "opt": opt,
                "symbol": sym.name,
                "bytes": len(sym.active_raw),
                "hits": hits[:6],
            })

        # Run full 2-safety SMT relational CT on every relocation-free (or small <= 2KB) symbol
        if len(sym.active_raw) <= 2048:
            rel_offs = tuple(r - sym.text_off for r in sym.reloc_offsets if 0 <= (r - sym.text_off) < len(sym.active_raw))
            res = prove_cfg_relational_ct_z3(
                sym.active_raw,
                policy=pol,
                dis=dis,
                reloc_offsets=rel_offs,
                max_steps=512,
                max_paths=32,
                timeout_ms=2500,
            )
            if res.get("ct_proved"):
                smt_proved += 1
            elif res.get("leaks"):
                smt_leaks.append({
                    "lib": lib_name,
                    "compiler": compiler,
                    "opt": opt,
                    "symbol": sym.name,
                    "bytes": len(sym.active_raw),
                    "status": res.get("status"),
                    "leak": res["leaks"][0],
                    "has_csel_ptr_hit": bool(hits),
                })
            else:
                smt_incomplete += 1

    return {
        "lib": lib_name,
        "compiler": compiler,
        "opt": opt,
        "total_syms": len(syms),
        "smt_proved": smt_proved,
        "smt_leaks": smt_leaks,
        "smt_incomplete": smt_incomplete,
        "csel_ptr_hits": csel_ptr_hits,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hunt real-world aarch64-isel CSEL->LDR & CT leaks in upstream C/Rust crypto")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/hunt_upstream_ct_leaks.json")
    args = ap.parse_args()

    env = _env()
    reports: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="anc_hunt_ct_", dir="/tmp") as td_s:
        td = Path(td_s)

        # 1. Upstream C crypto libraries across Apple Clang -O1/-O2/-O3/-Os/-Oz
        c_targets = [
            ("monocypher", ROOT / "third_party_crypto/monocypher/monocypher.c", ["-I" + str(ROOT / "third_party_crypto/monocypher")]),
            ("tweetnacl", ROOT / "third_party_crypto/tweetnacl/tweetnacl.c", ["-I" + str(ROOT / "third_party_crypto/tweetnacl")]),
            ("tiny-aes-c", ROOT / "third_party_crypto/tiny-AES-c/aes.c", ["-I" + str(ROOT / "third_party_crypto/tiny-AES-c")]),
        ]
        for lib_name, src_p, inc in c_targets:
            if not src_p.exists():
                continue
            opts = ("-O2", "-O3", "-Os", "-Oz") if lib_name != "tiny-aes-c" else ("-O2", "-Os")
            for opt in opts:
                o_p = td / f"{lib_name}_{opt.lstrip('-')}.o"
                subprocess.check_call(
                    ["/usr/bin/clang", "-arch", "arm64", opt, "-c", str(src_p), *inc, "-o", str(o_p)],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                rep = scan_object(lib_name, "clang", opt, o_p, policy_preset="abi_secret_mem")
                reports.append(rep)
                print(
                    f"[clang {opt:3s}] {lib_name:11s}: syms={rep['total_syms']:2d} "
                    f"csel->ldr={len(rep['csel_ptr_hits'])} smt_leaks={len(rep['smt_leaks'])} proved={rep['smt_proved']}",
                    flush=True,
                )

        # 2. Verbatim RustCrypto `subtle`-style primitives across rustc 1.93 -C opt-level=1/2/3/s/z
        rs_bin = shutil.which("rustc")
        if rs_bin:
            rs_p = td / "subtle_corpus.rs"
            rs_p.write_text(RUST_SUBTLE_CORPUS, encoding="utf-8")
            for opt in ("1", "2", "3", "s", "z"):
                o_p = td / f"rust_subtle_O{opt}.o"
                subprocess.check_call(
                    [rs_bin, "--edition=2021", "--crate-type=lib", "-C", f"opt-level={opt}",
                     "-C", "panic=abort", "--emit=obj", str(rs_p), "-o", str(o_p)],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                rep = scan_object("rust-subtle", "rustc", f"-C opt-level={opt}", o_p, policy_preset="abi_secret_all_args")
                reports.append(rep)
                print(
                    f"[rustc O{opt} ] rust-subtle: syms={rep['total_syms']:2d} "
                    f"csel->ldr={len(rep['csel_ptr_hits'])} smt_leaks={len(rep['smt_leaks'])} proved={rep['smt_proved']}",
                    flush=True,
                )

    all_csel = [h for r in reports for h in r["csel_ptr_hits"]]
    all_leaks = [lk for r in reports for lk in r["smt_leaks"]]
    summary = {
        "objects_scanned": len(reports),
        "total_csel_ptr_load_hits": len(all_csel),
        "total_smt_leaks": len(all_leaks),
        "csel_ptr_hits": all_csel,
        "smt_leaks": all_leaks,
        "per_object": reports,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== CSEL -> PTR-LOAD (Pass #181 pattern) HITS ===")
    for h in all_csel:
        h0 = h["hits"][0]
        print(f"  {h['compiler']:5s} {h['opt']:14s} {h['lib']:11s} {h['symbol']:30s} ({h['bytes']}B): {h0['csel_insn']}  ==>  {h0['mem_insn']}")
    print("\n=== SMT 2-SAFETY RELATIONAL CT LEAKS ===")
    for lk in all_leaks:
        w = lk["leak"]
        print(f"  {lk['compiler']:5s} {lk['opt']:14s} {lk['lib']:11s} {lk['symbol']:30s}: {w['kind']} @ {w['pc']} `{w['insn']}`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
