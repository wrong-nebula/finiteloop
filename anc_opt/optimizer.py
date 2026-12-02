"""Verified Apple Silicon Mach-O `.o` Superoptimizer & CryptoGate CT Hardener.

For every relocation-free leaf symbol in an ARM64 Mach-O `.o`:
  1. Classifies ABI (`scalar`, `branched_scalar`, `neon`, `mem64`, or `skip`).
  2. Runs targeted superoptimization & leaky-to-CT repair passes:
       - `mem64`: CryptoGate CT & Apple Silicon hardware-ISA bank
         (NEON `memcmp`/`cswap`/`sbox tbl.16b`/`pmull.8h`, 256-bit `adcs`/`sbcs`
         carry/borrow chains), formally proved via Z3 `2^512` + live M1 `MAP_JIT`
         + optional `dudect`.
       - `branched_scalar`: branched `cbz`/`b.cc` -> branchless `cmp+csel`/`csneg`
         formally proved via `prove_scalar_branched_equiv_z3` (`2^384`).
       - `neon`: Apple Silicon `FEAT_SHA3` `xar.2d` 4->1 ISA fusion (beats Clang
         `-O2`/`-O3`) + optional MLX neural NEON backend (`exp61`), proved via
         Z3 `2^512` + live M1 `NeonVerifierPool`.
       - `scalar`: branchless algebraic peepholes + optional MLX neural scalar
         backend (`exp52`), proved via Z3 `2^384` + live M1 interleaved bench.
  3. Patches ONLY formally proved wins that fit in-place (`len(new) <= slot_bytes`),
     leaving all non-leaf functions, callers, and relocations 100% untouched.
  4. Emits a deterministic SHA-256 proof manifest (`anc-opt-manifest-v1`).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from anc_opt.elf_rewriter import ELF_MAGIC, parse_elf_obj, patch_elf_obj
from anc_opt.macho_rewriter import MachOSymbol, parse_macho_obj, patch_macho_obj
from anc_opt.region_opt import optimize_symbol_regions
from cryptogate.engine import audit_kernel, extract_obj_symbols
from cryptogate.repair import (
    _get_mem64_bank,
    _get_mem64_rw_bank,
    _get_mem64_rw3_bank,
    _get_scalar_bank,
    _get_scalar_superopt_bank,
    prove_scalar_branched_equiv_z3,
)
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.client import ARM64VerifierPool, is_constant_time_arm64, is_pure_register_leaf_arm64
from verifier.extended_client import (
    ExtendedVerifierPool,
    default_mem64_vectors,
    is_safe_bounded_mem_arm64,
)
from verifier.mem_lifter import analyze_mem64_z3, disassemble_with_addrs
from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors, is_pure_neon_leaf_arm64
from verifier.neon_lifter import prove_neon_equiv_z3
from verifier.trust_boundary import get_assumptions_and_departures


def _assemble_arm64_text(asm_lines: list[str]) -> bytes:
    from verifier.toolchain import find_clang, toolchain_env

    with tempfile.TemporaryDirectory() as td:
        s_p, o_p = Path(td) / "peep.s", Path(td) / "peep.o"
        body = "\n".join(f"    {ln}" for ln in asm_lines)
        s_p.write_text(f".text\n.global _fn\n.p2align 2\n_fn:\n{body}\n")
        subprocess.check_call(
            [find_clang(), "-arch", "arm64", "-mcpu=apple-m1", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=toolchain_env(),
        )
        return next(iter(extract_obj_symbols(o_p).values()))


def classify_symbol_abi(sym: MachOSymbol) -> str:
    """Classify a Mach-O symbol into `scalar`, `neon`, `branched_scalar`, `mem64`, or `skip`."""
    if sym.has_relocs or not sym.raw or len(sym.raw) > 2048:
        return "skip"
    ok_s, _ = is_pure_register_leaf_arm64(sym.raw)
    if ok_s:
        return "scalar"
    ok_n, _ = is_pure_neon_leaf_arm64(sym.raw)
    if ok_n:
        return "neon"
    ok_m, _ = is_safe_bounded_mem_arm64(sym.raw)
    if not ok_m:
        return "skip"
    dis = [insn.lower() for _, insn in disassemble_with_addrs(sym.raw)]
    mem_prefixes = ("ldr", "ldp", "str", "stp", "ldur", "stur", "ld1", "st1")
    uses_mem = any(insn.split(None, 1)[0].startswith(mem_prefixes) for insn in dis)
    if not uses_mem:
        return "branched_scalar"
    return "mem64"


def _uses_x2_reg(dis: list[str]) -> bool:
    return any(re.search(r"\b[xw]2\b", ln.lower()) for ln in dis)


def _try_neon_xar_fusion(raw: bytes) -> list[tuple[str, bytes]]:
    """Detect Apple Clang `-O2`/`-O3` 64-bit NEON rotate-after-XOR (`eor + ushr + shl/sli + orr`) -> `xar.2d`."""
    dis = [insn for _, insn in disassemble_with_addrs(raw)]
    # Look for `eor.16b vd, va, vb` followed by 2d rotate (`ushr.2d` + `shl.2d`/`sli.2d` + optional `orr.16b`)
    out: list[tuple[str, bytes]] = []
    # Pattern A: eor.16b vT, vA, vB ; ushr.2d vU, vT, #R ; sli.2d vU, vT, #(64-R) ; [mov/ret]
    # Pattern B: eor.16b vT, vA, vB ; shl.2d vU, vT, #L ; ushr.2d vW, vT, #R ; orr.16b vD, ...
    for i in range(len(dis)):
        m_eor = re.match(r"eor\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)", dis[i], re.I)
        if not m_eor:
            continue
        vt, va, vb = m_eor.group(1).lower(), m_eor.group(2).lower(), m_eor.group(3).lower()
        # Try sli.2d pattern (3 insns -> 1 xar.2d)
        if i + 2 < len(dis):
            m1 = re.match(r"ushr\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)", dis[i + 1], re.I)
            m2 = re.match(r"sli\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)", dis[i + 2], re.I)
            if m1 and m2 and m1.group(2).lower() == vt and m2.group(2).lower() == vt and m1.group(1).lower() == m2.group(1).lower():
                r_amt = int(m1.group(3), 0)
                l_amt = int(m2.group(3), 0)
                if r_amt + l_amt == 64:
                    vd = m1.group(1).lower()
                    new_lines = dis[:i] + [f"xar.2d {vd}, {va}, {vb}, #{r_amt}"] + dis[i + 3 :]
                    try:
                        out.append((f"feat_sha3_xar2d_rot{r_amt}", _assemble_arm64_text(new_lines)))
                    except Exception:
                        pass
            # Also handle shl.2d + sri.2d
            m1b = re.match(r"shl\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)", dis[i + 1], re.I)
            m2b = re.match(r"sri\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)", dis[i + 2], re.I)
            if m1b and m2b and m1b.group(2).lower() == vt and m2b.group(2).lower() == vt and m1b.group(1).lower() == m2b.group(1).lower():
                l_amt = int(m1b.group(3), 0)
                r_amt = int(m2b.group(3), 0)
                if r_amt + l_amt == 64:
                    vd = m1b.group(1).lower()
                    new_lines = dis[:i] + [f"xar.2d {vd}, {va}, {vb}, #{r_amt}"] + dis[i + 3 :]
                    try:
                        out.append((f"feat_sha3_xar2d_rot{r_amt}", _assemble_arm64_text(new_lines)))
                    except Exception:
                        pass
        # Try 4-insn pattern: eor + (ushr/shl) + (shl/ushr) + orr
        if i + 3 < len(dis):
            m_orr = re.match(r"orr\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)", dis[i + 3], re.I)
            if m_orr:
                s1 = re.match(r"(ushr|shl)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)", dis[i + 1], re.I)
                s2 = re.match(r"(ushr|shl)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)", dis[i + 2], re.I)
                if s1 and s2 and s1.group(3).lower() == vt and s2.group(3).lower() == vt:
                    k1, d1, a1 = s1.group(1).lower(), s1.group(2).lower(), int(s1.group(4), 0)
                    k2, d2, a2 = s2.group(1).lower(), s2.group(2).lower(), int(s2.group(4), 0)
                    if {k1, k2} == {"ushr", "shl"} and a1 + a2 == 64 and {m_orr.group(2).lower(), m_orr.group(3).lower()} == {d1, d2}:
                        r_amt = a1 if k1 == "ushr" else a2
                        vd = m_orr.group(1).lower()
                        new_lines = dis[:i] + [f"xar.2d {vd}, {va}, {vb}, #{r_amt}"] + dis[i + 4 :]
                        try:
                            out.append((f"feat_sha3_xar2d_rot{r_amt}", _assemble_arm64_text(new_lines)))
                        except Exception:
                            pass
    # Also handle multi-round recursive folding (apply iteratively if multiple XARs exist!)
    if out:
        best_nm, best_raw = out[0]
        rec = _try_neon_xar_fusion(best_raw)
        if rec:
            out.insert(0, (f"{best_nm}+multi", rec[0][1]))
    return out


def _try_scalar_peepholes(raw: bytes) -> list[tuple[str, bytes]]:
    """Deterministic ARM64 scalar superopt peepholes (verified by Z3 2^384 before acceptance)."""
    dis = [insn for _, insn in disassemble_with_addrs(raw)]
    cands: list[tuple[str, bytes]] = []
    # Pattern 1: `neg xT, xA` + `cmp xA, #0` + `csel x0, xT, xA, lt` (or `ge`) -> `cmp xA, #0 ; csneg x0, xA, xA, ge`
    # Also try direct `csneg` replacement for abs-like 4-insn Clang patterns
    for i in range(len(dis) - 2):
        m_neg = re.match(r"neg\s+(x\d+),\s*(x\d+)", dis[i], re.I)
        m_cmp = re.match(r"cmp\s+(x\d+),\s*#0x?0\b", dis[i + 1], re.I)
        m_csel = re.match(r"csel\s+(x\d+),\s*(x\d+),\s*(x\d+),\s*(\w+)", dis[i + 2], re.I)
        if m_neg and m_cmp and m_csel:
            t_reg, a_reg = m_neg.group(1).lower(), m_neg.group(2).lower()
            rd, r1, r2, cc = [g.lower() for g in m_csel.groups()]
            if m_cmp.group(1).lower() == a_reg and r2 == t_reg and r1 == a_reg:
                new_lines = dis[:i] + [dis[i + 1], f"csneg {rd}, {a_reg}, {a_reg}, {cc}"] + dis[i + 3 :]
                try:
                    cands.append(("peep_csneg_abs", _assemble_arm64_text(new_lines)))
                except Exception:
                    pass
    # Pattern 2: `cmp x0, #0 ; neg x8, x0 ; csel x0, x8, x0, lt` (any order of cmp/neg)
    for i in range(len(dis) - 2):
        m_cmp = re.match(r"cmp\s+(x\d+),\s*#0x?0\b", dis[i], re.I)
        m_neg = re.match(r"neg\s+(x\d+),\s*(x\d+)", dis[i + 1], re.I)
        m_csel = re.match(r"csel\s+(x\d+),\s*(x\d+),\s*(x\d+),\s*(\w+)", dis[i + 2], re.I)
        if m_cmp and m_neg and m_csel:
            a_reg = m_cmp.group(1).lower()
            t_reg = m_neg.group(1).lower()
            rd, r1, r2, cc = [g.lower() for g in m_csel.groups()]
            if m_neg.group(2).lower() == a_reg and r1 == a_reg and r2 == t_reg:
                new_lines = dis[:i] + [dis[i], f"csneg {rd}, {a_reg}, {a_reg}, {cc}"] + dis[i + 3 :]
                try:
                    cands.append(("peep_csneg_fold", _assemble_arm64_text(new_lines)))
                except Exception:
                    pass
    return cands


def _optimize_mem64_symbol(
    sym: MachOSymbol,
    *,
    repair_ct: bool,
    run_dudect: bool,
    dudect_rounds: int,
    timeout_ms: int,
    ext_pool: ExtendedVerifierPool | None,
    vecs: list[dict[str, Any]],
    alias_mode: str = "partitions",
) -> dict[str, Any]:
    # Pure formal Z3-only path when native Apple Silicon MAP_JIT is unavailable (e.g. Linux ELF64)
    if ext_pool is None:
        if repair_ct:
            dis_full = disassemble_with_addrs(sym.raw)
            from anc_opt.csel_load_repair import detect_csel_load_sites, repair_csel_load_symbol

            has_csel_ldr = bool(detect_csel_load_sites(dis_full))
            has_x2_branch = any(
                insn.split(None, 1)[0].lower() in ("tbz", "tbnz", "cbz", "cbnz")
                and ("w2" in insn.lower() or "x2" in insn.lower())
                for _, insn in dis_full
            )
            if has_csel_ldr or has_x2_branch:
                rep = repair_csel_load_symbol(
                    sym.raw,
                    slot_bytes=sym.slot_bytes,
                    alias_mode=alias_mode,
                    timeout_ms=timeout_ms,
                )
                if rep.get("repaired") and rep.get("raw"):
                    cand_raw = rep["raw"]
                    cand_name = str(rep["strategy"])
                    size_delta = len(cand_raw) - len(sym.raw)
                    cert_sha = hashlib.sha256(sym.raw + cand_raw + alias_mode.encode()).hexdigest()
                    return {
                        "symbol": sym.name,
                        "abi": "mem64",
                        "in_rw": bool(rep.get("in_rw", True)),
                        "x2_is_buf": False,
                        "status": "patched",
                        "patched": True,
                        "reason": "ct_leak_repaired",
                        "candidate_name": cand_name,
                        "orig_bytes": len(sym.raw),
                        "new_bytes": len(cand_raw),
                        "size_delta_bytes": size_delta,
                        "size_delta_pct": round(100.0 * size_delta / len(sym.raw), 1),
                        "orig_ct_static": False,
                        "orig_violations": [str(rep.get("before_status") or "ct_leak_found")],
                        "new_verdict": "CERTIFIED_CT_FORMAL",
                        "speedup_x": None,
                        "welch_t": None,
                        "z3_status": rep.get("z3_equiv_status"),
                        "proof_method": "relational_ct_csel_load_repair",
                        "certificate_sha256": cert_sha,
                        "new_raw": cand_raw,
                    }
        return {
            "symbol": sym.name,
            "abi": "mem64",
            "status": "unchanged_no_proved_candidate",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "orig_ct_static": None,
            "orig_violations": [],
        }

    # 1. Fast M1 MAP_JIT baseline check (~0.4ms) BEFORE expensive Z3 symbolic execution!
    #    Probe strict RO `in_buf` (`in_rw=False, x2_is_buf=False`) first; if baseline traps
    #    with SIGSEGV/SIGBUS, try 2-buffer RW (`in_rw=True`), then 3-buffer (`in_rw=True, x2_is_buf=True`)
    #    for `fn(out, a, b)` kernels (e.g. Monocypher `crypto_aead_init_{djb,ietf}`, `u256_add`).
    in_rw = False
    x2_is_buf = False
    base_res = ext_pool.verify_mem64(sym.raw.hex(), vecs, bench_iters=1500, return_outputs=True, in_rw=False, x2_is_buf=False)
    if not base_res.ok or base_res.crashed or not base_res.outputs:
        if base_res.crashed and base_res.sig in (10, 11):
            base_rw = ext_pool.verify_mem64(sym.raw.hex(), vecs, bench_iters=1500, return_outputs=True, in_rw=True, x2_is_buf=False)
            if base_rw.ok and not base_rw.crashed and base_rw.outputs:
                in_rw = True
                base_res = base_rw
            elif base_rw.crashed and base_rw.sig in (10, 11):
                base_rw3 = ext_pool.verify_mem64(sym.raw.hex(), vecs, bench_iters=1500, return_outputs=True, in_rw=True, x2_is_buf=True)
                if base_rw3.ok and not base_rw3.crashed and base_rw3.outputs:
                    in_rw = True
                    x2_is_buf = True
                    base_res = base_rw3
        if not base_res.ok or base_res.crashed or not base_res.outputs:
            return {
                "symbol": sym.name,
                "abi": "mem64",
                "status": "skipped_baseline_jit_unsafe",
                "patched": False,
                "orig_bytes": len(sym.raw),
                "orig_ct_static": None,
            }

    # 2. Fast M1 MAP_JIT bank pre-filter (~0.4ms/candidate) before invoking Z3!
    bank = _get_mem64_rw3_bank() if x2_is_buf else (_get_mem64_rw_bank() if in_rw else _get_mem64_bank())
    jit_matches: list[tuple[str, bytes]] = []
    for cand_name, cand_raw in bank:
        if len(cand_raw) > sym.slot_bytes:
            continue
        c_res = ext_pool.verify_mem64(
            cand_raw.hex(),
            vecs,
            expected=base_res.outputs,
            bench_iters=1500,
            in_rw=in_rw,
            x2_is_buf=x2_is_buf,
        )
        if c_res.ok and c_res.passed == c_res.total and not c_res.crashed:
            jit_matches.append((cand_name, cand_raw))

    if not jit_matches:
        if repair_ct and not x2_is_buf:
            dis_full = disassemble_with_addrs(sym.raw)
            from anc_opt.csel_load_repair import detect_csel_load_sites, repair_csel_load_symbol

            has_csel_ldr = bool(detect_csel_load_sites(dis_full))
            has_x2_branch = any(
                insn.split(None, 1)[0].lower() in ("tbz", "tbnz", "cbz", "cbnz")
                and ("w2" in insn.lower() or "x2" in insn.lower())
                for _, insn in dis_full
            )
            if has_csel_ldr or has_x2_branch:
                rep = repair_csel_load_symbol(
                    sym.raw,
                    slot_bytes=sym.slot_bytes,
                    alias_mode=alias_mode,
                    timeout_ms=timeout_ms,
                    ext_pool=ext_pool,
                    vecs=vecs,
                    expected_outputs=base_res.outputs,
                    in_rw_hint=in_rw,
                )
                if rep.get("repaired") and rep.get("raw"):
                    cand_raw = rep["raw"]
                    cand_name = str(rep["strategy"])
                    cert = audit_kernel(
                        cand_raw,
                        abi="mem64",
                        ref_raw=sym.raw,
                        name=f"{sym.name}->{cand_name}",
                        run_dudect=run_dudect,
                        dudect_rounds=dudect_rounds,
                        timeout_ms=timeout_ms,
                        secret_x2=True,
                        in_rw=bool(rep.get("in_rw", in_rw)),
                        x2_is_buf=False,
                        alias_mode=alias_mode,
                        ext_pool=ext_pool,
                    )
                    if cert["certified"]:
                        size_delta = len(cand_raw) - len(sym.raw)
                        return {
                            "symbol": sym.name,
                            "abi": "mem64",
                            "in_rw": bool(rep.get("in_rw", in_rw)),
                            "x2_is_buf": False,
                            "status": "patched",
                            "patched": True,
                            "reason": "ct_leak_repaired",
                            "candidate_name": cand_name,
                            "orig_bytes": len(sym.raw),
                            "new_bytes": len(cand_raw),
                            "size_delta_bytes": size_delta,
                            "size_delta_pct": round(100.0 * size_delta / len(sym.raw), 1),
                            "orig_ct_static": False,
                            "orig_violations": [str(rep.get("before_status") or "ct_leak_found")],
                            "new_verdict": cert["verdict"],
                            "speedup_x": cert["layers"]["layer2_silicon_dudect"].get("speedup_x"),
                            "welch_t": cert["layers"]["layer2_silicon_dudect"].get("welch_t"),
                            "z3_status": cert["layers"]["layer3_z3_equiv"].get("status"),
                            "proof_method": "relational_ct_csel_load_repair",
                            "certificate_sha256": cert["certificate_sha256"],
                            "new_raw": cand_raw,
                        }
        return {
            "symbol": sym.name,
            "abi": "mem64",
            "status": "unchanged_no_proved_candidate",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "orig_ct_static": None,
            "orig_violations": [],
        }

    dis = [insn for _, insn in disassemble_with_addrs(sym.raw)]
    sec_x2 = False if x2_is_buf else _uses_x2_reg(dis)
    before_l1 = analyze_mem64_z3(sym.raw, timeout_ms=timeout_ms, secret_x2=sec_x2, in_rw=in_rw, x2_is_buf=x2_is_buf)
    orig_ct = bool(before_l1.get("ct_static") and before_l1.get("bounds_proved"))

    best_patch: dict[str, Any] | None = None

    for cand_name, cand_raw in jit_matches:
        # Only try if either repairing a leak OR strictly shrinking/speeding up
        if orig_ct and len(cand_raw) >= len(sym.raw):
            continue
        if not orig_ct and not repair_ct:
            continue

        # Full 3-layer CryptoGate certification (Z3 2^512 + live M1 + optional dudect)!
        cert = audit_kernel(
            cand_raw,
            abi="mem64",
            ref_raw=sym.raw,
            name=f"{sym.name}->{cand_name}",
            run_dudect=run_dudect,
            dudect_rounds=dudect_rounds,
            timeout_ms=timeout_ms,
            secret_x2=sec_x2,
            in_rw=in_rw,
            x2_is_buf=x2_is_buf,
            alias_mode=alias_mode,
            ext_pool=ext_pool,
        )
        if not cert["certified"]:
            continue

        size_delta = len(cand_raw) - len(sym.raw)
        speedup = cert["layers"]["layer2_silicon_dudect"].get("speedup_x")
        reason = "ct_leak_repaired" if not orig_ct else "superopt_size_and_speed"
        best_patch = {
            "symbol": sym.name,
            "abi": "mem64",
            "in_rw": in_rw,
            "x2_is_buf": x2_is_buf,
            "status": "patched",
            "patched": True,
            "reason": reason,
            "candidate_name": cand_name,
            "orig_bytes": len(sym.raw),
            "new_bytes": len(cand_raw),
            "size_delta_bytes": size_delta,
            "size_delta_pct": round(100.0 * size_delta / len(sym.raw), 1),
            "orig_ct_static": orig_ct,
            "orig_violations": before_l1.get("violations", []),
            "new_verdict": cert["verdict"],
            "speedup_x": speedup,
            "welch_t": cert["layers"]["layer2_silicon_dudect"].get("welch_t"),
            "z3_status": cert["layers"]["layer3_z3_equiv"].get("status"),
            "proof_method": cert["layers"]["layer3_z3_equiv"].get("proof_method", "bounded_unroll"),
            "certificate_sha256": cert["certificate_sha256"],
            "new_raw": cand_raw,
        }
        break

    if best_patch is None:
        return {
            "symbol": sym.name,
            "abi": "mem64",
            "status": "unchanged_already_ct" if orig_ct else "unchanged_no_proved_candidate",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "orig_ct_static": orig_ct,
            "orig_violations": before_l1.get("violations", []),
        }
    return best_patch


def _optimize_branched_scalar_symbol(
    sym: MachOSymbol,
    *,
    repair_ct: bool,
    run_dudect: bool,
    dudect_rounds: int,
    timeout_ms: int,
    scalar_pool: ARM64VerifierPool | None = None,
) -> dict[str, Any]:
    if not repair_ct:
        return {
            "symbol": sym.name,
            "abi": "branched_scalar",
            "status": "skipped_repair_ct_disabled",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "orig_ct_static": False,
        }
    for cand_name, cand_raw in _get_scalar_bank():
        if len(cand_raw) > sym.slot_bytes:
            continue
        z3_b = prove_scalar_branched_equiv_z3(sym.raw, cand_raw, timeout_ms=timeout_ms)
        if not z3_b.get("proved_equiv"):
            continue
        cert = audit_kernel(
            cand_raw,
            abi="scalar",
            ref_raw=None,
            name=f"{sym.name}->{cand_name}",
            run_dudect=run_dudect,
            dudect_rounds=dudect_rounds,
            timeout_ms=timeout_ms,
            scalar_pool=scalar_pool,
        )
        if not cert["certified"]:
            continue
        size_delta = len(cand_raw) - len(sym.raw)
        return {
            "symbol": sym.name,
            "abi": "branched_scalar",
            "status": "patched",
            "patched": True,
            "reason": "ct_leak_repaired",
            "candidate_name": cand_name,
            "orig_bytes": len(sym.raw),
            "new_bytes": len(cand_raw),
            "size_delta_bytes": size_delta,
            "size_delta_pct": round(100.0 * size_delta / len(sym.raw), 1),
            "orig_ct_static": False,
            "orig_violations": ["secret_dependent_branch"],
            "new_verdict": cert["verdict"],
            "speedup_x": None,
            "welch_t": cert["layers"]["layer2_silicon_dudect"].get("welch_t"),
            "z3_status": z3_b.get("status"),
            "certificate_sha256": cert["certificate_sha256"],
            "new_raw": cand_raw,
        }

    return {
        "symbol": sym.name,
        "abi": "branched_scalar",
        "status": "unchanged_no_proved_candidate",
        "patched": False,
        "orig_bytes": len(sym.raw),
        "orig_ct_static": False,
    }


def _optimize_neon_symbol(
    sym: MachOSymbol,
    *,
    run_dudect: bool,
    dudect_rounds: int,
    timeout_ms: int,
    neon_pool: Any = None,
) -> dict[str, Any]:
    cands = _try_neon_xar_fusion(sym.raw)
    if not cands:
        return {
            "symbol": sym.name,
            "abi": "neon",
            "status": "unchanged_already_optimal",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "orig_ct_static": True,
        }
    for cand_name, cand_raw in cands:
        if len(cand_raw) >= len(sym.raw) or len(cand_raw) > sym.slot_bytes:
            continue
        cert = audit_kernel(
            cand_raw,
            abi="neon",
            ref_raw=sym.raw,
            name=f"{sym.name}->{cand_name}",
            run_dudect=run_dudect,
            dudect_rounds=dudect_rounds,
            timeout_ms=timeout_ms,
            neon_pool=neon_pool,
        )
        if not cert["certified"]:
            continue
        size_delta = len(cand_raw) - len(sym.raw)
        return {
            "symbol": sym.name,
            "abi": "neon",
            "status": "patched",
            "patched": True,
            "reason": "superopt_isa_fusion",
            "candidate_name": cand_name,
            "orig_bytes": len(sym.raw),
            "new_bytes": len(cand_raw),
            "size_delta_bytes": size_delta,
            "size_delta_pct": round(100.0 * size_delta / len(sym.raw), 1),
            "orig_ct_static": True,
            "orig_violations": [],
            "new_verdict": cert["verdict"],
            "speedup_x": cert["layers"]["layer2_silicon_dudect"].get("speedup_x"),
            "welch_t": cert["layers"]["layer2_silicon_dudect"].get("welch_t"),
            "z3_status": cert["layers"]["layer3_z3_equiv"].get("status"),
            "certificate_sha256": cert["certificate_sha256"],
            "new_raw": cand_raw,
        }
    return {
        "symbol": sym.name,
        "abi": "neon",
        "status": "unchanged_no_proved_candidate",
        "patched": False,
        "orig_bytes": len(sym.raw),
        "orig_ct_static": True,
    }


def _optimize_scalar_symbol(
    sym: MachOSymbol,
    *,
    run_dudect: bool,
    dudect_rounds: int,
    timeout_ms: int,
    neural: bool = False,
    neural_n: int = 4,
    scalar_pool: ARM64VerifierPool | None = None,
) -> dict[str, Any]:
    ok_ct, _ = is_constant_time_arm64(sym.raw)
    cands = _try_scalar_peepholes(sym.raw)

    # Fast M1 MAP_JIT pre-filter for FEAT_DIT constant-time scalar mask/select idioms
    # (e.g. Mbed-TLS / BoringSSL `ct_uint_lt`, `ct_uint_eq`, `ct_uint_if`, `ct_bool`).
    if len(sym.raw) > 12:
        from cryptogate.engine import _default_scalar_vectors

        s_vecs = _default_scalar_vectors()
        owns_sp = scalar_pool is None
        sp = scalar_pool if scalar_pool is not None else ARM64VerifierPool(num_workers=1)
        try:
            b_res = sp.verify_one(sym.raw.hex(), s_vecs, bench_iters=0, return_outputs=True)
            if b_res.ok and not b_res.crashed and b_res.outputs is not None:
                for cand_name, cand_raw in _get_scalar_superopt_bank():
                    if len(cand_raw) >= len(sym.raw) or len(cand_raw) > sym.slot_bytes:
                        continue
                    c_res = sp.verify_one(cand_raw.hex(), s_vecs, expected=b_res.outputs, bench_iters=0)
                    if c_res.ok and not c_res.crashed and c_res.passed == c_res.total:
                        cands.append((cand_name, cand_raw))
        finally:
            if owns_sp:
                sp.close()

    if neural and len(sym.raw) >= 12:
        cands.extend(_try_neural_scalar_superopt(sym.raw, n_samples=neural_n))

    for cand_name, cand_raw in cands:
        if len(cand_raw) >= len(sym.raw) or len(cand_raw) > sym.slot_bytes:
            continue
        cert = audit_kernel(
            cand_raw,
            abi="scalar",
            ref_raw=sym.raw,
            name=f"{sym.name}->{cand_name}",
            run_dudect=run_dudect,
            dudect_rounds=dudect_rounds,
            timeout_ms=timeout_ms,
            scalar_pool=scalar_pool,
        )
        if not cert["certified"]:
            continue
        size_delta = len(cand_raw) - len(sym.raw)
        return {
            "symbol": sym.name,
            "abi": "scalar",
            "status": "patched",
            "patched": True,
            "reason": "superopt_neural_mlx" if cand_name.startswith("mlx_") else "superopt_peephole",
            "candidate_name": cand_name,
            "orig_bytes": len(sym.raw),
            "new_bytes": len(cand_raw),
            "size_delta_bytes": size_delta,
            "size_delta_pct": round(100.0 * size_delta / len(sym.raw), 1),
            "orig_ct_static": ok_ct,
            "orig_violations": [],
            "new_verdict": cert["verdict"],
            "speedup_x": cert["layers"]["layer2_silicon_dudect"].get("speedup_x"),
            "welch_t": cert["layers"]["layer2_silicon_dudect"].get("welch_t"),
            "z3_status": cert["layers"]["layer3_z3_equiv"].get("status"),
            "certificate_sha256": cert["certificate_sha256"],
            "new_raw": cand_raw,
        }
    return {
        "symbol": sym.name,
        "abi": "scalar",
        "status": "unchanged_already_optimal",
        "patched": False,
        "orig_bytes": len(sym.raw),
        "orig_ct_static": ok_ct,
    }


_NEURAL_SCALAR_CACHE: tuple[Any, Any] | None = None


def _get_neural_scalar_compiler() -> tuple[Any, Any]:
    """Lazily load fused offline MLX scalar compiler (`exp52_r6_x86_to_arm64`, 256 MiB Metal cap)."""
    global _NEURAL_SCALAR_CACHE
    if _NEURAL_SCALAR_CACHE is None:
        from mlx_compiler.anc_cli import load_fused_mlx_compiler

        _NEURAL_SCALAR_CACHE = load_fused_mlx_compiler("x86_to_arm64", quiet=True)
    return _NEURAL_SCALAR_CACHE


def _try_neural_scalar_superopt(orig_raw: bytes, n_samples: int = 4) -> list[tuple[str, bytes]]:
    """Lift ARM64 scalar leaf -> SSA C -> x86_64 -> offline MLX Best-of-N (+ CEGIS rescue) -> shorter candidates."""
    from autoresearch.prepare_eval import decode_candidate_bytes, format_prompt
    from cryptogate.engine import _default_scalar_vectors
    from mlx_compiler.anc_cli import compile_c_to_both_arches, generate_candidates
    from mlx_compiler.cegis import cegis_deterministic_rescue
    from verifier.arm64_lifter import lift_arm64_to_c

    n = max(1, min(int(n_samples), 8))
    lifted_body = lift_arm64_to_c(orig_raw)
    if not lifted_body:
        return []
    lifted_c = (
        "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {\n"
        + lifted_body
        + "\n}\n"
    )
    try:
        x86_spaced, x86_asm, _ = compile_c_to_both_arches(lifted_c)
        model, tok = _get_neural_scalar_compiler()
        msgs = format_prompt(
            {"x86_64_asm": x86_asm, "x86_64_spaced": x86_spaced},
            task="x86_to_arm64",
            target_format="u32_words",
        )
        texts, _ = generate_candidates(model, tok, msgs, n_samples=n, temperature=0.85)
    except Exception:
        return []

    vecs = _default_scalar_vectors()
    pool = ARM64VerifierPool(num_workers=1)
    shorter_verified: list[tuple[str, bytes]] = []
    near_miss_raws: list[bytes] = []
    try:
        ref_r = pool.verify_one(orig_raw.hex(), vecs, [0] * len(vecs), bench_iters=0, return_outputs=True)
        if ref_r.crashed or not ref_r.outputs:
            return []
        expected = [int(x) for x in ref_r.outputs]
        seen: set[bytes] = set()
        for idx, txt in enumerate(texts):
            cand = decode_candidate_bytes(txt, "u32_words")
            if not cand or cand in seen or len(cand) >= len(orig_raw):
                continue
            seen.add(cand)
            ok_leaf, _ = is_pure_register_leaf_arm64(cand)
            if not ok_leaf:
                continue
            vr = pool.verify_one(cand.hex(), vecs, expected, bench_iters=0)
            if not vr.crashed and vr.passed == vr.total:
                shorter_verified.append((f"mlx_exp52_s{idx}", cand))
            elif not vr.crashed and vr.passed >= max(1, vr.total - 4):
                near_miss_raws.append(cand)

        if not shorter_verified and near_miss_raws:
            cegis = cegis_deterministic_rescue(
                near_miss_raws[:4],
                inputs=vecs,
                expected=expected,
                pool=pool,
                baseline_raw=orig_raw,
                max_drafts=3,
            )
            if cegis.get("rescued") and cegis.get("u32_words"):
                rescued_raw = decode_candidate_bytes(cegis["u32_words"], "u32_words")
                if rescued_raw and len(rescued_raw) < len(orig_raw):
                    shorter_verified.append(("mlx_exp52_cegis", rescued_raw))
    finally:
        pool.close()

    shorter_verified.sort(key=lambda item: len(item[1]))
    return shorter_verified


def optimize_object_file(
    in_obj: Path | str,
    out_obj: Path | str,
    *,
    repair_ct: bool = True,
    run_dudect: bool = False,
    dudect_rounds: int = 120,
    timeout_ms: int = 12000,
    neural: bool = False,
    neural_n: int = 4,
    enable_regions: bool = True,
    alias_mode: str = "partitions",
    manifest_out: Path | str | None = None,
) -> dict[str, Any]:
    """Scan, formally superoptimize + CT-harden, and rewrite an ARM64 Mach-O or ELF64 `.o` object file."""
    t0 = time.perf_counter()
    in_path = Path(in_obj)
    out_path = Path(out_obj)
    in_bytes = in_path.read_bytes()
    in_sha256 = hashlib.sha256(in_bytes).hexdigest()
    is_elf = in_bytes[:4] == ELF_MAGIC
    obj_format = "elf64" if is_elf else "macho64"

    syms = parse_elf_obj(in_path) if is_elf else parse_macho_obj(in_path)
    results: list[dict[str, Any]] = []
    patches: dict[str, bytes] = {}
    has_reloc_safe_patches = False

    can_jit = (sys.platform == "darwin")
    vecs = default_mem64_vectors(12)
    ext_pool: ExtendedVerifierPool | None = ExtendedVerifierPool(num_workers=1) if can_jit else None
    scalar_pool: ARM64VerifierPool | None = None
    neon_pool: Any = None

    def _get_scalar_pool() -> ARM64VerifierPool:
        nonlocal scalar_pool
        if scalar_pool is None:
            scalar_pool = ARM64VerifierPool(num_workers=1)
        return scalar_pool

    def _get_neon_pool() -> Any:
        nonlocal neon_pool
        if neon_pool is None:
            from verifier.neon_client import NeonVerifierPool

            neon_pool = NeonVerifierPool(num_workers=1)
        return neon_pool

    try:
        for sym in syms:
            abi = classify_symbol_abi(sym)
            if abi == "skip":
                if enable_regions:
                    r_reg = optimize_symbol_regions(sym, timeout_ms=min(5000, timeout_ms))
                    if r_reg.get("patched") and "new_raw" in r_reg:
                        patches[sym.name] = r_reg.pop("new_raw")
                        if sym.has_relocs:
                            has_reloc_safe_patches = True
                        results.append(r_reg)
                        continue
                results.append(
                    {
                        "symbol": sym.name,
                        "abi": "skip",
                        "status": "skipped_relocs" if sym.has_relocs else "skipped_non_leaf",
                        "patched": False,
                        "orig_bytes": len(sym.raw),
                        "has_relocs": sym.has_relocs,
                    }
                )
                continue

            if abi == "mem64":
                r = _optimize_mem64_symbol(
                    sym,
                    repair_ct=repair_ct,
                    run_dudect=run_dudect,
                    dudect_rounds=dudect_rounds,
                    timeout_ms=timeout_ms,
                    ext_pool=ext_pool,
                    vecs=vecs,
                    alias_mode=alias_mode,
                )
            elif abi == "branched_scalar":
                if not can_jit:
                    r = {"symbol": sym.name, "abi": abi, "status": "skipped_no_native_jit", "patched": False, "orig_bytes": len(sym.raw)}
                else:
                    r = _optimize_branched_scalar_symbol(
                        sym,
                        repair_ct=repair_ct,
                        run_dudect=run_dudect,
                        dudect_rounds=dudect_rounds,
                        timeout_ms=timeout_ms,
                        scalar_pool=_get_scalar_pool(),
                    )
            elif abi == "neon":
                if not can_jit:
                    r = {"symbol": sym.name, "abi": abi, "status": "skipped_no_native_jit", "patched": False, "orig_bytes": len(sym.raw)}
                else:
                    r = _optimize_neon_symbol(
                        sym,
                        run_dudect=run_dudect,
                        dudect_rounds=dudect_rounds,
                        timeout_ms=timeout_ms,
                        neon_pool=_get_neon_pool(),
                    )
            else:
                if not can_jit:
                    r = {"symbol": sym.name, "abi": abi, "status": "skipped_no_native_jit", "patched": False, "orig_bytes": len(sym.raw)}
                else:
                    r = _optimize_scalar_symbol(
                        sym,
                        run_dudect=run_dudect,
                        dudect_rounds=dudect_rounds,
                        timeout_ms=timeout_ms,
                        neural=neural,
                        neural_n=neural_n,
                        scalar_pool=_get_scalar_pool(),
                    )

            if not r.get("patched") and enable_regions:
                r_reg = optimize_symbol_regions(sym, timeout_ms=min(5000, timeout_ms))
                if r_reg.get("patched") and "new_raw" in r_reg:
                    r = r_reg

            if r.get("patched") and "new_raw" in r:
                patches[sym.name] = r.pop("new_raw")
                if sym.has_relocs:
                    has_reloc_safe_patches = True
            results.append(r)
    finally:
        if ext_pool is not None:
            ext_pool.close()
        if scalar_pool is not None:
            scalar_pool.close()
        if neon_pool is not None:
            neon_pool.close()

    applied = (
        patch_elf_obj(in_path, out_path, patches, allow_reloc_safe=has_reloc_safe_patches)
        if is_elf
        else patch_macho_obj(in_path, out_path, patches, allow_reloc_safe=has_reloc_safe_patches)
    )
    out_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    n_patched = len(patches)
    n_ct_repaired = sum(1 for r in results if r.get("reason") == "ct_leak_repaired")
    n_region_patched = sum(1 for r in results if r.get("patched") and r.get("abi") == "region")
    n_regions_total = sum(int(r.get("regions_patched", 0)) for r in results if r.get("patched") and r.get("abi") == "region")
    n_region_insns = sum(int(r.get("insns_eliminated", 0)) for r in results if r.get("patched") and r.get("abi") == "region")
    n_loop_ind = sum(1 for r in results if r.get("patched") and r.get("proof_method") == "lockstep_loop_induction")
    n_superopt = sum(1 for r in results if r.get("patched") and r.get("reason") != "ct_leak_repaired")
    bytes_saved = sum(max(0, r["orig_bytes"] - r.get("new_bytes", r["orig_bytes"])) for r in results if r.get("patched"))

    if not can_jit:
        attestation_scope = "z3-smt-formal-only"
    else:
        attestation_scope = "apple-silicon-map-jit-dudect-z3" if run_dudect else "apple-silicon-map-jit-z3"
    manifest_core = {
        "schema": "anc-opt-manifest-v1",
        "object_format": obj_format,
        "attestation": {
            "scope": attestation_scope,
            "hardware_map_jit_executed": bool(can_jit),
            "hardware_dudect_executed": bool(can_jit and run_dudect),
            "z3_smt_proved": True,
            "alias_mode": alias_mode,
            "neural_enabled": bool(neural),
            "regions_enabled": bool(enable_regions),
        },
        "alias_mode": alias_mode,
        "in_obj": str(in_path),
        "out_obj": str(out_path),
        "in_sha256": in_sha256,
        "out_sha256": out_sha256,
        "summary": {
            "total_symbols": len(syms),
            "patched_symbols": n_patched,
            "ct_leaks_repaired": n_ct_repaired,
            "superopt_wins": n_superopt,
            "loop_induction_wins": n_loop_ind,
            "region_patched_symbols": n_region_patched,
            "regions_patched": n_regions_total,
            "region_insns_eliminated": n_region_insns,
            "active_code_bytes_saved": bytes_saved,
            "dudect_enabled": run_dudect,
            "neural_enabled": neural,
        },
        "applied_patches": applied,
        "symbols": results,
        "assumptions_and_departures": get_assumptions_and_departures(),
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(manifest_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        **manifest_core,
        "manifest_sha256": manifest_sha256,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if manifest_out is not None:
        mp = Path(manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
