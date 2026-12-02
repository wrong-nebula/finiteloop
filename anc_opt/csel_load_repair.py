#!/usr/bin/env python3
"""Automatic In-Place `CSEL -> LDR` & `SimpleLoopUnswitch` Constant-Time Repair (`anc_opt/csel_load_repair.py`).

Detects and repairs the real LLVM / `rustc 1.93.1` AArch64 constant-time regressions documented in
Reports `05` and `06`:
  1. `aarch64-isel` (`DAGCombiner::SimplifySelectOps`) hoisting scalar (`ldrb`/`ldrh`/`ldr w/x`)
     or 128-bit NEON (`ldr q`) loads out of `select` into secret-pointer `csel -> ldr [ptr]`
     under `-O1/-O2/-Os/-Oz`.
  2. `SimpleLoopUnswitchPass` turning branchless masked conditional moves into secret-dependent
     early-exit `tbz`/`tbnz` branches under `-O3` (`cargo build --release`).

Every candidate replacement is strictly gated before any byte is patched:
  - Must fit strictly within `slot_bytes` (in-place Mach-O/ELF64 safe, zero relocation drift).
  - Must pass `verifier.relational_ct.prove_cfg_relational_ct_z3` (2-safety CT proved: zero
    `mem_addr`, zero `branch_cond`, zero `div_op` leaks).
  - Must pass `verifier.mem_lifter.prove_mem64_equiv_z3` under the caller's `alias_mode`
    (default `"partitions"`), plus optional independent Bitwuzla replay (`strict_cert=True`).
"""

from __future__ import annotations

import functools
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from verifier.mem_lifter import (
    _parse_gpreg,
    _split_top_args,
    analyze_mem64_z3,
    disassemble_with_addrs,
    prove_mem64_equiv_z3,
)
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3
from verifier.smt_cert import replay_smt2_certificate
from verifier.toolchain import find_clang, find_objdump, toolchain_env

ARM64_NOP_BYTES = struct.pack("<I", 0xD503201F)

_LOAD_MNEMS = frozenset({"ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw"})


def _assemble_arm64(asm_lines: list[str]) -> bytes | None:
    env = toolchain_env()
    with tempfile.TemporaryDirectory(prefix="anc_csel_ldr_") as td:
        s_p = Path(td) / "cand.s"
        o_p = Path(td) / "cand.o"
        body = ".text\n.p2align 2\n  nop\n.globl _cand\n_cand:\n" + "".join(f"  {ln}\n" for ln in asm_lines)
        s_p.write_text(body, encoding="utf-8")
        rc = subprocess.run(
            [find_clang(), "-arch", "arm64", "-march=armv8.2-a+crypto+sha3", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        if rc.returncode != 0:
            return None
        out = subprocess.check_output([find_objdump(), "-d", str(o_p)], text=True, env=env)
        in_cand = False
        words: list[int] = []
        for ln in out.splitlines():
            if "<_cand>:" in ln:
                in_cand = True
                continue
            if in_cand and ":" in ln:
                parts = ln.split(":", 1)[1].strip().split()
                if parts and len(parts[0]) == 8:
                    try:
                        words.append(int(parts[0], 16))
                    except ValueError:
                        pass
        if not words:
            return None
        return b"".join(struct.pack("<I", w) for w in words)


@functools.lru_cache(maxsize=1)
def _get_ct_cmov_candidate_bank() -> tuple[tuple[str, bytes, bool], ...]:
    """Compiled branchless NEON & scalar CT cmov repair bank: `(name, raw_bytes, in_rw)`."""
    specs: list[tuple[str, list[str], bool]] = [
        # 32-byte CT NEON cmov: dst(x0) = (x2 & 1) ? src(x1) : dst(x0) — 40B!
        # Fits inside rustc -O2 (100B), -O3 (264B), -Os (44B), and poly_cmov_u64x4 (-O2 80B, -O3 40B, -Os 44B)!
        (
            "ct_cmov32_neon_bsl_bit0",
            [
                "and w8, w2, #0x1",
                "neg w8, w8",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "bsl.16b v4, v2, v0",
                "dup.16b v5, w8",
                "bsl.16b v5, v3, v1",
                "stp q4, q5, [x0]",
                "ret",
            ],
            True,
        ),
        # 32-byte CT NEON cmov: dst(x0) = (x2 != 0) ? src(x1) : dst(x0) — 40B!
        (
            "ct_cmov32_neon_bsl_nz",
            [
                "cmp x2, #0x0",
                "csetm w8, ne",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "bsl.16b v4, v2, v0",
                "dup.16b v5, w8",
                "bsl.16b v5, v3, v1",
                "stp q4, q5, [x0]",
                "ret",
            ],
            True,
        ),
        # 32-byte CT NEON cmov (32-bit w2 != 0) — 40B
        (
            "ct_cmov32_neon_bsl_wnz",
            [
                "cmp w2, #0x0",
                "csetm w8, ne",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "bsl.16b v4, v2, v0",
                "dup.16b v5, w8",
                "bsl.16b v5, v3, v1",
                "stp q4, q5, [x0]",
                "ret",
            ],
            True,
        ),
        # 32-byte CT NEON cmov inverted polarity: dst(x0) = ((x2 & 1) == 0) ? src(x1) : dst(x0) — 40B
        (
            "ct_cmov32_neon_bsl_bit0_inv",
            [
                "and w8, w2, #0x1",
                "neg w8, w8",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "bsl.16b v4, v0, v2",
                "dup.16b v5, w8",
                "bsl.16b v5, v1, v3",
                "stp q4, q5, [x0]",
                "ret",
            ],
            True,
        ),
        # 32-byte CT scalar byte-by-byte loop (alias_mode="any" safe even for partial overlaps!) — 48B
        (
            "ct_cmov32_scalar_any_alias_bit0",
            [
                "mov x8, #0x0",
                "1:",
                "add x9, x0, x8",
                "add x10, x1, x8",
                "ldrb w11, [x9]",
                "ldrb w12, [x10]",
                "tst x2, #0x1",
                "csel w11, w11, w12, eq",
                "strb w11, [x9]",
                "add x8, x8, #0x1",
                "cmp x8, #0x20",
                "b.ne 1b",
                "ret",
            ],
            True,
        ),
        # 16-byte CT NEON cmov: dst(x0) = (x2 & 1) ? src(x1) : dst(x0) — 32B
        (
            "ct_cmov16_neon_bsl_bit0",
            [
                "and w8, w2, #0x1",
                "neg w8, w8",
                "dup.16b v2, w8",
                "ldr q0, [x0]",
                "ldr q1, [x1]",
                "bsl.16b v2, v1, v0",
                "str q2, [x0]",
                "ret",
            ],
            True,
        ),
        # 16-byte CT NEON cmov (x2 != 0) — 32B
        (
            "ct_cmov16_neon_bsl_nz",
            [
                "cmp x2, #0x0",
                "csetm w8, ne",
                "dup.16b v2, w8",
                "ldr q0, [x0]",
                "ldr q1, [x1]",
                "bsl.16b v2, v1, v0",
                "str q2, [x0]",
                "ret",
            ],
            True,
        ),
        # 64-byte CT NEON cmov: dst(x0) = (x2 & 1) ? src(x1) : dst(x0) — 64B
        (
            "ct_cmov64_neon_bsl_bit0",
            [
                "and w8, w2, #0x1",
                "neg w8, w8",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "bsl.16b v4, v2, v0",
                "dup.16b v5, w8",
                "bsl.16b v5, v3, v1",
                "stp q4, q5, [x0]",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0, #0x20]",
                "ldp q2, q3, [x1, #0x20]",
                "bsl.16b v4, v2, v0",
                "dup.16b v5, w8",
                "bsl.16b v5, v3, v1",
                "stp q4, q5, [x0, #0x20]",
                "ret",
            ],
            True,
        ),
        # 32-byte CT NEON in-place cswap: if (x2 & 1) swap(x0[0..32], x1[0..32]) — 64B
        (
            "ct_cswap32_neon_bit0",
            [
                "and w8, w2, #0x1",
                "neg w8, w8",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "eor.16b v5, v0, v2",
                "and.16b v5, v5, v4",
                "eor.16b v0, v0, v5",
                "eor.16b v2, v2, v5",
                "eor.16b v6, v1, v3",
                "and.16b v6, v6, v4",
                "eor.16b v1, v1, v6",
                "eor.16b v3, v3, v6",
                "stp q0, q1, [x0]",
                "stp q2, q3, [x1]",
                "ret",
            ],
            True,
        ),
        # 32-byte CT NEON in-place cswap: if (x2 != 0) swap(x0[0..32], x1[0..32]) — 64B
        (
            "ct_cswap32_neon_nz",
            [
                "cmp x2, #0x0",
                "csetm w8, ne",
                "dup.16b v4, w8",
                "ldp q0, q1, [x0]",
                "ldp q2, q3, [x1]",
                "eor.16b v5, v0, v2",
                "and.16b v5, v5, v4",
                "eor.16b v0, v0, v5",
                "eor.16b v2, v2, v5",
                "eor.16b v6, v1, v3",
                "and.16b v6, v6, v4",
                "eor.16b v1, v1, v6",
                "eor.16b v3, v3, v6",
                "stp q0, q1, [x0]",
                "stp q2, q3, [x1]",
                "ret",
            ],
            True,
        ),
    ]
    out: list[tuple[str, bytes, bool]] = []
    for name, lines, in_rw in specs:
        raw = _assemble_arm64(lines)
        if raw is not None:
            out.append((name, raw, in_rw))
    return tuple(out)


def detect_csel_load_sites(dis: list[tuple[int, str]]) -> list[dict[str, Any]]:
    """Find `csel xD, xA, xB, cc` immediately followed by `ldr* rT, [xD]`."""
    sites: list[dict[str, Any]] = []
    for i in range(len(dis) - 1):
        addr0, insn0 = dis[i]
        addr1, insn1 = dis[i + 1]
        p0 = insn0.split(None, 1)
        p1 = insn1.split(None, 1)
        if len(p0) < 2 or len(p1) < 2:
            continue
        if p0[0].lower() != "csel":
            continue
        mnem1 = p1[0].lower()
        if mnem1 not in _LOAD_MNEMS:
            continue
        ops0 = _split_top_args(p0[1])
        ops1 = _split_top_args(p1[1])
        if len(ops0) != 4 or len(ops1) != 2:
            continue
        rd_sel = ops0[0].strip().lower()
        rn_sel = ops0[1].strip().lower()
        rm_sel = ops0[2].strip().lower()
        cc = ops0[3].strip().lower()
        rt_ld = ops1[0].strip().lower()
        mem_op = ops1[1].strip().lower()
        # Match exact `[xD]` (zero-offset base pointer selected by csel)
        if not (rd_sel.startswith("x") and mem_op == f"[{rd_sel}]"):
            continue
        sites.append(
            {
                "idx": i,
                "csel_addr": addr0,
                "load_addr": addr1,
                "rd_ptr": rd_sel,
                "ptr_true": rn_sel,
                "ptr_false": rm_sel,
                "cond": cc,
                "load_mnem": mnem1,
                "load_rt": rt_ld,
                "insns": [insn0, insn1],
            }
        )
    return sites


def _is_branch_or_label(insn: str) -> bool:
    mnem = insn.split(None, 1)[0].lower()
    return mnem == "b" or mnem.startswith(("b.", "cb", "tb", "bl", "br"))


def _synthesize_local_csel_load_rewrite(
    dis: list[tuple[int, str]],
    slot_bytes: int,
) -> list[tuple[str, bytes]]:
    """For straight-line leaf functions with `csel xD, xA, xB, cc; ldr* rT, [xD]`, synthesize
    unconditional dual loads + `csel` on the loaded value.

    Only rewrites straight-line (branch-free) functions so PC-relative branch targets are never shifted.
    """
    if any(_is_branch_or_label(insn) for _, insn in dis):
        return []
    sites = detect_csel_load_sites(dis)
    if not sites:
        return []

    # Collect all GPR indices referenced anywhere in the function to pick a clean scratch reg
    used_gprs: set[int] = set()
    for _, insn in dis:
        for tok in re.findall(r"\b[xw](\d+)\b", insn.lower()):
            used_gprs.add(int(tok))
    scratch_candidates = [r for r in (16, 17, 15, 14, 13, 12, 11, 10, 9, 8) if r not in used_gprs]
    if not scratch_candidates:
        return []
    tmp_r = scratch_candidates[0]

    new_lines: list[str] = []
    skip_next = False
    site_by_idx = {s["idx"]: s for s in sites}
    replaced = 0

    for i, (_, insn) in enumerate(dis):
        if skip_next:
            skip_next = False
            continue
        site = site_by_idx.get(i)
        if site is None:
            new_lines.append(insn)
            continue

        rt = site["load_rt"]
        mnem = site["load_mnem"]
        ptr_t = site["ptr_true"]
        ptr_f = site["ptr_false"]
        cc = site["cond"]
        rd_ptr = site["rd_ptr"]

        # Only rewrite scalar GPR loads (`w*`/`x*`) where `rd_ptr` is overwritten by `rt` or dead afterward
        if not (rt.startswith("w") or rt.startswith("x")):
            new_lines.append(insn)
            continue
        rt_idx, rt_bits = _parse_gpreg(rt)
        rd_idx, _ = _parse_gpreg(rd_ptr)
        # Check whether rd_ptr is read by any subsequent instruction after the load
        rd_used_later = any(
            re.search(rf"\b[xw]{rd_idx}\b", later_insn.lower())
            for _, later_insn in dis[i + 2 :]
        )
        if rd_used_later and rt_idx != rd_idx:
            new_lines.append(insn)
            continue

        tmp_reg = f"x{tmp_r}" if rt_bits == 64 else f"w{tmp_r}"
        # Both loads execute unconditionally BEFORE selecting the value!
        # Load into tmp_reg first from ptr_t, then into rt from ptr_f, then csel rt, tmp_reg, rt, cc
        if re.search(rf"\b[xw]{rt_idx}\b", ptr_f):
            # If rt aliases ptr_f, load ptr_f into tmp_reg first so we don't clobber ptr_f before reading ptr_t
            new_lines.append(f"{mnem} {tmp_reg}, [{ptr_f}]")
            new_lines.append(f"{mnem} {rt}, [{ptr_t}]")
            new_lines.append(f"csel {rt}, {rt}, {tmp_reg}, {cc}")
        else:
            new_lines.append(f"{mnem} {tmp_reg}, [{ptr_t}]")
            new_lines.append(f"{mnem} {rt}, [{ptr_f}]")
            new_lines.append(f"csel {rt}, {tmp_reg}, {rt}, {cc}")
        replaced += 1
        skip_next = True

    if replaced == 0 or len(new_lines) * 4 > slot_bytes:
        return []
    raw = _assemble_arm64(new_lines)
    if raw is None or len(raw) > slot_bytes:
        return []
    return [(f"local_dual_load_csel_x{replaced}", raw)]


def repair_csel_load_symbol(
    orig_raw: bytes,
    *,
    slot_bytes: int | None = None,
    alias_mode: str = "partitions",
    timeout_ms: int = 8000,
    strict_cert: bool = False,
    policy_preset: str = "abi_secret_all_args",
) -> dict[str, Any]:
    """Attempt formally verified in-place CT repair for `csel -> ldr` or `tbz` cmov leaks.

    Returns dict with `repaired: bool`, `strategy`, `raw`, `before_ct`, `after_ct`, `z3_equiv`,
    and optional `smt2_replay`.
    """
    eff_slot = len(orig_raw) if slot_bytes is None else int(slot_bytes)
    pol = CTPolicy.from_preset(policy_preset)

    before_ct = prove_cfg_relational_ct_z3(
        orig_raw,
        policy=pol,
        timeout_ms=min(timeout_ms, 5000),
        max_steps=512,
        max_paths=32,
    )
    if before_ct.get("ct_proved"):
        return {
            "repaired": False,
            "status": "already_ct_proved",
            "before_ct": before_ct,
        }

    dis = disassemble_with_addrs(orig_raw)
    csel_sites = detect_csel_load_sites(dis)
    leaks = before_ct.get("leaks") or []
    leak_kinds = {str(lk.get("kind", "")) for lk in leaks}
    if not csel_sites and not (leak_kinds & {"mem_addr", "branch_cond"}):
        return {
            "repaired": False,
            "status": f"no_csel_load_or_branch_leak:{before_ct.get('status')}",
            "before_ct": before_ct,
        }

    # Determine whether baseline writes x0 (`in_rw`)
    an_ro = analyze_mem64_z3(orig_raw, timeout_ms=min(timeout_ms, 4000), in_rw=False)
    in_rw = not bool(an_ro.get("bounds_proved"))

    candidates: list[tuple[str, bytes, bool]] = []
    # 1. Try local straight-line dual-load + csel rewrite first (general!)
    for name, raw in _synthesize_local_csel_load_rewrite(dis, eff_slot):
        candidates.append((name, raw, in_rw))
    # 2. Try verified NEON & scalar CT cmov bank (handles vectorized -O2, unswitched -O3, and -Os loops!)
    for name, raw, c_in_rw in _get_ct_cmov_candidate_bank():
        if len(raw) <= eff_slot:
            candidates.append((name, raw, c_in_rw))

    for cand_name, cand_raw, c_in_rw in candidates:
        if len(cand_raw) > eff_slot:
            continue

        # Gate 1: Relational 2-safety CT proof on candidate
        after_ct = prove_cfg_relational_ct_z3(
            cand_raw,
            policy=pol,
            timeout_ms=min(timeout_ms, 5000),
            max_steps=512,
            max_paths=32,
        )
        if not after_ct.get("ct_proved"):
            continue

        # Gate 2: Bit-exact functional equivalence under caller's exact `alias_mode`
        eq = prove_mem64_equiv_z3(
            orig_raw,
            cand_raw,
            timeout_ms=timeout_ms,
            in_rw=(in_rw or c_in_rw),
            return_smt2=strict_cert,
            alias_mode=alias_mode,
        )
        if not eq.get("proved_equiv"):
            continue

        # Gate 3: Optional independent Bitwuzla secondary solver replay
        cert_replay = None
        if strict_cert:
            smt2 = eq.get("smt2")
            if not smt2:
                continue
            cert_replay = replay_smt2_certificate(
                smt2,
                secondary_solver="auto",
                strict_cert=True,
            )
            if not cert_replay.get("ok"):
                continue

        return {
            "repaired": True,
            "status": "repaired_csel_load_ct",
            "strategy": cand_name,
            "raw": cand_raw,
            "orig_bytes": len(orig_raw),
            "new_bytes": len(cand_raw),
            "in_rw": bool(in_rw or c_in_rw),
            "alias_mode": alias_mode,
            "csel_load_sites_found": len(csel_sites),
            "before_status": before_ct.get("status"),
            "before_leaks": leaks[:4],
            "after_status": after_ct.get("status"),
            "after_ct_proved": True,
            "z3_equiv_status": eq.get("status"),
            "smt2_replay": cert_replay,
        }

    return {
        "repaired": False,
        "status": "no_proved_csel_load_repair",
        "csel_load_sites_found": len(csel_sites),
        "before_ct": before_ct,
    }
