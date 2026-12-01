#!/usr/bin/env python3
"""All-4-Lifters ARMv8-A + Live Apple Silicon M1 (`mrs nzcv`) Differential Oracle Fuzzer.

Cross-checks ALL four FiniteLoop Z3 ARM64 lifters directly against native Apple Silicon
hardware (`verifier/diff_oracle_jit` via `MAP_JIT` + `msr/mrs nzcv` + full `x0..x15`,
`v0..v7`, `sp_delta`, and guarded scratch memory):

  1. `scalar_nzcv`   — `verifier/arm64_lifter.py` (all 14 scalar families + raw unallocated
                        32-bit opcodes + all 16 hardware `NZCV` input/output states)
  2. `region_full`   — `verifier/region_lifter.py` (every scalar ALU/flag/cond op, NEON `.16b`/`.8b`/
                        narrow/SHA3/lane/fmov op, flat-memory load/store/pair/pre-post writeback,
                        disjoint & aliased `x0 == x1` / overlapping pointers, + real `.o` corpus spans)
  3. `neon_128_fp`   — `verifier/neon_lifter.py` (all 128-bit & 64-bit AdvSIMD integer/shift/sat/
                        compare/permute/SHA3 ops + IEEE-754 FP ops)
  4. `mem64_full`    — `verifier/mem_lifter.py` (bounded memory, unaligned, signed loads, `ldp`/`stp`,
                        stack spills, branches, bounded loops, FEAT_AES / PMULL / FEAT_SHA3)
  5. `cross_3way`    — 3-way consistency (`M1 silicon == region_lifter == arm64_lifter / neon_lifter`)

Zero circularity: PSTATE `NZCV` is loaded directly via `msr nzcv` before each snippet and
read directly via `mrs nzcv` immediately after, without going through any lifter.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import z3  # type: ignore

from verifier.arm64_lifter import (
    _eval_z3_sequence,
    decode_arm64_insn,
    decode_arm64_sequence,
)
from verifier.client import ARM64_RET
from verifier.diff_oracle import M1DiffOracle, words_to_bytes
from verifier.mem_lifter import (
    BUF_SIZE,
    _bv,
    _eval_mem64_paths,
    _extract_out_bytes,
    disassemble_with_addrs,
)
from verifier.neon_lifter import _eval_neon_symbolic
from verifier.region_lifter import _RegionState, _exec_region

EDGE_VALS_64 = [
    0,
    1,
    2,
    3,
    7,
    8,
    15,
    16,
    31,
    32,
    33,
    63,
    64,
    0x7F,
    0x80,
    0xFF,
    0x7FFF,
    0x8000,
    0xFFFF,
    0x7FFFFFFF,
    0x80000000,
    0x80000001,
    0xFFFFFFFF,
    0x100000000,
    0x7FFFFFFFFFFFFFFF,
    0x8000000000000000,
    0x8000000000000001,
    0xFFFFFFFFFFFFFFFE,
    0xFFFFFFFFFFFFFFFF,
    0x0123456789ABCDEF,
    0xFEDCBA9876543210,
    0xAAAAAAAAAAAAAAAA,
    0x5555555555555555,
]

EDGE_VALS_128 = [
    0,
    1,
    (1 << 128) - 1,
    0x80808080808080808080808080808080,
    0x7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F,
    0x0123456789ABCDEFFEDCBA9876543210,
    0xFFFFFFFFFFFFFFFF0000000000000000,
    0x0000000000000000FFFFFFFFFFFFFFFF,
    0x80000000000000007FFFFFFFFFFFFFFF,
    0x00FF00FF80007FFF123456789ABCDEF0,
    0x5555555555555555AAAAAAAAAAAAAAAA,
    0x0102030405060708090A0B0C0D0E0F10,
]

# IEEE-754 edge doubles (normal, -0.0, +0.0, subnormal, inf, -inf, finite extremes; avoid NaN payload canonicalization)
EDGE_F64_BITS = [
    0x0000000000000000,  # +0.0
    0x8000000000000000,  # -0.0
    0x3FF0000000000000,  # +1.0
    0xBFF0000000000000,  # -1.0
    0x4004000000000000,  # +2.5
    0xC028800000000000,  # -12.25
    0x0000000000000001,  # min subnormal
    0x7FEFFFFFFFFFFFFF,  # max finite
    0xFFEFFFFFFFFFFFFF,  # min finite
    0x7FF0000000000000,  # +inf
    0xFFF0000000000000,  # -inf
]


def _clang_env() -> dict[str, str]:
    env = dict(os.environ)
    if "DEVELOPER_DIR" not in env and Path("/Library/Developer/CommandLineTools").exists():
        env["DEVELOPER_DIR"] = "/Library/Developer/CommandLineTools"
    return env


def batch_assemble_arm64(snippets: Sequence[tuple[str, str]], march: str = "armv8.2-a+crypto+sha3") -> dict[str, bytes]:
    """Assemble many labeled ARM64 assembly snippets in ONE clang + objdump invocation (with per-item fallback)."""
    results: dict[str, bytes] = {}
    if not snippets:
        return results

    def _assemble_list(items: Sequence[tuple[str, str]]) -> dict[str, bytes] | None:
        with tempfile.TemporaryDirectory(prefix="anc_diff_asm_") as td:
            s_path = Path(td) / "batch.s"
            o_path = Path(td) / "batch.o"
            lines = [".text", ".p2align 2", "  nop"]
            for idx, (_, body) in enumerate(items):
                lines.append(f".globl _snip_{idx}")
                lines.append(f"_snip_{idx}:")
                for ln in body.strip().splitlines():
                    lines.append(f"  {ln}")
            s_path.write_text("\n".join(lines) + "\n")
            rc = subprocess.run(
                ["/usr/bin/clang", "-arch", "arm64", f"-march={march}", "-c", str(s_path), "-o", str(o_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=_clang_env(),
            )
            if rc.returncode != 0:
                return None
            out = subprocess.check_output(["/usr/bin/objdump", "-d", str(o_path)], text=True, env=_clang_env())
            cur_idx: int | None = None
            words_by_idx: dict[int, list[int]] = {}
            for ln in out.splitlines():
                m_lbl = re.match(r"^[0-9a-fA-F]+\s+<_snip_(\d+)>:", ln)
                if m_lbl:
                    cur_idx = int(m_lbl.group(1))
                    words_by_idx[cur_idx] = []
                    continue
                if cur_idx is not None and ":" in ln:
                    parts = ln.split(":", 1)[1].strip().split()
                    if parts and len(parts[0]) == 8:
                        try:
                            words_by_idx[cur_idx].append(int(parts[0], 16))
                        except ValueError:
                            pass
            out_map: dict[str, bytes] = {}
            for idx, (name, _) in enumerate(items):
                ws = words_by_idx.get(idx, [])
                if ws:
                    out_map[name] = words_to_bytes(ws)
            return out_map

    batch_out = _assemble_list(snippets)
    if batch_out is not None:
        return batch_out
    # Fallback to individual assembly only for failing snippets
    for item in snippets:
        one = _assemble_list([item])
        if one:
            results.update(one)
    return results


def _nzcv_tuple(nzcv_int: int) -> tuple[Any, Any, Any, Any]:
    return (
        z3.BoolVal(bool((nzcv_int >> 3) & 1)),
        z3.BoolVal(bool((nzcv_int >> 2) & 1)),
        z3.BoolVal(bool((nzcv_int >> 1) & 1)),
        z3.BoolVal(bool(nzcv_int & 1)),
    )


def _eval_bool_z3(expr: Any) -> bool:
    s = z3.simplify(expr)
    if z3.is_true(s):
        return True
    if z3.is_false(s):
        return False
    raise RuntimeError(f"Non-concrete Z3 bool: {s}")


def _eval_bv_z3(expr: Any) -> int:
    s = z3.simplify(expr)
    if not z3.is_bv_value(s):
        raise RuntimeError(f"Non-concrete Z3 bv: {s}")
    return int(s.as_long())


def _flags_to_int(n_e: Any, z_e: Any, c_e: Any, v_e: Any) -> int:
    return (
        (8 if _eval_bool_z3(n_e) else 0)
        | (4 if _eval_bool_z3(z_e) else 0)
        | (2 if _eval_bool_z3(c_e) else 0)
        | (1 if _eval_bool_z3(v_e) else 0)
    )


# =====================================================================
# Suite 1: `verifier/arm64_lifter.py` with Direct Hardware `mrs nzcv`
# =====================================================================

def _gen_scalar_cases(rng: random.Random, scale: int) -> list[tuple[str, list[int]]]:
    """Generate targeted boundary + random ARM64 encodings across all 14 scalar families + raw space."""
    cases: list[tuple[str, list[int]]] = []

    def r_in() -> int:
        return rng.choice([0, 1, 2, 3, 4, 5, 31])

    n = max(1, scale)

    # 1. addsub_imm (including MTE op1=3 and SP rn/rd=31 checks)
    for _ in range(18 * n):
        sf, sub, setflags = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        op1 = rng.choice([2, 2, 2, 2, 3])
        sh = rng.randint(0, 1)
        imm12 = rng.choice([0, 1, 15, 255, 0xFFF, rng.randint(0, 0xFFF)])
        rn, rd = r_in(), rng.choice([0, 0, 31])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x4 << 26) | (op1 << 23) | (sh << 22) | (imm12 << 10) | (rn << 5) | rd
        cases.append(("addsub_imm", [w, ARM64_RET]))

    # 2. addsub_reg
    for _ in range(18 * n):
        sf, sub, setflags = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        shift_t = rng.randint(0, 3)
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        imm6 = rng.choice([0, 1, 7, 31, 32, 63, rng.randint(0, 63)])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x0B << 24) | (shift_t << 22) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
        cases.append(("addsub_reg", [w, ARM64_RET]))

    # 3. addsub_ext
    for _ in range(18 * n):
        sf, sub, setflags = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        option, imm3 = rng.randint(0, 7), rng.randint(0, 7)
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x0B << 24) | (1 << 21) | (rm << 16) | (option << 13) | (imm3 << 10) | (rn << 5) | rd
        cases.append(("addsub_ext", [w, ARM64_RET]))

    # 4. adc/adcs/sbc/sbcs (directly receives arbitrary hardware C flag via `msr nzcv`!)
    for _ in range(20 * n):
        sf, sub, setflags = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x1A << 24) | (rm << 16) | (rn << 5) | rd
        cases.append(("adc_sbc", [w, ARM64_RET]))

    # 5. logic_imm
    for _ in range(18 * n):
        sf, opc, N = rng.randint(0, 1), rng.randint(0, 3), rng.randint(0, 1)
        immr, imms = rng.randint(0, 63), rng.randint(0, 63)
        rn, rd = r_in(), rng.choice([0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x24 << 23) | (N << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
        cases.append(("logic_imm", [w, ARM64_RET]))

    # 6. logic_reg
    for _ in range(18 * n):
        sf, opc, shift_t, inv = rng.randint(0, 1), rng.randint(0, 3), rng.randint(0, 3), rng.randint(0, 1)
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        imm6 = rng.choice([0, 1, 15, 31, 32, 63, rng.randint(0, 63)])
        w = (sf << 31) | (opc << 29) | (0x0A << 24) | (shift_t << 22) | (inv << 21) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
        cases.append(("logic_reg", [w, ARM64_RET]))

    # 7. mov_wide
    for _ in range(12 * n):
        sf, opc, hw = rng.randint(0, 1), rng.choice([0, 1, 2, 3]), rng.randint(0, 3)
        imm16 = rng.choice([0, 1, 0xFFFF, 0x8000, rng.randint(0, 0xFFFF)])
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x25 << 23) | (hw << 21) | (imm16 << 5) | rd
        cases.append(("mov_wide", [w, ARM64_RET]))

    # 8. bitfield
    for _ in range(28 * n):
        sf, opc = rng.randint(0, 1), rng.choice([0, 1, 2, 3])
        N = rng.choice([sf, sf, sf, 1 - sf])
        immr = rng.choice([0, 1, 7, 15, 31, 32, 33, 63, rng.randint(0, 63)])
        imms = rng.choice([0, 1, 7, 15, 31, 32, 33, 63, rng.randint(0, 63)])
        rn, rd = r_in(), rng.choice([0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x26 << 23) | (N << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
        cases.append(("bitfield", [w, ARM64_RET]))

    # 9. extr
    for _ in range(16 * n):
        sf = rng.randint(0, 1)
        N = rng.choice([sf, sf, 1 - sf])
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        imms = rng.choice([0, 1, 15, 31, 32, 63, rng.randint(0, 63)])
        w = (sf << 31) | (0x27 << 23) | (N << 22) | (rm << 16) | (imms << 10) | (rn << 5) | rd
        cases.append(("extr", [w, ARM64_RET]))

    # 10. ccmp / ccmn (all 16 conds & 16 nzcv imm values, directly checked via `mrs nzcv`!)
    for _ in range(22 * n):
        sf, sub, is_imm = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        rm = rng.randint(0, 31) if is_imm else r_in()
        cond, rn, nzcv = rng.randint(0, 15), r_in(), rng.randint(0, 15)
        w = (sf << 31) | (sub << 30) | (1 << 29) | (0x1A << 24) | (0x2 << 21) | (rm << 16) | (cond << 12) | (is_imm << 11) | (rn << 5) | nzcv
        cases.append(("ccmp", [w, ARM64_RET]))

    # 11. csel / csinc / csinv / csneg (all 16 conds across arbitrary initial NZCV!)
    for _ in range(22 * n):
        sf, inv, inc = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        cond = rng.randint(0, 15)
        w = (sf << 31) | (inv << 30) | (0x1A << 24) | (0x4 << 21) | (rm << 16) | (cond << 12) | (inc << 10) | (rn << 5) | rd
        cases.append(("csel", [w, ARM64_RET]))

    # 12. dp2
    for _ in range(18 * n):
        sf, opc = rng.randint(0, 1), rng.choice([2, 3, 8, 9, 10, 11])
        rm, rn, rd = r_in(), r_in(), rng.choice([0, 0, 31])
        w = (sf << 31) | (0x1A << 24) | (0x6 << 21) | (rm << 16) | (opc << 10) | (rn << 5) | rd
        cases.append(("dp2", [w, ARM64_RET]))

    # 13. dp1
    for _ in range(16 * n):
        sf, opc = rng.randint(0, 1), rng.choice([0, 1, 2, 3, 4, 5])
        rn, rd = r_in(), rng.choice([0, 0, 31])
        w = (sf << 31) | (1 << 30) | (0x1A << 24) | (0x6 << 21) | (opc << 10) | (rn << 5) | rd
        cases.append(("dp1", [w, ARM64_RET]))

    # 14. madd / maddl / mulh
    for _ in range(18 * n):
        kind = rng.choice(["madd", "maddl", "mulh"])
        rn, rm, ra, rd = r_in(), r_in(), r_in(), rng.choice([0, 0, 31])
        if kind == "madd":
            sf, sub = rng.randint(0, 1), rng.randint(0, 1)
            w = (sf << 31) | (0x1B << 24) | (rm << 16) | (sub << 15) | (ra << 10) | (rn << 5) | rd
        elif kind == "maddl":
            op31, sub = rng.choice([1, 5]), rng.randint(0, 1)
            w = (1 << 31) | (0x1B << 24) | (op31 << 21) | (rm << 16) | (sub << 15) | (ra << 10) | (rn << 5) | rd
        else:
            op31 = rng.choice([2, 6])
            w = (1 << 31) | (0x1B << 24) | (op31 << 21) | (rm << 16) | (31 << 10) | (rn << 5) | rd
        cases.append((kind, [w, ARM64_RET]))

    # 15. Multi-instruction random chains (exercises flag carry chains + register interactions)
    valid_singles = [seq[0] for _, seq in cases if len(seq) == 2 and decode_arm64_insn(seq[0]) is not None]
    for _ in range(30 * n):
        chain = [rng.choice(valid_singles) for _ in range(rng.randint(2, 4))] + [ARM64_RET]
        cases.append(("chain", chain))

    # 16. Pure random 32-bit words inside DP-Imm / DP-Reg space (catch false-accepts / SIGILL!)
    found = 0
    for _ in range(4000 * n):
        op0 = rng.choice([0x8, 0x9, 0x5, 0xD])
        w = (rng.getrandbits(32) & ~(0xF << 25)) | (op0 << 25)
        if rng.random() < 0.7:
            rd = rng.choice([0, 1, 2, 3, 4, 5, 31])
            rn = rng.choice([0, 1, 2, 3, 4, 5, 31])
            w = (w & ~0x3FF) | (rn << 5) | rd
        op = decode_arm64_insn(w)
        if op is not None and op.kind not in ("nop", "ret"):
            cases.append((f"rand_{op.kind}", [w, ARM64_RET]))
            found += 1
            if found >= 80 * n:
                break

    return cases


def fuzz_scalar_nzcv(oracle: M1DiffOracle, *, scale: int = 8, inputs_per_prog: int = 16, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cases = _gen_scalar_cases(rng, scale=scale)

    decoded = 0
    checks = 0
    crashes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    by_family: Counter[str] = Counter()
    bugs_by_family: Counter[str] = Counter()

    for fam, words in cases:
        raw = words_to_bytes(words)
        ops = decode_arm64_sequence(raw)
        if ops is None:
            continue

        xs_sym = [z3.BitVec(f"x{i}", 64) for i in range(6)]
        nzcv_sym = (z3.Bool("in_N"), z3.Bool("in_Z"), z3.Bool("in_C"), z3.Bool("in_V"))
        res_pair = _eval_z3_sequence(ops, xs_sym, uninit_tag="fz", ret_regs=(0,), init_nzcv=nzcv_sym, return_flags=True)
        if res_pair is None:
            continue
        x0_expr, flag_exprs = res_pair

        allowed = {f"x{i}" for i in range(6)} | {"in_N", "in_Z", "in_C", "in_V"}
        used_vars = {str(v) for v in z3.z3util.get_vars(x0_expr)}
        for fe in flag_exprs:
            used_vars |= {str(v) for v in z3.z3util.get_vars(fe)}
        if not used_vars.issubset(allowed):
            continue

        decoded += 1
        for vi in range(inputs_per_prog):
            # Cover all 16 hardware NZCV input states systematically across vectors!
            nzcv_in = vi & 0xF
            if vi < 4:
                x_in = [rng.choice(EDGE_VALS_64) for _ in range(6)]
            elif vi < 10:
                x_in = [rng.choice(EDGE_VALS_64) if rng.random() < 0.7 else rng.getrandbits(64) for _ in range(6)]
            else:
                x_in = [rng.getrandbits(64) for _ in range(6)]

            subs: list[tuple[Any, Any]] = [(xs_sym[i], z3.BitVecVal(x_in[i], 64)) for i in range(6)]
            for b_sym, b_val in zip(nzcv_sym, _nzcv_tuple(nzcv_in)):
                subs.append((b_sym, b_val))

            exp_x0 = _eval_bv_z3(z3.substitute(x0_expr, subs)) & 0xFFFFFFFFFFFFFFFF
            exp_nzcv = _flags_to_int(*(z3.substitute(fe, subs) for fe in flag_exprs))

            hw = oracle.execute(raw, x=x_in, nzcv_in=nzcv_in, has_ret=True)
            checks += 1
            by_family[fam] += 1

            if hw.crashed or not hw.ok:
                bugs_by_family[f"{fam}:CRASH(sig={hw.sig})"] += 1
                if len(crashes) < 30:
                    crashes.append({"family": fam, "words": [f"{w:08x}" for w in words], "sig": hw.sig, "error": hw.error})
                break
            if hw.x[0] != exp_x0 or hw.nzcv != exp_nzcv:
                bugs_by_family[f"{fam}:MISMATCH"] += 1
                if len(mismatches) < 30:
                    mismatches.append({
                        "family": fam,
                        "words": [f"{w:08x}" for w in words],
                        "nzcv_in": f"{nzcv_in:04b}",
                        "x_in": [hex(v) for v in x_in],
                        "z3_x0": hex(exp_x0),
                        "m1_x0": hex(hw.x[0]),
                        "z3_nzcv": f"{exp_nzcv:04b}",
                        "m1_nzcv": f"{hw.nzcv:04b}",
                    })
                break

    return {
        "suite": "scalar_arm64_lifter_nzcv",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "decoded_programs": decoded,
        "total_checks": checks,
        "crash_count": sum(v for k, v in bugs_by_family.items() if ":CRASH" in k),
        "mismatch_count": sum(v for k, v in bugs_by_family.items() if ":MISMATCH" in k),
        "bugs_by_family": dict(bugs_by_family.most_common()),
        "checks_by_family": dict(by_family.most_common()),
        "sample_crashes": crashes[:10],
        "sample_mismatches": mismatches[:10],
    }


# =====================================================================
# Suite 2: `verifier/region_lifter.py` (Full ISA + Aliased Flat Memory + Real `.o` Regions)
# =====================================================================

def _build_region_concrete_state(
    x_in: Sequence[int],
    v_in: Sequence[int],
    nzcv_in: int,
    buf_addr: int,
    mem_in: bytes,
) -> _RegionState:
    xs = [_bv(x_in[i] if i < len(x_in) else 0, 64) for i in range(31)] + [_bv(0, 64), _bv(0x700000000000, 64)]
    vs = [_bv(v_in[i] if i < len(v_in) else 0, 128) for i in range(32)]
    mem_arr: Any = z3.K(z3.BitVecSort(64), _bv(0, 8))
    for off, b in enumerate(mem_in):
        mem_arr = z3.Store(mem_arr, _bv(buf_addr + off, 64), _bv(b, 8))
    fn, fz, fc, fv = _nzcv_tuple(nzcv_in)
    return _RegionState(x=xs, v=vs, flag_n=fn, flag_z=fz, flag_c=fc, flag_v=fv, mem=mem_arr)


def fuzz_region_lifter(oracle: M1DiffOracle, *, inputs_per_prog: int = 16, seed: int = 43) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    # 1) Pure-register scalar + flag + cond + NEON + SHA3 + lane + fmov templates
    pure_templates: list[tuple[str, str]] = [
        # Scalar ALU & flag-setters (32-bit & 64-bit)
        ("mov_imm64", "movz x8, #0x1234, lsl #16"),
        ("mov_imm32", "movz w8, #0xabcd, lsl #16"),
        ("mov_reg32", "mov w8, w1"),
        ("add_imm64", "add x8, x0, #0x123, lsl #12"),
        ("adds_reg64", "adds x8, x0, x1, lsr #3"),
        ("adds_reg32", "adds w8, w0, w1, asr #5"),
        ("subs_reg64", "subs x8, x0, x1, lsl #2"),
        ("subs_reg32", "subs w8, w0, w1, lsr #1"),
        ("cmp_imm64", "cmp x0, #42"),
        ("cmp_reg32", "cmp w0, w1, asr #7"),
        ("cmn_imm32", "cmn w0, #0xfff"),
        ("cmn_reg64", "cmn x0, x1, lsl #4"),
        ("neg_reg64", "neg x8, x0, asr #3"),
        ("negs_reg64", "negs x8, x0"),
        ("negs_reg32", "negs w8, w0, lsr #2"),
        ("and_imm64", "and x8, x0, #0xff00ff00ff00ff00"),
        ("ands_reg64", "ands x8, x0, x1, ror #13"),
        ("ands_reg32", "ands w8, w0, w1, asr #9"),
        ("orr_reg64", "orr x8, x0, x1, lsl #5"),
        ("orn_reg64", "orn x8, x0, x1, ror #7"),
        ("eor_reg64", "eor x8, x0, x1, lsr #11"),
        ("eon_reg32", "eon w8, w0, w1, ror #5"),
        ("bic_reg64", "bic x8, x0, x1, lsl #1"),
        ("bics_reg64", "bics x8, x0, x1, ror #19"),
        ("bics_reg32", "bics w8, w0, w1"),
        ("mvn_reg64", "mvn x8, x0, ror #17"),
        ("mvn_reg32", "mvn w8, w0, lsl #3"),
        # Conditional select / set / inc / inv / neg across all major conditions
        ("csel_eq", "csel x8, x0, x1, eq"),
        ("csel_ne", "csel w8, w0, w1, ne"),
        ("csel_cs", "csel x8, x0, x1, hs"),
        ("csel_cc", "csel x8, x0, x1, lo"),
        ("csel_mi", "csel x8, x0, x1, mi"),
        ("csel_pl", "csel x8, x0, x1, pl"),
        ("csel_vs", "csel x8, x0, x1, vs"),
        ("csel_vc", "csel x8, x0, x1, vc"),
        ("csel_hi", "csel x8, x0, x1, hi"),
        ("csel_ls", "csel x8, x0, x1, ls"),
        ("csel_ge", "csel x8, x0, x1, ge"),
        ("csel_lt", "csel x8, x0, x1, lt"),
        ("csel_gt", "csel x8, x0, x1, gt"),
        ("csel_le", "csel x8, x0, x1, le"),
        ("csinc_lt", "csinc x8, x0, x1, lt"),
        ("csinv_ge", "csinv w8, w0, w1, ge"),
        ("csneg_hi", "csneg x8, x0, x1, hi"),
        ("cset_gt", "cset x8, gt"),
        ("csetm_le", "csetm w8, le"),
        ("cinc_ls", "cinc x8, x0, ls"),
        ("cinv_vs", "cinv w8, w0, vs"),
        ("cneg_mi", "cneg x8, x0, mi"),
        # NEON 128-bit & 64-bit narrow bitwise (`.8b` MUST zero-extend high 64 bits!)
        ("neon_eor_16b", "eor.16b v4, v0, v1"),
        ("neon_eor_8b", "eor.8b v4, v0, v1"),
        ("neon_orr_8b", "orr.8b v4, v0, v1"),
        ("neon_and_8b", "and.8b v4, v0, v1"),
        ("neon_bic_8b", "bic.8b v4, v0, v1"),
        ("neon_orn_8b", "orn.8b v4, v0, v1"),
        ("neon_mov_16b", "mov v4.16b, v0.16b"),
        ("neon_mov_8b", "mov v4.8b, v0.8b"),
        ("neon_eor3", "eor3.16b v4, v0, v1, v2"),
        ("neon_bcax", "bcax.16b v4, v0, v1, v2"),
        ("neon_rax1", "rax1.2d v4, v0, v1"),
        ("neon_xar_19", "xar.2d v4, v0, v1, #19"),
        ("neon_xar_0", "xar.2d v4, v0, v1, #0"),
        ("neon_add_4s", "add.4s v4, v0, v1"),
        ("neon_add_2s", "add.2s v4, v0, v1"),
        ("neon_sub_2d", "sub.2d v4, v0, v1"),
        ("neon_sub_8b", "sub.8b v4, v0, v1"),
        ("neon_shl_16b", "shl.16b v4, v0, #3"),
        ("neon_shl_2d_0", "shl.2d v4, v0, #0"),
        ("neon_ushr_4s_32", "ushr.4s v4, v0, #32"),
        ("neon_sshr_4s_32", "sshr.4s v4, v0, #32"),
        ("neon_ushr_2d_64", "ushr.2d v4, v0, #64"),
        ("neon_sshr_2d_64", "sshr.2d v4, v0, #64"),
        ("neon_sli_4s_11", "sli.4s v0, v1, #11"),
        ("neon_sri_4s_11", "sri.4s v0, v1, #11"),
        ("neon_sri_4s_32", "sri.4s v0, v1, #32"),
        ("neon_sli_2d_0", "sli.2d v0, v1, #0"),
        ("neon_movi_0", "movi.2d v4, #0"),
        ("neon_lane_ins_d", "mov.d v0[1], x1"),
        ("neon_lane_ins_s", "mov.s v0[2], w1"),
        ("neon_lane_ext_d", "mov.d x8, v0[1]"),
        ("neon_lane_copy_s", "mov.s v0[3], v1[1]"),
        ("fmov_x_d", "fmov x8, d0"),
        ("fmov_w_s", "fmov w8, s0"),
        ("fmov_d_x", "fmov d4, x0"),
        ("fmov_s_w", "fmov s4, w0"),
        # Multi-instruction flag+ALU+NEON chain
        ("chain_flags_csel", "adds x8, x0, x1\ncsel x9, x2, x3, cs\neor x10, x8, x9"),
        # Full-ISA #4: Carry-chain, ccmp/ccmn, tst, extended-reg ALU
        ("adc_64", "adc x8, x0, x1"),
        ("adcs_64", "adcs x8, x0, x1"),
        ("adcs_32", "adcs w8, w0, w1"),
        ("sbc_64", "sbc x8, x0, x1"),
        ("sbcs_64", "sbcs x8, x0, x1"),
        ("sbcs_32", "sbcs w8, w0, w1"),
        ("ngcs_64", "ngcs x8, x0"),
        ("ngc_32", "ngc w8, w0"),
        ("chain_u128_add", "adds x8, x0, x2\nadcs x9, x1, x3"),
        ("chain_u128_sub", "subs x8, x0, x2\nsbcs x9, x1, x3"),
        ("ccmp_reg64", "ccmp x0, x1, #0x5, lo"),
        ("ccmp_imm32", "ccmp w0, #13, #0xa, ne"),
        ("ccmn_reg64", "ccmn x0, x1, #0x3, hs"),
        ("ccmn_imm64", "ccmn x0, #7, #0xc, gt"),
        ("tst_imm64", "tst x0, #0xff00ff00ff00ff00"),
        ("tst_reg32", "tst w0, w1, ror #7"),
        ("add_ext_uxtw", "add x8, x0, w1, uxtw"),
        ("adds_ext_sxtw_lsl", "adds x8, x0, w1, sxtw #2"),
        ("sub_ext_uxtb", "sub w8, w0, w1, uxtb #1"),
        ("cmp_ext_sxth", "cmp x0, w1, sxth #1"),
        # Shifts, rotates, extr
        ("lsl_imm64", "lsl x8, x0, #13"),
        ("lsr_imm64", "lsr x8, x0, #32"),
        ("asr_imm32", "asr w8, w0, #7"),
        ("ror_imm32", "ror w8, w0, #16"),
        ("ror_imm64", "ror x8, x0, #23"),
        ("lsl_reg64", "lsl x8, x0, x1"),
        ("lsr_reg32", "lsr w8, w0, w1"),
        ("asr_reg64", "asr x8, x0, x1"),
        ("ror_reg64", "ror x8, x0, x1"),
        ("ror_reg32", "ror w8, w0, w1"),
        ("extr_64", "extr x8, x0, x1, #19"),
        ("extr_32", "extr w8, w0, w1, #7"),
        # Multiply, MAC, widening, mulh, div
        ("mul_64", "mul x8, x0, x1"),
        ("mneg_32", "mneg w8, w0, w1"),
        ("madd_64", "madd x8, x0, x1, x2"),
        ("msub_32", "msub w8, w0, w1, w2"),
        ("umull_64", "umull x8, w0, w1"),
        ("smull_64", "smull x8, w0, w1"),
        ("umnegl_64", "umnegl x8, w0, w1"),
        ("smnegl_64", "smnegl x8, w0, w1"),
        ("umaddl_64", "umaddl x8, w0, w1, x2"),
        ("smaddl_64", "smaddl x8, w0, w1, x2"),
        ("umsubl_64", "umsubl x8, w0, w1, x2"),
        ("smsubl_64", "smsubl x8, w0, w1, x2"),
        ("umulh_64", "umulh x8, x0, x1"),
        ("smulh_64", "smulh x8, x0, x1"),
        ("udiv_64", "udiv x8, x0, x1"),
        ("sdiv_64", "sdiv x8, x0, x1"),
        ("sdiv_32", "sdiv w8, w0, w1"),
        # movk/movn, bitfields, extends, bit-ops
        ("movk_64", "movk x0, #0xf2bd, lsl #16"),
        ("movn_32", "movn w8, #0x1234, lsl #16"),
        ("ubfx_64", "ubfx x8, x0, #7, #19"),
        ("sbfx_32", "sbfx w8, w0, #5, #11"),
        ("ubfiz_64", "ubfiz x8, x0, #10, #32"),
        ("sbfiz_64", "sbfiz x8, x0, #6, #12"),
        ("bfi_32", "bfi w0, w1, #8, #8"),
        ("bfxil_64", "bfxil x0, x1, #4, #12"),
        ("uxtb_32", "uxtb w8, w0"),
        ("uxth_32", "uxth w8, w0"),
        ("sxtb_64", "sxtb x8, w0"),
        ("sxth_64", "sxth x8, w0"),
        ("sxtw_64", "sxtw x8, w0"),
        ("rev_64", "rev x8, x0"),
        ("rev_32", "rev w8, w0"),
        ("rev32_64", "rev32 x8, x0"),
        ("rev16_64", "rev16 x8, x0"),
        ("rbit_64", "rbit x8, x0"),
        ("clz_64", "clz x8, x0"),
        ("cls_32", "cls w8, w0"),
        # Full-ISA #4 NEON widening, narrowing, permute, compare, dup, umov, reduce
        ("neon_ushll_2d", "ushll.2d v4, v0, #0"),
        ("neon_ushll2_2d", "ushll2.2d v4, v0, #7"),
        ("neon_ushll_4s", "ushll.4s v4, v0, #3"),
        ("neon_sshll2_8h", "sshll2.8h v4, v0, #2"),
        ("neon_xtn_4h", "xtn.4h v4, v0"),
        ("neon_xtn2_8h", "xtn2.8h v4, v0"),
        ("neon_xtn_2s", "xtn.2s v4, v0"),
        ("neon_addhn_4h", "addhn.4h v4, v0, v1"),
        ("neon_addhn2_8h", "addhn2.8h v4, v0, v1"),
        ("neon_subhn_2s", "subhn.2s v4, v0, v1"),
        ("neon_ext_16b", "ext.16b v4, v0, v1, #8"),
        ("neon_ext_8b", "ext.8b v4, v0, v1, #3"),
        ("neon_uzp1_8h", "uzp1.8h v4, v0, v1"),
        ("neon_uzp2_8h", "uzp2.8h v4, v0, v1"),
        ("neon_uzp1_16b", "uzp1.16b v4, v0, v1"),
        ("neon_zip1_4s", "zip1.4s v4, v0, v1"),
        ("neon_trn2_2d", "trn2.2d v4, v0, v1"),
        ("neon_bsl_16b", "bsl.16b v0, v1, v2"),
        ("neon_bsl_8b", "bsl.8b v0, v1, v2"),
        ("neon_bit_8b", "bit.8b v0, v1, v2"),
        ("neon_bif_16b", "bif.16b v0, v1, v2"),
        ("neon_mvn_8b", "mvn.8b v4, v0"),
        ("neon_neg_4s", "neg.4s v4, v0"),
        ("neon_abs_2d", "abs.2d v4, v0"),
        ("neon_mul_4s", "mul.4s v4, v0, v1"),
        ("neon_mla_4s", "mla.4s v0, v1, v2"),
        ("neon_rev32_8h", "rev32.8h v4, v0"),
        ("neon_cmeq_2d", "cmeq.2d v4, v0, v1"),
        ("neon_cmlt_4h_0", "cmlt.4h v4, v0, #0"),
        ("neon_cmhi_4s", "cmhi.4s v4, v0, v1"),
        ("neon_cmtst_4s", "cmtst.4s v4, v0, v1"),
        ("neon_movi_2s", "movi.2s v4, #0x13"),
        ("neon_movi_4s_msl", "movi.4s v4, #0xab, msl #8"),
        ("neon_mvni_4h", "mvni.4h v4, #0x1b, lsl #8"),
        ("neon_dup_2d_gpr", "dup.2d v4, x0"),
        ("neon_dup_4h_lane", "dup.4h v4, v0[2]"),
        ("neon_umov_h", "umov.h w8, v0[3]"),
        ("neon_smov_b", "smov.b x8, v0[5]"),
        ("neon_umaxv_4h", "umaxv.4h h4, v0"),
        ("neon_addv_4s", "addv.4s s4, v0"),
    ]

    # 2) Flat-memory templates tested under BOTH disjoint (`x0=buf+64, x1=buf+192`) AND aliased (`x0=buf+64, x1=buf+64` / `buf+67`)!
    mem_templates: list[tuple[str, str]] = [
        ("mem_ldr_str_64", "ldr x8, [x0, #8]\neor x8, x8, x2\nstr x8, [x1, #16]"),
        ("mem_ldr_str_32", "ldr w8, [x0, #4]\nadd w8, w8, w2\nstr w8, [x1, #8]"),
        ("mem_ldrb_strb", "ldrb w8, [x0, #3]\neor w8, w8, #0xff\nstrb w8, [x1, #5]"),
        ("mem_ldrsb_64", "ldrsb x8, [x0, #7]\nstr x8, [x1, #8]"),
        ("mem_ldrsb_32", "ldrsb w8, [x0, #7]\nstr x8, [x1, #8]"),
        ("mem_ldrh_strh", "ldrh w8, [x0, #6]\nstrh w8, [x1, #10]"),
        ("mem_ldrsh_64", "ldrsh x8, [x0, #6]\nstr x8, [x1, #8]"),
        ("mem_ldrsh_32", "ldrsh w8, [x0, #6]\nstr x8, [x1, #8]"),
        ("mem_ldrsw", "ldrsw x8, [x0, #4]\nstr x8, [x1, #8]"),
        ("mem_ldur_stur_neg", "ldur x8, [x0, #-7]\nstur x8, [x1, #-5]"),
        ("mem_ldp_stp_x", "ldp x8, x9, [x0, #16]\neor x10, x8, x9\nstp x10, x8, [x1, #8]"),
        ("mem_ldp_stp_w", "ldp w8, w9, [x0, #8]\nadd w10, w8, w9\nstp w10, w8, [x1, #12]"),
        ("mem_ldpsw", "ldpsw x8, x9, [x0, #8]\nstp x8, x9, [x1, #16]"),
        ("mem_pre_idx_ldr", "ldr x8, [x0, #16]!\nstr x8, [x1, #-16]!"),
        ("mem_post_idx_ldr", "ldr x8, [x0], #16\nstr x8, [x1], #-8"),
        ("mem_pre_idx_ldp", "ldp x8, x9, [x0, #-16]!\nstp x9, x8, [x1, #16]!"),
        ("mem_post_idx_ldp", "ldp x8, x9, [x0], #16\nstp x9, x8, [x1], #16"),
        ("mem_q_ldr_str", "ldr q4, [x0, #16]\neor.16b v4, v4, v0\nstr q4, [x1, #16]"),
        ("mem_d_s_h_b_simd", "ldr d4, [x0, #8]\nldr s5, [x0, #16]\nldr h6, [x0, #20]\nldr b7, [x0, #22]\nstr d4, [x1, #8]\nstr s5, [x1, #16]\nstr h6, [x1, #20]\nstr b7, [x1, #22]"),
        ("mem_ldp_stp_q", "ldp q4, q5, [x0]\neor.16b v4, v4, v5\nstp q4, q5, [x1]"),
        ("mem_ldp_stp_d", "ldp d4, d5, [x0, #8]\nstp d5, d4, [x1, #8]"),
        ("mem_alias_store_load", "str x2, [x0, #4]\nldr x8, [x1, #4]\neor x9, x8, x3\nstr x9, [x1, #8]"),
        # Full-ISA #4: Register-indexed memory + NEON ld1/st1/st4
        ("mem_reg_idx_ldr_str", "mov x4, #16\nldr x8, [x0, x4]\neor x8, x8, x2\nstr x8, [x1, x4]"),
        ("mem_reg_idx_ldrb_strb", "mov x4, #7\nldrb w8, [x0, x4]\nstrb w8, [x1, x4]"),
        ("mem_reg_idx_lsl3", "mov x4, #3\nldr x8, [x0, x4, lsl #3]\nstr x8, [x1, x4, lsl #3]"),
        ("mem_reg_idx_uxtw", "mov w4, #5\nldr w8, [x0, w4, uxtw #2]\nstr w8, [x1, w4, uxtw #2]"),
        ("mem_reg_idx_sxtw_neg", "mov w4, #-2\nldr x8, [x0, w4, sxtw #3]\nstr x8, [x1, w4, sxtw #3]"),
        ("mem_ld1_st1_lane_s", "ld1.s { v4 }[1], [x0]\nst1.s { v4 }[1], [x1]"),
        ("mem_ld1_st1_lane_b_post", "ld1.b { v4 }[3], [x0], #1\nst1.b { v4 }[3], [x1], #1"),
        ("mem_ld1_st1_full_2reg", "ld1.16b { v4, v5 }, [x0]\neor.16b v4, v4, v5\nst1.16b { v4, v5 }, [x1]"),
        ("mem_st4_16b", "st4.16b { v0, v1, v2, v3 }, [x1]"),
    ]

    assembled_pure = batch_assemble_arm64(pure_templates)
    assembled_mem = batch_assemble_arm64(mem_templates)

    checks = 0
    checked_progs = 0
    unsupported: list[str] = []
    mismatches: list[dict[str, Any]] = []
    bugs_by_name: Counter[str] = Counter()

    # Check pure templates
    for name, _ in pure_templates:
        raw = assembled_pure.get(name)
        if not raw:
            unsupported.append(f"{name} (asm_failed)")
            continue
        dis = disassemble_with_addrs(raw)
        # Dry-check liftability once
        probe_st = _build_region_concrete_state([0] * 16, [0] * 8, 0, 0, b"")
        try:
            _exec_region(raw, probe_st, dis=dis)
        except Exception as exc:
            unsupported.append(f"{name} ({exc})")
            continue

        checked_progs += 1
        for vi in range(inputs_per_prog):
            nzcv_in = vi & 0xF
            x_in = [rng.choice(EDGE_VALS_64) if vi < 8 else rng.getrandbits(64) for _ in range(16)]
            v_in = [rng.choice(EDGE_VALS_128) if vi < 6 else rng.getrandbits(128) for _ in range(8)]

            hw = oracle.execute(raw, x=x_in, v=v_in, nzcv_in=nzcv_in, has_ret=False)
            checks += 1
            if hw.crashed or not hw.ok:
                bugs_by_name[f"{name}:CRASH(sig={hw.sig})"] += 1
                mismatches.append({"name": name, "dis": [t for _, t in dis], "crashed": True, "sig": hw.sig})
                break

            init_st = _build_region_concrete_state(x_in, v_in, nzcv_in, 0, b"")
            st = _exec_region(raw, init_st, dis=dis)

            diff: dict[str, Any] = {}
            for r in sorted(st.written_x):
                if r < 16:
                    z_v = _eval_bv_z3(st.x[r]) & 0xFFFFFFFFFFFFFFFF
                    if z_v != hw.x[r]:
                        diff[f"x{r}"] = {"z3": hex(z_v), "m1": hex(hw.x[r])}
            for vr in sorted(st.written_v):
                if vr < 8:
                    z_v = _eval_bv_z3(st.v[vr]) & ((1 << 128) - 1)
                    if z_v != hw.v[vr]:
                        diff[f"v{vr}"] = {"z3": hex(z_v), "m1": hex(hw.v[vr])}
            z_nzcv = _flags_to_int(st.flag_n, st.flag_z, st.flag_c, st.flag_v)
            if z_nzcv != hw.nzcv:
                diff["nzcv"] = {"z3": f"{z_nzcv:04b}", "m1": f"{hw.nzcv:04b}", "nzcv_in": f"{nzcv_in:04b}"}

            if diff:
                bugs_by_name[f"{name}:MISMATCH"] += 1
                mismatches.append({"name": name, "dis": [t for _, t in dis], "diff": diff})
                break

    # Check flat-memory templates across disjoint, aliased (`x0 == x1`), and overlapping (`x1 == x0 + 3`) configs!
    alias_modes = [
        ("disjoint", {0: 64, 1: 192}),
        ("aliased_eq", {0: 128, 1: 128}),
        ("overlap_p3", {0: 128, 1: 131}),
    ]
    mem_len = 320
    for name, _ in mem_templates:
        raw = assembled_mem.get(name)
        if not raw:
            unsupported.append(f"{name} (asm_failed)")
            continue
        dis = disassemble_with_addrs(raw)
        probe_st = _build_region_concrete_state([0] * 16, [0] * 8, 0, 0x10000, bytes(mem_len))
        try:
            _exec_region(raw, probe_st, dis=dis)
        except Exception as exc:
            unsupported.append(f"{name} ({exc})")
            continue

        checked_progs += 1
        found_bug = False
        for mode_name, ptr_regs in alias_modes:
            if found_bug:
                break
            for vi in range(max(4, inputs_per_prog // 3)):
                nzcv_in = vi & 0xF
                x_in = [rng.choice(EDGE_VALS_64) if vi < 2 else rng.getrandbits(64) for _ in range(16)]
                v_in = [rng.choice(EDGE_VALS_128) if vi < 2 else rng.getrandbits(128) for _ in range(8)]
                mem_in = bytes(rng.getrandbits(8) for _ in range(mem_len))

                hw = oracle.execute(raw, x=x_in, v=v_in, nzcv_in=nzcv_in, mem=mem_in, ptr_regs=ptr_regs, has_ret=False)
                checks += 1
                if hw.crashed or not hw.ok:
                    bugs_by_name[f"{name}[{mode_name}]:CRASH(sig={hw.sig})"] += 1
                    mismatches.append({"name": f"{name}[{mode_name}]", "dis": [t for _, t in dis], "crashed": True, "sig": hw.sig})
                    found_bug = True
                    break

                x_concrete = list(x_in)
                for r_idx, off in ptr_regs.items():
                    x_concrete[r_idx] = (hw.buf_addr + off) & 0xFFFFFFFFFFFFFFFF
                init_st = _build_region_concrete_state(x_concrete, v_in, nzcv_in, hw.buf_addr, mem_in)
                st = _exec_region(raw, init_st, dis=dis)

                diff = {}
                for r in sorted(st.written_x):
                    if r < 16:
                        z_v = _eval_bv_z3(st.x[r]) & 0xFFFFFFFFFFFFFFFF
                        if z_v != hw.x[r]:
                            diff[f"x{r}"] = {"z3": hex(z_v), "m1": hex(hw.x[r])}
                for vr in sorted(st.written_v):
                    if vr < 8:
                        z_v = _eval_bv_z3(st.v[vr]) & ((1 << 128) - 1)
                        if z_v != hw.v[vr]:
                            diff[f"v{vr}"] = {"z3": hex(z_v), "m1": hex(hw.v[vr])}
                z_nzcv = _flags_to_int(st.flag_n, st.flag_z, st.flag_c, st.flag_v)
                if z_nzcv != hw.nzcv:
                    diff["nzcv"] = {"z3": f"{z_nzcv:04b}", "m1": f"{hw.nzcv:04b}"}
                if st.wrote_mem:
                    # Verify every byte in the scratch memory window!
                    z_mem = bytes(
                        _eval_bv_z3(z3.Select(st.mem, _bv(hw.buf_addr + off, 64))) & 0xFF
                        for off in range(mem_len)
                    )
                    if z_mem != hw.mem:
                        first_b = next(i for i in range(mem_len) if z_mem[i] != hw.mem[i])
                        diff["mem"] = {"first_diff_off": first_b, "z3": hex(z_mem[first_b]), "m1": hex(hw.mem[first_b])}
                if diff:
                    bugs_by_name[f"{name}[{mode_name}]:MISMATCH"] += 1
                    mismatches.append({"name": f"{name}[{mode_name}]", "dis": [t for _, t in dis], "diff": diff})
                    found_bug = True
                    break

    # 3) Real-world `.o` corpus pure-register straight-line spans from `studio/public/samples/*.o`
    corpus_spans_checked = 0
    try:
        from anc_opt.macho_rewriter import parse_macho_obj

        samples_dir = ROOT / "studio" / "public" / "samples"
        for obj_p in sorted(samples_dir.glob("*.o")):
            for sym in parse_macho_obj(obj_p):
                if len(sym.raw) < 12 or len(sym.raw) > 2048:
                    continue
                dis = disassemble_with_addrs(sym.raw)
                # Extract maximal liftable pure-register spans touching ONLY x0..x15 / v0..v7 (no mem/sp)
                span_start: int | None = None
                spans: list[tuple[int, int]] = []
                for idx, (_, txt) in enumerate(dis):
                    low = txt.lower()
                    touches_mem_or_sp = ("[" in low) or ("sp" in re.findall(r"\b[a-z]+\b", low))
                    # Forbid x16..x30 and v8..v31 so our trampoline oracle covers all regs
                    hi_gpr = any(int(m) >= 16 for m in re.findall(r"\b[xw](\d+)\b", low))
                    hi_vec = any(int(m) >= 8 for m in re.findall(r"\b[vqdshb](\d+)\b", low))
                    can_lift = False
                    if not (touches_mem_or_sp or hi_gpr or hi_vec):
                        try:
                            st_try = _build_region_concrete_state([0] * 16, [0] * 8, 0, 0, b"")
                            _exec_region(sym.raw[idx * 4 : (idx + 1) * 4], st_try, dis=[dis[idx]])
                            can_lift = True
                        except Exception:
                            can_lift = False
                    if can_lift:
                        if span_start is None:
                            span_start = idx
                    else:
                        if span_start is not None and (idx - span_start) >= 2:
                            spans.append((span_start, idx))
                        span_start = None
                if span_start is not None and (len(dis) - span_start) >= 2:
                    spans.append((span_start, len(dis)))

                for s_i, e_i in spans[:3]:
                    span_raw = sym.raw[s_i * 4 : e_i * 4]
                    span_dis = dis[s_i:e_i]
                    corpus_spans_checked += 1
                    for vi in range(4):
                        nzcv_in = rng.randint(0, 15)
                        x_in = [rng.choice(EDGE_VALS_64) if vi < 2 else rng.getrandbits(64) for _ in range(16)]
                        v_in = [rng.choice(EDGE_VALS_128) if vi < 2 else rng.getrandbits(128) for _ in range(8)]
                        hw = oracle.execute(span_raw, x=x_in, v=v_in, nzcv_in=nzcv_in, has_ret=False)
                        checks += 1
                        if hw.crashed or not hw.ok:
                            bugs_by_name[f"corpus:{sym.name}:CRASH"] += 1
                            mismatches.append({"name": f"corpus:{obj_p.name}::{sym.name}[{s_i}:{e_i}]", "dis": [t for _, t in span_dis], "crashed": True, "sig": hw.sig})
                            break
                        init_st = _build_region_concrete_state(x_in, v_in, nzcv_in, 0, b"")
                        st = _exec_region(span_raw, init_st, dis=span_dis)
                        diff = {}
                        for r in sorted(st.written_x):
                            if r < 16 and (_eval_bv_z3(st.x[r]) & 0xFFFFFFFFFFFFFFFF) != hw.x[r]:
                                diff[f"x{r}"] = {"z3": hex(_eval_bv_z3(st.x[r])), "m1": hex(hw.x[r])}
                        for vr in sorted(st.written_v):
                            if vr < 8 and (_eval_bv_z3(st.v[vr]) & ((1 << 128) - 1)) != hw.v[vr]:
                                diff[f"v{vr}"] = {"z3": hex(_eval_bv_z3(st.v[vr])), "m1": hex(hw.v[vr])}
                        z_nzcv = _flags_to_int(st.flag_n, st.flag_z, st.flag_c, st.flag_v)
                        if z_nzcv != hw.nzcv:
                            diff["nzcv"] = {"z3": f"{z_nzcv:04b}", "m1": f"{hw.nzcv:04b}"}
                        if diff:
                            bugs_by_name[f"corpus:{sym.name}:MISMATCH"] += 1
                            mismatches.append({"name": f"corpus:{obj_p.name}::{sym.name}[{s_i}:{e_i}]", "dis": [t for _, t in span_dis], "diff": diff})
                            break
    except Exception as exc:
        unsupported.append(f"corpus_scan ({exc})")

    return {
        "suite": "region_lifter_full_and_aliased_mem",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checked_templates": checked_progs,
        "corpus_spans_checked": corpus_spans_checked,
        "unsupported": unsupported,
        "total_checks": checks,
        "mismatch_count": len(mismatches),
        "bugs_by_name": dict(bugs_by_name.most_common()),
        "mismatches": mismatches[:25],
    }


# =====================================================================
# Suite 3: `verifier/neon_lifter.py` (128-bit & 64-bit AdvSIMD + IEEE-754 FP)
# =====================================================================

def fuzz_neon_lifter(oracle: M1DiffOracle, *, inputs_per_prog: int = 16, seed: int = 44) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    int_templates: list[tuple[str, str]] = [
        ("and_16b", "and.16b v0, v0, v1\nret"),
        ("and_8b", "and.8b v0, v0, v1\nret"),
        ("orr_16b", "orr.16b v0, v0, v1\nret"),
        ("eor_16b", "eor.16b v0, v0, v1\nret"),
        ("eor_8b", "eor.8b v0, v0, v1\nret"),
        ("bic_16b", "bic.16b v0, v0, v1\nret"),
        ("orn_16b", "orn.16b v0, v0, v1\nret"),
        ("not_16b", "not.16b v0, v0\nret"),
        ("bsl_16b", "bsl.16b v0, v1, v2\nret"),
        ("bit_16b", "bit.16b v0, v1, v2\nret"),
        ("bif_16b", "bif.16b v0, v1, v2\nret"),
        ("add_16b", "add.16b v0, v0, v1\nret"),
        ("add_8b", "add.8b v0, v0, v1\nret"),
        ("add_8h", "add.8h v0, v0, v1\nret"),
        ("add_4h", "add.4h v0, v0, v1\nret"),
        ("add_4s", "add.4s v0, v0, v1\nret"),
        ("add_2s", "add.2s v0, v0, v1\nret"),
        ("add_2d", "add.2d v0, v0, v1\nret"),
        ("sub_16b", "sub.16b v0, v0, v1\nret"),
        ("sub_2d", "sub.2d v0, v0, v1\nret"),
        ("mul_4s", "mul.4s v0, v0, v1\nret"),
        ("mla_4s", "mla.4s v0, v1, v2\nret"),
        ("mls_4s", "mls.4s v0, v1, v2\nret"),
        ("neg_4s", "neg.4s v0, v0\nret"),
        ("abs_2d", "abs.2d v0, v0\nret"),
        ("smin_16b", "smin.16b v0, v0, v1\nret"),
        ("umin_4s", "umin.4s v0, v0, v1\nret"),
        ("smax_8h", "smax.8h v0, v0, v1\nret"),
        ("umax_16b", "umax.16b v0, v0, v1\nret"),
        ("sabd_16b", "sabd.16b v0, v0, v1\nret"),
        ("uabd_4s", "uabd.4s v0, v0, v1\nret"),
        ("sqadd_16b", "sqadd.16b v0, v0, v1\nret"),
        ("uqadd_2d", "uqadd.2d v0, v0, v1\nret"),
        ("sqsub_2d", "sqsub.2d v0, v0, v1\nret"),
        ("uqsub_4s", "uqsub.4s v0, v0, v1\nret"),
        ("shadd_16b", "shadd.16b v0, v0, v1\nret"),
        ("uhadd_4s", "uhadd.4s v0, v0, v1\nret"),
        ("srhadd_8h", "srhadd.8h v0, v0, v1\nret"),
        ("urhadd_4s", "urhadd.4s v0, v0, v1\nret"),
        ("addp_2d", "addp.2d v0, v0, v1\nret"),
        ("sminp_4s", "sminp.4s v0, v0, v1\nret"),
        ("umaxp_4s", "umaxp.4s v0, v0, v1\nret"),
        ("shl_16b", "shl.16b v0, v0, #3\nret"),
        ("shl_2d", "shl.2d v0, v0, #45\nret"),
        ("ushr_16b_8", "ushr.16b v0, v0, #8\nret"),
        ("sshr_4s_32", "sshr.4s v0, v0, #32\nret"),
        ("sli_4s", "sli.4s v0, v1, #11\nret"),
        ("sri_2d", "sri.2d v0, v1, #17\nret"),
        ("ushl_4s", "ushl.4s v0, v0, v1\nret"),
        ("sshl_2d", "sshl.2d v0, v0, v1\nret"),
        ("cmeq_4s", "cmeq.4s v0, v0, v1\nret"),
        ("cmgt_4s_0", "cmgt.4s v0, v0, #0\nret"),
        ("cmge_16b", "cmge.16b v0, v0, v1\nret"),
        ("cmhi_4s", "cmhi.4s v0, v0, v1\nret"),
        ("cmhs_2d", "cmhs.2d v0, v0, v1\nret"),
        ("cmtst_4s", "cmtst.4s v0, v0, v1\nret"),
        ("cmlt_16b_0", "cmlt.16b v0, v0, #0\nret"),
        ("cmle_4s_0", "cmle.4s v0, v0, #0\nret"),
        ("rev16_16b", "rev16.16b v0, v0\nret"),
        ("rev32_16b", "rev32.16b v0, v0\nret"),
        ("rev64_4s", "rev64.4s v0, v0\nret"),
        ("ext_16b", "ext.16b v0, v0, v1, #5\nret"),
        ("ext_8b", "ext.8b v0, v0, v1, #3\nret"),
        ("zip1_16b", "zip1.16b v0, v0, v1\nret"),
        ("zip2_4s", "zip2.4s v0, v0, v1\nret"),
        ("uzp1_16b", "uzp1.16b v0, v0, v1\nret"),
        ("trn1_4s", "trn1.4s v0, v0, v1\nret"),
        ("dup_4s", "dup v0.4s, v1.s[2]\nret"),
        ("rbit_16b", "rbit.16b v0, v0\nret"),
        ("cnt_16b", "cnt.16b v0, v0\nret"),
        ("clz_4s", "clz.4s v0, v0\nret"),
        ("cls_4s", "cls.4s v0, v0\nret"),
        ("tbl_1reg", "tbl v0.16b, { v1.16b }, v0.16b\nret"),
        ("eor3_16b", "eor3.16b v0, v0, v1, v2\nret"),
        ("bcax_16b", "bcax.16b v0, v0, v1, v2\nret"),
        ("xar_2d", "xar.2d v0, v0, v1, #19\nret"),
        ("rax1_2d", "rax1.2d v0, v0, v1\nret"),
        ("movi_16b", "movi.16b v0, #0xab\nret"),
        ("mvni_4s", "mvni.4s v0, #0x12, lsl #16\nret"),
        ("orr_imm_2s", "orr.2s v0, #0x55, lsl #8\nret"),
        ("bic_imm_4h", "bic.4h v0, #0xaa\nret"),
    ]
    fp_templates: list[tuple[str, str]] = [
        ("fadd_2d", "fadd.2d v0, v0, v1\nret"),
        ("fsub_2d", "fsub.2d v0, v0, v1\nret"),
        ("fmul_2d", "fmul.2d v0, v0, v1\nret"),
        ("fminnm_2d", "fminnm.2d v0, v0, v1\nret"),
        ("fmaxnm_2d", "fmaxnm.2d v0, v0, v1\nret"),
        ("fmin_2d", "fmin.2d v0, v0, v1\nret"),
        ("fmax_2d", "fmax.2d v0, v0, v1\nret"),
        ("fadd_d", "fadd d0, d0, d1\nret"),
        ("fneg_2d", "fneg.2d v0, v0\nret"),
        ("fabs_2d", "fabs.2d v0, v0\nret"),
    ]

    assembled = batch_assemble_arm64(int_templates + fp_templates)
    checks = 0
    checked_ops = 0
    unsupported: list[str] = []
    mismatches: list[dict[str, Any]] = []

    def _run_group(group: list[tuple[str, str]], is_fp: bool) -> None:
        nonlocal checks, checked_ops
        for name, _ in group:
            raw = assembled.get(name)
            if not raw:
                unsupported.append(f"{name} (asm_failed)")
                continue
            vs = [z3.BitVec(f"v{k}", 128) for k in range(4)]
            try:
                expr = _eval_neon_symbolic(raw, vs, uninit_tag="nf")
            except Exception as exc:
                unsupported.append(f"{name} ({exc})")
                continue
            checked_ops += 1
            for vi in range(inputs_per_prog):
                if is_fp:
                    v_in = [
                        (rng.choice(EDGE_F64_BITS) << 64) | rng.choice(EDGE_F64_BITS)
                        for _ in range(4)
                    ]
                else:
                    v_in = [
                        rng.choice(EDGE_VALS_128) if vi < 6 else rng.getrandbits(128)
                        for _ in range(4)
                    ]
                hw = oracle.execute(raw, v=v_in, has_ret=True)
                checks += 1
                if hw.crashed or not hw.ok:
                    mismatches.append({"name": name, "crashed": True, "sig": hw.sig})
                    break
                subs = [(vs[k], z3.BitVecVal(v_in[k], 128)) for k in range(4)]
                # Use Z3 Solver for FP expressions (z3.simplify doesn't always fold fpToIEEEBV)
                sub_e = z3.substitute(expr, subs)
                sv = z3.simplify(sub_e)
                if z3.is_bv_value(sv):
                    z3_v = int(sv.as_long()) & ((1 << 128) - 1)
                else:
                    s_fp = z3.Solver()
                    out_bv = z3.BitVec("out", 128)
                    s_fp.add(out_bv == sub_e)
                    if s_fp.check() != z3.sat:
                        mismatches.append({"name": name, "error": "z3_eval_unsat"})
                        break
                    z3_v = int(s_fp.model()[out_bv].as_long()) & ((1 << 128) - 1)
                if z3_v != hw.v[0]:
                    # For FP, tolerate NaN-vs-NaN canonicalization when both lanes are NaN
                    if is_fp:
                        lo_z, hi_z = z3_v & 0xFFFFFFFFFFFFFFFF, z3_v >> 64
                        lo_m, hi_m = hw.v[0] & 0xFFFFFFFFFFFFFFFF, hw.v[0] >> 64
                        def _is_nan64(b: int) -> bool:
                            return ((b >> 52) & 0x7FF) == 0x7FF and (b & ((1 << 52) - 1)) != 0
                        ok_lo = (lo_z == lo_m) or (_is_nan64(lo_z) and _is_nan64(lo_m))
                        ok_hi = (hi_z == hi_m) or (_is_nan64(hi_z) and _is_nan64(hi_m))
                        if ok_lo and ok_hi:
                            continue
                    mismatches.append({
                        "name": name,
                        "v_in": [hex(x) for x in v_in],
                        "z3_v0": hex(z3_v),
                        "m1_v0": hex(hw.v[0]),
                    })
                    break

    _run_group(int_templates, is_fp=False)
    _run_group(fp_templates, is_fp=True)

    return {
        "suite": "neon_128_and_fp_lifter",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checked_ops": checked_ops,
        "unsupported": unsupported,
        "total_checks": checks,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:25],
    }


# =====================================================================
# Suite 4: `verifier/mem_lifter.py` (Bounded Memory, Spills, Loops, AES/PMULL/SHA3)
# =====================================================================

def fuzz_mem64_lifter(oracle: M1DiffOracle, *, inputs_per_prog: int = 8, seed: int = 45) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    asm_kernels: list[tuple[str, str]] = [
        ("ldrb_strb_unaligned", "ldrb w8, [x0, #3]\nldrb w9, [x0, #63]\neor w8, w8, w9\nstrb w8, [x1, #17]\nmov x0, x8\nret"),
        ("ldrsb_ldrsh_ldrsw", "ldrsb x8, [x0, #5]\nldrsh x9, [x0, #11]\nldrsw x10, [x0, #23]\nadd x8, x8, x9\neor x0, x8, x10\nstr x0, [x1, #8]\nret"),
        ("ldrh_strh_boundary", "ldrh w8, [x0, #62]\nstrh w8, [x1, #62]\nmov w0, w8\nret"),
        ("ldr_str_64_unaligned", "ldr x8, [x0, #7]\nldr x9, [x1, #15]\nadd x10, x8, x9\nstr x10, [x1, #56]\nmov x0, x10\nret"),
        ("ldp_stp_64", "ldp x8, x9, [x0, #16]\neor x10, x8, x9\nadd x11, x8, x9\nstp x10, x11, [x1, #32]\nmov x0, x10\nret"),
        ("ldp_stp_q128", "ldp q0, q1, [x0]\nldp q2, q3, [x0, #32]\neor.16b v0, v0, v2\nadd.4s v1, v1, v3\nstp q0, q1, [x1, #16]\numov.d x0, v0[0]\nret"),
        ("stack_frame_spill", "sub sp, sp, #32\nldr x8, [x0, #8]\nstr x8, [sp, #8]\nldr x9, [sp, #8]\neor x9, x9, #0xff\nstr x9, [x1, #24]\nadd sp, sp, #32\nmov x0, x9\nret"),
        ("bounded_loop_xor16", "mov w8, #0\nmov w9, #0\nL_xor1:\nldrb w10, [x0, x8]\nldrb w11, [x1, x8]\neor w10, w10, w11\nstrb w10, [x1, x8]\norr w9, w9, w10\nadd x8, x8, #1\ncmp x8, #16\nb.ne L_xor1\nmov w0, w9\nret"),
        ("bounded_loop_postinc", "mov x8, #0\nmov x9, #4\nL_pi1:\nldr x10, [x0], #8\neor x8, x8, x10\nstr x8, [x1], #8\nsubs x9, x9, #1\nb.ne L_pi1\nmov x0, x8\nret"),
        ("cond_branch_on_x2", "ldr x8, [x0]\nldr x9, [x0, #8]\ncbz x2, L_cb0\nadd x10, x8, x9\nb L_cb1\nL_cb0:\nsub x10, x8, x9\nL_cb1:\nstr x10, [x1]\nmov x0, x10\nret"),
        ("aes_round_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\naese.16b v0, v1\naesmc.16b v0, v0\nstr q0, [x1]\numov.d x0, v0[0]\nret"),
        ("aes_inv_round_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\naesd.16b v0, v1\naesimc.16b v0, v0\nstr q0, [x1]\numov.d x0, v0[1]\nret"),
        ("pmull_mem", "ldr d0, [x0]\nldr d1, [x0, #8]\npmull.1q v0, v0, v1\nstr q0, [x1]\numov.d x0, v0[0]\nret"),
        ("sha3_xar_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\nxar.2d v0, v0, v1, #19\nstr q0, [x1]\numov.d x0, v0[0]\nret"),
        ("neon_8b_zeroext_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\neor.8b v0, v0, v1\nstr q0, [x1]\numov.d x0, v0[1]\nret"),
        ("neon_bsl_8b_zeroext_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\nldr q2, [x0, #32]\nbsl.8b v0, v1, v2\nstr q0, [x1]\numov.d x0, v0[1]\nret"),
        ("overlap_out_rw", "ldr x8, [x1, #4]\nstr x8, [x1, #6]\nldr x9, [x1, #4]\nmov x0, x9\nret"),
    ]

    assembled = batch_assemble_arm64(asm_kernels)
    checked = 0
    checks = 0
    unsupported: list[str] = []
    mismatches: list[dict[str, Any]] = []

    for name, _ in asm_kernels:
        raw = assembled.get(name)
        if not raw:
            unsupported.append(f"{name} (asm_failed)")
            continue
        checked += 1
        for vi in range(inputs_per_prog):
            in_b = bytes(rng.getrandbits(8) for _ in range(BUF_SIZE))
            out_b = bytes(rng.getrandbits(8) for _ in range(BUF_SIZE))
            x2_v = 0 if vi == 0 else (1 if vi == 1 else rng.choice(EDGE_VALS_64))
            x3_v = rng.choice(EDGE_VALS_64)

            # Place in_buf at offset 0..63 and out_buf at offset 128..191 in oracle scratch buffer
            mem_buf = in_b + bytes(64) + out_b
            hw = oracle.execute(
                raw,
                x=[0, 0, x2_v, x3_v],
                mem=mem_buf,
                ptr_regs={0: 0, 1: 128},
                has_ret=True,
            )
            checks += 1
            if hw.crashed or not hw.ok:
                mismatches.append({"kernel": name, "crashed": True, "sig": hw.sig})
                break

            try:
                res_p = _eval_mem64_paths(
                    raw,
                    [_bv(b, 8) for b in in_b],
                    [_bv(b, 8) for b in out_b],
                    _bv(x2_v, 64),
                    _bv(x3_v, 64),
                    uninit_tag="mf",
                    max_steps=512,
                    max_paths=32,
                    in_rw=False,
                )
                if res_p["truncated"] or not res_p["paths"]:
                    raise RuntimeError("truncated_or_no_path")
                chosen = None
                for p in res_p["paths"]:
                    s_chk = z3.Solver()
                    for c in p.path_conds:
                        s_chk.add(c)
                    if s_chk.check() == z3.sat:
                        chosen = p
                        break
                if chosen is None:
                    raise RuntimeError("no_feasible_path")
                z3_ret = _eval_bv_z3(chosen.x[0]) & 0xFFFFFFFFFFFFFFFF
                z3_out = bytes(_eval_bv_z3(e) & 0xFF for e in _extract_out_bytes(chosen))
            except Exception as exc:
                unsupported.append(f"{name} ({exc})")
                break

            hw_out = hw.mem[128 : 128 + BUF_SIZE]
            if z3_ret != hw.x[0] or z3_out != hw_out:
                mismatches.append({
                    "kernel": name,
                    "vec_idx": vi,
                    "z3_ret": hex(z3_ret),
                    "m1_ret": hex(hw.x[0]),
                    "out_match": z3_out == hw_out,
                })
                break

    return {
        "suite": "mem64_lifter_full",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checked_kernels": checked,
        "unsupported": unsupported,
        "total_checks": checks,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


# =====================================================================
# Suite 5: 3-Way Cross-Lifter Consistency (`M1 == region_lifter == arm64/neon_lifter`)
# =====================================================================

def fuzz_cross_lifter_3way(oracle: M1DiffOracle, *, seed: int = 46) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    scalar_overlap = [
        ("x3_adds_csel", "adds x0, x0, x1\ncsel x0, x0, x2, cs"),
        ("x3_subs_cneg", "subs x8, x0, x1\ncneg x0, x2, lt"),
        ("x3_bics_csetm", "bics x8, x0, x1, ror #7\ncsetm x0, eq"),
        ("x3_and_imm_eor", "and x8, x0, #0xff00ff00ff00ff00\neor x0, x8, x1, lsr #3"),
        ("x3_w_zeroext", "adds w8, w0, w1\ncsinv w0, w8, w2, ne"),
        ("x3_cmn_csinc", "cmn x0, x1\ncsinc x0, x2, x3, vs"),
    ]
    neon_overlap = [
        ("n3_eor3_xar", "eor3.16b v0, v0, v1, v2\nxar.2d v0, v0, v3, #19"),
        ("n3_bcax_rax1", "bcax.16b v0, v0, v1, v2\nrax1.2d v0, v0, v3"),
        ("n3_eor8b_add8b", "eor.8b v0, v0, v1\nadd.8b v0, v0, v2"),
        ("n3_sli_sri", "sli.4s v0, v1, #11\nsri.4s v0, v2, #13"),
    ]

    asm_s = batch_assemble_arm64(scalar_overlap)
    asm_n = batch_assemble_arm64(neon_overlap)

    checks = 0
    mismatches: list[dict[str, Any]] = []

    for name, _ in scalar_overlap:
        raw = asm_s.get(name)
        if not raw:
            continue
        raw_ret = raw + struct.pack("<I", ARM64_RET)
        ops = decode_arm64_sequence(raw_ret)
        dis = disassemble_with_addrs(raw)
        if ops is None:
            continue
        for vi in range(16):
            nzcv_in = vi & 0xF
            x_in = [rng.choice(EDGE_VALS_64) if vi < 8 else rng.getrandbits(64) for _ in range(6)]
            hw = oracle.execute(raw, x=x_in, nzcv_in=nzcv_in, has_ret=False)
            checks += 1

            # Lifter A: arm64_lifter
            a_x0_e, a_f = _eval_z3_sequence(ops, [_bv(v, 64) for v in x_in], uninit_tag="a3", ret_regs=(0,), init_nzcv=_nzcv_tuple(nzcv_in), return_flags=True)
            a_x0 = _eval_bv_z3(a_x0_e) & 0xFFFFFFFFFFFFFFFF
            a_nzcv = _flags_to_int(*a_f)

            # Lifter B: region_lifter
            r_st = _exec_region(raw, _build_region_concrete_state(x_in, [0] * 8, nzcv_in, 0, b""), dis=dis)
            r_x0 = _eval_bv_z3(r_st.x[0]) & 0xFFFFFFFFFFFFFFFF
            r_nzcv = _flags_to_int(r_st.flag_n, r_st.flag_z, r_st.flag_c, r_st.flag_v)

            if not (hw.x[0] == a_x0 == r_x0 and hw.nzcv == a_nzcv == r_nzcv):
                mismatches.append({
                    "name": name,
                    "m1": {"x0": hex(hw.x[0]), "nzcv": f"{hw.nzcv:04b}"},
                    "arm64_lifter": {"x0": hex(a_x0), "nzcv": f"{a_nzcv:04b}"},
                    "region_lifter": {"x0": hex(r_x0), "nzcv": f"{r_nzcv:04b}"},
                })
                break

    for name, _ in neon_overlap:
        raw = asm_n.get(name)
        if not raw:
            continue
        raw_ret = raw + struct.pack("<I", ARM64_RET)
        dis = disassemble_with_addrs(raw)
        vs_sym = [z3.BitVec(f"v{k}", 128) for k in range(4)]
        n_expr = _eval_neon_symbolic(raw_ret, vs_sym, uninit_tag="n3")
        for vi in range(12):
            v_in = [rng.choice(EDGE_VALS_128) if vi < 6 else rng.getrandbits(128) for _ in range(4)]
            hw = oracle.execute(raw, v=v_in, has_ret=False)
            checks += 1
            n_v0 = _eval_bv_z3(z3.substitute(n_expr, [(vs_sym[k], _bv(v_in[k], 128)) for k in range(4)])) & ((1 << 128) - 1)
            r_st = _exec_region(raw, _build_region_concrete_state([0] * 16, v_in, 0, 0, b""), dis=dis)
            r_v0 = _eval_bv_z3(r_st.v[0]) & ((1 << 128) - 1)
            if not (hw.v[0] == n_v0 == r_v0):
                mismatches.append({
                    "name": name,
                    "m1": hex(hw.v[0]),
                    "neon_lifter": hex(n_v0),
                    "region_lifter": hex(r_v0),
                })
                break

    return {
        "suite": "cross_lifter_3way",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_checks": checks,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def run_all_suites(
    *,
    scale: int = 8,
    inputs_per_prog: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with M1DiffOracle() as oracle:
        s1 = fuzz_scalar_nzcv(oracle, scale=scale, inputs_per_prog=inputs_per_prog, seed=seed)
        s2 = fuzz_region_lifter(oracle, inputs_per_prog=inputs_per_prog, seed=seed + 1)
        s3 = fuzz_neon_lifter(oracle, inputs_per_prog=inputs_per_prog, seed=seed + 2)
        s4 = fuzz_mem64_lifter(oracle, inputs_per_prog=max(4, inputs_per_prog // 2), seed=seed + 3)
        s5 = fuzz_cross_lifter_3way(oracle, seed=seed + 4)

    total_checks = (
        s1["total_checks"]
        + s2["total_checks"]
        + s3["total_checks"]
        + s4["total_checks"]
        + s5["total_checks"]
    )
    total_bugs = (
        s1["crash_count"] + s1["mismatch_count"]
        + s2["mismatch_count"]
        + s3["mismatch_count"]
        + s4["mismatch_count"]
        + s5["mismatch_count"]
    )
    return {
        "schema": "finiteloop-diff-oracle-v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_checks": total_checks,
        "total_bugs": total_bugs,
        "ok": total_bugs == 0,
        "suites": {
            "scalar_nzcv": s1,
            "region_full": s2,
            "neon_128_fp": s3,
            "mem64_full": s4,
            "cross_3way": s5,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="All-4-Lifters ARMv8-A + M1 `mrs nzcv` Differential Oracle Fuzzer.")
    ap.add_argument("--scale", type=int, default=8, help="Scalar fuzz scale multiplier (8 ~= 35k+ checks, 25 ~= 100k+ checks).")
    ap.add_argument("--inputs-per-prog", type=int, default=16, help="Input vectors per program (16 covers all 16 NZCV states).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    report = run_all_suites(scale=args.scale, inputs_per_prog=args.inputs_per_prog, seed=args.seed)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
