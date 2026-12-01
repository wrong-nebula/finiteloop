#!/usr/bin/env python3
"""Hardware-Oracle Differential Lifter Soundness Fuzzer (`eval/fuzz_lifter_soundness.py`).

Tests FiniteLoop's Z3 ARM64 lifters (`verifier/arm64_lifter.py`, `verifier/neon_lifter.py`,
`verifier/mem_lifter.py`) directly against native Apple Silicon M1 (`MAP_JIT`) across
100,000+ instruction/input executions covering:
  1. Every decoded scalar opcode family (including all 16 conditions, NZCV flag propagation,
     bitfield/extr boundaries, WZR/XZR vs SP register-31 semantics, 32-bit zero-extension,
     div-by-zero & INT_MIN/-1, shift-amount masking, and unallocated bit encodings).
  2. Random raw 32-bit word fuzzing inside Data Processing Immediate/Register op0 space to
     catch any unallocated instruction that the decoder falsely accepts (SIGILL/misdecode).
  3. 128-bit NEON AdvSIMD instruction fuzzing (`verifier/neon_lifter.py` vs `neon_jit_verifier`).
  4. Bounded-memory + branch/loop fuzzing (`verifier/mem_lifter.py` vs `extended_jit_verifier`).

Every discrepancy is reported with exact ARM64 hex words, disassembly, input vector,
M1 silicon result (or signal), and Z3 predicted result.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import z3  # type: ignore

from verifier.arm64_lifter import (
    _eval_z3_sequence,
    decode_arm64_insn,
    decode_arm64_sequence,
    prove_arm64_equiv_z3,
)
from verifier.client import ARM64_RET, ARM64VerifierPool, is_pure_register_leaf_arm64

# Boundary + adversarial 64-bit values to expose sign/overflow/shift/width bugs
EDGE_VALS_64 = [
    0,
    1,
    2,
    7,
    15,
    16,
    31,
    32,
    33,
    63,
    64,
    65,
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

# Pre-assemble flag-capture epilogue (uses only CSEL/CSINC/ORR/LSL which are themselves tested!)
# Packs (N<<3 | Z<<2 | C<<1 | V) into x12 and returns (x0 ^ (x12 << 56) ^ x12) OR returns x12 directly.
# Specifically:
#   cset x8, mi   (N): csinc x8, xzr, xzr, pl (cond=5 -> inv=4) -> 0x9a9f57e8
#   cset x9, eq   (Z): csinc x9, xzr, xzr, ne (cond=1 -> inv=0) -> 0x9a9f17e9
#   cset x10, cs  (C): csinc x10, xzr, xzr, cc (cond=3 -> inv=2) -> 0x9a9f37ea
#   cset x11, vs  (V): csinc x11, xzr, xzr, vc (cond=7 -> inv=6) -> 0x9a9f77eb
#   orr x8, x9, x8, lsl #1  -> 0xaa080528  (N<<1 | Z)
#   orr x8, x10, x8, lsl #1 -> 0xaa080548  (N<<2 | Z<<1 | C)
#   orr x0, x11, x8, lsl #1 -> 0xaa080560  (N<<3 | Z<<2 | C<<1 | V)
FLAG_EXTRACT_WORDS = [
    0x9A9F57E8,  # cset x8, mi  (N)
    0x9A9F17E9,  # cset x9, eq  (Z)
    0x9A9F37EA,  # cset x10, cs (C)
    0x9A9F77EB,  # cset x11, vs (V)
    0xAA080528,  # orr x8, x9, x8, lsl #1
    0xAA080548,  # orr x8, x10, x8, lsl #1
    0xAA080560,  # orr x0, x11, x8, lsl #1
]

# Pre-load deterministic NZCV from inputs (x4, x5): `subs xzr, x4, x5` -> 0xeb05009f
PRELOAD_FLAGS_WORD = 0xEB05009F


def words_to_bytes(words: list[int]) -> bytes:
    return b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in words)


def make_test_vectors(rng: random.Random, count: int) -> list[list[int]]:
    vecs: list[list[int]] = []
    # First 8 vectors: structured boundary pairs
    fixed = [
        [0, 0, 0, 0, 0, 0],
        [1, 0, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 1, 1],
        [0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 1, 0x8000000000000000, 1],
        [0x80000000, 0xFFFFFFFF, 0x7FFFFFFF, 0xFFFFFFFF80000000, 0, 1],
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0, 0, 0xFFFFFFFFFFFFFFFF, 0],
        [0x0123456789ABCDEF, 0xFEDCBA9876543210, 31, 63, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000],
        [0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 32, 64, 5, 10],
        [0xFFFFFFFF00000000, 0x00000000FFFFFFFF, 0, 1, 10, 5],
    ]
    for v in fixed[:count]:
        vecs.append(v)
    while len(vecs) < count:
        if rng.random() < 0.5:
            vecs.append([rng.choice(EDGE_VALS_64) for _ in range(6)])
        else:
            vecs.append([rng.getrandbits(64) for _ in range(6)])
    return vecs


def eval_z3_concrete(ops: list[Any], inputs: list[list[int]]) -> list[int] | None:
    """Evaluate decoded ops via `_eval_z3_sequence` on concrete inputs; returns None if unsupported/symbolic-free-var."""
    xs_sym = [z3.BitVec(f"x{i}", 64) for i in range(6)]
    expr = _eval_z3_sequence(ops, xs_sym, uninit_tag="fz", ret_regs=(0,))
    if expr is None:
        return None
    # Check if expr depends on any uninitialized symbol (fz_x6.., fz_N..); if so, flag it!
    free_vars = {str(v) for v in z3.z3util.get_vars(expr)}
    allowed = {f"x{i}" for i in range(6)}
    if not free_vars.issubset(allowed):
        return None
    out: list[int] = []
    for vec in inputs:
        subs = [(xs_sym[i], z3.BitVecVal(vec[i] & 0xFFFFFFFFFFFFFFFF, 64)) for i in range(6)]
        val = z3.simplify(z3.substitute(expr, subs))
        if not z3.is_bv_value(val):
            return None
        out.append(int(val.as_long()) & 0xFFFFFFFFFFFFFFFF)
    return out


def gen_scalar_family_words(rng: random.Random) -> list[tuple[str, list[int]]]:
    """Generate targeted single-instruction (and flag-probed) ARM64 sequences across ALL scalar families."""
    cases: list[tuple[str, list[int]]] = []

    def r_in() -> int:
        return rng.choice([0, 1, 2, 3, 4, 5, 31])

    def r_in_no31() -> int:
        return rng.choice([0, 1, 2, 3, 4, 5])

    # 1. addsub_imm (INCLUDING op1=2 vs op1=3 MTE, rn=31 SP, rd=31 SP/XZR!)
    for _ in range(260):
        sf = rng.randint(0, 1)
        sub = rng.randint(0, 1)
        setflags = rng.randint(0, 1)
        op1 = rng.choice([2, 2, 2, 2, 3])  # test op1=3 intentionally!
        sh = rng.randint(0, 1)
        imm12 = rng.choice([0, 1, 15, 16, 255, 0xFFF, rng.randint(0, 0xFFF)])
        rn = r_in()
        rd = rng.choice([0, 0, 0, 31])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x4 << 26) | (op1 << 23) | (sh << 22) | (imm12 << 10) | (rn << 5) | rd
        cases.append(("addsub_imm", [w, ARM64_RET]))
        if setflags:
            cases.append(("addsub_imm_flags", [w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 2. addsub_reg
    for _ in range(240):
        sf = rng.randint(0, 1)
        sub = rng.randint(0, 1)
        setflags = rng.randint(0, 1)
        shift_t = rng.randint(0, 3)  # includes unallocated shift_t=3
        rm = r_in()
        imm6 = rng.choice([0, 1, 7, 31, 32, 63, rng.randint(0, 63)])
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x0B << 24) | (shift_t << 22) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
        cases.append(("addsub_reg", [w, ARM64_RET]))
        if setflags:
            cases.append(("addsub_reg_flags", [w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 3. addsub_ext (INCLUDING rn=31 SP, rd=31 SP/XZR, all options 0..7, imm3 0..7)
    for _ in range(260):
        sf = rng.randint(0, 1)
        sub = rng.randint(0, 1)
        setflags = rng.randint(0, 1)
        rm = r_in()
        option = rng.randint(0, 7)
        imm3 = rng.randint(0, 7)  # includes >4 unallocated
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x0B << 24) | (1 << 21) | (rm << 16) | (option << 13) | (imm3 << 10) | (rn << 5) | rd
        cases.append(("addsub_ext", [w, ARM64_RET]))
        if setflags:
            cases.append(("addsub_ext_flags", [w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 4. adc_sbc (preceded by subs xzr, x4, x5 so C flag is deterministic!)
    for _ in range(200):
        sf = rng.randint(0, 1)
        sub = rng.randint(0, 1)
        setflags = rng.randint(0, 1)
        rm = r_in()
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (sub << 30) | (setflags << 29) | (0x1A << 24) | (rm << 16) | (rn << 5) | rd
        cases.append(("adc_sbc", [PRELOAD_FLAGS_WORD, w, ARM64_RET]))
        if setflags:
            cases.append(("adc_sbc_flags", [PRELOAD_FLAGS_WORD, w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 5. logic_imm (INCLUDING rd=31 SP when opc!=3, N/immr/imms boundaries)
    for _ in range(260):
        sf = rng.randint(0, 1)
        opc = rng.randint(0, 3)
        N = rng.randint(0, 1)
        immr = rng.randint(0, 63)
        imms = rng.randint(0, 63)
        rn = r_in()
        rd = rng.choice([0, 0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x24 << 23) | (N << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
        cases.append(("logic_imm", [w, ARM64_RET]))
        if opc == 3:
            cases.append(("logic_imm_flags", [w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 6. logic_reg
    for _ in range(240):
        sf = rng.randint(0, 1)
        opc = rng.randint(0, 3)
        shift_t = rng.randint(0, 3)
        invert = rng.randint(0, 1)
        rm = r_in()
        imm6 = rng.choice([0, 1, 15, 31, 32, 63, rng.randint(0, 63)])
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x0A << 24) | (shift_t << 22) | (invert << 21) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
        cases.append(("logic_reg", [w, ARM64_RET]))
        if opc == 3:
            cases.append(("logic_reg_flags", [w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 7. mov_wide (MOVN/MOVZ/MOVK; pre-seed x0 from x1 for MOVK)
    for _ in range(180):
        sf = rng.randint(0, 1)
        opc = rng.choice([0, 1, 2, 3])
        hw = rng.randint(0, 3)
        imm16 = rng.choice([0, 1, 0xFFFF, 0x8000, rng.randint(0, 0xFFFF)])
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x25 << 23) | (hw << 21) | (imm16 << 5) | rd
        cases.append(("mov_wide", [w, ARM64_RET]))

    # 8. bitfield (SBFM/BFM/UBFM — exhaustive edge combos of sf, N, immr, imms!)
    for _ in range(450):
        sf = rng.randint(0, 1)
        opc = rng.choice([0, 1, 2, 3])
        N = rng.choice([sf, sf, sf, 1 - sf])
        immr = rng.choice([0, 1, 7, 15, 31, 32, 33, 63, rng.randint(0, 63)])
        imms = rng.choice([0, 1, 7, 15, 31, 32, 33, 63, rng.randint(0, 63)])
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (opc << 29) | (0x26 << 23) | (N << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
        # Note: for BFM (opc==1), rd is read+modified, so x0 is already defined from input!
        cases.append(("bitfield", [w, ARM64_RET]))

    # 9. extr
    for _ in range(250):
        sf = rng.randint(0, 1)
        N = rng.choice([sf, sf, 1 - sf])
        rm = r_in()
        imms = rng.choice([0, 1, 15, 31, 32, 63, rng.randint(0, 63)])
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (0x27 << 23) | (N << 22) | (rm << 16) | (imms << 10) | (rn << 5) | rd
        cases.append(("extr", [w, ARM64_RET]))

    # 10. ccmp (CCMP/CCMN reg & imm, all 16 conds & nzcv)
    for _ in range(260):
        sf = rng.randint(0, 1)
        sub = rng.randint(0, 1)
        is_imm = rng.randint(0, 1)
        rm = rng.randint(0, 31) if is_imm else r_in()
        cond = rng.randint(0, 15)
        rn = r_in()
        nzcv = rng.randint(0, 15)
        w = (sf << 31) | (sub << 30) | (1 << 29) | (0x1A << 24) | (0x2 << 21) | (rm << 16) | (cond << 12) | (is_imm << 11) | (rn << 5) | nzcv
        cases.append(("ccmp", [PRELOAD_FLAGS_WORD, w] + FLAG_EXTRACT_WORDS + [ARM64_RET]))

    # 11. csel (CSEL/CSINC/CSINV/CSNEG across all 16 conds)
    for _ in range(260):
        sf = rng.randint(0, 1)
        inv = rng.randint(0, 1)
        inc = rng.randint(0, 1)
        rm = r_in()
        cond = rng.randint(0, 15)
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (inv << 30) | (0x1A << 24) | (0x4 << 21) | (rm << 16) | (cond << 12) | (inc << 10) | (rn << 5) | rd
        cases.append(("csel", [PRELOAD_FLAGS_WORD, w, ARM64_RET]))

    # 12. dp2 (UDIV/SDIV/LSLV/LSRV/ASRV/RORV)
    for _ in range(260):
        sf = rng.randint(0, 1)
        opc = rng.choice([2, 3, 8, 9, 10, 11])
        rm = r_in()
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (0x1A << 24) | (0x6 << 21) | (rm << 16) | (opc << 10) | (rn << 5) | rd
        cases.append(("dp2", [w, ARM64_RET]))

    # 13. dp1 (RBIT/REV16/REV32/REV64/CLZ/CLS)
    for _ in range(220):
        sf = rng.randint(0, 1)
        opc = rng.choice([0, 1, 2, 3, 4, 5])
        rn = r_in()
        rd = rng.choice([0, 0, 31])
        w = (sf << 31) | (1 << 30) | (0x1A << 24) | (0x6 << 21) | (opc << 10) | (rn << 5) | rd
        cases.append(("dp1", [w, ARM64_RET]))

    # 14. madd / maddl / mulh
    for _ in range(260):
        kind = rng.choice(["madd", "maddl", "mulh"])
        rn, rm, ra = r_in(), r_in(), r_in()
        rd = rng.choice([0, 0, 31])
        if kind == "madd":
            sf = rng.randint(0, 1)
            sub = rng.randint(0, 1)
            w = (sf << 31) | (0x1B << 24) | (rm << 16) | (sub << 15) | (ra << 10) | (rn << 5) | rd
        elif kind == "maddl":
            op31 = rng.choice([1, 5])
            sub = rng.randint(0, 1)
            w = (1 << 31) | (0x1B << 24) | (op31 << 21) | (rm << 16) | (sub << 15) | (ra << 10) | (rn << 5) | rd
        else:
            op31 = rng.choice([2, 6])
            w = (1 << 31) | (0x1B << 24) | (op31 << 21) | (rm << 16) | (31 << 10) | (rn << 5) | rd
        cases.append((kind, [w, ARM64_RET]))

    # 15. Multi-instruction random chains (3-5 instructions, exercises register/flag interactions)
    valid_singles = [seq[0] for fam, seq in cases if len(seq) == 2 and decode_arm64_insn(seq[0]) is not None]
    for _ in range(500):
        chain = [PRELOAD_FLAGS_WORD] + [rng.choice(valid_singles) for _ in range(rng.randint(2, 4))] + [ARM64_RET]
        cases.append(("chain", chain))

    # 16. Pure random 32-bit words inside DP-Imm / DP-Reg space (catch decoder false-accepts / SIGILL!)
    # Constrain rn/rm/ra/rd to {0..5, 31} half the time so we don't hit uninit x6..x30!
    raw_found = 0
    for _ in range(40000):
        op0 = rng.choice([0x8, 0x9, 0x5, 0xD])
        w = (rng.getrandbits(32) & ~(0xF << 25)) | (op0 << 25)
        # Keep register fields in x0..x5 or 31 so concrete eval is defined
        if rng.random() < 0.7:
            rd = rng.choice([0, 1, 2, 3, 4, 5, 31])
            rn = rng.choice([0, 1, 2, 3, 4, 5, 31])
            w = (w & ~0x3FF) | (rn << 5) | rd
        op = decode_arm64_insn(w)
        if op is not None and op.kind not in ("nop", "ret"):
            cases.append((f"rand_{op.kind}", [PRELOAD_FLAGS_WORD, w, ARM64_RET]))
            raw_found += 1
            if raw_found >= 1200:
                break

    return cases


def fuzz_scalar(n_inputs_per_prog: int = 20, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cases = gen_scalar_family_words(rng)
    pool = ARM64VerifierPool(num_workers=4)

    decoded_progs = 0
    skipped_uninit = 0
    total_checks = 0
    crashes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    by_family = Counter()
    bugs_by_family = Counter()

    try:
        for fam, words in cases:
            raw = words_to_bytes(words)
            ops = decode_arm64_sequence(raw)
            if ops is None:
                continue
            vecs = make_test_vectors(rng, n_inputs_per_prog)
            z3_outs = eval_z3_concrete(ops, vecs)
            if z3_outs is None:
                skipped_uninit += 1
                continue
            decoded_progs += 1
            by_family[fam] += len(vecs)
            total_checks += len(vecs)

            res = pool.verify_one(
                raw.hex(),
                vecs,
                expected=z3_outs,
                bench_iters=0,
                return_outputs=True,
                require_pure_leaf=False,
            )
            if res.crashed:
                bugs_by_family[f"{fam}:CRASH(sig={res.signal})"] += 1
                if len(crashes) < 60:
                    crashes.append({
                        "family": fam,
                        "words": [f"{w:08x}" for w in words],
                        "signal": res.signal,
                        "reason": res.reason,
                    })
            elif not res.ok or res.passed != res.total:
                bugs_by_family[f"{fam}:MISMATCH"] += 1
                if len(mismatches) < 60:
                    first_diff = None
                    if res.outputs:
                        for i, (exp_v, act_v) in enumerate(zip(z3_outs, res.outputs)):
                            if exp_v != act_v:
                                first_diff = {
                                    "inputs": [hex(x) for x in vecs[i]],
                                    "z3_expected": hex(exp_v),
                                    "m1_actual": hex(act_v),
                                }
                                break
                    mismatches.append({
                        "family": fam,
                        "words": [f"{w:08x}" for w in words],
                        "passed": res.passed,
                        "total": res.total,
                        "first_diff": first_diff,
                    })
    finally:
        pool.close()

    return {
        "suite": "scalar_arm64_lifter",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "decoded_programs": decoded_progs,
        "skipped_uninit_or_unsupported": skipped_uninit,
        "total_silicon_vs_z3_checks": total_checks,
        "crash_count": sum(v for k, v in bugs_by_family.items() if ":CRASH" in k),
        "mismatch_count": sum(v for k, v in bugs_by_family.items() if ":MISMATCH" in k),
        "bugs_by_family": dict(bugs_by_family.most_common()),
        "checks_by_family": dict(by_family.most_common()),
        "sample_crashes": crashes[:15],
        "sample_mismatches": mismatches[:15],
    }


def fuzz_neon(seed: int = 43) -> dict[str, Any]:
    """Differential fuzz `verifier/neon_lifter.py` against native Apple M1 `neon_jit_verifier`."""
    from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors
    from verifier.neon_lifter import _eval_neon_symbolic

    t0 = time.perf_counter()
    # Curated + systematically assembled NEON opcodes covering every major family in neon_lifter.py
    asm_templates = [
        # Bitwise
        "and.16b v0, v0, v1", "orr.16b v0, v0, v1", "eor.16b v0, v0, v1",
        "bic.16b v0, v0, v1", "orn.16b v0, v0, v1", "not.16b v0, v0",
        "bsl.16b v0, v1, v2", "bit.16b v0, v1, v2", "bif.16b v0, v1, v2",
        "and.8b v0, v0, v1", "eor.8b v0, v0, v1",
        # Arithmetic across 16b/8h/4s/2d + 8b/4h/2s
        "add.16b v0, v0, v1", "add.8h v0, v0, v1", "add.4s v0, v0, v1", "add.2d v0, v0, v1",
        "add.8b v0, v0, v1", "add.4h v0, v0, v1", "add.2s v0, v0, v1",
        "sub.16b v0, v0, v1", "sub.8h v0, v0, v1", "sub.4s v0, v0, v1", "sub.2d v0, v0, v1",
        "mul.16b v0, v0, v1", "mul.8h v0, v0, v1", "mul.4s v0, v0, v1",
        "mla.16b v0, v1, v2", "mla.4s v0, v1, v2", "mls.4s v0, v1, v2",
        "neg.16b v0, v0", "neg.4s v0, v0", "neg.2d v0, v0",
        "abs.16b v0, v0", "abs.4s v0, v0", "abs.2d v0, v0",
        "smin.16b v0, v0, v1", "umin.16b v0, v0, v1", "smax.4s v0, v0, v1", "umax.4s v0, v0, v1",
        "sabd.16b v0, v0, v1", "uabd.4s v0, v0, v1",
        "sqadd.16b v0, v0, v1", "uqadd.16b v0, v0, v1", "sqsub.8h v0, v0, v1", "uqsub.4s v0, v0, v1",
        "sqadd.2d v0, v0, v1", "uqadd.2d v0, v0, v1", "sqsub.2d v0, v0, v1", "uqsub.2d v0, v0, v1",
        "shadd.16b v0, v0, v1", "uhadd.4s v0, v0, v1", "srhadd.8h v0, v0, v1", "urhadd.4s v0, v0, v1",
        "addp.16b v0, v0, v1", "addp.4s v0, v0, v1", "addp.2d v0, v0, v1",
        "sminp.4s v0, v0, v1", "uminp.4s v0, v0, v1", "smaxp.4s v0, v0, v1", "umaxp.4s v0, v0, v1",
        # Shifts
        "shl.16b v0, v0, #3", "shl.8h v0, v0, #7", "shl.4s v0, v0, #19", "shl.2d v0, v0, #45",
        "ushr.16b v0, v0, #3", "ushr.4s v0, v0, #19", "ushr.2d v0, v0, #19",
        "sshr.16b v0, v0, #5", "sshr.4s v0, v0, #31", "sshr.2d v0, v0, #63",
        "sli.4s v0, v1, #11", "sri.4s v0, v1, #11", "sli.2d v0, v1, #17", "sri.2d v0, v1, #17",
        "ushl.16b v0, v0, v1", "ushl.4s v0, v0, v1", "ushl.2d v0, v0, v1",
        "sshl.16b v0, v0, v1", "sshl.4s v0, v0, v1", "sshl.2d v0, v0, v1",
        # Compares
        "cmeq.16b v0, v0, v1", "cmeq.4s v0, v0, #0", "cmeq.2d v0, v0, v1",
        "cmgt.16b v0, v0, v1", "cmgt.4s v0, v0, #0", "cmge.4s v0, v0, v1", "cmge.4s v0, v0, #0",
        "cmhi.16b v0, v0, v1", "cmhs.4s v0, v0, v1", "cmtst.4s v0, v0, v1",
        "cmlt.16b v0, v0, #0", "cmle.4s v0, v0, #0",
        # Permutes & Bit-ops & SHA3
        "rev16.16b v0, v0", "rev32.16b v0, v0", "rev32.8h v0, v0",
        "rev64.16b v0, v0", "rev64.8h v0, v0", "rev64.4s v0, v0",
        "ext.16b v0, v0, v1, #5", "ext.8b v0, v0, v1, #3",
        "zip1.16b v0, v0, v1", "zip2.4s v0, v0, v1",
        "uzp1.16b v0, v0, v1", "uzp2.8h v0, v0, v1",
        "trn1.4s v0, v0, v1", "trn2.2d v0, v0, v1",
        "dup v0.16b, v1.b[3]", "dup v0.4s, v1.s[2]", "dup v0.2d, v1.d[1]",
        "rbit.16b v0, v0", "cnt.16b v0, v0", "clz.16b v0, v0", "clz.4s v0, v0",
        "cls.16b v0, v0", "cls.4s v0, v0",
        "tbl v0.16b, { v1.16b }, v0.16b",
        "eor3.16b v0, v0, v1, v2", "bcax.16b v0, v0, v1, v2", "xar.2d v0, v0, v1, #19",
        "movi.16b v0, #0xab", "movi.4s v0, #0x55, lsl #8", "mvni.4s v0, #0x12, lsl #16",
    ]

    # Assemble all templates in one batch via Apple Clang
    import subprocess, tempfile
    mismatches: list[dict[str, Any]] = []
    unsupported: list[str] = []
    checked_ops = 0
    total_checks = 0
    vecs = default_neon_test_vectors()

    sym_words: dict[int, list[int]] = {}
    with tempfile.TemporaryDirectory(prefix="anc_neon_fuzz_") as td:
        # Assemble individually if batch fails, or find valid ones cleanly
        for i, insn in enumerate(asm_templates):
            s_i = Path(td) / f"n_{i}.s"
            o_i = Path(td) / f"n_{i}.o"
            s_i.write_text(f".text\n.p2align 2\n_nf_{i}:\n  {insn}\n  ret\n")
            rc = subprocess.run(
                ["/usr/bin/clang", "-arch", "arm64", "-march=armv8.2-a+sha3", "-c", str(s_i), "-o", str(o_i)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if rc.returncode != 0:
                unsupported.append(f"{insn} (asm_syntax)")
                continue
            out = subprocess.check_output(["/usr/bin/objdump", "-d", str(o_i)], text=True)
            ws: list[int] = []
            for ln in out.splitlines():
                if ":" in ln and not ln.strip().endswith(":"):
                    parts = ln.split(":", 1)[1].strip().split()
                    if parts and len(parts[0]) == 8:
                        try:
                            ws.append(int(parts[0], 16))
                        except ValueError:
                            pass
            if ws:
                sym_words[i] = ws

    pool = NeonVerifierPool(num_workers=2)
    try:
        for i, insn in enumerate(asm_templates):
            ws = sym_words.get(i, [])
            if not ws:
                unsupported.append(insn)
                continue
            raw = words_to_bytes(ws)
            vs = [z3.BitVec(f"v{k}", 128) for k in range(4)]
            try:
                expr = _eval_neon_symbolic(raw, vs, uninit_tag="nf")
            except Exception as exc:
                unsupported.append(f"{insn} ({exc})")
                continue
            checked_ops += 1
            # Evaluate Z3 on all vectors (each vec is 8 u64s: v0_lo, v0_hi, ..., v3_lo, v3_hi)
            z3_outs: list[list[int]] = []
            for vec in vecs:
                subs = []
                for k in range(4):
                    lo, hi = int(vec[2 * k]), int(vec[2 * k + 1])
                    val128 = ((hi & 0xFFFFFFFFFFFFFFFF) << 64) | (lo & 0xFFFFFFFFFFFFFFFF)
                    subs.append((vs[k], z3.BitVecVal(val128, 128)))
                sv = z3.simplify(z3.substitute(expr, subs))
                v128 = int(sv.as_long())
                z3_outs.append([v128 & 0xFFFFFFFFFFFFFFFF, (v128 >> 64) & 0xFFFFFFFFFFFFFFFF])
            total_checks += len(vecs)
            res = pool.verify_one(raw.hex(), vecs, expected=z3_outs, return_outputs=True)
            if res.crashed or not res.ok or res.passed != res.total:
                diff = None
                if res.outputs:
                    for j, (exp_lh, act_lh) in enumerate(zip(z3_outs, res.outputs)):
                        if exp_lh != act_lh:
                            diff = {"vec_idx": j, "z3": [hex(exp_lh[0]), hex(exp_lh[1])], "m1": [hex(act_lh[0]), hex(act_lh[1])]}
                            break
                mismatches.append({"insn": insn, "words": [f"{w:08x}" for w in ws], "crashed": res.crashed, "passed": res.passed, "total": res.total, "diff": diff})
    finally:
        pool.close()

    return {
        "suite": "neon_128_lifter",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "templates": len(asm_templates),
        "checked_ops": checked_ops,
        "unsupported": unsupported,
        "total_silicon_vs_z3_checks": total_checks,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def fuzz_mem64(seed: int = 44) -> dict[str, Any]:
    """Differential fuzz `verifier/mem_lifter.py` against native Apple M1 `extended_jit_verifier`."""
    import subprocess, tempfile
    from verifier.extended_client import ExtendedVerifierPool, default_mem64_vectors
    from verifier.mem_lifter import BUF_SIZE, _bv, _eval_mem64_paths, _extract_out_bytes

    t0 = time.perf_counter()
    # Diverse bounded-memory, unaligned, signed/unsigned load/store, stack spill, loop, NEON & crypto kernels
    asm_kernels: list[tuple[str, str]] = [
        ("ldrb_strb_unaligned", "ldrb w8, [x0, #3]\nldrb w9, [x0, #63]\neor w8, w8, w9\nstrb w8, [x1, #17]\nmov x0, x8\nret"),
        ("ldrsb_ldrsh_ldrsw", "ldrsb x8, [x0, #5]\nldrsh x9, [x0, #11]\nldrsw x10, [x0, #23]\nadd x8, x8, x9\neor x0, x8, x10\nstr x0, [x1, #8]\nret"),
        ("ldrh_strh_boundary", "ldrh w8, [x0, #62]\nstrh w8, [x1, #62]\nmov w0, w8\nret"),
        ("ldr_str_64_unaligned", "ldr x8, [x0, #7]\nldr x9, [x1, #15]\nadd x10, x8, x9\nstr x10, [x1, #56]\nmov x0, x10\nret"),
        ("ldp_stp_64", "ldp x8, x9, [x0, #16]\neor x10, x8, x9\nadd x11, x8, x9\nstp x10, x11, [x1, #32]\nmov x0, x10\nret"),
        ("ldp_stp_q128", "ldp q0, q1, [x0]\nldp q2, q3, [x0, #32]\neor.16b v0, v0, v2\nadd.4s v1, v1, v3\nstp q0, q1, [x1, #16]\numov.d x0, v0[0]\nret"),
        ("stack_frame_spill", "sub sp, sp, #32\nldr x8, [x0, #8]\nstr x8, [sp, #8]\nldr x9, [sp, #8]\neor x9, x9, #0xff\nstr x9, [x1, #24]\nadd sp, sp, #32\nmov x0, x9\nret"),
        ("bounded_loop_xor16", "mov w8, #0\nmov w9, #0\nL1:\nldrb w10, [x0, x8]\nldrb w11, [x1, x8]\neor w10, w10, w11\nstrb w10, [x1, x8]\norr w9, w9, w10\nadd x8, x8, #1\ncmp x8, #16\nb.ne L1\nmov w0, w9\nret"),
        ("bounded_loop_postinc", "mov x8, #0\nmov x9, #4\nL2:\nldr x10, [x0], #8\neor x8, x8, x10\nstr x8, [x1], #8\nsubs x9, x9, #1\nb.ne L2\nmov x0, x8\nret"),
        ("cond_branch_on_x2", "ldr x8, [x0]\nldr x9, [x0, #8]\ncbz x2, Lzero\nadd x10, x8, x9\nb Ldone\nLzero:\nsub x10, x8, x9\nLdone:\nstr x10, [x1]\nmov x0, x10\nret"),
        ("aes_round_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\naese.16b v0, v1\naesmc.16b v0, v0\nstr q0, [x1]\numov.d x0, v0[0]\nret"),
        ("aes_inv_round_mem", "ldr q0, [x0]\nldr q1, [x0, #16]\naesd.16b v0, v1\naesimc.16b v0, v0\nstr q0, [x1]\numov.d x0, v0[1]\nret"),
        ("pmull_mem", "ldr d0, [x0]\nldr d1, [x0, #8]\npmull.1q v0, v0, v1\nstr q0, [x1]\numov.d x0, v0[0]\nret"),
        ("overlap_out_rw", "ldr x8, [x1, #4]\nstr x8, [x1, #6]\nldr x9, [x1, #4]\nmov x0, x9\nret"),
    ]

    vecs = default_mem64_vectors(n=16, seed=seed)
    pool = ExtendedVerifierPool(num_workers=2)
    mismatches: list[dict[str, Any]] = []
    unsupported: list[str] = []
    checked = 0
    total_checks = 0

    try:
        with tempfile.TemporaryDirectory(prefix="anc_mem_fuzz_") as td:
            for name, body in asm_kernels:
                s_i = Path(td) / f"{name}.s"
                o_i = Path(td) / f"{name}.o"
                s_i.write_text(f".text\n.p2align 2\n_{name}:\n{body}\n")
                rc = subprocess.run(
                    ["/usr/bin/clang", "-arch", "arm64", "-march=armv8.2-a+crypto", "-c", str(s_i), "-o", str(o_i)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if rc.returncode != 0:
                    unsupported.append(f"{name} (asm_syntax)")
                    continue
                out = subprocess.check_output(["/usr/bin/objdump", "-d", str(o_i)], text=True)
                ws: list[int] = []
                for ln in out.splitlines():
                    if ":" in ln and not ln.strip().endswith(":"):
                        parts = ln.split(":", 1)[1].strip().split()
                        if parts and len(parts[0]) == 8:
                            try:
                                ws.append(int(parts[0], 16))
                            except ValueError:
                                pass
                if not ws:
                    unsupported.append(f"{name} (no_words)")
                    continue
                raw = words_to_bytes(ws)
                z3_expected: list[dict[str, Any]] = []
                try:
                    for vec in vecs:
                        in_b = bytes.fromhex(vec["in_hex"])
                        out_b = bytes.fromhex(vec["init_out_hex"])
                        in_sym = [_bv(b, 8) for b in in_b]
                        out_sym = [_bv(b, 8) for b in out_b]
                        res_p = _eval_mem64_paths(
                            raw,
                            in_sym,
                            out_sym,
                            _bv(int(vec["x2"]), 64),
                            _bv(int(vec["x3"]), 64),
                            uninit_tag="mf",
                            max_steps=512,
                            max_paths=32,
                            in_rw=False,
                        )
                        if res_p["truncated"] or not res_p["paths"]:
                            raise RuntimeError("truncated_or_no_path")
                        # Find the single feasible concrete path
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
                        ret_v = int(z3.simplify(chosen.x[0]).as_long()) & 0xFFFFFFFFFFFFFFFF
                        ob_exprs = _extract_out_bytes(chosen)
                        ob_bytes = bytes(int(z3.simplify(e).as_long()) & 0xFF for e in ob_exprs)
                        z3_expected.append({"ret": ret_v, "out_hex": ob_bytes.hex()})
                except Exception as exc:
                    unsupported.append(f"{name} ({exc})")
                    continue

                checked += 1
                total_checks += len(vecs)
                res = pool.verify_mem64(raw.hex(), vecs, expected=z3_expected, bench_iters=0, return_outputs=True)
                if res.crashed or not res.ok or res.passed != res.total:
                    diff = None
                    if res.outputs:
                        for j, (exp_d, act_d) in enumerate(zip(z3_expected, res.outputs)):
                            if exp_d["ret"] != act_d["ret"] or exp_d["out_hex"] != act_d["out_hex"]:
                                diff = {"vec_idx": j, "z3": exp_d, "m1": act_d}
                                break
                    mismatches.append({"kernel": name, "words": [f"{w:08x}" for w in ws], "crashed": res.crashed, "sig": res.sig, "passed": res.passed, "total": res.total, "diff": diff})
    finally:
        pool.close()

    return {
        "suite": "mem64_lifter",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "kernels": len(asm_kernels),
        "checked_kernels": checked,
        "unsupported": unsupported,
        "total_silicon_vs_z3_checks": total_checks,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-per-prog", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    scalar_rep = fuzz_scalar(n_inputs_per_prog=args.inputs_per_prog, seed=args.seed)
    neon_rep = fuzz_neon(seed=args.seed + 1)
    mem_rep = fuzz_mem64(seed=args.seed + 2)

    report = {
        "total_checks": (
            scalar_rep["total_silicon_vs_z3_checks"]
            + neon_rep["total_silicon_vs_z3_checks"]
            + mem_rep["total_silicon_vs_z3_checks"]
        ),
        "scalar": scalar_rep,
        "neon": neon_rep,
        "mem64": mem_rep,
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
