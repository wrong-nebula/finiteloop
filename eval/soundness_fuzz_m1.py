#!/usr/bin/env python3
"""Hardware-Grounded Raw-Opcode Differential Fuzzer for `finiteloop` Lifters (`eval/soundness_fuzz_m1.py`).

Generates >= 10,000 randomized valid raw 32-bit ARM64 instruction-word sequences directly from
ARMv8-A bit encodings (NOT assembly text) across:
  - Phase A (Pure Register + Flags, 8,000 sequences):
      `addsub_imm`, `addsub_reg`, `addsub_ext` (all 8 UXTB..SXTX modes + shift 0..4),
      `adc/adcs/sbc/sbcs`, `ccmp/ccmn` (reg & imm, all 16 conds), `csel/csinc/csinv/csneg`,
      `logic_imm` (valid N/immr/imms), `logic_reg` (all 4 shifts + invert + setflags),
      `movz/movn/movk`, `sbfm/bfm/ubfm`, `extr`, `dp2` (`lslv/lsrv/asrv/rorv/udiv/sdiv`),
      `dp1` (`rbit/rev16/rev32/rev64/clz/cls`), `madd/msub/smaddl/smsubl/umaddl/umsubl/smulh/umulh`.
      Compares EVERY GPR (`x0..x15`) and EVERY PSTATE flag (`N, Z, C, V`) across:
        1. Native Apple Silicon M1 (`M1DiffOracle`, `MAP_JIT`)
        2. `verifier/arm64_lifter.py` (`decode_arm64_sequence` + `_eval_z3_sequence`)
        3. `verifier/mem_lifter.py` (`_eval_mem64_paths`)
        4. `verifier/region_lifter.py` (`_exec_region`)
  - Phase B (Aliased & Mixed-Width Memory + Flags, 4,000 sequences):
      Raw 32-bit encodings of `str/ldr` (64b & 32b), `strb/ldrb/ldrsb`, `strh/ldrh/ldrsh`,
      `ldrsw`, `stur/ldur`, `stp/ldp` (64b & 32b), pre/post-index, and register-indexed
      `[base, xm, lsl #s]` / `[base, wm, uxtw/sxtw #s]` executed with aliased pointers
      (`x1 == x0`, `x1 == x0 + 1..7`, `x1 == x0 + 16`, disjoint) on a 64B scratch buffer.
      Compares EVERY GPR (`x0..x15`), EVERY PSTATE flag (`N, Z, C, V`), and EVERY byte of memory
      across M1 silicon vs `mem_lifter` vs `region_lifter`.

Uses batched `/usr/bin/clang` + `/usr/bin/objdump` so `mem_lifter` and `region_lifter` see the
EXACT Apple `objdump` disassembly syntax used in production while running 12,000+ cases in seconds.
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
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import z3  # type: ignore

from verifier.arm64_lifter import _eval_z3_sequence, decode_arm64_insn, decode_arm64_sequence, decode_bitmask_imm
from verifier.diff_oracle import M1DiffOracle
from verifier.mem_lifter import BUF_SIZE, _bv, _eval_mem64_paths
from verifier.region_lifter import _RegionState, _exec_region

ARM64_RET_W = 0xD65F03C0
MASK64 = 0xFFFFFFFFFFFFFFFF


# ---------------------------------------------------------------------------
# Precomputed valid ARM64 logical bitmask immediates (N, immr, imms)
# ---------------------------------------------------------------------------

def _build_valid_bitmasks(sf: int) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    n_vals = (0, 1) if sf else (0,)
    max_r = 64 if sf else 32
    for N in n_vals:
        for imms in range(64):
            if decode_bitmask_imm(sf, N, 0, imms) is not None:
                for immr in range(max_r):
                    if decode_bitmask_imm(sf, N, immr, imms) is not None:
                        out.append((N, immr, imms))
    return out


VALID_BM_32 = _build_valid_bitmasks(0)
VALID_BM_64 = _build_valid_bitmasks(1)


# ---------------------------------------------------------------------------
# Raw 32-bit ARM64 instruction-word generators (regs restricted to x0..x15)
# ---------------------------------------------------------------------------

def _gen_reg_word(rng: random.Random, *, allow_div: bool = True, allow_sp_rd: bool = False) -> tuple[int, str]:
    """Generate a single valid raw 32-bit ARM64 scalar/flag instruction word."""
    regs = list(range(16))  # x0..x15 (safe scratch & arg regs for M1DiffOracle)
    pick_r = lambda: rng.choice(regs)
    pick_r_zr = lambda: rng.choice(regs + [31])

    families = [
        "addsub_imm",
        "addsub_reg",
        "addsub_ext",
        "adc_sbc",
        "ccmp",
        "csel",
        "logic_imm",
        "logic_reg",
        "mov_wide",
        "bitfield",
        "extr",
        "dp2",
        "dp1",
        "madd",
        "maddl",
        "mulh",
    ]
    fam = rng.choice(families)
    sf = rng.choice((0, 1))
    rd = pick_r()
    rn = pick_r()
    rm = pick_r()

    if fam == "addsub_imm":
        sub = rng.choice((0, 1))
        setf = rng.choice((0, 1))
        sh = rng.choice((0, 1))
        imm12 = rng.choice((0, 1, 7, 255, 0xFFF, rng.randint(0, 0xFFF)))
        rd_e = 31 if (setf and rng.random() < 0.25) else rd
        w = (sf << 31) | (sub << 30) | (setf << 29) | (0b100010 << 23) | (sh << 22) | (imm12 << 10) | (rn << 5) | rd_e
        return w, fam

    if fam == "addsub_reg":
        sub = rng.choice((0, 1))
        setf = rng.choice((0, 1))
        shift_t = rng.choice((0, 1, 2))
        amt = rng.choice((0, 1, 7, 31 if sf == 0 else 63, rng.randint(0, 31 if sf == 0 else 63)))
        rd_e = 31 if (setf and rng.random() < 0.2) else rd
        rn_e = pick_r_zr()
        w = (sf << 31) | (sub << 30) | (setf << 29) | (0b01011 << 24) | (shift_t << 22) | (rm << 16) | (amt << 10) | (rn_e << 5) | rd_e
        return w, fam

    if fam == "addsub_ext":
        sub = rng.choice((0, 1))
        setf = rng.choice((0, 1))
        option = rng.randint(0, 7)
        imm3 = rng.randint(0, 4)
        rd_e = 31 if (setf and rng.random() < 0.2) else rd
        w = (sf << 31) | (sub << 30) | (setf << 29) | (0b01011001 << 21) | (rm << 16) | (option << 13) | (imm3 << 10) | (rn << 5) | rd_e
        return w, f"addsub_ext_opt{option}"

    if fam == "adc_sbc":
        sub = rng.choice((0, 1))
        setf = rng.choice((0, 1))
        rn_e = pick_r_zr()
        w = (sf << 31) | (sub << 30) | (setf << 29) | (0b11010000 << 21) | (rm << 16) | (rn_e << 5) | rd
        return w, fam

    if fam == "ccmp":
        sub = rng.choice((0, 1))
        is_imm = rng.choice((0, 1))
        cond = rng.randint(0, 15)
        nzcv = rng.randint(0, 15)
        rm_or_imm = rng.randint(0, 31) if is_imm else rm
        w = (
            (sf << 31) | (sub << 30) | (1 << 29) | (0b11010010 << 21)
            | (rm_or_imm << 16) | (cond << 12) | (is_imm << 11) | (rn << 5) | nzcv
        )
        return w, fam

    if fam == "csel":
        inv = rng.choice((0, 1))
        inc = rng.choice((0, 1))
        cond = rng.randint(0, 15)
        rn_e = pick_r_zr()
        rm_e = pick_r_zr()
        w = (sf << 31) | (inv << 30) | (0b011010100 << 21) | (rm_e << 16) | (cond << 12) | (inc << 10) | (rn_e << 5) | rd
        return w, fam

    if fam == "logic_imm":
        opc = rng.randint(0, 3)
        N, immr, imms = rng.choice(VALID_BM_64 if sf else VALID_BM_32)
        rd_e = 31 if (opc == 3 and rng.random() < 0.25) else rd
        rn_e = pick_r_zr()
        w = (sf << 31) | (opc << 29) | (0b100100 << 23) | (N << 22) | (immr << 16) | (imms << 10) | (rn_e << 5) | rd_e
        return w, fam

    if fam == "logic_reg":
        opc = rng.randint(0, 3)
        shift_t = rng.randint(0, 3)
        inv = rng.choice((0, 1))
        amt = rng.choice((0, 1, 7, 31 if sf == 0 else 63, rng.randint(0, 31 if sf == 0 else 63)))
        rd_e = 31 if (opc == 3 and rng.random() < 0.25) else rd
        rn_e = pick_r_zr()
        w = (sf << 31) | (opc << 29) | (0b01010 << 24) | (shift_t << 22) | (inv << 21) | (rm << 16) | (amt << 10) | (rn_e << 5) | rd_e
        return w, fam

    if fam == "mov_wide":
        opc = rng.choice((0, 2, 3))
        hw = rng.randint(0, 3 if sf else 1)
        imm16 = rng.choice((0, 1, 0xFFFF, 0x8000, rng.randint(0, 0xFFFF)))
        w = (sf << 31) | (opc << 29) | (0b100101 << 23) | (hw << 21) | (imm16 << 5) | rd
        return w, fam

    if fam == "bitfield":
        opc = rng.choice((0, 1, 2))
        max_b = 63 if sf else 31
        immr = rng.randint(0, max_b)
        imms = rng.randint(0, max_b)
        w = (sf << 31) | (opc << 29) | (0b100110 << 23) | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
        return w, f"bitfield_opc{opc}"

    if fam == "extr":
        lsb = rng.randint(0, 63 if sf else 31)
        rm_e = rn if rng.random() < 0.5 else rm
        w = (sf << 31) | (0b00100111 << 23) | (sf << 22) | (rm_e << 16) | (lsb << 10) | (rn << 5) | rd
        return w, fam

    if fam == "dp2":
        opcs = (2, 3, 8, 9, 10, 11) if allow_div else (8, 9, 10, 11)
        opcode = rng.choice(opcs)
        w = (sf << 31) | (0b0011010110 << 21) | (rm << 16) | (opcode << 10) | (rn << 5) | rd
        return w, f"dp2_{opcode}"

    if fam == "dp1":
        opcs = (0, 1, 2, 3, 4, 5) if sf else (0, 1, 2, 4, 5)
        opcode = rng.choice(opcs)
        w = (sf << 31) | (0b1011010110 << 21) | (opcode << 10) | (rn << 5) | rd
        return w, f"dp1_{opcode}"

    if fam == "madd":
        sub = rng.choice((0, 1))
        ra = pick_r_zr()
        w = (sf << 31) | (0b0011011000 << 21) | (rm << 16) | (sub << 15) | (ra << 10) | (rn << 5) | rd
        return w, fam

    if fam == "maddl":
        op31 = rng.choice((1, 5))
        sub = rng.choice((0, 1))
        ra = pick_r_zr()
        w = (1 << 31) | (0b0011011 << 24) | (op31 << 21) | (rm << 16) | (sub << 15) | (ra << 10) | (rn << 5) | rd
        return w, fam

    # mulh
    op31 = rng.choice((2, 6))
    w = (1 << 31) | (0b0011011 << 24) | (op31 << 21) | (rm << 16) | (31 << 10) | (rn << 5) | rd
    return w, "mulh"


def _gen_mem_word(rng: random.Random) -> tuple[int, str]:
    """Generate a single valid raw 32-bit ARM64 memory load/store instruction touching base `x0` or `x1` within [0..48]."""
    base = rng.choice((0, 1))
    rt = rng.choice(list(range(4, 16)))  # Keep x0..x3 as clean pointers/indices!
    rt2 = rng.choice([r for r in range(4, 16) if r != rt])
    kind = rng.choice([
        "str64_uimm", "ldr64_uimm", "str32_uimm", "ldr32_uimm",
        "strb_uimm", "ldrb_uimm", "ldrsb64_uimm", "ldrsb32_uimm",
        "strh_uimm", "ldrh_uimm", "ldrsh64_uimm", "ldrsh32_uimm",
        "ldrsw_uimm", "stur64", "ldur64", "sturb", "ldurb", "sturh", "ldurh",
        "stp64", "ldp64", "stp32", "ldp32", "ldpsw",
        "ldr64_regoff", "str64_regoff", "ldrb_regoff", "strb_regoff",
    ])

    if kind == "str64_uimm":
        imm12 = rng.randint(0, 5)  # scaled by 8 -> 0..40
        return 0xF9000000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldr64_uimm":
        imm12 = rng.randint(0, 5)
        return 0xF9400000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "str32_uimm":
        imm12 = rng.randint(0, 10)  # scaled by 4 -> 0..40
        return 0xB9000000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldr32_uimm":
        imm12 = rng.randint(0, 10)
        return 0xB9400000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "strb_uimm":
        imm12 = rng.randint(0, 47)
        return 0x39000000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrb_uimm":
        imm12 = rng.randint(0, 47)
        return 0x39400000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrsb64_uimm":
        imm12 = rng.randint(0, 47)
        return 0x39800000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrsb32_uimm":
        imm12 = rng.randint(0, 47)
        return 0x39C00000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "strh_uimm":
        imm12 = rng.randint(0, 22)
        return 0x79000000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrh_uimm":
        imm12 = rng.randint(0, 22)
        return 0x79400000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrsh64_uimm":
        imm12 = rng.randint(0, 22)
        return 0x79800000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrsh32_uimm":
        imm12 = rng.randint(0, 22)
        return 0x79C00000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "ldrsw_uimm":
        imm12 = rng.randint(0, 10)
        return 0xB9800000 | (imm12 << 10) | (base << 5) | rt, kind
    if kind == "stur64":
        imm9 = rng.randint(0, 40) & 0x1FF  # intentionally includes unaligned offsets!
        return 0xF8000000 | (imm9 << 12) | (base << 5) | rt, kind
    if kind == "ldur64":
        imm9 = rng.randint(0, 40) & 0x1FF
        return 0xF8400000 | (imm9 << 12) | (base << 5) | rt, kind
    if kind == "sturb":
        imm9 = rng.randint(0, 47) & 0x1FF
        return 0x38000000 | (imm9 << 12) | (base << 5) | rt, kind
    if kind == "ldurb":
        imm9 = rng.randint(0, 47) & 0x1FF
        return 0x38400000 | (imm9 << 12) | (base << 5) | rt, kind
    if kind == "sturh":
        imm9 = rng.randint(0, 45) & 0x1FF
        return 0x78000000 | (imm9 << 12) | (base << 5) | rt, kind
    if kind == "ldurh":
        imm9 = rng.randint(0, 45) & 0x1FF
        return 0x78400000 | (imm9 << 12) | (base << 5) | rt, kind
    if kind == "stp64":
        imm7 = rng.randint(0, 4) & 0x7F  # scaled by 8 -> 0..32 (16B total)
        return 0xA9000000 | (imm7 << 15) | (rt2 << 10) | (base << 5) | rt, kind
    if kind == "ldp64":
        imm7 = rng.randint(0, 4) & 0x7F
        return 0xA9400000 | (imm7 << 15) | (rt2 << 10) | (base << 5) | rt, kind
    if kind == "stp32":
        imm7 = rng.randint(0, 9) & 0x7F
        return 0x29000000 | (imm7 << 15) | (rt2 << 10) | (base << 5) | rt, kind
    if kind == "ldp32":
        imm7 = rng.randint(0, 9) & 0x7F
        return 0x29400000 | (imm7 << 15) | (rt2 << 10) | (base << 5) | rt, kind
    if kind == "ldpsw":
        imm7 = rng.randint(0, 9) & 0x7F
        return 0x69400000 | (imm7 << 15) | (rt2 << 10) | (base << 5) | rt, kind

    # Register-indexed loads/stores using x2 (in range 0..3) with option in {uxtw(2), lsl(3), sxtw(6), sxtx(7)}
    idx_reg = 2
    opt = rng.choice((2, 3, 6, 7))
    S = rng.choice((0, 1))
    if kind == "ldr64_regoff":
        return 0xF8600800 | (idx_reg << 16) | (opt << 13) | (S << 12) | (base << 5) | rt, f"{kind}_opt{opt}_S{S}"
    if kind == "str64_regoff":
        return 0xF8200800 | (idx_reg << 16) | (opt << 13) | (S << 12) | (base << 5) | rt, f"{kind}_opt{opt}_S{S}"
    if kind == "ldrb_regoff":
        return 0x38600800 | (idx_reg << 16) | (opt << 13) | (S << 12) | (base << 5) | rt, f"{kind}_opt{opt}_S{S}"
    return 0x38200800 | (idx_reg << 16) | (opt << 13) | (S << 12) | (base << 5) | rt, f"{kind}_opt{opt}_S{S}"


# ---------------------------------------------------------------------------
# Fast Batched Apple `objdump` Disassembler (100% identical syntax to prod)
# ---------------------------------------------------------------------------

def batch_disassemble_apple(seqs: list[bytes]) -> list[list[tuple[int, str]]]:
    """Disassemble thousands of raw ARM64 byte sequences in ONE `clang` + `objdump` call."""
    with tempfile.TemporaryDirectory(prefix="anc_fuzz_dis_", dir="/tmp") as td_s:
        td = Path(td_s)
        s_p = td / "batch.s"
        o_p = td / "batch.o"
        lines = [".text", ".p2align 2", ".globl _fn_0"]
        for i, raw in enumerate(seqs):
            lines.append(f"_fn_{i}:")
            for off in range(0, len(raw), 4):
                w = struct.unpack_from("<I", raw, off)[0]
                lines.append(f"  .long 0x{w:08x}")
        s_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        if Path("/Library/Developer/CommandLineTools").exists():
            env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
        env.setdefault("TMPDIR", "/tmp")
        subprocess.check_call(
            ["/usr/bin/clang", "-arch", "arm64", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        out = subprocess.check_output(["/usr/bin/objdump", "-d", "--no-show-raw-insn", str(o_p)], text=True, env=env)

    res: list[list[tuple[int, str]]] = [[] for _ in range(len(seqs))]
    cur_idx = -1
    base_addr = 0
    for ln in out.splitlines():
        m_sym = re.match(r"^[0-9a-fA-F]+\s+<_fn_(\d+)>:$", ln.strip())
        if m_sym:
            cur_idx = int(m_sym.group(1))
            base_addr = -1
            continue
        if cur_idx < 0:
            continue
        m_in = re.match(r"^\s*([0-9a-fA-F]+):\s+(.*)$", ln)
        if m_in:
            addr = int(m_in.group(1), 16)
            if base_addr < 0:
                base_addr = addr
            txt = m_in.group(2).split(";")[0].split("//")[0].strip()
            res[cur_idx].append((addr - base_addr, txt))
    return res


def _z3_bv_int(expr: Any) -> int:
    s = z3.simplify(expr)
    if z3.is_bv_value(s):
        return int(s.as_long())
    raise RuntimeError(f"Non-concrete Z3 BV result: {s}")


def _z3_bool_int(expr: Any) -> int:
    s = z3.simplify(expr)
    if z3.is_true(s):
        return 1
    if z3.is_false(s):
        return 0
    raise RuntimeError(f"Non-concrete Z3 Bool result: {s}")


def _nzcv_from_bools(n: Any, z: Any, c: Any, v: Any) -> int:
    return (_z3_bool_int(n) << 3) | (_z3_bool_int(z) << 2) | (_z3_bool_int(c) << 1) | _z3_bool_int(v)


def _rand_edge_u64(rng: random.Random) -> int:
    if rng.random() < 0.35:
        return rng.choice([
            0, 1, 2, 3, 7, 15, 31, 32, 63, 64, 127, 128, 255, 256,
            0x7FFFFFFF, 0x80000000, 0xFFFFFFFF,
            0x100000000, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000,
            0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFE, 0xFFFFFFFF00000000,
            0x00000000FFFFFFFF, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA,
        ])
    return rng.getrandbits(64)


# ---------------------------------------------------------------------------
# Phase A: Pure-Register + Flag Differential Fuzzing (All 3 Lifters vs M1)
# ---------------------------------------------------------------------------

def run_phase_a(oracle: M1DiffOracle, n_cases: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seqs: list[bytes] = []
    fams_list: list[list[str]] = []
    inputs: list[tuple[list[int], int]] = []

    for _ in range(n_cases):
        seq_len = rng.randint(1, 5)
        words: list[int] = []
        fams: list[str] = []
        for _k in range(seq_len):
            w, fam = _gen_reg_word(rng, allow_div=True)
            words.append(w)
            fams.append(fam)
        words.append(ARM64_RET_W)
        seqs.append(b"".join(struct.pack("<I", w) for w in words))
        fams_list.append(fams)
        x_in = [_rand_edge_u64(rng) for _ in range(16)]
        nzcv_in = rng.randint(0, 15)
        inputs.append((x_in, nzcv_in))

    t0 = time.perf_counter()
    dis_all = batch_disassemble_apple(seqs)
    t_dis = time.perf_counter() - t0

    counts = Counter()
    mismatches: dict[str, list[dict[str, Any]]] = {
        "arm64_lifter": [],
        "mem_lifter": [],
        "region_lifter": [],
    }
    unsupported_samples: dict[str, list[dict[str, Any]]] = {
        "arm64_lifter": [],
        "mem_lifter": [],
        "region_lifter": [],
    }

    for i, (raw, dis, fams, (x_in, nzcv_in)) in enumerate(zip(seqs, dis_all, fams_list, inputs)):
        hw = oracle.execute(raw, x=x_in, nzcv_in=nzcv_in, has_ret=True)
        if not hw.ok or hw.crashed:
            counts["hw_crash"] += 1
            continue
        counts["hw_ok"] += 1

        bv_x = [z3.BitVecVal(v, 64) for v in x_in]
        init_fl = (
            z3.BoolVal(bool((nzcv_in >> 3) & 1)),
            z3.BoolVal(bool((nzcv_in >> 2) & 1)),
            z3.BoolVal(bool((nzcv_in >> 1) & 1)),
            z3.BoolVal(bool(nzcv_in & 1)),
        )

        # 1. arm64_lifter (raw 32-bit decoder + Z3 evaluator, ALL 16 GPRs + NZCV)
        ops = decode_arm64_sequence(raw)
        if ops is None:
            counts["arm64_unsupported"] += 1
            if len(unsupported_samples["arm64_lifter"]) < 15:
                unsupported_samples["arm64_lifter"].append({"idx": i, "fams": fams, "dis": [t for _, t in dis]})
        else:
            vals, fl = _eval_z3_sequence(ops, bv_x, ret_regs=tuple(range(16)), init_nzcv=init_fl, return_flags=True)
            got_x = [_z3_bv_int(v) for v in vals]
            got_fl = _nzcv_from_bools(*fl)
            if got_x != hw.x or got_fl != hw.nzcv:
                counts["arm64_mismatch"] += 1
                if len(mismatches["arm64_lifter"]) < 25:
                    mismatches["arm64_lifter"].append({
                        "idx": i, "fams": fams, "raw_hex": raw.hex(), "dis": [t for _, t in dis],
                        "nzcv_in": nzcv_in, "hw_nzcv": hw.nzcv, "got_nzcv": got_fl,
                        "reg_diffs": {
                            r: {"hw": hex(hw.x[r]), "got": hex(got_x[r])}
                            for r in range(16) if hw.x[r] != got_x[r]
                        },
                        "x_in": [hex(v) for v in x_in],
                    })
            else:
                counts["arm64_exact"] += 1

        # 2. region_lifter (all insns except final ret, ALL 16 GPRs + NZCV)
        body_dis = dis[:-1]
        body_raw = raw[:-4]
        try:
            st0 = _RegionState(
                x=bv_x + [_bv(0, 64)] * 16 + [_bv(0x30000100, 64)],
                v=[_bv(0, 128)] * 32,
                flag_n=init_fl[0], flag_z=init_fl[1], flag_c=init_fl[2], flag_v=init_fl[3],
                mem=z3.K(z3.BitVecSort(64), _bv(0, 8)),
            )
            st_r = _exec_region(body_raw, st0, dis=body_dis)
            got_x = [_z3_bv_int(st_r.x[r]) for r in range(16)]
            got_fl = _nzcv_from_bools(st_r.flag_n, st_r.flag_z, st_r.flag_c, st_r.flag_v)
            if got_x != hw.x or got_fl != hw.nzcv:
                counts["region_mismatch"] += 1
                if len(mismatches["region_lifter"]) < 25:
                    mismatches["region_lifter"].append({
                        "idx": i, "fams": fams, "raw_hex": raw.hex(), "dis": [t for _, t in dis],
                        "nzcv_in": nzcv_in, "hw_nzcv": hw.nzcv, "got_nzcv": got_fl,
                        "reg_diffs": {
                            r: {"hw": hex(hw.x[r]), "got": hex(got_x[r])}
                            for r in range(16) if hw.x[r] != got_x[r]
                        },
                        "x_in": [hex(v) for v in x_in],
                    })
            else:
                counts["region_exact"] += 1
        except Exception as exc:
            counts["region_unsupported"] += 1
            if len(unsupported_samples["region_lifter"]) < 15:
                unsupported_samples["region_lifter"].append({"idx": i, "fams": fams, "dis": [t for _, t in dis], "err": str(exc)})

        # 3. mem_lifter (only when no udiv/sdiv/cls, or test ALL and separate unsupported vs mismatch!)
        try:
            dummy = [_bv(0, 8)] * BUF_SIZE
            init_x_m = bv_x + [_bv(0, 64)] * 16 + [_bv(0x30000100, 64)]
            res_m = _eval_mem64_paths(
                raw, dummy, dummy, bv_x[2], bv_x[3],
                init_x_override=init_x_m,
                init_flags_override=init_fl,
                dis_override=dis,
            )
            st_m = res_m["paths"][0]
            got_x = [_z3_bv_int(st_m.x[r]) for r in range(16)]
            got_fl = _nzcv_from_bools(st_m.flag_n, st_m.flag_z, st_m.flag_c, st_m.flag_v)
            if got_x != hw.x or got_fl != hw.nzcv:
                counts["mem_mismatch"] += 1
                if len(mismatches["mem_lifter"]) < 25:
                    mismatches["mem_lifter"].append({
                        "idx": i, "fams": fams, "raw_hex": raw.hex(), "dis": [t for _, t in dis],
                        "nzcv_in": nzcv_in, "hw_nzcv": hw.nzcv, "got_nzcv": got_fl,
                        "reg_diffs": {
                            r: {"hw": hex(hw.x[r]), "got": hex(got_x[r])}
                            for r in range(16) if hw.x[r] != got_x[r]
                        },
                        "x_in": [hex(v) for v in x_in],
                    })
            else:
                counts["mem_exact"] += 1
        except Exception as exc:
            counts["mem_unsupported"] += 1
            if len(unsupported_samples["mem_lifter"]) < 15:
                unsupported_samples["mem_lifter"].append({"idx": i, "fams": fams, "dis": [t for _, t in dis], "err": str(exc)})

    return {
        "n_cases": n_cases,
        "disasm_s": round(t_dis, 2),
        "counts": dict(counts),
        "mismatches": mismatches,
        "unsupported_samples": unsupported_samples,
    }


# ---------------------------------------------------------------------------
# Phase B: Aliased & Mixed-Width Memory Differential Fuzzing (mem + region vs M1)
# ---------------------------------------------------------------------------

def run_phase_b(oracle: M1DiffOracle, n_cases: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seqs: list[bytes] = []
    fams_list: list[list[str]] = []
    cases: list[tuple[bytes, int, list[int], int]] = []

    for _ in range(n_cases):
        seq_len = rng.randint(2, 6)
        words: list[int] = []
        fams: list[str] = []
        for _k in range(seq_len):
            if rng.random() < 0.72:
                w, fam = _gen_mem_word(rng)
            else:
                # ALU op writing only x4..x15 so x0/x1 base pointers & x2 index stay valid!
                for _try in range(20):
                    w, fam = _gen_reg_word(rng, allow_div=False)
                    op = decode_arm64_insn(w)
                    if op is not None and op.args.get("rd", 4) not in (0, 1, 2):
                        break
            words.append(w)
            fams.append(fam)
        words.append(ARM64_RET_W)
        seqs.append(b"".join(struct.pack("<I", w) for w in words))
        fams_list.append(fams)

        mem_init = bytes(rng.getrandbits(8) for _ in range(64))
        # Pointer aliasing offset for x1 relative to x0 (x0 = buf + 0, x1 = buf + off1)
        # Note: all accesses touch offsets 0..48, so off1 in [0..15] stays strictly inside 64B!
        off1 = rng.choice((0, 0, 1, 2, 3, 4, 7, 8, 12, 16))
        x_in = [_rand_edge_u64(rng) for _ in range(16)]
        # Keep x2 in [0..2] (or high-32 garbage ONLY when no 64-bit lsl/sxtx index uses full x2!)
        uses_x2_64 = any(("_opt3_" in f or "_opt7_" in f) for f in fams)
        idx_lo = rng.randint(0, 2)  # scaled by 8 -> 0..16, well inside 64B
        x_in[2] = idx_lo if (uses_x2_64 or rng.random() < 0.5) else ((rng.getrandbits(32) << 32) | idx_lo)
        nzcv_in = rng.randint(0, 15)
        cases.append((mem_init, off1, x_in, nzcv_in))

    t0 = time.perf_counter()
    dis_all = batch_disassemble_apple(seqs)
    t_dis = time.perf_counter() - t0

    counts = Counter()
    mismatches: dict[str, list[dict[str, Any]]] = {"mem_lifter": [], "region_lifter": []}
    unsupported_samples: dict[str, list[dict[str, Any]]] = {"mem_lifter": [], "region_lifter": []}

    for i, (raw, dis, fams, (mem_init, off1, x_in, nzcv_in)) in enumerate(zip(seqs, dis_all, fams_list, cases)):
        hw = oracle.execute(
            raw,
            x=x_in,
            nzcv_in=nzcv_in,
            mem=mem_init,
            ptr_regs={0: 0, 1: off1},
            has_ret=True,
        )
        if not hw.ok or hw.crashed:
            counts["hw_crash"] += 1
            continue
        counts["hw_ok"] += 1

        base_addr = hw.buf_addr
        x_eff = list(x_in)
        x_eff[0] = base_addr
        x_eff[1] = (base_addr + off1) & MASK64
        bv_x = [z3.BitVecVal(v, 64) for v in x_eff]
        init_fl = (
            z3.BoolVal(bool((nzcv_in >> 3) & 1)),
            z3.BoolVal(bool((nzcv_in >> 2) & 1)),
            z3.BoolVal(bool((nzcv_in >> 1) & 1)),
            z3.BoolVal(bool(nzcv_in & 1)),
        )

        # Build concrete flat memory array with initial 64 bytes at `base_addr`
        mem_arr = z3.K(z3.BitVecSort(64), _bv(0, 8))
        for b_i, byte_v in enumerate(mem_init):
            mem_arr = z3.Store(mem_arr, _bv(base_addr + b_i, 64), _bv(byte_v, 8))

        # 1. region_lifter (flat memory + GPRs + flags)
        body_dis = dis[:-1]
        body_raw = raw[:-4]
        try:
            st0 = _RegionState(
                x=bv_x + [_bv(0, 64)] * 16 + [_bv(0x30000100, 64)],
                v=[_bv(0, 128)] * 32,
                flag_n=init_fl[0], flag_z=init_fl[1], flag_c=init_fl[2], flag_v=init_fl[3],
                mem=mem_arr,
            )
            st_r = _exec_region(body_raw, st0, dis=body_dis)
            got_x = [_z3_bv_int(st_r.x[r]) for r in range(16)]
            got_fl = _nzcv_from_bools(st_r.flag_n, st_r.flag_z, st_r.flag_c, st_r.flag_v)
            got_mem = bytes(_z3_bv_int(z3.Select(st_r.mem, _bv(base_addr + b_i, 64))) for b_i in range(64))
            if got_x != hw.x or got_fl != hw.nzcv or got_mem != hw.mem:
                counts["region_mismatch"] += 1
                if len(mismatches["region_lifter"]) < 25:
                    mismatches["region_lifter"].append({
                        "idx": i, "fams": fams, "off1": off1, "dis": [t for _, t in dis],
                        "hw_nzcv": hw.nzcv, "got_nzcv": got_fl,
                        "mem_match": got_mem == hw.mem,
                        "reg_diffs": {r: {"hw": hex(hw.x[r]), "got": hex(got_x[r])} for r in range(16) if hw.x[r] != got_x[r]},
                    })
            else:
                counts["region_exact"] += 1
        except Exception as exc:
            counts["region_unsupported"] += 1
            if len(unsupported_samples["region_lifter"]) < 15:
                unsupported_samples["region_lifter"].append({"idx": i, "fams": fams, "dis": [t for _, t in dis], "err": str(exc)})

        # 2. mem_lifter (flat memory mode + GPRs + flags)
        try:
            dummy = [_bv(0, 8)] * BUF_SIZE
            init_x_m = bv_x + [_bv(0, 64)] * 16 + [_bv(0x30000100, 64)]
            res_m = _eval_mem64_paths(
                raw, dummy, dummy, bv_x[2], bv_x[3],
                in_rw=True,
                init_x_override=init_x_m,
                init_flags_override=init_fl,
                flat_mem_init=mem_arr,
                flat_read_bases=[_bv(base_addr, 64), _bv(base_addr + off1, 64)],
                flat_write_bases=[_bv(base_addr, 64), _bv(base_addr + off1, 64)],
                dis_override=dis,
            )
            st_m = res_m["paths"][0]
            got_x = [_z3_bv_int(st_m.x[r]) for r in range(16)]
            got_fl = _nzcv_from_bools(st_m.flag_n, st_m.flag_z, st_m.flag_c, st_m.flag_v)
            got_mem = bytes(_z3_bv_int(z3.Select(st_m.flat_mem, _bv(base_addr + b_i, 64))) for b_i in range(64))
            if got_x != hw.x or got_fl != hw.nzcv or got_mem != hw.mem:
                counts["mem_mismatch"] += 1
                if len(mismatches["mem_lifter"]) < 25:
                    mismatches["mem_lifter"].append({
                        "idx": i, "fams": fams, "off1": off1, "dis": [t for _, t in dis],
                        "hw_nzcv": hw.nzcv, "got_nzcv": got_fl,
                        "mem_match": got_mem == hw.mem,
                        "reg_diffs": {r: {"hw": hex(hw.x[r]), "got": hex(got_x[r])} for r in range(16) if hw.x[r] != got_x[r]},
                    })
            else:
                counts["mem_exact"] += 1
        except Exception as exc:
            counts["mem_unsupported"] += 1
            if len(unsupported_samples["mem_lifter"]) < 15:
                unsupported_samples["mem_lifter"].append({"idx": i, "fams": fams, "dis": [t for _, t in dis], "err": str(exc)})

    return {
        "n_cases": n_cases,
        "disasm_s": round(t_dis, 2),
        "counts": dict(counts),
        "mismatches": mismatches,
        "unsupported_samples": unsupported_samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="12,000-case raw-opcode M1 differential fuzzer for finiteloop lifters")
    ap.add_argument("--phase-a", type=int, default=8000)
    ap.add_argument("--phase-b", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/soundness_fuzz_m1.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    with M1DiffOracle() as oracle:
        res_a = run_phase_a(oracle, args.phase_a, seed=args.seed)
        res_b = run_phase_b(oracle, args.phase_b, seed=args.seed + 1)

    report = {
        "total_sequences": args.phase_a + args.phase_b,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "phase_a_reg_flags": res_a,
        "phase_b_aliased_mem": res_b,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== M1 RAW-OPCODE DIFFERENTIAL FUZZ ({report['total_sequences']} sequences in {report['elapsed_s']}s) ===")
    print("Phase A (Reg + Flags):", json.dumps(res_a["counts"], indent=2))
    print("Phase B (Aliased Mem):", json.dumps(res_b["counts"], indent=2))
    for phase_name, res in (("Phase A", res_a), ("Phase B", res_b)):
        for lifter, mms in res["mismatches"].items():
            if mms:
                print(f"\n[{phase_name}] {lifter} MISMATCHES ({len(mms)} sampled):")
                for m in mms[:5]:
                    print(" ", json.dumps(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
