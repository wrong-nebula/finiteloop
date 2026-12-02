#!/usr/bin/env python3
"""10,000-Case Raw-Opcode Apple M1 Differential Fuzzer for 128-bit NEON & Crypto Lifters (`eval/soundness_fuzz_neon_m1.py`).

Generates >= 10,000 randomized valid raw 32-bit ARM64 AdvSIMD / `FEAT_AES` / `FEAT_SHA3` / `FEAT_PMULL`
instruction-word sequences directly from ARMv8-A bit encodings (NOT assembly text) touching `v0..v7`,
executes them natively on Apple M1 silicon (`M1DiffOracle`, `MAP_JIT`), and compares ALL EIGHT
128-bit vector registers `v0..v7` (1,024 bits per case!) against:
  1. `verifier/neon_lifter.py` (`_eval_neon_symbolic`)
  2. `verifier/mem_lifter.py` (`_eval_mem64_paths`)
  3. `verifier/region_lifter.py` (`_exec_region`)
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

from verifier.diff_oracle import M1DiffOracle
from verifier.mem_lifter import BUF_SIZE, _bv, _eval_mem64_paths
from verifier.neon_lifter import _eval_neon_symbolic
from verifier.region_lifter import _RegionState, _exec_region

ARM64_RET_W = 0xD65F03C0


def _gen_neon_word(rng: random.Random) -> tuple[int, str]:
    """Generate a single valid raw 32-bit ARM64 AdvSIMD / Crypto instruction word on `v0..v7`."""
    vd = rng.randint(0, 7)
    vn = rng.randint(0, 7)
    vm = rng.randint(0, 7)
    va = rng.randint(0, 7)
    Q = rng.choice((0, 1))

    fam = rng.choice([
        "bitwise", "bsl_bit_bif", "not_rbit_cnt_clz_cls",
        "add_sub_mul_mla_mls", "minmax_abd_sat_hadd", "pairwise",
        "shift_imm", "shift_reg", "compare", "compare_zero",
        "ext", "permute", "rev", "dup_lane",
        "movi_mvni", "widening_shll", "narrow_xtn", "narrow_addhn",
        "reduce_across", "tbl",
        "feat_aes", "feat_pmull", "feat_sha3",
    ])

    if fam == "bitwise":
        # AND(U=0,sz=00), BIC(U=0,sz=01), ORR(U=0,sz=10), ORN(U=0,sz=11), EOR(U=1,sz=00)
        U, sz = rng.choice([(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)])
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b000111 << 10) | (vn << 5) | vd
        return w, "bitwise"

    if fam == "bsl_bit_bif":
        # BSL(U=1,sz=01), BIT(U=1,sz=10), BIF(U=1,sz=11)
        sz = rng.choice((1, 2, 3))
        w = (Q << 30) | (1 << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b000111 << 10) | (vn << 5) | vd
        return w, f"bsl_sz{sz}"

    if fam == "not_rbit_cnt_clz_cls":
        # NOT/RBIT/CNT (sz=00), CLZ/CLS (sz=00,01,10), NEG/ABS
        sub = rng.choice(("not", "rbit", "cnt", "clz", "cls", "neg", "abs"))
        if sub == "not":
            w = (Q << 30) | (1 << 29) | (0b0111000100000 << 16) | (0b0010110 << 9) | (vn << 5) | vd
        elif sub == "rbit":
            w = (Q << 30) | (1 << 29) | (0b0111001100000 << 16) | (0b0010110 << 9) | (vn << 5) | vd
        elif sub == "cnt":
            w = (Q << 30) | (0 << 29) | (0b0111000100000 << 16) | (0b0010110 << 9) | (vn << 5) | vd
        elif sub == "clz":
            sz = rng.choice((0, 1, 2))
            w = (Q << 30) | (1 << 29) | (0b01110 << 24) | (sz << 22) | (0b100000010010 << 10) | (vn << 5) | vd
        elif sub == "cls":
            sz = rng.choice((0, 1, 2))
            w = (Q << 30) | (0 << 29) | (0b01110 << 24) | (sz << 22) | (0b100000010010 << 10) | (vn << 5) | vd
        elif sub == "neg":
            sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
            w = (Q << 30) | (1 << 29) | (0b01110 << 24) | (sz << 22) | (0b100000101110 << 10) | (vn << 5) | vd
        else:  # abs
            sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
            w = (Q << 30) | (0 << 29) | (0b01110 << 24) | (sz << 22) | (0b100000101110 << 10) | (vn << 5) | vd
        return w, sub

    if fam == "add_sub_mul_mla_mls":
        sub = rng.choice(("add", "sub", "mul", "mla", "mls"))
        if sub in ("add", "sub"):
            sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
            U = 0 if sub == "add" else 1
            w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b100001 << 10) | (vn << 5) | vd
        elif sub == "mul":
            sz = rng.choice((0, 1, 2))
            w = (Q << 30) | (0 << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b100111 << 10) | (vn << 5) | vd
        else:  # mla (U=0), mls (U=1)
            sz = rng.choice((0, 1, 2))
            U = 0 if sub == "mla" else 1
            w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b100101 << 10) | (vn << 5) | vd
        return w, sub

    if fam == "minmax_abd_sat_hadd":
        # Three-same ops on sz in {0,1,2} (or {0,1,2,3} for sqadd/uqadd/sqsub/uqsub)
        op_kind = rng.choice((
            "shadd", "uhadd", "sqadd", "uqadd", "srhadd", "urhadd",
            "sqsub", "uqsub", "smax", "umax", "smin", "umin", "sabd", "uabd",
        ))
        tbl = {
            "shadd":  (0, 0b00000), "uhadd":  (1, 0b00000),
            "sqadd":  (0, 0b00001), "uqadd":  (1, 0b00001),
            "srhadd": (0, 0b00010), "urhadd": (1, 0b00010),
            "sqsub":  (0, 0b00101), "uqsub":  (1, 0b00101),
            "smax":   (0, 0b01100), "umax":   (1, 0b01100),
            "smin":   (0, 0b01101), "umin":   (1, 0b01101),
            "sabd":   (0, 0b01110), "uabd":   (1, 0b01110),
        }
        U, opc = tbl[op_kind]
        sz_choices = (0, 1, 2, 3) if (Q and op_kind in ("sqadd", "uqadd", "sqsub", "uqsub")) else (0, 1, 2)
        sz = rng.choice(sz_choices)
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (opc << 11) | (1 << 10) | (vn << 5) | vd
        return w, op_kind

    if fam == "pairwise":
        op_kind = rng.choice(("addp", "smaxp", "umaxp", "sminp", "uminp"))
        tbl = {"addp": (0, 0b10111), "smaxp": (0, 0b10100), "umaxp": (1, 0b10100), "sminp": (0, 0b10101), "uminp": (1, 0b10101)}
        U, opc = tbl[op_kind]
        sz = rng.choice((0, 1, 2, 3) if (Q and op_kind == "addp") else (0, 1, 2))
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (opc << 11) | (1 << 10) | (vn << 5) | vd
        return w, op_kind

    if fam == "shift_imm":
        # shl (U=0,op=01010), sli (U=1,op=01010), sshr (U=0,op=00000), ushr (U=1,op=00000), sri (U=1,op=01000)
        op_kind = rng.choice(("shl", "sli", "sshr", "ushr", "sri"))
        # Choose lane width w in {8, 16, 32, 64} (64 only when Q=1)
        lane_w = rng.choice((8, 16, 32, 64) if Q else (8, 16, 32))
        if op_kind in ("shl", "sli"):
            sh = rng.randint(0, lane_w - 1)
            immh_immb = lane_w + sh
            U = 0 if op_kind == "shl" else 1
            opc = 0b01010
        else:
            sh = rng.randint(1, lane_w)
            immh_immb = 2 * lane_w - sh
            U = 0 if op_kind == "sshr" else 1
            opc = 0b01000 if op_kind == "sri" else 0b00000
        immh = (immh_immb >> 3) & 0xF
        immb = immh_immb & 0x7
        w = (Q << 30) | (U << 29) | (0b011110 << 23) | (immh << 19) | (immb << 16) | (opc << 11) | (1 << 10) | (vn << 5) | vd
        return w, f"{op_kind}_w{lane_w}"

    if fam == "shift_reg":
        # sshl (U=0,op=01000), ushl (U=1,op=01000)
        U = rng.choice((0, 1))
        sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b010001 << 10) | (vn << 5) | vd
        return w, "ushl" if U else "sshl"

    if fam == "compare":
        op_kind = rng.choice(("cmeq", "cmgt", "cmge", "cmhi", "cmhs", "cmtst"))
        tbl = {
            "cmgt": (0, 0b00110), "cmge": (0, 0b00111),
            "cmhi": (1, 0b00110), "cmhs": (1, 0b00111),
            "cmeq": (1, 0b10001), "cmtst": (0, 0b10001),
        }
        U, opc = tbl[op_kind]
        sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (opc << 11) | (1 << 10) | (vn << 5) | vd
        return w, op_kind

    if fam == "compare_zero":
        # cmgt #0 (U=0,op=01000), cmge #0 (U=1,op=01000), cmeq #0 (U=0,op=01001), cmle #0 (U=1,op=01001), cmlt #0 (U=0,op=01010)
        U, opc = rng.choice([(0, 0b01000), (1, 0b01000), (0, 0b01001), (1, 0b01001), (0, 0b01010)])
        sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (0b10000 << 17) | (opc << 12) | (0b10 << 10) | (vn << 5) | vd
        return w, "cmp_zero"

    if fam == "ext":
        imm4 = rng.randint(0, 15 if Q else 7)
        w = (Q << 30) | (0b101110000 << 21) | (vm << 16) | (imm4 << 11) | (vn << 5) | vd
        return w, f"ext_Q{Q}"

    if fam == "permute":
        # uzp1(001), trn1(010), zip1(011), uzp2(101), trn2(110), zip2(111)
        opc = rng.choice((1, 2, 3, 5, 6, 7))
        sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
        w = (Q << 30) | (0b001110 << 24) | (sz << 22) | (0 << 21) | (vm << 16) | (opc << 12) | (0b10 << 10) | (vn << 5) | vd
        return w, f"perm_{opc}"

    if fam == "rev":
        # rev64 (U=0,op=00000,sz=0,1,2), rev32 (U=1,op=00000,sz=0,1), rev16 (U=0,op=00001,sz=0)
        U, opc, sz = rng.choice([(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 0), (1, 0, 1), (0, 1, 0)])
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (0b10000 << 17) | (opc << 12) | (0b10 << 10) | (vn << 5) | vd
        return w, f"rev_U{U}_o{opc}"

    if fam == "dup_lane":
        # DUP Vd.<T>, Vn.<Ts>[index]
        sz = rng.choice((0, 1, 2, 3) if Q else (0, 1, 2))
        lane_cnt = 16 >> sz
        lane = rng.randint(0, lane_cnt - 1)
        imm5 = (lane << (sz + 1)) | (1 << sz)
        w = (Q << 30) | (0b001110000 << 21) | (imm5 << 16) | (0b000001 << 10) | (vn << 5) | vd
        return w, "dup_lane"

    if fam == "movi_mvni":
        # Valid AdvSIMD modified immediates: 32-bit LSL {0,8,16,24}, 16-bit LSL {0,8}, 32-bit MSL {8,16}, 8-bit
        kind = rng.choice(("movi_8b", "movi_16h", "movi_32s", "mvni_32s", "movi_msl", "mvni_msl"))
        imm8 = rng.choice((0, 1, 0x0F, 0x55, 0x80, 0xFF, rng.randint(0, 255)))
        abc = (imm8 >> 5) & 0x7
        defgh = imm8 & 0x1F
        if kind == "movi_8b":
            op, cmode = 0, 0b1110
        elif kind == "movi_16h":
            op, cmode = 0, rng.choice((0b1000, 0b1010))
        elif kind == "movi_32s":
            op, cmode = 0, rng.choice((0b0000, 0b0010, 0b0100, 0b0110))
        elif kind == "mvni_32s":
            op, cmode = 1, rng.choice((0b0000, 0b0010, 0b0100, 0b0110))
        elif kind == "movi_msl":
            op, cmode = 0, rng.choice((0b1100, 0b1101))
        else:
            op, cmode = 1, rng.choice((0b1100, 0b1101))
        w = (Q << 30) | (op << 29) | (0b0111100000 << 19) | (abc << 16) | (cmode << 12) | (0b01 << 10) | (defgh << 5) | vd
        return w, kind

    if fam == "widening_shll":
        # SSHLL/SSHLL2 (U=0), USHLL/USHLL2 (U=1); src_w in {8, 16, 32}, sh in [0, src_w - 1]
        U = rng.choice((0, 1))
        src_w = rng.choice((8, 16, 32))
        sh = rng.randint(0, src_w - 1)
        immh_immb = src_w + sh
        immh = (immh_immb >> 3) & 0xF
        immb = immh_immb & 0x7
        w = (Q << 30) | (U << 29) | (0b011110 << 23) | (immh << 19) | (immb << 16) | (0b101001 << 10) | (vn << 5) | vd
        return w, f"{'u' if U else 's'}shll{'2' if Q else ''}"

    if fam == "narrow_xtn":
        # XTN (Q=0) / XTN2 (Q=1): sz in {0, 1, 2}
        sz = rng.choice((0, 1, 2))
        w = (Q << 30) | (0b001110 << 24) | (sz << 22) | (0b100001001010 << 10) | (vn << 5) | vd
        return w, f"xtn{'2' if Q else ''}"

    if fam == "narrow_addhn":
        # ADDHN/ADDHN2 (op=0100), SUBHN/SUBHN2 (op=0110)
        opc = rng.choice((0b0100, 0b0110))
        sz = rng.choice((0, 1, 2))
        w = (Q << 30) | (0b001110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (opc << 12) | (0b00 << 10) | (vn << 5) | vd
        return w, f"{'add' if opc == 4 else 'sub'}hn{'2' if Q else ''}"

    if fam == "reduce_across":
        # UMAXV (U=1,op=01010), UMINV (U=1,op=11010), ADDV (U=0,op=11011), UADDLV (U=1,op=00011)
        op_kind = rng.choice(("umaxv", "uminv", "addv", "uaddlv"))
        tbl = {"umaxv": (1, 0b01010), "uminv": (1, 0b11010), "addv": (0, 0b11011), "uaddlv": (1, 0b00011)}
        U, opc = tbl[op_kind]
        sz = rng.choice((0, 1, 2) if Q else (0, 1))
        w = (Q << 30) | (U << 29) | (0b01110 << 24) | (sz << 22) | (0b11000 << 17) | (opc << 12) | (0b10 << 10) | (vn << 5) | vd
        return w, op_kind

    if fam == "tbl":
        # 1-register TBL (len=00, op=0) or TBX (len=00, op=1)
        is_tbx = rng.choice((0, 1))
        w = (Q << 30) | (0b001110000 << 21) | (vm << 16) | (0b000 << 13) | (is_tbx << 12) | (0b00 << 10) | (vn << 5) | vd
        return w, "tbx" if is_tbx else "tbl"

    if fam == "feat_aes":
        # AESE(4), AESD(5), AESMC(6), AESIMC(7)
        opc = rng.choice((4, 5, 6, 7))
        w = 0x4E280800 | (opc << 12) | (vn << 5) | vd
        return w, f"aes_{opc}"

    if fam == "feat_pmull":
        # PMULL/PMULL2 .8h (sz=00) or .1q (sz=11)
        sz = rng.choice((0, 3))
        w = (Q << 30) | (0b001110 << 24) | (sz << 22) | (1 << 21) | (vm << 16) | (0b111000 << 10) | (vn << 5) | vd
        return w, f"pmull{'2' if Q else ''}_sz{sz}"

    # FEAT_SHA3 (Apple Silicon M1 native!): EOR3, BCAX, RAX1, XAR
    sub = rng.choice(("eor3", "bcax", "rax1", "xar"))
    if sub == "eor3":
        w = 0xCE000000 | (vm << 16) | (va << 10) | (vn << 5) | vd
    elif sub == "bcax":
        w = 0xCE200000 | (vm << 16) | (va << 10) | (vn << 5) | vd
    elif sub == "rax1":
        w = 0xCE608C00 | (vm << 16) | (vn << 5) | vd
    else:  # xar
        imm6 = rng.randint(0, 63)
        w = 0xCE800000 | (vm << 16) | (imm6 << 10) | (vn << 5) | vd
    return w, sub


def batch_disassemble_neon(seqs: list[bytes]) -> list[list[tuple[int, str]]]:
    with tempfile.TemporaryDirectory(prefix="anc_neon_fuzz_", dir="/tmp") as td_s:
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
            ["/usr/bin/clang", "-arch", "arm64", "-march=armv8.4-a+crypto+sha3", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        out = subprocess.check_output(["/usr/bin/objdump", "-d", "--no-show-raw-insn", str(o_p)], text=True, env=env)

    res: list[list[tuple[int, str]]] = [[] for _ in range(len(seqs))]
    cur_idx = -1
    base_addr = -1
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
    raise RuntimeError(f"Non-concrete Z3 BV: {s}")


def _rand_edge_u128(rng: random.Random) -> int:
    if rng.random() < 0.25:
        return rng.choice([
            0,
            (1 << 128) - 1,
            0x80000000800000008000000080000000,
            0x7FFFFFFF7FFFFFFF7FFFFFFF7FFFFFFF,
            0x0102030405060708090A0B0C0D0E0F10,
            0xFF00FF00FF00FF00FF00FF00FF00FF00,
            0x00010002000300040005000600070008,
            0x80808080808080808080808080808080,
        ])
    return rng.getrandbits(128)


def main() -> int:
    ap = argparse.ArgumentParser(description="10,000-case raw-opcode M1 NEON & Crypto differential fuzzer")
    ap.add_argument("--n-cases", type=int, default=10000)
    ap.add_argument("--max-len", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/soundness_fuzz_neon_m1.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seqs: list[bytes] = []
    fams_list: list[list[str]] = []
    v_inputs: list[list[int]] = []

    for _ in range(args.n_cases):
        seq_len = rng.randint(1, max(1, args.max_len))
        words: list[int] = []
        fams: list[str] = []
        for _k in range(seq_len):
            w, fam = _gen_neon_word(rng)
            words.append(w)
            fams.append(fam)
        words.append(ARM64_RET_W)
        seqs.append(b"".join(struct.pack("<I", w) for w in words))
        fams_list.append(fams)
        v_inputs.append([_rand_edge_u128(rng) for _ in range(8)])

    t0 = time.perf_counter()
    dis_all = batch_disassemble_neon(seqs)
    t_dis = time.perf_counter() - t0

    counts = Counter()
    mismatches: dict[str, list[dict[str, Any]]] = {
        "neon_lifter": [],
        "mem_lifter": [],
        "region_lifter": [],
    }
    unsupported_by_err: dict[str, Counter[str]] = {
        "neon_lifter": Counter(),
        "mem_lifter": Counter(),
        "region_lifter": Counter(),
    }

    with M1DiffOracle() as oracle:
        for i, (raw, dis, fams, v_in) in enumerate(zip(seqs, dis_all, fams_list, v_inputs)):
            hw = oracle.execute(raw, v=v_in, has_ret=True)
            if not hw.ok or hw.crashed:
                counts["hw_crash"] += 1
                continue
            counts["hw_ok"] += 1

            bv_v = [z3.BitVecVal(val, 128) for val in v_in]
            dis_lines = [txt for _, txt in dis]

            # 1. neon_lifter (ALL 8 vector registers v0..v7)
            try:
                out_n = _eval_neon_symbolic(raw, bv_v, ret_regs=tuple(range(8)), dis_override=dis_lines)
                got_v = [_z3_bv_int(e) for e in out_n]
                if got_v != hw.v:
                    counts["neon_mismatch"] += 1
                    if len(mismatches["neon_lifter"]) < 30:
                        mismatches["neon_lifter"].append({
                            "idx": i, "fams": fams, "raw_hex": raw.hex(), "dis": dis_lines,
                            "v_diffs": {r: {"hw": f"0x{hw.v[r]:032x}", "got": f"0x{got_v[r]:032x}"} for r in range(8) if hw.v[r] != got_v[r]},
                            "v_in": [f"0x{x:032x}" for x in v_in],
                        })
                else:
                    counts["neon_exact"] += 1
            except Exception as exc:
                counts["neon_unsupported"] += 1
                unsupported_by_err["neon_lifter"][str(exc).split(":")[0][:60]] += 1

            # 2. region_lifter (body without final ret, ALL 8 vector registers v0..v7)
            try:
                st0 = _RegionState(
                    x=[_bv(0, 64)] * 32 + [_bv(0x30000100, 64)],
                    v=bv_v + [_bv(0, 128)] * 24,
                    flag_n=z3.BoolVal(False), flag_z=z3.BoolVal(False),
                    flag_c=z3.BoolVal(False), flag_v=z3.BoolVal(False),
                    mem=z3.K(z3.BitVecSort(64), _bv(0, 8)),
                )
                st_r = _exec_region(raw[:-4], st0, dis=dis[:-1])
                got_v = [_z3_bv_int(st_r.v[r]) for r in range(8)]
                if got_v != hw.v:
                    counts["region_mismatch"] += 1
                    if len(mismatches["region_lifter"]) < 30:
                        mismatches["region_lifter"].append({
                            "idx": i, "fams": fams, "raw_hex": raw.hex(), "dis": dis_lines,
                            "v_diffs": {r: {"hw": f"0x{hw.v[r]:032x}", "got": f"0x{got_v[r]:032x}"} for r in range(8) if hw.v[r] != got_v[r]},
                            "v_in": [f"0x{x:032x}" for x in v_in],
                        })
                else:
                    counts["region_exact"] += 1
            except Exception as exc:
                counts["region_unsupported"] += 1
                unsupported_by_err["region_lifter"][str(exc).split(":")[0][:60]] += 1

            # 3. mem_lifter (ALL 8 vector registers v0..v7)
            try:
                dummy = [_bv(0, 8)] * BUF_SIZE
                res_m = _eval_mem64_paths(
                    raw, dummy, dummy, _bv(0, 64), _bv(0, 64),
                    init_v_override=bv_v + [_bv(0, 128)] * 24,
                    dis_override=dis,
                )
                st_m = res_m["paths"][0]
                got_v = [_z3_bv_int(st_m.v[r]) for r in range(8)]
                if got_v != hw.v:
                    counts["mem_mismatch"] += 1
                    if len(mismatches["mem_lifter"]) < 30:
                        mismatches["mem_lifter"].append({
                            "idx": i, "fams": fams, "raw_hex": raw.hex(), "dis": dis_lines,
                            "v_diffs": {r: {"hw": f"0x{hw.v[r]:032x}", "got": f"0x{got_v[r]:032x}"} for r in range(8) if hw.v[r] != got_v[r]},
                            "v_in": [f"0x{x:032x}" for x in v_in],
                        })
                else:
                    counts["mem_exact"] += 1
            except Exception as exc:
                counts["mem_unsupported"] += 1
                unsupported_by_err["mem_lifter"][str(exc).split(":")[0][:60]] += 1

    report = {
        "n_cases": args.n_cases,
        "disasm_s": round(t_dis, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "counts": dict(counts),
        "mismatches": mismatches,
        "unsupported_top": {k: v.most_common(10) for k, v in unsupported_by_err.items()},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== M1 RAW-OPCODE NEON & CRYPTO DIFFERENTIAL FUZZ ({args.n_cases} sequences in {report['elapsed_s']}s) ===")
    print(json.dumps(report["counts"], indent=2))
    for lifter, mms in mismatches.items():
        if mms:
            print(f"\n[{lifter}] MISMATCHES ({len(mms)} sampled):")
            for m in mms[:6]:
                print(" ", json.dumps(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
