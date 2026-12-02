"""Deterministic Canonical ARM64 Assembly Parser & Exact Bit-Encoder (`mlx_compiler/arm64_asm_encoder.py`).

Implements Direction #10 (Split Neural Synthesis):
  Neural model emits canonical ARM64 assembly (e.g. inside `<asm>...</asm>` or plain lines)
  instead of guessing raw 32-bit hex bitfields (`N/immr/imms` logical immediates, `w`-vs-`x`
  `sf` bits, shift `immr`/`imms`, or PC-relative branch offsets). This module deterministically
  sanitizes, canonicalizes, and encodes that assembly into exact little-endian ARM64 machine
  code (`bytes` + `u32_words`).

Encoding strategy:
  1. Pure-Python fast path for common straight-line scalar leaf instructions (including an
     exact ARMv8-A `(N, immr, imms)` logical-immediate bitmask encoder, `mov`/`movz`/`movn`/
     `movk`, `add`/`sub`/`adds`/`subs`/`cmp`/`cmn`, `and`/`orr`/`eor`/`tst`, shifts, `csel`/
     `cset`/`csinc`/`csinv`/`csneg`, `mul`/`madd`/`msub`/`umulh`, `rev`/`rev16`/`clz`, `ret`).
  2. Automatic exact fallback to the LLVM/Clang integrated ARM64 assembler (`clang -x assembler
     -target arm64-apple-macos -c`) with an in-memory LRU cache for labels, branches, `ccmp`,
     bitfield aliases, NEON SIMD, and memory instructions — guaranteeing 100% ISA accuracy.
  3. Zero-trust: encoded machine code is strictly a candidate; downstream callers MUST prove
     equivalence via `verifier/arm64_lifter.py` / `verifier/recheck_obj.py` (`Z3 + Bitwuzla`).
"""

from __future__ import annotations

import functools
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# ARMv8-A exact logical immediate encoder (AArch64 Bitmask Immediates)
# ---------------------------------------------------------------------------

def _ror_bits(val: int, shift: int, width: int) -> int:
    shift %= width
    mask = (1 << width) - 1
    return ((val >> shift) | (val << (width - shift))) & mask


def encode_logical_immediate(val: int, is_64bit: bool) -> tuple[int, int, int] | None:
    """Encode an ARMv8-A bitmask immediate into `(N, immr, imms)` or return `None`."""
    width = 64 if is_64bit else 32
    mask = (1 << width) - 1
    v = val & mask
    if v == 0 or v == mask:
        return None

    # Find smallest repeating element size e in {2, 4, 8, 16, 32, 64}
    size = width
    while size > 2:
        half = size // 2
        half_mask = (1 << half) - 1
        if (v & half_mask) == ((v >> half) & half_mask):
            v &= half_mask
            size = half
        else:
            break

    elem_mask = (1 << size) - 1
    v &= elem_mask
    if v == 0 or v == elem_mask:
        return None

    # Rotate right until MSB is 0 and LSB is 1 so ones form a contiguous low run
    rot = None
    for r in range(size):
        cand = _ror_bits(v, r, size)
        if (cand & 1) == 1 and ((cand >> (size - 1)) & 1) == 0:
            # Verify cand == (1 << ones) - 1
            if (cand & (cand + 1)) == 0:
                rot = r
                ones = cand.bit_length()
                break
    if rot is None:
        return None

    # Note: decoding rotates `(1<<ones)-1` RIGHT by `immr`.
    # We rotated `v` RIGHT by `rot` to get `(1<<ones)-1`, so `v = ROR((1<<ones)-1, -rot)`.
    immr = (-rot) % size
    if size == 64:
        n_bit = 1
        imms = ones - 1
    else:
        n_bit = 0
        # Top bits encode ~(2*size - 1) within 6 bits, low bits encode (ones - 1)
        imms = ((~(size * 2 - 1)) & 0x3F) | (ones - 1)
    return (n_bit, immr, imms)


# ---------------------------------------------------------------------------
# Pure-Python fast encoder for core scalar ARM64 leaf instructions
# ---------------------------------------------------------------------------

_COND_CODES: dict[str, int] = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE, "nv": 0xF,
}

_SHIFT_CODES: dict[str, int] = {"lsl": 0, "lsr": 1, "asr": 2, "ror": 3}


def _parse_reg(tok: str, *, allow_sp: bool = False) -> tuple[int, int] | None:
    """Parse `x0..x30/xzr/sp` or `w0..w30/wzr/wsp` -> `(sf, reg_num)`."""
    t = tok.strip().lower()
    if t == "xzr":
        return (1, 31)
    if t == "wzr":
        return (0, 31)
    if allow_sp and t == "sp":
        return (1, 31)
    if allow_sp and t == "wsp":
        return (0, 31)
    if len(t) >= 2 and t[0] in ("x", "w") and t[1:].isdigit():
        num = int(t[1:])
        if 0 <= num <= 30:
            return (1 if t[0] == "x" else 0, num)
    return None


def _parse_imm(tok: str) -> int | None:
    t = tok.strip()
    if t.startswith("#"):
        t = t[1:].strip()
    try:
        return int(t, 0)
    except ValueError:
        return None


def _encode_add_sub_imm(sf: int, op: int, s: int, rd: int, rn: int, imm: int, sh: int = 0) -> int | None:
    if sh not in (0, 1) or not (0 <= imm <= 0xFFF):
        return None
    return (sf << 31) | (op << 30) | (s << 29) | (0b100010 << 23) | (sh << 22) | (imm << 10) | (rn << 5) | rd


def _encode_add_sub_reg(sf: int, op: int, s: int, rd: int, rn: int, rm: int, shift: int = 0, imm6: int = 0) -> int | None:
    if shift not in (0, 1, 2) or not (0 <= imm6 < (64 if sf else 32)):
        return None
    return (sf << 31) | (op << 30) | (s << 29) | (0b01011 << 24) | (shift << 22) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd


def _encode_logical_reg(sf: int, opc: int, n_inv: int, rd: int, rn: int, rm: int, shift: int = 0, imm6: int = 0) -> int | None:
    if shift not in (0, 1, 2, 3) or not (0 <= imm6 < (64 if sf else 32)):
        return None
    return (sf << 31) | (opc << 29) | (0b01010 << 24) | (shift << 22) | (n_inv << 21) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd


def _encode_logical_imm(sf: int, opc: int, rd: int, rn: int, imm: int) -> int | None:
    enc = encode_logical_immediate(imm, bool(sf))
    if enc is None:
        return None
    n_bit, immr, imms = enc
    return (sf << 31) | (opc << 29) | (0b100100 << 23) | (n_bit << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd


def _encode_mov_wide(sf: int, opc: int, rd: int, imm16: int, shift: int = 0) -> int | None:
    if shift not in (0, 16, 32, 48):
        return None
    if not sf and shift >= 32:
        return None
    if not (0 <= imm16 <= 0xFFFF):
        return None
    hw = shift // 16
    return (sf << 31) | (opc << 29) | (0b100101 << 23) | (hw << 21) | (imm16 << 5) | rd


def encode_single_instruction_fast(line: str) -> int | None:
    """Fast pure-Python encoder for common straight-line scalar ARM64 instructions.

    Returns the 32-bit unsigned instruction word, or `None` to delegate to the exact
    LLVM/Clang integrated assembler fallback.
    """
    s = line.strip()
    if not s:
        return None
    parts = s.split(None, 1)
    mnem = parts[0].lower()
    ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []

    if mnem == "ret" and not ops:
        return 0xD65F03C0
    if mnem == "nop" and not ops:
        return 0xD503201F

    # Single-source data processing: rev, rev16, rev32, rbit, clz, cls
    if mnem in ("rbit", "rev16", "rev32", "rev", "clz", "cls") and len(ops) == 2:
        rd_p, rn_p = _parse_reg(ops[0]), _parse_reg(ops[1])
        if rd_p and rn_p and rd_p[0] == rn_p[0]:
            sf, rd, rn = rd_p[0], rd_p[1], rn_p[1]
            if mnem == "rev32" and sf == 0:
                return None
            op_map = {
                "rbit": 0b000000,
                "rev16": 0b000001,
                "rev32": 0b000010,
                "rev": 0b000011 if sf else 0b000010,
                "clz": 0b000100,
                "cls": 0b000101,
            }
            return (sf << 31) | 0x5AC00000 | (op_map[mnem] << 10) | (rn << 5) | rd

    # mov / movz / movn / movk
    if mnem in ("movz", "movn", "movk") and len(ops) in (2, 3):
        rd_p = _parse_reg(ops[0])
        imm = _parse_imm(ops[1])
        sh = 0
        if len(ops) == 3:
            sp = ops[2].lower().split()
            if len(sp) != 2 or sp[0] != "lsl":
                return None
            sh = _parse_imm(sp[1])
            if sh is None:
                return None
        if rd_p and imm is not None:
            opc = {"movn": 0, "movz": 2, "movk": 3}[mnem]
            return _encode_mov_wide(rd_p[0], opc, rd_p[1], imm, sh)

    if mnem == "mov" and len(ops) == 2:
        rd_p = _parse_reg(ops[0])
        rm_p = _parse_reg(ops[1])
        if rd_p and rm_p and rd_p[0] == rm_p[0]:
            # ORR Rd, XZR, Rm
            return _encode_logical_reg(rd_p[0], 1, 0, rd_p[1], 31, rm_p[1])
        imm = _parse_imm(ops[1])
        if rd_p and imm is not None:
            sf, rd = rd_p
            mask = (1 << (64 if sf else 32)) - 1
            uval = imm & mask
            # Try MOVZ across 16-bit chunks
            for sh in (0, 16, 32, 48) if sf else (0, 16):
                if (uval & ~(0xFFFF << sh)) == 0:
                    return _encode_mov_wide(sf, 2, rd, (uval >> sh) & 0xFFFF, sh)
            # Try MOVN across 16-bit chunks
            inv = (~uval) & mask
            for sh in (0, 16, 32, 48) if sf else (0, 16):
                if (inv & ~(0xFFFF << sh)) == 0:
                    return _encode_mov_wide(sf, 0, rd, (inv >> sh) & 0xFFFF, sh)
            # Try bitmask immediate (ORR Rd, XZR, #imm)
            return _encode_logical_imm(sf, 1, rd, 31, uval)

    # mvn Rd, Rm
    if mnem == "mvn" and len(ops) == 2:
        rd_p, rm_p = _parse_reg(ops[0]), _parse_reg(ops[1])
        if rd_p and rm_p and rd_p[0] == rm_p[0]:
            return _encode_logical_reg(rd_p[0], 1, 1, rd_p[1], 31, rm_p[1])

    # neg / negs Rd, Rm
    if mnem in ("neg", "negs") and len(ops) == 2:
        rd_p, rm_p = _parse_reg(ops[0]), _parse_reg(ops[1])
        if rd_p and rm_p and rd_p[0] == rm_p[0]:
            return _encode_add_sub_reg(rd_p[0], 1, 1 if mnem == "negs" else 0, rd_p[1], 31, rm_p[1])

    # add / adds / sub / subs
    if mnem in ("add", "adds", "sub", "subs") and len(ops) in (3, 4):
        op = 1 if mnem.startswith("sub") else 0
        s_bit = 1 if mnem.endswith("s") else 0
        rd_p = _parse_reg(ops[0], allow_sp=(s_bit == 0))
        rn_p = _parse_reg(ops[1], allow_sp=True)
        if rd_p and rn_p and rd_p[0] == rn_p[0]:
            sf, rd, rn = rd_p[0], rd_p[1], rn_p[1]
            imm = _parse_imm(ops[2])
            if imm is not None:
                sh = 0
                if len(ops) == 4:
                    sp = ops[3].lower().split()
                    if len(sp) == 2 and sp[0] == "lsl" and _parse_imm(sp[1]) == 12:
                        sh = 1
                    else:
                        return None
                if imm < 0 and len(ops) == 3:
                    op ^= 1
                    imm = -imm
                return _encode_add_sub_imm(sf, op, s_bit, rd, rn, imm, sh)
            rm_p = _parse_reg(ops[2])
            if rm_p and rm_p[0] == sf and ops[0].lower() not in ("sp", "wsp") and ops[1].lower() not in ("sp", "wsp"):
                shift_code, shift_amt = 0, 0
                if len(ops) == 4:
                    sp = ops[3].lower().split()
                    if len(sp) != 2 or sp[0] not in ("lsl", "lsr", "asr"):
                        return None
                    shift_code = _SHIFT_CODES[sp[0]]
                    shift_amt = _parse_imm(sp[1])
                    if shift_amt is None:
                        return None
                return _encode_add_sub_reg(sf, op, s_bit, rd, rn, rm_p[1], shift_code, shift_amt)

    # cmp / cmn
    if mnem in ("cmp", "cmn") and len(ops) in (2, 3):
        op = 1 if mnem == "cmp" else 0
        rn_p = _parse_reg(ops[0], allow_sp=True)
        if rn_p:
            sf, rn = rn_p
            imm = _parse_imm(ops[1])
            if imm is not None:
                sh = 0
                if len(ops) == 3:
                    sp = ops[2].lower().split()
                    if len(sp) == 2 and sp[0] == "lsl" and _parse_imm(sp[1]) == 12:
                        sh = 1
                    else:
                        return None
                if imm < 0 and len(ops) == 2:
                    op ^= 1
                    imm = -imm
                return _encode_add_sub_imm(sf, op, 1, 31, rn, imm, sh)
            rm_p = _parse_reg(ops[1])
            if rm_p and rm_p[0] == sf and ops[0].lower() not in ("sp", "wsp"):
                shift_code, shift_amt = 0, 0
                if len(ops) == 3:
                    sp = ops[2].lower().split()
                    if len(sp) != 2 or sp[0] not in ("lsl", "lsr", "asr"):
                        return None
                    shift_code = _SHIFT_CODES[sp[0]]
                    shift_amt = _parse_imm(sp[1])
                    if shift_amt is None:
                        return None
                return _encode_add_sub_reg(sf, op, 1, 31, rn, rm_p[1], shift_code, shift_amt)

    # Logical: and / ands / orr / eor / bic / bics / orn / eon
    if mnem in ("and", "ands", "orr", "eor", "bic", "bics", "orn", "eon") and len(ops) in (3, 4):
        opc_map = {"and": (0, 0), "bic": (0, 1), "orr": (1, 0), "orn": (1, 1),
                   "eor": (2, 0), "eon": (2, 1), "ands": (3, 0), "bics": (3, 1)}
        opc, n_inv = opc_map[mnem]
        rd_p, rn_p = _parse_reg(ops[0]), _parse_reg(ops[1])
        if rd_p and rn_p and rd_p[0] == rn_p[0]:
            sf, rd, rn = rd_p[0], rd_p[1], rn_p[1]
            if len(ops) == 3 and n_inv == 0:
                imm = _parse_imm(ops[2])
                if imm is not None:
                    return _encode_logical_imm(sf, opc, rd, rn, imm)
            rm_p = _parse_reg(ops[2])
            if rm_p and rm_p[0] == sf:
                shift_code, shift_amt = 0, 0
                if len(ops) == 4:
                    sp = ops[3].lower().split()
                    if len(sp) != 2 or sp[0] not in _SHIFT_CODES:
                        return None
                    shift_code = _SHIFT_CODES[sp[0]]
                    shift_amt = _parse_imm(sp[1])
                    if shift_amt is None:
                        return None
                return _encode_logical_reg(sf, opc, n_inv, rd, rn, rm_p[1], shift_code, shift_amt)

    # tst Rn, Rm/#imm
    if mnem == "tst" and len(ops) == 2:
        rn_p = _parse_reg(ops[0])
        if rn_p:
            sf, rn = rn_p
            imm = _parse_imm(ops[1])
            if imm is not None:
                return _encode_logical_imm(sf, 3, 31, rn, imm)
            rm_p = _parse_reg(ops[1])
            if rm_p and rm_p[0] == sf:
                return _encode_logical_reg(sf, 3, 0, 31, rn, rm_p[1])

    # Shifts (reg & imm): lsl, lsr, asr, ror
    if mnem in ("lsl", "lsr", "asr", "ror") and len(ops) == 3:
        rd_p, rn_p = _parse_reg(ops[0]), _parse_reg(ops[1])
        if rd_p and rn_p and rd_p[0] == rn_p[0]:
            sf, rd, rn = rd_p[0], rd_p[1], rn_p[1]
            width = 64 if sf else 32
            imm = _parse_imm(ops[2])
            if imm is not None and 0 <= imm < width:
                if mnem == "lsl":
                    immr = (-imm) % width
                    imms = width - 1 - imm
                    return (sf << 31) | (0b10100110 << 23) | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
                if mnem == "lsr":
                    return (sf << 31) | (0b10100110 << 23) | (sf << 22) | (imm << 16) | ((width - 1) << 10) | (rn << 5) | rd
                if mnem == "asr":
                    return (sf << 31) | (0b00100110 << 23) | (sf << 22) | (imm << 16) | ((width - 1) << 10) | (rn << 5) | rd
                if mnem == "ror":
                    # EXTR Rd, Rn, Rn, #imm
                    return (sf << 31) | (0b00100111 << 23) | (sf << 22) | (rn << 16) | (imm << 10) | (rn << 5) | rd
            rm_p = _parse_reg(ops[2])
            if rm_p and rm_p[0] == sf:
                op2 = {"lsl": 0b001000, "lsr": 0b001001, "asr": 0b001010, "ror": 0b001011}[mnem]
                return (sf << 31) | (0b0011010110 << 21) | (rm_p[1] << 16) | (op2 << 10) | (rn << 5) | rd

    # Conditional select: csel, csinc, csinv, csneg, cset, csetm
    if mnem in ("csel", "csinc", "csinv", "csneg") and len(ops) == 4:
        rd_p, rn_p, rm_p = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        cond = _COND_CODES.get(ops[3].lower())
        if rd_p and rn_p and rm_p and cond is not None and rd_p[0] == rn_p[0] == rm_p[0]:
            sf = rd_p[0]
            op, o2 = {"csel": (0, 0), "csinc": (0, 1), "csinv": (1, 0), "csneg": (1, 1)}[mnem]
            return (sf << 31) | (op << 30) | (0b011010100 << 21) | (rm_p[1] << 16) | (cond << 12) | (o2 << 10) | (rn_p[1] << 5) | rd_p[1]

    if mnem in ("cset", "csetm") and len(ops) == 2:
        rd_p = _parse_reg(ops[0])
        cond = _COND_CODES.get(ops[1].lower())
        if rd_p and cond is not None and cond < 0xE:
            inv_cond = cond ^ 1
            op, o2 = (0, 1) if mnem == "cset" else (1, 0)
            return (rd_p[0] << 31) | (op << 30) | (0b011010100 << 21) | (31 << 16) | (inv_cond << 12) | (o2 << 10) | (31 << 5) | rd_p[1]

    # Multiply / divide: mul, madd, msub, umulh, smulh, udiv, sdiv
    if mnem == "mul" and len(ops) == 3:
        rd_p, rn_p, rm_p = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        if rd_p and rn_p and rm_p and rd_p[0] == rn_p[0] == rm_p[0]:
            return (rd_p[0] << 31) | (0b0011011000 << 21) | (rm_p[1] << 16) | (31 << 10) | (rn_p[1] << 5) | rd_p[1]

    if mnem in ("madd", "msub") and len(ops) == 4:
        rd_p, rn_p, rm_p, ra_p = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2]), _parse_reg(ops[3])
        if rd_p and rn_p and rm_p and ra_p and rd_p[0] == rn_p[0] == rm_p[0] == ra_p[0]:
            o0 = 1 if mnem == "msub" else 0
            return (rd_p[0] << 31) | (0b0011011000 << 21) | (rm_p[1] << 16) | (o0 << 15) | (ra_p[1] << 10) | (rn_p[1] << 5) | rd_p[1]

    if mnem in ("umulh", "smulh") and len(ops) == 3:
        rd_p, rn_p, rm_p = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        if rd_p and rn_p and rm_p and rd_p[0] == rn_p[0] == rm_p[0] == 1:
            u = 1 if mnem == "umulh" else 0
            return (1 << 31) | (0b00110111 << 23) | (u << 23) | (0b10 << 21) | (rm_p[1] << 16) | (31 << 10) | (rn_p[1] << 5) | rd_p[1]

    if mnem in ("udiv", "sdiv") and len(ops) == 3:
        rd_p, rn_p, rm_p = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        if rd_p and rn_p and rm_p and rd_p[0] == rn_p[0] == rm_p[0]:
            op2 = 0b000011 if mnem == "sdiv" else 0b000010
            return (rd_p[0] << 31) | (0b0011010110 << 21) | (rm_p[1] << 16) | (op2 << 10) | (rn_p[1] << 5) | rd_p[1]

    return None


# ---------------------------------------------------------------------------
# Canonical ARM64 assembly extraction & sanitization
# ---------------------------------------------------------------------------

_OBJDUMP_BRANCH_RE = re.compile(
    r"^(b(?:\.[a-z]+)?|cbz|cbnz|tbz|tbnz)\s+(.*?)0x([0-9a-fA-F]+)(?:\s*<([^>]+)>)?\s*$",
    re.IGNORECASE,
)


def extract_asm_block(text: str) -> str:
    """Extract canonical ARM64 assembly from `<asm>...</asm>`, fenced code block, or raw text."""
    if not text:
        return ""
    s = text.strip()
    m = re.search(r"<asm>\s*(.*?)\s*</asm>", s, re.S | re.I)
    if m:
        s = m.group(1).strip()
    elif "```" in s:
        parts = s.split("```")
        if len(parts) >= 3:
            body = parts[1]
            body = re.sub(r"^[a-zA-Z0-9_+-]+\n", "", body.lstrip("\r\n"))
            s = body.strip()
        else:
            s = s.replace("```", "").strip()
    # Strip any duplicated/stray <asm> or </asm> tags
    s = re.sub(r"</?asm>", "", s, flags=re.I).strip()
    return s


def canonicalize_arm64_asm(asm_text: str) -> list[str]:
    """Sanitize LLM or objdump ARM64 assembly into clean, assembler-ready lines.

    Handles:
      - Stripping `; ...`, `// ...`, `@ ...` comments and leading hex address prefixes (`0: ...`)
      - Dropping stray assembler directives (`.text`, `.globl`, `.align`, etc.)
      - Converting objdump branch targets (`b.gt 0x76c <_fn+0x3c>`) into local labels (`.L_off_...`)
      - Preserving explicit user labels (`L1:`, `.L0:`, `done:`)
    """
    raw_lines = extract_asm_block(asm_text).splitlines()
    cleaned: list[str] = []
    for ln in raw_lines:
        # Strip inline comments (`;` or `//`)
        ln = re.split(r";|//", ln, maxsplit=1)[0].strip()
        if not ln:
            continue
        # Strip optional leading index/address like `0:` or `0000000000000004: 5ac00400  rev16 w0, w0`
        ln = re.sub(r"^\s*[0-9a-fA-F]{1,16}:\s+(?:[0-9a-fA-F]{8}\s+)?", "", ln)
        # Strip leading numbered line prefix like `[0]` or `0.` from CEGIS prompts
        ln = re.sub(r"^\[\d+\]\s*", "", ln)
        if not ln:
            continue
        # Skip assembler directives except local labels `.L...:`
        if ln.startswith(".") and not ln.endswith(":"):
            continue
        # Normalize whitespace
        cleaned.append(re.sub(r"\s+", " ", ln).strip())

    if not cleaned:
        return []

    # Check if objdump `<sym+0xNN>` targets appear; if so, map instruction indices to `.L_i` labels
    has_objdump_targets = any(
        _OBJDUMP_BRANCH_RE.match(ln) and "<" in ln for ln in cleaned
    )
    if has_objdump_targets:
        # Compute instruction byte offset assuming each non-label line is 4 bytes
        insn_lines = [ln for ln in cleaned if not ln.endswith(":")]
        label_offsets: set[int] = set()
        rewritten: list[str] = []
        for idx, ln in enumerate(insn_lines):
            m = _OBJDUMP_BRANCH_RE.match(ln)
            if m and m.group(4):
                sym_expr = m.group(4)
                off_m = re.search(r"\+0x([0-9a-fA-F]+)$", sym_expr)
                tgt_off = int(off_m.group(1), 16) if off_m else 0
                if tgt_off % 4 == 0 and 0 <= tgt_off // 4 <= len(insn_lines):
                    label_offsets.add(tgt_off // 4)
                    rewritten.append(f"{m.group(1)} {m.group(2)}.L_tgt_{tgt_off // 4}")
                    continue
            rewritten.append(ln)
        final_lines: list[str] = []
        for idx, ln in enumerate(rewritten):
            if idx in label_offsets:
                final_lines.append(f".L_tgt_{idx}:")
            final_lines.append(ln)
        if len(rewritten) in label_offsets:
            final_lines.append(f".L_tgt_{len(rewritten)}:")
        return final_lines

    return cleaned


# ---------------------------------------------------------------------------
# Exact LLVM/Clang integrated assembler fallback (sandbox-safe on macOS)
# ---------------------------------------------------------------------------

def _clang_env() -> dict[str, str]:
    env = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    env.setdefault("TMPDIR", "/tmp")
    return env


def _extract_macho_text(obj_bytes: bytes) -> bytes | None:
    """Extract raw `__TEXT,__text` bytes from a 64-bit Mach-O relocatable `.o`."""
    if len(obj_bytes) < 32 or struct.unpack_from("<I", obj_bytes, 0)[0] != 0xFEEDFACF:
        return None
    ncmds = struct.unpack_from("<I", obj_bytes, 16)[0]
    off = 32
    for _ in range(ncmds):
        if off + 8 > len(obj_bytes):
            break
        cmd, cmdsize = struct.unpack_from("<II", obj_bytes, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            nsects = struct.unpack_from("<I", obj_bytes, off + 64)[0]
            soff = off + 72
            for _ in range(nsects):
                sectname = obj_bytes[soff : soff + 16].split(b"\x00", 1)[0].decode("ascii", "ignore")
                segname = obj_bytes[soff + 16 : soff + 32].split(b"\x00", 1)[0].decode("ascii", "ignore")
                if segname == "__TEXT" and sectname == "__text":
                    size = struct.unpack_from("<Q", obj_bytes, soff + 40)[0]
                    fileoff = struct.unpack_from("<I", obj_bytes, soff + 48)[0]
                    return obj_bytes[fileoff : fileoff + size]
                soff += 80
        off += cmdsize
    return None


@functools.lru_cache(maxsize=4096)
def _assemble_via_clang_cached(asm_src: str) -> tuple[bytes | None, str | None]:
    """Assemble canonical ARM64 assembly via Apple Clang integrated assembler."""
    src = ".text\n.p2align 2\n" + asm_src + "\n"
    from verifier.toolchain import find_clang

    with tempfile.TemporaryDirectory(prefix="anc_asm_") as td:
        s_path = Path(td) / "cand.s"
        o_path = Path(td) / "cand.o"
        s_path.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [
                find_clang(),
                "-x", "assembler",
                "-target", "arm64-apple-macos",
                "-c", str(s_path),
                "-o", str(o_path),
            ],
            capture_output=True,
            text=True,
            env=_clang_env(),
            timeout=10,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "clang_assemble_failed").strip()
            return (None, err[:400])
        raw = _extract_macho_text(o_path.read_bytes())
        if not raw or (len(raw) % 4) != 0:
            return (None, "empty_or_unaligned_text_section")
        return (raw, None)


@dataclass
class EncodeResult:
    ok: bool
    raw: bytes
    u32_words: str
    backend: str  # "fast_python" | "clang" | "error"
    lines: list[str]
    error: str | None = None


def encode_arm64_asm(asm_text: str, *, require_ret: bool = False) -> EncodeResult:
    """Deterministically encode canonical ARM64 assembly into exact machine code."""
    lines = canonicalize_arm64_asm(asm_text)
    if not lines:
        return EncodeResult(False, b"", "", "error", [], "empty_asm")

    # Fast pure-Python path if there are no labels/branches and every line matches
    has_label = any(ln.endswith(":") for ln in lines)
    if not has_label:
        words: list[int] = []
        fast_ok = True
        for ln in lines:
            w = encode_single_instruction_fast(ln)
            if w is None:
                fast_ok = False
                break
            words.append(w)
        if fast_ok and words:
            if require_ret and 0xD65F03C0 not in words:
                return EncodeResult(False, b"", "", "error", lines, "no_ret")
            raw = b"".join(struct.pack("<I", w) for w in words)
            u32 = " ".join(f"{w:08x}" for w in words)
            return EncodeResult(True, raw, u32, "fast_python", lines)

    # Exact LLVM/Clang integrated assembler fallback
    raw, err = _assemble_via_clang_cached("\n".join(lines))
    if raw is None:
        return EncodeResult(False, b"", "", "error", lines, err or "assemble_failed")
    words = [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 4)]
    if require_ret and 0xD65F03C0 not in words:
        return EncodeResult(False, b"", "", "error", lines, "no_ret")
    u32 = " ".join(f"{w:08x}" for w in words)
    return EncodeResult(True, raw, u32, "clang", lines)


def format_split_asm_prompt(row: dict[str, Any], task: str = "x86_to_arm64") -> list[dict[str, str]]:
    """Build a split-synthesis prompt asking ONLY for canonical ARM64 assembly inside `<asm>...</asm>`."""
    sys_msg = (
        "You are an Apple Silicon ARM64 compiler. Emit ONLY valid, compact, branchless-when-possible "
        "ARM64 assembly ending in `ret` inside <asm>...</asm> tags (ABI: uint64_t fn(x0..x5) -> x0). "
        "Do NOT output hex bytes or explanations."
    )
    if task == "spec_to_arm64" and row.get("seen_prompt"):
        user = f"ABI: arm64-u64-reg (x0..x5 -> x0)\nSpec: {row['seen_prompt']}\nEmit <asm>...</asm>:"
    else:
        user = (
            "ABI: arm64-u64-reg (x0..x5 -> x0)\n"
            f"x86_64 asm:\n{row.get('x86_64_asm', '').strip()}\n"
            "Emit <asm>...</asm>:"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def format_z3_xor_diff_repair_prompt(
    row: dict[str, Any],
    prev_lines: list[str],
    z3_result: dict[str, Any],
    *,
    encode_error: str | None = None,
    task: str = "x86_to_arm64",
) -> list[dict[str, str]]:
    """Build a CEGIS round-N repair prompt with numbered canonical asm and exact Z3 `xor_diff`."""
    sys_msg = (
        "You are an Apple Silicon ARM64 CEGIS compiler. Fix the ARM64 assembly draft using the "
        "exact Z3 formal counterexample (expected vs actual and xor_diff). Emit ONLY the corrected "
        "ARM64 assembly ending in `ret` inside <asm>...</asm> tags."
    )
    numbered = "\n".join(f"[{i}] {ln}" for i, ln in enumerate(prev_lines)) if prev_lines else "(empty)"
    if encode_error:
        obs = f"ASSEMBLER_ERROR: {encode_error}"
    else:
        ce = z3_result.get("counterexample") or {}
        if ce and "expected" in ce and "actual" in ce:
            exp = int(ce["expected"]) & 0xFFFFFFFFFFFFFFFF
            act = int(ce["actual"]) & 0xFFFFFFFFFFFFFFFF
            xd = exp ^ act
            inps = ce.get("inputs") or []
            inp_str = ", ".join(f"x{i}=0x{int(v) & 0xFFFFFFFFFFFFFFFF:x}" for i, v in enumerate(inps[:6]))
            obs = (
                f"Z3_COUNTEREXAMPLE:\n"
                f"  inputs: {inp_str}\n"
                f"  expected_x0: 0x{exp:016x}\n"
                f"  actual_x0:   0x{act:016x}\n"
                f"  xor_diff:    0x{xd:016x}"
            )
        else:
            obs = f"Z3_STATUS: {z3_result.get('status', 'unknown')} ({z3_result.get('reason', '')})"

    if task == "spec_to_arm64" and row.get("seen_prompt"):
        src = f"Spec: {row['seen_prompt']}"
    else:
        src = f"x86_64 asm:\n{row.get('x86_64_asm', '').strip()}"

    user = (
        f"ABI: arm64-u64-reg (x0..x5 -> x0)\n{src}\n\n"
        f"Previous ARM64 draft:\n{numbered}\n\n{obs}\n\n"
        "Emit the fixed <asm>...</asm>:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]

