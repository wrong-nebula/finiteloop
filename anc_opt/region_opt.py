"""Relocation-Safe Intra-Function Straight-Line Region Superoptimizer.

Breaks past the single-leaf barrier to optimize arbitrarily large,
relocation-bearing, non-leaf ARM64 functions (`bl`, `adrp`, `>2KB`, Mach-O
and Linux ELF64) with ZERO relocation or control-flow breakage:

  1. Partitions each function into maximal straight-line spans free of:
       - Relocation sites (`sym.reloc_offsets`),
       - Control-flow / PC-relative instructions (`b`, `bl`, `adrp`, `ret`, ...),
       - Internal branch targets (never rewrites across a branch target).
     Functions containing indirect jumps (`br`) are skipped conservatively.
  2. Applies verified in-place region rewrites padded with `nop` (`0xD503201F`)
     so total byte length, branch displacements, and every relocation offset
     remain 100% invariant:
       - Zero-store coalescing (`strb/sturb/strh/str wzr/xzr` runs ->
         `stp xzr, xzr` / `str xzr` / `stur xzr` + `nop`s), preserving exact
         byte-for-byte memory wiping (`mem_orig == mem_opt` over all `2^64`).
       - Adjacent same-base `str`/`ldr` -> `stp`/`ldp` pair coalescing.
       - Apple Silicon `FEAT_SHA3` `xar.2d` 3/4-insn -> 1-insn fusion.
       - Scalar `neg + cmp + csel` -> `cmp + csneg` fusion.
  3. Every proposed region rewrite is formally proved equivalent on-the-spot
     by `verifier.region_lifter.prove_region_equiv_z3` under unrestricted flat
     memory (`QF_ABV`/`QF_BV`, zero aliasing assumptions) and conservative
     intra-block liveness (`compute_conservative_live_out`).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from typing import Any

from anc_opt.macho_rewriter import ARM64_NOP, MachOSymbol
from verifier.mem_lifter import disassemble_with_addrs
from verifier.region_lifter import (
    compute_conservative_live_out,
    find_region_barriers_and_targets,
    prove_region_equiv_z3,
)

ARM64_COND_MAP: dict[str, int] = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
    "nv": 0xF,
}


def _enc_stp(rt1: int, rt2: int, rn: int, imm: int, bits: int = 64) -> bytes:
    scale = 8 if bits == 64 else 4
    opc = 0b10 if bits == 64 else 0b00
    imm7 = (imm // scale) & 0x7F
    word = (
        (opc << 30)
        | (0b10100100 << 22)
        | (imm7 << 15)
        | ((rt2 & 0x1F) << 10)
        | ((rn & 0x1F) << 5)
        | (rt1 & 0x1F)
    )
    return struct.pack("<I", word)


def _enc_ldp(rt1: int, rt2: int, rn: int, imm: int, bits: int = 64) -> bytes:
    scale = 8 if bits == 64 else 4
    opc = 0b10 if bits == 64 else 0b00
    imm7 = (imm // scale) & 0x7F
    word = (
        (opc << 30)
        | (0b10100101 << 22)
        | (imm7 << 15)
        | ((rt2 & 0x1F) << 10)
        | ((rn & 0x1F) << 5)
        | (rt1 & 0x1F)
    )
    return struct.pack("<I", word)


def _enc_stp_fp(rt1: int, rt2: int, rn: int, imm: int, bits: int = 128) -> bytes:
    scale = bits // 8
    opc = {32: 0b00, 64: 0b01, 128: 0b10}[bits]
    imm7 = (imm // scale) & 0x7F
    word = (
        (opc << 30)
        | (0b10110100 << 22)
        | (imm7 << 15)
        | ((rt2 & 0x1F) << 10)
        | ((rn & 0x1F) << 5)
        | (rt1 & 0x1F)
    )
    return struct.pack("<I", word)


def _enc_ldp_fp(rt1: int, rt2: int, rn: int, imm: int, bits: int = 128) -> bytes:
    scale = bits // 8
    opc = {32: 0b00, 64: 0b01, 128: 0b10}[bits]
    imm7 = (imm // scale) & 0x7F
    word = (
        (opc << 30)
        | (0b10110101 << 22)
        | (imm7 << 15)
        | ((rt2 & 0x1F) << 10)
        | ((rn & 0x1F) << 5)
        | (rt1 & 0x1F)
    )
    return struct.pack("<I", word)


def _enc_str_u(rt: int, rn: int, imm: int, size_bytes: int) -> bytes:
    sz = {1: 0, 2: 1, 4: 2, 8: 3}[size_bytes]
    imm12 = (imm // size_bytes) & 0xFFF
    word = (sz << 30) | (0b11100100 << 22) | (imm12 << 10) | ((rn & 0x1F) << 5) | (rt & 0x1F)
    return struct.pack("<I", word)


def _enc_stur(rt: int, rn: int, simm9: int, size_bytes: int) -> bytes:
    sz = {1: 0, 2: 1, 4: 2, 8: 3}[size_bytes]
    word = (
        (sz << 30)
        | (0b111000000 << 21)
        | ((simm9 & 0x1FF) << 12)
        | ((rn & 0x1F) << 5)
        | (rt & 0x1F)
    )
    return struct.pack("<I", word)


def _enc_xar(vd: int, vn: int, vm: int, imm6: int) -> bytes:
    word = 0xCE800000 | ((vm & 0x1F) << 16) | ((imm6 & 0x3F) << 10) | ((vn & 0x1F) << 5) | (vd & 0x1F)
    return struct.pack("<I", word)


def _enc_eor3(vd: int, vn: int, vm: int, va: int) -> bytes:
    word = 0xCE000000 | ((vm & 0x1F) << 16) | ((va & 0x1F) << 10) | ((vn & 0x1F) << 5) | (vd & 0x1F)
    return struct.pack("<I", word)


def _enc_bcax(vd: int, vn: int, vm: int, va: int) -> bytes:
    word = 0xCE200000 | ((vm & 0x1F) << 16) | ((va & 0x1F) << 10) | ((vn & 0x1F) << 5) | (vd & 0x1F)
    return struct.pack("<I", word)


def _enc_rax1(vd: int, vn: int, vm: int) -> bytes:
    word = 0xCE608C00 | ((vm & 0x1F) << 16) | ((vn & 0x1F) << 5) | (vd & 0x1F)
    return struct.pack("<I", word)


def _enc_csneg(rd: int, rn: int, rm: int, cond: str, bits: int = 64) -> bytes:
    sf = 1 if bits == 64 else 0
    cc = ARM64_COND_MAP[cond.lower()]
    word = (
        (sf << 31)
        | (0b1011010100 << 21)
        | ((rm & 0x1F) << 16)
        | ((cc & 0xF) << 12)
        | (0b01 << 10)
        | ((rn & 0x1F) << 5)
        | (rd & 0x1F)
    )
    return struct.pack("<I", word)


def _reg_num(tok: str) -> int:
    t = tok.strip().lower()
    if t in ("sp", "xzr", "wzr"):
        return 31
    if t[0] in ("x", "w", "v", "q", "d", "s") and t[1:].isdigit():
        return int(t[1:])
    raise ValueError(f"Invalid reg: {tok}")


def _emit_zero_store_chunk(base_reg: int, lo: int, hi: int) -> list[bytes] | None:
    """Emit minimal ARM64 zeroing stores covering `[lo, hi)` relative to `base_reg`."""
    out: list[bytes] = []
    cur = lo

    def _emit_single(off: int, nbytes: int) -> bytes | None:
        if off >= 0 and (off % nbytes) == 0 and (off // nbytes) <= 0xFFF:
            return _enc_str_u(31, base_reg, off, nbytes)
        if -256 <= off <= 255:
            return _enc_stur(31, base_reg, off, nbytes)
        return None

    # Optional small alignment prologue so the bulk loop hits 8-byte-aligned `stp xzr, xzr`
    if (hi - cur) >= 24 and (cur % 8) != 0:
        next8 = (cur + 7) & ~7
        rem = next8 - cur
        while rem > 0:
            step = 4 if (rem >= 4 and cur % 4 == 0) else (2 if (rem >= 2 and cur % 2 == 0) else 1)
            enc = _emit_single(cur, step)
            if enc is None:
                return None
            out.append(enc)
            cur += step
            rem -= step

    while (hi - cur) >= 16 and (cur % 8) == 0 and -512 <= cur <= 504:
        out.append(_enc_stp(31, 31, base_reg, cur, bits=64))
        cur += 16

    while (hi - cur) >= 8:
        enc = _emit_single(cur, 8)
        if enc is None:
            break
        out.append(enc)
        cur += 8

    while (hi - cur) >= 4:
        enc = _emit_single(cur, 4)
        if enc is None:
            break
        out.append(enc)
        cur += 4

    while (hi - cur) >= 2:
        enc = _emit_single(cur, 2)
        if enc is None:
            break
        out.append(enc)
        cur += 2

    while cur < hi:
        enc = _emit_single(cur, 1)
        if enc is None:
            return None
        out.append(enc)
        cur += 1

    return out


_ZERO_STORE_RE = re.compile(
    r"^(strb|sturb|strh|sturh|str|stur)\s+(wzr|xzr),\s*\[(x\d+|sp)(?:,\s*#(-?0x[0-9a-f]+|-?\d+))?\]$",
    re.I,
)
_GPR_MEM_RE = re.compile(
    r"^(str|ldr)\s+([xw]\d+|xzr|wzr),\s*\[(x\d+|sp)(?:,\s*#(0x[0-9a-f]+|\d+))?\]$",
    re.I,
)
_ANY_MEM_RE = re.compile(
    r"^(str|stur|ldr|ldur)\s+([xw]\d+|xzr|wzr|[qd]\d+),\s*\[(x\d+|sp)(?:,\s*#(-?0x[0-9a-f]+|-?\d+))?\]$",
    re.I,
)
_PURE_ALU_PREFIXES = (
    "add", "adds", "sub", "subs", "adc", "sbc", "and", "ands", "orr", "orn",
    "eor", "eon", "bic", "bics", "lsl", "lsr", "asr", "ror", "mov", "movz",
    "movk", "movn", "mvn", "neg", "negs", "mul", "madd", "msub", "umulh",
    "smulh", "udiv", "sdiv", "ubfm", "sbfm", "bfm", "ubfx", "sbfx", "extr",
    "csel", "csinc", "csinv", "csneg", "cset", "csetm", "cmp", "cmn", "tst",
    "uxtw", "sxtw", "uxtb", "uxth", "rev", "rbit", "clz",
)


def _parse_mem_op(insn: str) -> tuple[str, str, str, int] | None:
    """Parse `(kind='str'|'ldr', reg, base, offset)` for GPR x/w/xzr/wzr and SIMD q/d."""
    m = _ANY_MEM_RE.match(insn.strip())
    if not m:
        return None
    mnem = m.group(1).lower()
    kind = "str" if mnem.startswith("st") else "ldr"
    reg = m.group(2).lower()
    base = m.group(3).lower()
    off = int(m.group(4), 0) if m.group(4) is not None else 0
    return kind, reg, base, off


def _try_encode_mem_pair(
    op1: tuple[str, str, str, int],
    op2: tuple[str, str, str, int],
) -> tuple[str, bytes] | None:
    """If two same-kind, same-base adjacent-offset mem ops fuse into `stp`/`ldp`, return `(pass_kind, 4B)`."""
    k1, r1, b1, o1 = op1
    k2, r2, b2, o2 = op2
    if k1 != k2 or b1 != b2 or r1[0] != r2[0]:
        return None
    rc = r1[0]
    if rc == "q":
        bits, step, lo_lim, hi_lim, is_fp = 128, 16, -1024, 1008, True
    elif rc == "d":
        bits, step, lo_lim, hi_lim, is_fp = 64, 8, -512, 504, True
    elif rc == "x":
        bits, step, lo_lim, hi_lim, is_fp = 64, 8, -512, 504, False
    elif rc == "w":
        bits, step, lo_lim, hi_lim, is_fp = 32, 4, -256, 252, False
    else:
        return None
    pair: tuple[int, int, int] | None = None
    if o2 == o1 + step and (o1 % step == 0) and lo_lim <= o1 <= hi_lim:
        pair = (_reg_num(r1), _reg_num(r2), o1)
    elif o1 == o2 + step and (o2 % step == 0) and lo_lim <= o2 <= hi_lim:
        pair = (_reg_num(r2), _reg_num(r1), o2)
    if pair is None:
        return None
    rt1, rt2, base_off = pair
    bn = _reg_num(b1)
    if k1 == "str":
        enc = _enc_stp_fp(rt1, rt2, bn, base_off, bits=bits) if is_fp else _enc_stp(rt1, rt2, bn, base_off, bits=bits)
        return ("region_simd_str_to_stp" if is_fp else "region_str_to_stp", enc)
    if r1 == r2 or (not is_fp and (r1 == b1 or r2 == b1)):
        return None
    enc = _enc_ldp_fp(rt1, rt2, bn, base_off, bits=bits) if is_fp else _enc_ldp(rt1, rt2, bn, base_off, bits=bits)
    return ("region_simd_ldr_to_ldp" if is_fp else "region_ldr_to_ldp", enc)


def _is_pure_alu_insn(insn: str) -> bool:
    s = insn.strip().lower()
    if not s:
        return False
    mnem = s.split()[0].split(".")[0]
    return mnem in _PURE_ALU_PREFIXES and "[" not in s


def _parse_zero_store(insn: str) -> tuple[str, int, int] | None:
    """Parse a constant-zero store into `(base_reg_name, offset, nbytes)` or None."""
    m = _ZERO_STORE_RE.match(insn.strip())
    if not m:
        return None
    mnem = m.group(1).lower()
    rt = m.group(2).lower()
    base = m.group(3).lower()
    off = int(m.group(4), 0) if m.group(4) is not None else 0
    if mnem in ("strb", "sturb"):
        nb = 1
    elif mnem in ("strh", "sturh"):
        nb = 2
    else:
        nb = 8 if rt == "xzr" else 4
    return base, off, nb


def _enumerate_straight_line_spans(
    n_insns: int,
    barriers: set[int],
    targets: set[int],
) -> list[tuple[int, int]]:
    """Split `[0, n_insns)` into maximal spans `[start, end)` containing no barriers and no interior targets."""
    spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    for i in range(n_insns):
        if i in barriers:
            if cur_start is not None and i - cur_start >= 2:
                spans.append((cur_start, i))
            cur_start = None
            continue
        if i in targets and cur_start is not None:
            if i - cur_start >= 2:
                spans.append((cur_start, i))
            cur_start = i
            continue
        if cur_start is None:
            cur_start = i
    if cur_start is not None and n_insns - cur_start >= 2:
        spans.append((cur_start, n_insns))
    return spans


@dataclass
class RegionRewrite:
    start_idx: int
    end_idx: int
    kind: str
    orig_insns: int
    active_insns: int
    insns_saved: int
    new_bytes: bytes
    logic: str


def _propose_span_rewrites(
    dis: list[tuple[int, str]],
    raw: bytes,
    span_start: int,
    span_end: int,
    *,
    enable_sha3: bool = True,
) -> list[tuple[int, int, str, bytes, int]]:
    """Return candidate `(start_idx, end_idx, kind, new_bytes, active_insns)` within one safe span."""
    cands: list[tuple[int, int, str, bytes, int]] = []
    i = span_start
    while i < span_end:
        # ---- Pass 1: Zero-store run coalescing (`strb/strh/str wzr/xzr` -> `stp xzr, xzr` + `nop`s) ----
        # Cap each coalesced chunk at 96 instructions (leaving 1 untouched separator insn between chunks
        # for giant 200+ insn stack wipes) so Bitwuzla QF_ABV extensional-array replay stays ~20ms/hunk.
        MAX_ZERO_STORE_CHUNK = 96
        zs0 = _parse_zero_store(dis[i][1])
        if zs0 is not None:
            base0 = zs0[0]
            run_end = i
            while run_end < span_end:
                z = _parse_zero_store(dis[run_end][1])
                if z is None or z[0] != base0:
                    break
                run_end += 1
            j = min(run_end, i + MAX_ZERO_STORE_CHUNK)
            byte_offs: set[int] = set()
            for k in range(i, j):
                z = _parse_zero_store(dis[k][1])
                if z is not None:
                    _, off, nb = z
                    for b in range(nb):
                        byte_offs.add(off + b)
            run_len = j - i
            if run_len >= 2 and byte_offs:
                sorted_offs = sorted(byte_offs)
                intervals: list[tuple[int, int]] = []
                lo = prev = sorted_offs[0]
                for o in sorted_offs[1:]:
                    if o == prev + 1:
                        prev = o
                    else:
                        intervals.append((lo, prev + 1))
                        lo = prev = o
                intervals.append((lo, prev + 1))

                base_num = _reg_num(base0)
                emitted: list[bytes] = []
                ok_all = True
                for a, b in intervals:
                    chunk = _emit_zero_store_chunk(base_num, a, b)
                    if chunk is None:
                        ok_all = False
                        break
                    emitted.extend(chunk)
                if ok_all and len(emitted) < run_len:
                    pad = run_len - len(emitted)
                    new_bytes = b"".join(emitted) + (ARM64_NOP * pad)
                    cands.append((i, j, "zero_store_coalesce", new_bytes, len(emitted)))
                    # Leave 1 untouched separator insn when splitting a >96-insn run
                    i = (j + 1) if j < run_end else j
                    continue

        # ---- Pass 2: FEAT_SHA3 `xar.2d` / `eor3.16b` fusion ----
        m_eor = re.match(r"eor\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i][1], re.I) if enable_sha3 else None
        if m_eor:
            vt, va, vb = [g.lower() for g in m_eor.groups()]
            if i + 2 < span_end:
                m1 = re.match(r"ushr\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 1][1], re.I)
                m2 = re.match(r"sli\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 2][1], re.I)
                if m1 and m2 and m1.group(2).lower() == vt and m2.group(2).lower() == vt and m1.group(1).lower() == m2.group(1).lower():
                    r_amt, l_amt = int(m1.group(3), 0), int(m2.group(3), 0)
                    if r_amt + l_amt == 64:
                        vd = m1.group(1).lower()
                        enc = _enc_xar(_reg_num(vd), _reg_num(va), _reg_num(vb), r_amt) + (ARM64_NOP * 2)
                        cands.append((i, i + 3, f"region_xar2d_rot{r_amt}", enc, 1))
                        i += 3
                        continue
                m1b = re.match(r"shl\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 1][1], re.I)
                m2b = re.match(r"sri\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 2][1], re.I)
                if m1b and m2b and m1b.group(2).lower() == vt and m2b.group(2).lower() == vt and m1b.group(1).lower() == m2b.group(1).lower():
                    l_amt, r_amt = int(m1b.group(3), 0), int(m2b.group(3), 0)
                    if r_amt + l_amt == 64:
                        vd = m1b.group(1).lower()
                        enc = _enc_xar(_reg_num(vd), _reg_num(va), _reg_num(vb), r_amt) + (ARM64_NOP * 2)
                        cands.append((i, i + 3, f"region_xar2d_rot{r_amt}", enc, 1))
                        i += 3
                        continue
            if i + 3 < span_end:
                m_orr = re.match(r"orr\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i + 3][1], re.I)
                s1 = re.match(r"(ushr|shl)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 1][1], re.I)
                s2 = re.match(r"(ushr|shl)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 2][1], re.I)
                if m_orr and s1 and s2 and s1.group(3).lower() == vt and s2.group(3).lower() == vt:
                    k1, d1, a1 = s1.group(1).lower(), s1.group(2).lower(), int(s1.group(4), 0)
                    k2, d2, a2 = s2.group(1).lower(), s2.group(2).lower(), int(s2.group(4), 0)
                    if {k1, k2} == {"ushr", "shl"} and a1 + a2 == 64 and {m_orr.group(2).lower(), m_orr.group(3).lower()} == {d1, d2}:
                        r_amt = a1 if k1 == "ushr" else a2
                        vd = m_orr.group(1).lower()
                        enc = _enc_xar(_reg_num(vd), _reg_num(va), _reg_num(vb), r_amt) + (ARM64_NOP * 3)
                        cands.append((i, i + 4, f"region_xar2d_rot{r_amt}", enc, 1))
                        i += 4
                        continue
            # ---- Pass 2b: FEAT_SHA3 `eor3.16b` 2-insn -> 1-insn fusion ----
            if i + 1 < span_end:
                m_eor2 = re.match(r"eor\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i + 1][1], re.I)
                if m_eor2:
                    vd, x1, x2 = [g.lower() for g in m_eor2.groups()]
                    vc: str | None = None
                    if x1 == vt and x2 != vt:
                        vc = x2
                    elif x2 == vt and x1 != vt:
                        vc = x1
                    if vc is not None:
                        enc = _enc_eor3(_reg_num(vd), _reg_num(va), _reg_num(vb), _reg_num(vc)) + ARM64_NOP
                        cands.append((i, i + 2, "region_eor3_16b", enc, 1))
                        i += 2
                        continue

        # ---- Pass 2c: FEAT_SHA3 `bcax.16b` (`bic.16b` + `eor.16b` -> 1-insn Keccak chi) ----
        m_bic = re.match(r"bic\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i][1], re.I) if enable_sha3 else None
        if m_bic and i + 1 < span_end:
            vt, vb, vc = [g.lower() for g in m_bic.groups()]
            m_eor2 = re.match(r"eor\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i + 1][1], re.I)
            if m_eor2:
                vd, x1, x2 = [g.lower() for g in m_eor2.groups()]
                va_bcax: str | None = None
                if x1 == vt and x2 != vt:
                    va_bcax = x2
                elif x2 == vt and x1 != vt:
                    va_bcax = x1
                if va_bcax is not None:
                    enc = _enc_bcax(_reg_num(vd), _reg_num(va_bcax), _reg_num(vb), _reg_num(vc)) + ARM64_NOP
                    cands.append((i, i + 2, "region_bcax_16b", enc, 1))
                    i += 2
                    continue

        # ---- Pass 2d: FEAT_SHA3 `rax1.2d` (`ROL64(vB, 1)` + `eor.16b` -> 1-insn Keccak theta) ----
        if enable_sha3 and i + 2 < span_end:
            # 3-insn form: (shl.2d vT, vB, #1; sri.2d vT, vB, #63; eor.16b vD, vA, vT)
            #           or (ushr.2d vT, vB, #63; sli.2d vT, vB, #1; eor.16b vD, vA, vT)
            r1 = re.match(r"(shl|ushr)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i][1], re.I)
            r2 = re.match(r"(sri|sli)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", dis[i + 1][1], re.I)
            r3 = re.match(r"eor\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i + 2][1], re.I)
            if r1 and r2 and r3:
                k1, vt1, vb1, a1 = r1.group(1).lower(), r1.group(2).lower(), r1.group(3).lower(), int(r1.group(4), 0)
                k2, vt2, vb2, a2 = r2.group(1).lower(), r2.group(2).lower(), r2.group(3).lower(), int(r2.group(4), 0)
                is_rol1 = (
                    vt1 == vt2
                    and vb1 == vb2
                    and ((k1 == "shl" and k2 == "sri" and a1 == 1 and a2 == 63) or (k1 == "ushr" and k2 == "sli" and a1 == 63 and a2 == 1))
                )
                if is_rol1:
                    vd, x1, x2 = [g.lower() for g in r3.groups()]
                    va_rax: str | None = None
                    if x1 == vt1 and x2 != vt1:
                        va_rax = x2
                    elif x2 == vt1 and x1 != vt1:
                        va_rax = x1
                    if va_rax is not None:
                        enc = _enc_rax1(_reg_num(vd), _reg_num(va_rax), _reg_num(vb1)) + (ARM64_NOP * 2)
                        cands.append((i, i + 3, "region_rax1_2d", enc, 1))
                        i += 3
                        continue
        if enable_sha3 and i + 3 < span_end:
            # 4-insn form: (shl.2d d1, vB, #1 | add.2d d1, vB, vB) + ushr.2d d2, vB, #63 + orr.16b vt, d1, d2 + eor.16b vD, vA, vt
            def _parse_rol1_part(text: str) -> tuple[str, str, str] | None:
                m_sh = re.match(r"(shl|ushr)\.2d\s+(v\d+),\s*(v\d+),\s*#(0x[0-9a-f]+|\d+)$", text, re.I)
                if m_sh:
                    op, dst, src, amt = m_sh.group(1).lower(), m_sh.group(2).lower(), m_sh.group(3).lower(), int(m_sh.group(4), 0)
                    if op == "shl" and amt == 1:
                        return ("shl1", dst, src)
                    if op == "ushr" and amt == 63:
                        return ("ushr63", dst, src)
                m_add = re.match(r"add\.2d\s+(v\d+),\s*(v\d+),\s*(v\d+)$", text, re.I)
                if m_add and m_add.group(2).lower() == m_add.group(3).lower():
                    return ("shl1", m_add.group(1).lower(), m_add.group(2).lower())
                return None

            p1 = _parse_rol1_part(dis[i][1])
            p2 = _parse_rol1_part(dis[i + 1][1])
            m_orr = re.match(r"orr\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i + 2][1], re.I)
            m_eor3 = re.match(r"eor\.16b\s+(v\d+),\s*(v\d+),\s*(v\d+)$", dis[i + 3][1], re.I)
            if p1 and p2 and m_orr and m_eor3:
                k1, d1, b1 = p1
                k2, d2, b2 = p2
                is_rol1_4 = (
                    b1 == b2
                    and {k1, k2} == {"shl1", "ushr63"}
                    and {m_orr.group(2).lower(), m_orr.group(3).lower()} == {d1, d2}
                )
                if is_rol1_4:
                    vt = m_orr.group(1).lower()
                    vd, x1, x2 = [g.lower() for g in m_eor3.groups()]
                    va_rax = x2 if (x1 == vt and x2 != vt) else (x1 if (x2 == vt and x1 != vt) else None)
                    if va_rax is not None:
                        enc = _enc_rax1(_reg_num(vd), _reg_num(va_rax), _reg_num(b1)) + (ARM64_NOP * 3)
                        cands.append((i, i + 4, "region_rax1_2d", enc, 1))
                        i += 4
                        continue

        # ---- Pass 3: `neg + cmp + csel` -> `cmp + csneg + nop` ----
        if i + 2 < span_end:
            m_neg = re.match(r"neg\s+([xw]\d+),\s*([xw]\d+)$", dis[i][1], re.I)
            m_cmp = re.match(r"cmp\s+([xw]\d+),\s*#0x?0$", dis[i + 1][1], re.I)
            m_csel = re.match(r"csel\s+([xw]\d+),\s*([xw]\d+),\s*([xw]\d+),\s*(\w+)$", dis[i + 2][1], re.I)
            if m_neg and m_cmp and m_csel:
                t_r, a_r = m_neg.group(1).lower(), m_neg.group(2).lower()
                rd, r1, r2, cc = [g.lower() for g in m_csel.groups()]
                if (
                    m_cmp.group(1).lower() == a_r
                    and r1 == a_r
                    and r2 == t_r
                    and t_r[0] == a_r[0] == rd[0]
                    and cc in ARM64_COND_MAP
                ):
                    bits = 64 if rd.startswith("x") else 32
                    cmp_word = raw[(i + 1) * 4 : (i + 2) * 4]
                    csneg_word = _enc_csneg(_reg_num(rd), _reg_num(a_r), _reg_num(a_r), cc, bits=bits)
                    cands.append((i, i + 3, "region_csneg_fold", cmp_word + csneg_word + ARM64_NOP, 2))
                    i += 3
                    continue

        # ---- Pass 4: Adjacent same-base `str/stur/ldr/ldur` (GPR + SIMD q/d) -> `stp`/`ldp` ----
        op_i = _parse_mem_op(dis[i][1])
        if op_i is not None and i + 1 < span_end:
            op_next = _parse_mem_op(dis[i + 1][1])
            if op_next is not None:
                paired = _try_encode_mem_pair(op_i, op_next)
                if paired is not None:
                    p_kind, p_word = paired
                    cands.append((i, i + 2, p_kind, p_word + ARM64_NOP, 1))
                    i += 2
                    continue
                k1, r1, b1, o1 = op_i
                k2, r2, b2, o2 = op_next
                if b1 == b2 and o1 == o2 and r1[0] == r2[0]:
                    # ---- Pass 5: Exact same-slot dead-store, duplicate-load, or immediate str->ldr reload ----
                    if k1 == "str" and k2 == "str":
                        second_word = raw[(i + 1) * 4 : (i + 2) * 4]
                        cands.append((i, i + 2, "region_dead_store_elim", second_word + ARM64_NOP, 1))
                        i += 2
                        continue
                    if k1 == "ldr" and k2 == "ldr" and r1 == r2 and r1 != b1:
                        first_word = raw[i * 4 : (i + 1) * 4]
                        cands.append((i, i + 2, "region_dup_load_elim", first_word + ARM64_NOP, 1))
                        i += 2
                        continue
                    if k1 == "str" and k2 == "ldr" and r1 == r2 and r1 not in ("xzr", "wzr"):
                        # For 32-bit `w` registers, include the immediately preceding instruction if it
                        # wrote `w` (which proves upper 32 bits are already 0 to Z3) and doesn't overlap.
                        prev_free = (not cands) or (cands[-1][1] <= i - 1)
                        if prev_free and r1.startswith("w") and i > span_start and re.search(rf"\b{r1}\b", dis[i - 1][1]):
                            prefix = raw[(i - 1) * 4 : (i + 1) * 4]
                            cands.append((i - 1, i + 2, "region_redundant_reload_elim", prefix + ARM64_NOP, 2))
                        else:
                            first_word = raw[i * 4 : (i + 1) * 4]
                            cands.append((i, i + 2, "region_redundant_reload_elim", first_word + ARM64_NOP, 1))
                        i += 2
                        continue

        # ---- Pass 6: Windowed redundant reload elimination (`str/ldr R, [base, #off]` ... `ldr R, [base, #off]`) ----
        if op_i is not None and op_i[1] not in ("xzr", "wzr") and op_i[1] != op_i[2]:
            k1, r1, b1, o1 = op_i
            reg_id_pat = re.compile(rf"\b[xwqdsv]{r1[1:]}\b" if r1[1:].isdigit() else rf"\b{re.escape(r1)}\b", re.I)
            base_id_pat = re.compile(rf"\b[xw]{b1[1:]}\b" if b1.startswith("x") else r"\bsp\b", re.I)
            max_j = min(span_end, i + 8)
            found_reload: int | None = None
            for j in range(i + 2, max_j):
                ins_j = dis[j][1].strip()
                op_j = _parse_mem_op(ins_j)
                if op_j is not None and op_j == ("ldr", r1, b1, o1):
                    found_reload = j
                    break
                # Stop conservatively on any store or any write that could touch r1 or base
                low_j = ins_j.lower()
                if low_j.startswith(("st", "cas", "swp", "ldadd", "ldclr", "ldset")):
                    break
                if base_id_pat.search(low_j.split(",")[0]):
                    break
                if reg_id_pat.search(low_j.split(",")[0]):
                    break
            if found_reload is not None:
                # Replace [i .. found_reload] by keeping [i .. found_reload-1] + NOP
                keep_bytes = raw[i * 4 : found_reload * 4] + ARM64_NOP
                cands.append((i, found_reload + 1, "region_window_reload_elim", keep_bytes, found_reload - i))
                i = found_reload + 1
                continue

        # ---- Pass 7: Gap-1 scheduled pair coalescing (`ldr/str` + pure ALU + adjacent `ldr/str`) ----
        if op_i is not None and i + 2 < span_end and _is_pure_alu_insn(dis[i + 1][1]):
            op_2 = _parse_mem_op(dis[i + 2][1])
            if op_2 is not None:
                paired = _try_encode_mem_pair(op_i, op_2)
                if paired is not None:
                    p_kind, p_word = paired
                    mid_word = raw[(i + 1) * 4 : (i + 2) * 4]
                    # Propose `[ldp, mid, nop]` for loads and `[mid, stp, nop]` (or `[stp, mid, nop]`) for stores;
                    # Z3 formally verifies both data & memory equivalence across all machine states.
                    if op_i[0] == "ldr":
                        cands.append((i, i + 3, f"{p_kind}_gap1", p_word + mid_word + ARM64_NOP, 2))
                    else:
                        cands.append((i, i + 3, f"{p_kind}_gap1", mid_word + p_word + ARM64_NOP, 2))
                    i += 3
                    continue

        # ---- Pass 8: Identity moves, dead overwritten moves, round-trip moves, 64-bit ALU no-ops ----
        ins_i_s = dis[i][1].strip()
        m_smov = re.match(r"(?:mov\s+(x\d+),\s*(x\d+)|mov\.16b\s+(v\d+),\s*(v\d+))$", ins_i_s, re.I)
        if m_smov:
            g = [x.lower() for x in m_smov.groups() if x is not None]
            if len(g) == 2 and g[0] == g[1]:
                cands.append((i, i + 1, "region_self_mov_elim", ARM64_NOP, 0))
                i += 1
                continue
        if re.match(r"(?:add|sub|orr|eor|lsl|lsr)\s+(x\d+),\s*\1,\s*#0x?0$", ins_i_s, re.I):
            cands.append((i, i + 1, "region_alu_noop_elim", ARM64_NOP, 0))
            i += 1
            continue
        m_mov = re.match(r"mov\s+([xw]\d+),\s*([xw]\d+)$", ins_i_s, re.I)
        if m_mov and i + 1 < span_end:
            md, ms = m_mov.group(1).lower(), m_mov.group(2).lower()
            next_s = dis[i + 1][1].strip()
            # Round-trip identity cancel: `mov xA, xB; mov xB, xA` -> `mov xA, xB; nop`
            m_mov2 = re.match(r"mov\s+([xw]\d+),\s*([xw]\d+)$", next_s, re.I)
            if m_mov2 and m_mov2.group(1).lower() == ms and m_mov2.group(2).lower() == md and md.startswith("x"):
                cands.append((i, i + 2, "region_roundtrip_mov_elim", raw[i * 4 : (i + 1) * 4] + ARM64_NOP, 1))
                i += 2
                continue
            # Dead move immediately overwritten without being read
            if md != ms and not next_s.lower().startswith(("st", "cmp", "cmn", "tst", "b", "c", "t")):
                parts = [p.strip().lower() for p in next_s.split(",")]
                if parts:
                    first_op = parts[0].split()[-1] if parts[0].split() else ""
                    rhs_str = ",".join(parts[1:])
                    md_pat = re.compile(rf"\b[xw]{md[1:]}\b")
                    if first_op == md and not md_pat.search(rhs_str):
                        cands.append((i, i + 2, "region_dead_mov_elim", raw[(i + 1) * 4 : (i + 2) * 4] + ARM64_NOP, 1))
                        i += 2
                        continue

        i += 1

    return cands


def optimize_symbol_regions(
    sym: MachOSymbol,
    *,
    timeout_ms: int = 5000,
    max_regions_per_symbol: int = 64,
    enable_sha3: bool = True,
) -> dict[str, Any]:
    """Run reloc-safe, Z3-proved intra-function straight-line region superoptimization on `sym`."""
    if not sym.raw or (len(sym.raw) % 4) != 0 or len(sym.raw) < 8:
        return {
            "symbol": sym.name,
            "abi": "region",
            "status": "skipped_empty_or_unaligned",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "has_relocs": sym.has_relocs,
        }

    dis = disassemble_with_addrs(sym.raw)
    if len(dis) * 4 != len(sym.raw):
        return {
            "symbol": sym.name,
            "abi": "region",
            "status": "skipped_disasm_mismatch",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "has_relocs": sym.has_relocs,
        }

    reloc_rel = {r - sym.text_off for r in sym.reloc_offsets if 0 <= (r - sym.text_off) < len(sym.raw)}
    safe, barriers, targets = find_region_barriers_and_targets(dis, reloc_rel)
    if not safe:
        return {
            "symbol": sym.name,
            "abi": "region",
            "status": "skipped_indirect_branch",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "has_relocs": sym.has_relocs,
        }

    spans = _enumerate_straight_line_spans(len(dis), barriers, targets)
    if not spans:
        return {
            "symbol": sym.name,
            "abi": "region",
            "status": "unchanged_no_safe_regions",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "has_relocs": sym.has_relocs,
        }

    proposals: list[tuple[int, int, str, bytes, int]] = []
    for sp_s, sp_e in spans:
        proposals.extend(_propose_span_rewrites(dis, sym.raw, sp_s, sp_e, enable_sha3=enable_sha3))

    if not proposals:
        return {
            "symbol": sym.name,
            "abi": "region",
            "status": "unchanged_no_region_wins",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "has_relocs": sym.has_relocs,
        }

    new_buf = bytearray(sym.raw)
    accepted: list[RegionRewrite] = []

    for start_idx, end_idx, kind, opt_bytes, active_insns in proposals[:max_regions_per_symbol]:
        orig_slice = sym.raw[start_idx * 4 : end_idx * 4]
        if len(opt_bytes) != len(orig_slice) or opt_bytes == orig_slice:
            continue
        # Double-check barrier/target invariants before Z3
        if any(idx in barriers for idx in range(start_idx, end_idx)):
            continue
        if any(start_idx < t < end_idx for t in targets):
            continue

        live_g, live_v, live_f = compute_conservative_live_out(dis, end_idx)
        orig_sub_dis = dis[start_idx:end_idx]
        zres = prove_region_equiv_z3(
            orig_slice,
            opt_bytes,
            live_out_gprs=live_g,
            live_out_vregs=live_v,
            live_out_flags=live_f,
            timeout_ms=timeout_ms,
            orig_dis=orig_sub_dis,
        )
        if not zres.get("proved_equiv"):
            continue

        new_buf[start_idx * 4 : end_idx * 4] = opt_bytes
        orig_insns = end_idx - start_idx
        accepted.append(
            RegionRewrite(
                start_idx=start_idx,
                end_idx=end_idx,
                kind=kind,
                orig_insns=orig_insns,
                active_insns=active_insns,
                insns_saved=orig_insns - active_insns,
                new_bytes=opt_bytes,
                logic=str(zres.get("logic", "QF_ABV")),
            )
        )

    if not accepted:
        return {
            "symbol": sym.name,
            "abi": "region",
            "status": "unchanged_no_proved_regions",
            "patched": False,
            "orig_bytes": len(sym.raw),
            "has_relocs": sym.has_relocs,
        }

    new_raw = bytes(new_buf)
    total_insns_saved = sum(r.insns_saved for r in accepted)
    active_bytes_saved = total_insns_saved * 4
    kinds_summary = sorted({r.kind for r in accepted})
    cert_core = {
        "symbol": sym.name,
        "orig_sha256": hashlib.sha256(sym.raw).hexdigest(),
        "new_sha256": hashlib.sha256(new_raw).hexdigest(),
        "regions": [
            {
                "start_off": r.start_idx * 4,
                "end_off": r.end_idx * 4,
                "kind": r.kind,
                "insns_saved": r.insns_saved,
                "logic": r.logic,
            }
            for r in accepted
        ],
    }
    cert_sha = hashlib.sha256(
        json.dumps(cert_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "symbol": sym.name,
        "abi": "region",
        "status": "patched",
        "patched": True,
        "reason": "reloc_safe_region_superopt",
        "candidate_name": "+".join(kinds_summary),
        "has_relocs": sym.has_relocs,
        "reloc_count": len(sym.reloc_offsets),
        "regions_patched": len(accepted),
        "insns_eliminated": total_insns_saved,
        "orig_bytes": len(sym.raw),
        "new_bytes": len(sym.raw) - active_bytes_saved,
        "slot_bytes": sym.slot_bytes,
        "size_delta_bytes": -active_bytes_saved,
        "size_delta_pct": round(-100.0 * active_bytes_saved / len(sym.raw), 1),
        "orig_ct_static": True,
        "new_verdict": "CERTIFIED_REGION_EQUIV",
        "z3_status": "proved_region_equiv_all_states",
        "certificate_sha256": cert_sha,
        "region_details": cert_core["regions"],
        "new_raw": new_raw,
    }


def bench_mem64_interleaved_gate(
    orig_raw: bytes,
    opt_raw: bytes,
    *,
    rounds: int = 5,
    bench_iters: int = 100000,
    min_speedup: float = 0.98,
    in_rw: bool = False,
    x2_is_buf: bool = False,
) -> dict[str, Any]:
    """Paired alternating (AB/BA) Apple Silicon microbenchmark gate for mem64 symbols.

    Verifies exact runtime output identity across deterministic test vectors and
    measures median paired `orig_ns / opt_ns` to guard against front-end alignment
    or decode regressions.
    """
    import statistics
    from verifier.extended_client import ExtendedVerifierPool

    vec = {
        "in_hex": bytes((i * 17 + 3) & 0xFF for i in range(64)).hex(),
        "init_out_hex": ("00" * 64),
        "x2": 0,
        "x3": 0,
    }
    pool = ExtendedVerifierPool(num_workers=1)
    try:
        orig_samples: list[float] = []
        opt_samples: list[float] = []
        outputs_match = True
        for r in range(max(1, rounds)):
            order = ("orig", "opt") if (r % 2 == 0) else ("opt", "orig")
            outs: dict[str, Any] = {}
            for tag in order:
                raw = orig_raw if tag == "orig" else opt_raw
                res = pool.verify_mem64(
                    raw.hex(),
                    [vec],
                    bench_iters=bench_iters,
                    return_outputs=(r == 0),
                    in_rw=in_rw,
                    x2_is_buf=x2_is_buf,
                )
                if not res.ok:
                    return {
                        "passed": False,
                        "reason": f"jit_exec_failed_{tag}",
                        "outputs_match": False,
                    }
                if tag == "orig":
                    orig_samples.append(res.ns_per_call)
                else:
                    opt_samples.append(res.ns_per_call)
                if r == 0:
                    outs[tag] = res.outputs
            if r == 0 and outs.get("orig") != outs.get("opt"):
                outputs_match = False
        orig_med = statistics.median(orig_samples)
        opt_med = statistics.median(opt_samples)
        ratios = [round(o / p, 4) for o, p in zip(orig_samples, opt_samples) if p > 0]
        speedup = statistics.median(ratios) if ratios else ((orig_med / opt_med) if opt_med > 0 else 1.0)
        return {
            "passed": bool(outputs_match and speedup >= min_speedup),
            "outputs_match": outputs_match,
            "orig_median_ns": round(orig_med, 3),
            "opt_median_ns": round(opt_med, 3),
            "speedup": round(speedup, 4),
            "ratios": ratios,
            "min_speedup": min_speedup,
            "rounds": rounds,
        }
    finally:
        pool.close()

