"""Unrestricted Flat-Memory Z3 Region Equivalence Prover (`QF_BV` / `QF_ABV`).

Formally verifies in-place straight-line ARM64 sub-regions inside arbitrarily
large, relocation-bearing, non-leaf functions (`>2KB`, with `bl`/`adrp` outside
the region) with ZERO pointer-aliasing assumptions:

  - Every GPR (`x0..x30`, `sp`) starts as an unconstrained 64-bit BitVec.
  - Every NEON register (`v0..v31`) starts as an unconstrained 128-bit BitVec.
  - Every flag (`N, Z, C, V`) starts as an unconstrained Bool.
  - Memory starts as an unconstrained flat byte array `Array(BV64, BV8)`.
  - Uses SMT-LIB2 extensional array equality (`mem_orig == mem_opt`) over all
    `2^64` byte addresses, so any pointer-aliasing hazard is caught as `SAT`.
  - Pure-register regions stay in `QF_BV`; memory-touching regions emit clean
    `QF_ABV` certificates replayable by both Z3 and Bitwuzla (`--strict-cert`).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import z3

from verifier.mem_lifter import (
    ARR_SPEC,
    _bv,
    _lanes,
    _pack,
    _parse_gpreg,
    _parse_imm,
    _parse_vreg,
    _split_top_args,
    disassemble_with_addrs,
)

FORBIDDEN_REGION_MNEMS = frozenset(
    {
        "b",
        "bl",
        "blr",
        "br",
        "ret",
        "cbz",
        "cbnz",
        "tbz",
        "tbnz",
        "adr",
        "adrp",
        "svc",
        "hvc",
        "smc",
        "brk",
        "hlt",
    }
)


@dataclass
class _RegionState:
    x: list[Any]  # 0..30 GPRs, 31=xzr(0), 32=sp
    v: list[Any]  # 0..31 128-bit NEON regs
    flag_n: Any
    flag_z: Any
    flag_c: Any
    flag_v: Any
    mem: Any  # z3.Array(BV64, BV8)
    written_x: set[int] = field(default_factory=set)
    written_v: set[int] = field(default_factory=set)
    written_sp: bool = False
    written_flags: bool = False
    wrote_mem: bool = False
    read_mem: bool = False


def _mem_load_le(mem: Any, addr: Any, nbytes: int) -> Any:
    bs = [z3.Select(mem, addr + _bv(i, 64)) for i in range(nbytes)]
    return bs[0] if nbytes == 1 else z3.Concat(*reversed(bs))


def _mem_store_le(mem: Any, addr: Any, val: Any, nbytes: int) -> Any:
    cur = mem
    for i in range(nbytes):
        b = z3.Extract(i * 8 + 7, i * 8, val)
        cur = z3.Store(cur, addr + _bv(i, 64), b)
    return cur


def _parse_region_mem_operand(
    st: _RegionState, ops: list[str], start_idx: int
) -> tuple[Any, int | None, Any | None]:
    """Parse ARM64 `[base]`, `[base, #imm]`, `[base, #imm]!`, `[base], #imm`."""
    tail = ", ".join(ops[start_idx:]).strip()
    m_post = re.match(r"^\[([^\]]+)\]\s*,\s*(#[-+]?(?:0x[0-9a-fA-F]+|\d+))$", tail)
    if m_post:
        base_r, _ = _parse_gpreg(m_post.group(1).strip())
        off = _parse_imm(m_post.group(2))
        base_v = st.x[base_r]
        return base_v, base_r, base_v + _bv(off, 64)

    pre = tail.endswith("!")
    inner = tail[:-1].strip() if pre else tail
    if not (inner.startswith("[") and inner.endswith("]")):
        raise ValueError(f"Unsupported region mem operand: `{tail}`")
    parts = _split_top_args(inner[1:-1])
    base_r, _ = _parse_gpreg(parts[0])
    base_v = st.x[base_r]
    if len(parts) == 1:
        return base_v, None, None
    if len(parts) == 2 and parts[1].strip().startswith("#"):
        off = _parse_imm(parts[1])
        addr = base_v + _bv(off, 64)
        return addr, (base_r if pre else None), (addr if pre else None)
    raise ValueError(f"Unsupported region mem operand: `{tail}`")


def _get_x(st: _RegionState, reg: int, bits: int) -> Any:
    if reg == 31:
        return _bv(0, bits)
    return st.x[reg] if bits == 64 else z3.Extract(31, 0, st.x[reg])


def _set_x(st: _RegionState, reg: int, val: Any, bits: int) -> None:
    if reg == 31:
        return
    if reg == 32:
        st.x[32] = val if val.size() == 64 else z3.ZeroExt(64 - val.size(), val)
        st.written_sp = True
        return
    if bits == 32:
        v32 = val if val.size() == 32 else z3.Extract(31, 0, val)
        st.x[reg] = z3.ZeroExt(32, v32)
    else:
        st.x[reg] = val if val.size() == 64 else z3.ZeroExt(64 - val.size(), val)
    st.written_x.add(reg)


def _set_v(st: _RegionState, vr: int, val: Any) -> None:
    st.v[vr] = val
    st.written_v.add(vr)


def _eval_cond(st: _RegionState, cc: str) -> Any:
    c = cc.strip().lower()
    if c == "eq":
        return st.flag_z
    if c == "ne":
        return z3.Not(st.flag_z)
    if c in ("cs", "hs"):
        return st.flag_c
    if c in ("cc", "lo"):
        return z3.Not(st.flag_c)
    if c == "mi":
        return st.flag_n
    if c == "pl":
        return z3.Not(st.flag_n)
    if c == "vs":
        return st.flag_v
    if c == "vc":
        return z3.Not(st.flag_v)
    if c == "hi":
        return z3.And(st.flag_c, z3.Not(st.flag_z))
    if c == "ls":
        return z3.Or(z3.Not(st.flag_c), st.flag_z)
    if c == "ge":
        return st.flag_n == st.flag_v
    if c == "lt":
        return st.flag_n != st.flag_v
    if c == "gt":
        return z3.And(z3.Not(st.flag_z), st.flag_n == st.flag_v)
    if c == "le":
        return z3.Or(st.flag_z, st.flag_n != st.flag_v)
    if c in ("al", "nv"):
        return z3.BoolVal(True)
    raise ValueError(f"Unsupported condition code: {cc}")


def _set_add_flags(st: _RegionState, a: Any, b: Any, bits: int) -> Any:
    res = a + b
    a_ext = z3.ZeroExt(1, a)
    b_ext = z3.ZeroExt(1, b)
    st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
    st.flag_z = res == _bv(0, bits)
    st.flag_c = z3.Extract(bits, bits, a_ext + b_ext) == z3.BitVecVal(1, 1)
    sa = z3.Extract(bits - 1, bits - 1, a)
    sb = z3.Extract(bits - 1, bits - 1, b)
    sr = z3.Extract(bits - 1, bits - 1, res)
    st.flag_v = z3.And(sa == sb, sr != sa)
    st.written_flags = True
    return res


def _set_sub_flags(st: _RegionState, a: Any, b: Any, bits: int) -> Any:
    res = a - b
    st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
    st.flag_z = res == _bv(0, bits)
    st.flag_c = z3.UGE(a, b)
    sa = z3.Extract(bits - 1, bits - 1, a)
    sb = z3.Extract(bits - 1, bits - 1, b)
    sr = z3.Extract(bits - 1, bits - 1, res)
    st.flag_v = z3.And(sa != sb, sr != sa)
    st.written_flags = True
    return res


def _apply_shift_op(val: Any, op_str: str, bits: int) -> Any:
    s = op_str.strip().lower()
    m = re.match(r"^(lsl|lsr|asr|ror)\s+#(0x[0-9a-f]+|\d+)$", s)
    if not m:
        raise ValueError(f"Unsupported shift: {op_str}")
    kind, amt = m.group(1), int(m.group(2), 0) & (bits - 1)
    if amt == 0:
        return val
    if kind == "lsl":
        return val << _bv(amt, bits)
    if kind == "lsr":
        return z3.LShR(val, _bv(amt, bits))
    if kind == "asr":
        return val >> _bv(amt, bits)
    return z3.Concat(z3.Extract(amt - 1, 0, val), z3.Extract(bits - 1, amt, val))


def _exec_region(
    raw: bytes,
    init_st: _RegionState,
    *,
    dis: list[tuple[int, str]] | None = None,
) -> _RegionState:
    if dis is None:
        dis = disassemble_with_addrs(raw)
    if not dis:
        raise ValueError("Empty region disassembly")
    st = _RegionState(
        x=list(init_st.x),
        v=list(init_st.v),
        flag_n=init_st.flag_n,
        flag_z=init_st.flag_z,
        flag_c=init_st.flag_c,
        flag_v=init_st.flag_v,
        mem=init_st.mem,
    )

    for _, insn in dis:
        parts = insn.split(None, 1)
        raw_mnem = parts[0].lower()
        ops = _split_top_args(parts[1]) if len(parts) > 1 else []

        if raw_mnem in FORBIDDEN_REGION_MNEMS or raw_mnem.startswith("b."):
            raise ValueError(f"Control/PC-relative insn forbidden in straight-line region: `{insn}`")

        if raw_mnem in ("nop", "bti", "hint"):
            continue

        # ---- MEMORY STORES ----
        if raw_mnem in ("str", "stur", "strb", "sturb", "strh", "sturh"):
            addr, wb_r, wb_v = _parse_region_mem_operand(st, ops, 1)
            tok0 = ops[0].strip().lower()
            if tok0.startswith(("q", "d", "s", "h", "b")) and tok0[1:].isdigit():
                vr, kind, _ = _parse_vreg(tok0)
                nbytes = {"b": 1, "h": 2, "s": 4, "d": 8, "q": 16}[kind or "q"]
                val = z3.Extract(nbytes * 8 - 1, 0, st.v[vr]) if nbytes < 16 else st.v[vr]
            else:
                rt, bits = _parse_gpreg(tok0)
                if raw_mnem in ("strb", "sturb"):
                    nbytes = 1
                elif raw_mnem in ("strh", "sturh"):
                    nbytes = 2
                else:
                    nbytes = bits // 8
                val = _get_x(st, rt, bits)
                if val.size() > nbytes * 8:
                    val = z3.Extract(nbytes * 8 - 1, 0, val)
            st.mem = _mem_store_le(st.mem, addr, val, nbytes)
            st.wrote_mem = True
            if wb_r is not None and wb_v is not None:
                _set_x(st, wb_r, wb_v, 64)
            continue

        if raw_mnem == "stp":
            addr, wb_r, wb_v = _parse_region_mem_operand(st, ops, 2)
            t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
            if t0.startswith(("q", "d", "s")) and t0[1:].isdigit():
                v0, k0, _ = _parse_vreg(t0)
                v1, _, _ = _parse_vreg(t1)
                nb = {"s": 4, "d": 8, "q": 16}[k0 or "q"]
                val0 = z3.Extract(nb * 8 - 1, 0, st.v[v0]) if nb < 16 else st.v[v0]
                val1 = z3.Extract(nb * 8 - 1, 0, st.v[v1]) if nb < 16 else st.v[v1]
                st.mem = _mem_store_le(st.mem, addr, val0, nb)
                st.mem = _mem_store_le(st.mem, addr + _bv(nb, 64), val1, nb)
            else:
                r0, bits = _parse_gpreg(t0)
                r1, _ = _parse_gpreg(t1)
                nb = bits // 8
                st.mem = _mem_store_le(st.mem, addr, _get_x(st, r0, bits), nb)
                st.mem = _mem_store_le(st.mem, addr + _bv(nb, 64), _get_x(st, r1, bits), nb)
            st.wrote_mem = True
            if wb_r is not None and wb_v is not None:
                _set_x(st, wb_r, wb_v, 64)
            continue

        # ---- MEMORY LOADS ----
        if raw_mnem in ("ldr", "ldur", "ldrb", "ldurb", "ldrsb", "ldursb", "ldrh", "ldurh", "ldrsh", "ldursh", "ldrsw", "ldursw"):
            addr, wb_r, wb_v = _parse_region_mem_operand(st, ops, 1)
            tok0 = ops[0].strip().lower()
            if tok0.startswith(("q", "d", "s", "h", "b")) and tok0[1:].isdigit():
                vr, kind, _ = _parse_vreg(tok0)
                nbytes = {"b": 1, "h": 2, "s": 4, "d": 8, "q": 16}[kind or "q"]
                val = _mem_load_le(st.mem, addr, nbytes)
                _set_v(st, vr, z3.ZeroExt(128 - nbytes * 8, val) if nbytes < 16 else val)
            else:
                rt, bits = _parse_gpreg(tok0)
                if raw_mnem in ("ldrb", "ldurb", "ldrsb", "ldursb"):
                    nbytes = 1
                elif raw_mnem in ("ldrh", "ldurh", "ldrsh", "ldursh"):
                    nbytes = 2
                elif raw_mnem in ("ldrsw", "ldursw"):
                    nbytes = 4
                else:
                    nbytes = bits // 8
                val = _mem_load_le(st.mem, addr, nbytes)
                if raw_mnem in ("ldrsb", "ldursb", "ldrsh", "ldursh", "ldrsw", "ldursw"):
                    val = z3.SignExt(bits - nbytes * 8, val)
                elif nbytes * 8 < bits:
                    val = z3.ZeroExt(bits - nbytes * 8, val)
                _set_x(st, rt, val, bits)
            st.read_mem = True
            if wb_r is not None and wb_v is not None:
                _set_x(st, wb_r, wb_v, 64)
            continue

        if raw_mnem in ("ldp", "ldpsw"):
            addr, wb_r, wb_v = _parse_region_mem_operand(st, ops, 2)
            t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
            if t0.startswith(("q", "d", "s")) and t0[1:].isdigit():
                v0, k0, _ = _parse_vreg(t0)
                v1, _, _ = _parse_vreg(t1)
                nb = {"s": 4, "d": 8, "q": 16}[k0 or "q"]
                val0 = _mem_load_le(st.mem, addr, nb)
                val1 = _mem_load_le(st.mem, addr + _bv(nb, 64), nb)
                _set_v(st, v0, z3.ZeroExt(128 - nb * 8, val0) if nb < 16 else val0)
                _set_v(st, v1, z3.ZeroExt(128 - nb * 8, val1) if nb < 16 else val1)
            else:
                r0, bits = _parse_gpreg(t0)
                r1, _ = _parse_gpreg(t1)
                nb = 4 if raw_mnem == "ldpsw" else (bits // 8)
                val0 = _mem_load_le(st.mem, addr, nb)
                val1 = _mem_load_le(st.mem, addr + _bv(nb, 64), nb)
                if raw_mnem == "ldpsw":
                    val0 = z3.SignExt(32, val0)
                    val1 = z3.SignExt(32, val1)
                _set_x(st, r0, val0, bits)
                _set_x(st, r1, val1, bits)
            st.read_mem = True
            if wb_r is not None and wb_v is not None:
                _set_x(st, wb_r, wb_v, 64)
            continue

        # ---- NEON OPS ----
        if "." in raw_mnem:
            mnem, arr = raw_mnem.split(".", 1)
            if mnem in ("mov", "ins") and arr in ("b", "h", "s", "d"):
                w = {"b": 8, "h": 16, "s": 32, "d": 64}[arr]
                cnt = 128 // w
                t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
                if t0.startswith("v") and t1.startswith(("w", "x")):
                    vd, _, lane_d = _parse_vreg(t0)
                    rn, _ = _parse_gpreg(t1)
                    lanes = _lanes(st.v[vd], cnt, w)
                    lanes[lane_d or 0] = z3.Extract(w - 1, 0, _get_x(st, rn, 64))
                    _set_v(st, vd, _pack(lanes))
                elif t0.startswith(("w", "x")) and t1.startswith("v"):
                    rd, bits = _parse_gpreg(t0)
                    vn, _, lane_n = _parse_vreg(t1)
                    lane = _lanes(st.v[vn], cnt, w)[lane_n or 0]
                    _set_x(st, rd, z3.ZeroExt(bits - w, lane) if bits > w else z3.Extract(bits - 1, 0, lane), bits)
                elif t0.startswith("v") and t1.startswith("v"):
                    vd, _, lane_d = _parse_vreg(t0)
                    vn, _, lane_n = _parse_vreg(t1)
                    ld = _lanes(st.v[vd], cnt, w)
                    ln = _lanes(st.v[vn], cnt, w)
                    ld[lane_d or 0] = ln[lane_n or 0]
                    _set_v(st, vd, _pack(ld))
                else:
                    raise NotImplementedError(f"Unsupported NEON lane op: `{insn}`")
                continue
            if mnem == "mov" and arr in ("8b", "16b"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                res = st.v[vn]
                if arr == "8b":
                    res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                _set_v(st, vd, res)
                continue
            if mnem in ("eor", "orr", "and", "bic", "orn"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                a, b = st.v[vn], st.v[vm]
                if mnem == "eor":
                    res = a ^ b
                elif mnem == "orr":
                    res = a | b
                elif mnem == "and":
                    res = a & b
                elif mnem == "bic":
                    res = a & (~b)
                else:
                    res = a | (~b)
                if arr in ("8b", "4h", "2s", "1d"):
                    res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                _set_v(st, vd, res)
                continue
            if mnem == "eor3":
                vd, _, _ = _parse_vreg(ops[0])
                v1, _, _ = _parse_vreg(ops[1])
                v2, _, _ = _parse_vreg(ops[2])
                v3, _, _ = _parse_vreg(ops[3])
                _set_v(st, vd, st.v[v1] ^ st.v[v2] ^ st.v[v3])
                continue
            if mnem == "bcax":
                vd, _, _ = _parse_vreg(ops[0])
                v1, _, _ = _parse_vreg(ops[1])
                v2, _, _ = _parse_vreg(ops[2])
                v3, _, _ = _parse_vreg(ops[3])
                _set_v(st, vd, st.v[v1] ^ (st.v[v2] & (~st.v[v3])))
                continue
            if mnem == "rax1":
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                la = _lanes(st.v[vn], 2, 64)
                lb = _lanes(st.v[vm], 2, 64)
                _set_v(
                    st,
                    vd,
                    _pack([a ^ z3.Concat(z3.Extract(62, 0, b), z3.Extract(63, 63, b)) for a, b in zip(la, lb)]),
                )
                continue
            if mnem == "xar":
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                sh = _parse_imm(ops[3]) & 63
                la = _lanes(st.v[vn], 2, 64)
                lb = _lanes(st.v[vm], 2, 64)
                _set_v(
                    st,
                    vd,
                    _pack(
                        [
                            z3.Concat(z3.Extract(sh - 1, 0, a ^ b), z3.Extract(63, sh, a ^ b)) if sh else (a ^ b)
                            for a, b in zip(la, lb)
                        ]
                    ),
                )
                continue
            if mnem in ("shl", "ushr", "sshr", "sli", "sri"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                sh = _parse_imm(ops[2])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                ld = _lanes(st.v[vd], cnt, w)
                out_l = []
                for d_l, a in zip(ld, la):
                    if mnem == "shl":
                        out_l.append(a << _bv(sh, w))
                    elif mnem == "ushr":
                        out_l.append(z3.LShR(a, _bv(sh, w)))
                    elif mnem == "sshr":
                        out_l.append(a >> _bv(sh, w))
                    elif mnem == "sli":
                        low_m = (1 << sh) - 1 if sh < w else (1 << w) - 1
                        out_l.append((d_l & _bv(low_m, w)) | (a << _bv(sh, w)))
                    else:
                        hi_m = ((1 << w) - 1) ^ ((1 << (w - sh)) - 1) if sh < w else ((1 << w) - 1)
                        out_l.append((d_l & _bv(hi_m, w)) | z3.LShR(a, _bv(sh, w)))
                _set_v(st, vd, _pack(out_l))
                continue
            if mnem in ("add", "sub"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                lb = _lanes(st.v[vm], cnt, w)
                _set_v(st, vd, _pack([(a + b if mnem == "add" else a - b) for a, b in zip(la, lb)]))
                continue
            if mnem == "movi":
                vd, _, _ = _parse_vreg(ops[0])
                imm = _parse_imm(ops[1]) if len(ops) > 1 else 0
                if imm == 0:
                    _set_v(st, vd, _bv(0, 128))
                    continue
            raise NotImplementedError(f"Unsupported NEON region insn: `{insn}`")

        # ---- CROSS-DOMAIN FMOV ----
        if raw_mnem == "fmov":
            t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
            if t0.startswith(("w", "x")) and t1.startswith(("s", "d")):
                rd, bits = _parse_gpreg(t0)
                vr, _, _ = _parse_vreg(t1)
                _set_x(st, rd, z3.Extract(bits - 1, 0, st.v[vr]), bits)
                continue
            if t0.startswith(("s", "d")) and t1.startswith(("w", "x")):
                vr, kind, _ = _parse_vreg(t0)
                rn, _ = _parse_gpreg(t1)
                bw = 32 if kind == "s" else 64
                _set_v(st, vr, z3.ZeroExt(128 - bw, z3.Extract(bw - 1, 0, _get_x(st, rn, 64))))
                continue
            raise NotImplementedError(f"Unsupported fmov: `{insn}`")

        # ---- SCALAR ALU / COMPARE / CSEL ----
        if raw_mnem in ("mov", "movz"):
            if ops[0].strip().lower().startswith("v") or ops[1].strip().lower().startswith("v"):
                vr, arr_d, _ = _parse_vreg(ops[0])
                vn, arr_n, _ = _parse_vreg(ops[1])
                res = st.v[vn]
                if (arr_d or arr_n) in ("8b", "4h", "2s", "1d"):
                    res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                _set_v(st, vr, res)
                continue
            rd, bits = _parse_gpreg(ops[0])
            if ops[1].strip().startswith("#"):
                val = _parse_imm(ops[1])
                if len(ops) > 2 and ops[2].strip().lower().startswith("lsl"):
                    val <<= _parse_imm(ops[2].split()[1])
                _set_x(st, rd, _bv(val, bits), bits)
            else:
                rn, _ = _parse_gpreg(ops[1])
                _set_x(st, rd, _get_x(st, rn, bits), bits)
            continue

        if raw_mnem in ("add", "adds", "sub", "subs"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            a = _get_x(st, rn, bits)
            if ops[2].strip().startswith("#"):
                imm = _parse_imm(ops[2])
                if len(ops) > 3 and ops[3].strip().lower().startswith("lsl"):
                    imm <<= _parse_imm(ops[3].split()[1])
                b = _bv(imm, bits)
            else:
                rm, _ = _parse_gpreg(ops[2])
                b = _get_x(st, rm, bits)
                if len(ops) > 3:
                    b = _apply_shift_op(b, ops[3], bits)
            if raw_mnem == "add":
                _set_x(st, rd, a + b, bits)
            elif raw_mnem == "sub":
                _set_x(st, rd, a - b, bits)
            elif raw_mnem == "adds":
                _set_x(st, rd, _set_add_flags(st, a, b, bits), bits)
            else:
                _set_x(st, rd, _set_sub_flags(st, a, b, bits), bits)
            continue

        if raw_mnem in ("cmp", "cmn"):
            rn, bits = _parse_gpreg(ops[0])
            a = _get_x(st, rn, bits)
            if ops[1].strip().startswith("#"):
                imm = _parse_imm(ops[1])
                if len(ops) > 2 and ops[2].strip().lower().startswith("lsl"):
                    imm <<= _parse_imm(ops[2].split()[1])
                b = _bv(imm, bits)
            else:
                rm, _ = _parse_gpreg(ops[1])
                b = _get_x(st, rm, bits)
                if len(ops) > 2:
                    b = _apply_shift_op(b, ops[2], bits)
            if raw_mnem == "cmp":
                _set_sub_flags(st, a, b, bits)
            else:
                _set_add_flags(st, a, b, bits)
            continue

        if raw_mnem in ("neg", "negs"):
            rd, bits = _parse_gpreg(ops[0])
            rm, _ = _parse_gpreg(ops[1])
            b = _get_x(st, rm, bits)
            if len(ops) > 2:
                b = _apply_shift_op(b, ops[2], bits)
            if raw_mnem == "neg":
                _set_x(st, rd, _bv(0, bits) - b, bits)
            else:
                _set_x(st, rd, _set_sub_flags(st, _bv(0, bits), b, bits), bits)
            continue

        if raw_mnem in ("and", "ands", "orr", "orn", "eor", "eon", "bic", "bics"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            a = _get_x(st, rn, bits)
            if ops[2].strip().startswith("#"):
                b = _bv(_parse_imm(ops[2]), bits)
            else:
                rm, _ = _parse_gpreg(ops[2])
                b = _get_x(st, rm, bits)
                if len(ops) > 3:
                    b = _apply_shift_op(b, ops[3], bits)
            if raw_mnem in ("and", "ands"):
                res = a & b
            elif raw_mnem == "orr":
                res = a | b
            elif raw_mnem == "orn":
                res = a | (~b)
            elif raw_mnem == "eor":
                res = a ^ b
            elif raw_mnem == "eon":
                res = a ^ (~b)
            else:
                res = a & (~b)
            _set_x(st, rd, res, bits)
            if raw_mnem in ("ands", "bics"):
                st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
                st.flag_z = res == _bv(0, bits)
                st.flag_c = z3.BoolVal(False)
                st.flag_v = z3.BoolVal(False)
                st.written_flags = True
            continue

        if raw_mnem == "mvn":
            rd, bits = _parse_gpreg(ops[0])
            rm, _ = _parse_gpreg(ops[1])
            b = _get_x(st, rm, bits)
            if len(ops) > 2:
                b = _apply_shift_op(b, ops[2], bits)
            _set_x(st, rd, ~b, bits)
            continue

        if raw_mnem in ("csel", "csinc", "csinv", "csneg"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            cond = _eval_cond(st, ops[3])
            tv = _get_x(st, rn, bits)
            fv = _get_x(st, rm, bits)
            if raw_mnem == "csinc":
                fv = fv + _bv(1, bits)
            elif raw_mnem == "csinv":
                fv = ~fv
            elif raw_mnem == "csneg":
                fv = -fv
            _set_x(st, rd, z3.If(cond, tv, fv), bits)
            continue

        if raw_mnem in ("cset", "csetm"):
            rd, bits = _parse_gpreg(ops[0])
            cond = _eval_cond(st, ops[1])
            _set_x(st, rd, z3.If(cond, _bv(1 if raw_mnem == "cset" else -1, bits), _bv(0, bits)), bits)
            continue

        if raw_mnem in ("cinc", "cinv", "cneg"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            cond = _eval_cond(st, ops[2])
            v = _get_x(st, rn, bits)
            tv = (v + _bv(1, bits)) if raw_mnem == "cinc" else ((~v) if raw_mnem == "cinv" else (-v))
            _set_x(st, rd, z3.If(cond, tv, v), bits)
            continue

        raise NotImplementedError(f"Unsupported ARM64 region insn: `{insn}`")

    return st


def compute_conservative_live_out(
    dis: list[tuple[int, str]],
    end_idx: int,
) -> tuple[set[int], set[int], bool]:
    """Conservatively compute `(live_gprs, live_vregs, live_flags)` after `end_idx`.

    Starts with ALL registers & flags LIVE and ONLY removes a register if the
    straight-line suffix starting at `end_idx` unconditionally overwrites it
    before reading it (or reaches `ret` without reading a caller-saved scratch).
    Never removes a register once any branch or call is encountered.
    """
    live_g = set(range(31))
    live_v = set(range(32))
    live_flags = True
    read_g: set[int] = set()
    read_v: set[int] = set()
    read_flags = False

    def _scan_reads(ops_list: list[str]) -> None:
        for op in ops_list:
            for tok in re.findall(r"\b(?:[xw](?:\d+|zr)|[vqdshb]\d+)\b", op.lower()):
                if tok.startswith(("x", "w")):
                    r, _ = _parse_gpreg(tok)
                    if r < 31:
                        read_g.add(r)
                else:
                    vr, _, _ = _parse_vreg(tok)
                    read_v.add(vr)

    for _, insn in dis[end_idx:]:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        base = mnem.split(".")[0]
        ops = _split_top_args(parts[1]) if len(parts) > 1 else []

        if mnem == "ret":
            # At `ret`, caller-saved scratch regs x9..x15 and v1..v7/v16..v31 are dead if unread.
            for r in range(9, 16):
                if r not in read_g:
                    live_g.discard(r)
            for v in list(range(1, 8)) + list(range(16, 32)):
                if v not in read_v:
                    live_v.discard(v)
            if not read_flags:
                live_flags = False
            break

        # Any branch or call stops dead-register elimination conservatively!
        if mnem in FORBIDDEN_REGION_MNEMS or mnem.startswith("b."):
            if mnem.startswith("b."):
                read_flags = True
            _scan_reads(ops)
            break

        if base in ("csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "adc", "adcs", "sbc", "sbcs", "ccmp", "ccmn"):
            read_flags = True

        # Stores read ALL operands; loads write ops[0] (and ops[1] for ldp) and read address regs
        if base.startswith(("str", "stp", "stur", "st1")):
            _scan_reads(ops)
            continue

        if base.startswith(("ldr", "ldur", "ldp", "ldpsw")):
            dst_cnt = 2 if base in ("ldp", "ldpsw") else 1
            _scan_reads(ops[dst_cnt:])
            for d_op in ops[:dst_cnt]:
                t = d_op.strip().lower()
                if re.match(r"^[xw]\d+$", t):
                    r, _ = _parse_gpreg(t)
                    if r < 31 and r not in read_g:
                        live_g.discard(r)
                elif re.match(r"^[vqdshb]\d+$", t):
                    vr, _, _ = _parse_vreg(t)
                    if vr not in read_v:
                        live_v.discard(vr)
            continue

        # Standard ALU/NEON op
        reads_dst = base in ("sli", "sri", "bsl", "bit", "bif", "movk", "ins", "mla", "mls", "usra", "ssra", "bfi", "bfxil", "bfm")
        if base == "mov" and "." in mnem and ops and "[" in ops[0]:
            reads_dst = True
        if base in ("cmp", "cmn", "tst"):
            _scan_reads(ops)
            if not read_flags:
                live_flags = False
            continue

        _scan_reads(ops if reads_dst else ops[1:])
        if ops and not reads_dst:
            t = ops[0].strip().lower()
            if re.match(r"^[xw]\d+$", t):
                r, _ = _parse_gpreg(t)
                if r < 31 and r not in read_g:
                    live_g.discard(r)
            elif re.match(r"^[vqdshb]\d+$", t):
                vr, _, _ = _parse_vreg(t)
                if vr not in read_v:
                    live_v.discard(vr)
        if base in ("adds", "subs", "ands", "bics", "negs", "adcs", "sbcs") and not read_flags:
            live_flags = False

    return live_g, live_v, live_flags


def find_region_barriers_and_targets(
    dis: list[tuple[int, str]],
    reloc_rel_offsets: set[int] | list[int] | tuple[int, ...] = (),
) -> tuple[bool, set[int], set[int]]:
    """Return `(safe_for_regions, barrier_indices, branch_target_indices)`.

    - `safe_for_regions` is False if the function contains an indirect jump (`br`)
      whose targets cannot be statically bounded.
    - `barrier_indices`: instruction indices that MUST NOT be modified (relocations,
      branches, calls, PC-relative ops, traps).
    - `branch_target_indices`: instruction indices targeted by an internal branch
      (may START a region, but MUST NEVER lie strictly inside `(start, end)`).
    """
    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}
    reloc_idx = {int(r) // 4 for r in reloc_rel_offsets}
    barriers: set[int] = set(reloc_idx)
    targets: set[int] = set()

    for i, (_, insn) in enumerate(dis):
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""

        if mnem == "br":
            return False, barriers, targets

        is_ctrl = mnem in FORBIDDEN_REGION_MNEMS or mnem.startswith("b.")
        if is_ctrl:
            barriers.add(i)
            # Extract internal branch target address if present
            if mnem in ("b", "cbz", "cbnz", "tbz", "tbnz") or mnem.startswith("b."):
                m = re.search(r"0x([0-9a-fA-F]+)", rest)
                if m:
                    t_addr = int(m.group(1), 16)
                    if t_addr in addr_to_idx:
                        targets.add(addr_to_idx[t_addr])

    return True, barriers, targets


def prove_region_equiv_z3(
    orig_raw: bytes,
    opt_raw: bytes,
    *,
    live_out_gprs: set[int] | None = None,
    live_out_vregs: set[int] | None = None,
    live_out_flags: bool = True,
    timeout_ms: int = 5000,
    return_smt2: bool = False,
    orig_dis: list[tuple[int, str]] | None = None,
    opt_dis: list[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Formally prove two straight-line ARM64 regions equivalent under unrestricted flat memory."""
    t0 = time.perf_counter()
    init_x = [z3.BitVec(f"r_x{i}", 64) for i in range(31)] + [_bv(0, 64), z3.BitVec("r_sp", 64)]
    init_v = [z3.BitVec(f"r_v{i}", 128) for i in range(32)]
    init_st = _RegionState(
        x=init_x,
        v=init_v,
        flag_n=z3.Bool("r_N"),
        flag_z=z3.Bool("r_Z"),
        flag_c=z3.Bool("r_C"),
        flag_v=z3.Bool("r_V"),
        mem=z3.Array("r_mem", z3.BitVecSort(64), z3.BitVecSort(8)),
    )

    try:
        st_a = _exec_region(orig_raw, init_st, dis=orig_dis)
        st_b = _exec_region(opt_raw, init_st, dis=opt_dis)
    except Exception as exc:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"region_lift_error:{exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    check_g = set(range(31)) if live_out_gprs is None else set(live_out_gprs)
    check_v = set(range(32)) if live_out_vregs is None else set(live_out_vregs)
    diffs: list[Any] = []

    for r in sorted((st_a.written_x | st_b.written_x) & check_g):
        diffs.append(st_a.x[r] != st_b.x[r])
    if st_a.written_sp or st_b.written_sp:
        diffs.append(st_a.x[32] != st_b.x[32])
    for vr in sorted((st_a.written_v | st_b.written_v) & check_v):
        diffs.append(st_a.v[vr] != st_b.v[vr])
    if live_out_flags and (st_a.written_flags or st_b.written_flags):
        diffs.append(st_a.flag_n != st_b.flag_n)
        diffs.append(st_a.flag_z != st_b.flag_z)
        diffs.append(st_a.flag_c != st_b.flag_c)
        diffs.append(st_a.flag_v != st_b.flag_v)

    uses_mem = st_a.wrote_mem or st_b.wrote_mem or st_a.read_mem or st_b.read_mem
    if st_a.wrote_mem or st_b.wrote_mem:
        diffs.append(st_a.mem != st_b.mem)

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    if len(diffs) == 1:
        solver.add(diffs[0])
    elif len(diffs) > 1:
        solver.add(z3.Or(*diffs))
    else:
        solver.add(z3.BoolVal(False))

    smt2_text: str | None = None
    if return_smt2:
        logic = "QF_ABV" if uses_mem else "QF_BV"
        smt2_text = f"(set-logic {logic})\n" + solver.to_smt2()

    verdict = solver.check()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out: dict[str, Any] = {
        "available": True,
        "proved_equiv": verdict == z3.unsat,
        "logic": "QF_ABV" if uses_mem else "QF_BV",
        "aliasing_assumptions": "none_unrestricted_flat_mem",
        "ct_static": True,  # Straight-line regions have zero branches & constant/base+imm addressing
        "status": "proved_region_equiv_all_states" if verdict == z3.unsat else (
            "region_counterexample_found" if verdict == z3.sat else "region_z3_timeout"
        ),
        "elapsed_ms": elapsed_ms,
    }
    if smt2_text is not None:
        out["smt2"] = smt2_text
    return out
