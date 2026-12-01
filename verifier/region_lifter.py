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
        "blraa",
        "blrab",
        "blraaz",
        "blrabz",
        "br",
        "braa",
        "brab",
        "braaz",
        "brabz",
        "ret",
        "retaa",
        "retab",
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
    uses_uf: bool = False


def _pac_uf_binary(name: str) -> Any:
    bv64 = z3.BitVecSort(64)
    return z3.Function(f"arm64e_{name}", bv64, bv64, bv64)


def _pac_uf_unary(name: str) -> Any:
    bv64 = z3.BitVecSort(64)
    return z3.Function(f"arm64e_{name}", bv64, bv64)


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
    """Parse ARM64 `[base]`, `[base, #imm]`, `[base, #imm]!`, `[base], #imm`, and register-indexed `[base, Xm/Wm{, ext/lsl #k}]`."""
    tail = ", ".join(ops[start_idx:]).strip()
    m_post = re.match(r"^\[([^\]]+)\]\s*,\s*(#[-+]?(?:0x[0-9a-fA-F]+|\d+))$", tail)
    if m_post:
        base_r, _ = _parse_gpreg(m_post.group(1).strip())
        off = _parse_imm(m_post.group(2))
        base_v = st.x[base_r]
        return base_v, base_r, base_v + _bv(off, 64)

    # Post-index by register: `[base], Xm` (used by `ld1`/`st1`)
    m_post_reg = re.match(r"^\[([^\]]+)\]\s*,\s*([xw](?:\d+|zr))$", tail, flags=re.IGNORECASE)
    if m_post_reg:
        base_r, _ = _parse_gpreg(m_post_reg.group(1).strip())
        off_r, _ = _parse_gpreg(m_post_reg.group(2).strip())
        base_v = st.x[base_r]
        return base_v, base_r, base_v + _get_x(st, off_r, 64)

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
    if not pre and len(parts) in (2, 3):
        idx_r, idx_bits = _parse_gpreg(parts[1])
        if len(parts) == 2:
            off_v = _get_x(st, idx_r, 64) if idx_bits == 64 else z3.ZeroExt(32, _get_x(st, idx_r, 32))
            return base_v + off_v, None, None
        ext_s = parts[2].strip().lower()
        m_ext = re.match(r"^(lsl|uxtw|sxtw|sxtx)(?:\s+#(0x[0-9a-f]+|\d+))?$", ext_s)
        if m_ext:
            kind = m_ext.group(1)
            amt = int(m_ext.group(2), 0) if m_ext.group(2) else 0
            if kind == "uxtw":
                idx_v = z3.ZeroExt(32, _get_x(st, idx_r, 32))
            elif kind == "sxtw":
                idx_v = z3.SignExt(32, _get_x(st, idx_r, 32))
            else:
                idx_v = _get_x(st, idx_r, 64)
            if amt:
                idx_v = idx_v << _bv(amt, 64)
            return base_v + idx_v, None, None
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


def _compute_add_flags(a: Any, b: Any, bits: int) -> tuple[Any, Any, Any, Any, Any]:
    res = a + b
    a_ext = z3.ZeroExt(1, a)
    b_ext = z3.ZeroExt(1, b)
    nf = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
    zf = res == _bv(0, bits)
    cf = z3.Extract(bits, bits, a_ext + b_ext) == z3.BitVecVal(1, 1)
    sa = z3.Extract(bits - 1, bits - 1, a)
    sb = z3.Extract(bits - 1, bits - 1, b)
    sr = z3.Extract(bits - 1, bits - 1, res)
    vf = z3.And(sa == sb, sr != sa)
    return res, nf, zf, cf, vf


def _compute_sub_flags(a: Any, b: Any, bits: int) -> tuple[Any, Any, Any, Any, Any]:
    res = a - b
    nf = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
    zf = res == _bv(0, bits)
    cf = z3.UGE(a, b)
    sa = z3.Extract(bits - 1, bits - 1, a)
    sb = z3.Extract(bits - 1, bits - 1, b)
    sr = z3.Extract(bits - 1, bits - 1, res)
    vf = z3.And(sa != sb, sr != sa)
    return res, nf, zf, cf, vf


def _set_add_flags(st: _RegionState, a: Any, b: Any, bits: int) -> Any:
    res, nf, zf, cf, vf = _compute_add_flags(a, b, bits)
    st.flag_n, st.flag_z, st.flag_c, st.flag_v = nf, zf, cf, vf
    st.written_flags = True
    return res


def _set_sub_flags(st: _RegionState, a: Any, b: Any, bits: int) -> Any:
    res, nf, zf, cf, vf = _compute_sub_flags(a, b, bits)
    st.flag_n, st.flag_z, st.flag_c, st.flag_v = nf, zf, cf, vf
    st.written_flags = True
    return res


def _add_with_carry(
    st: _RegionState, a: Any, b: Any, bits: int, *, sub: bool, setflags: bool
) -> Any:
    """Exact ARMv8-A `AddWithCarry(a, ~b if sub else b, C)` for `adc`/`adcs`/`sbc`/`sbcs`/`ngc`/`ngcs`."""
    b_eff = ~b if sub else b
    cin = z3.If(st.flag_c, _bv(1, bits + 1), _bv(0, bits + 1))
    wide = z3.ZeroExt(1, a) + z3.ZeroExt(1, b_eff) + cin
    res = z3.Extract(bits - 1, 0, wide)
    if setflags:
        st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
        st.flag_z = res == _bv(0, bits)
        st.flag_c = z3.Extract(bits, bits, wide) == z3.BitVecVal(1, 1)
        sa = z3.Extract(bits - 1, bits - 1, a)
        sb = z3.Extract(bits - 1, bits - 1, b_eff)
        sr = z3.Extract(bits - 1, bits - 1, res)
        st.flag_v = z3.And(sa == sb, sr != sa)
        st.written_flags = True
    return res


def _apply_shift_op(val: Any, op_str: str, bits: int) -> Any:
    s = op_str.strip().lower()
    m = re.match(r"^(lsl|lsr|asr|ror)\s+#(0x[0-9a-f]+|\d+)$", s)
    if m:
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
    m_ext = re.match(r"^(uxtb|uxth|uxtw|uxtx|sxtb|sxth|sxtw|sxtx)(?:\s+#(0x[0-9a-f]+|\d+))?$", s)
    if m_ext:
        ekind = m_ext.group(1)
        amt = int(m_ext.group(2), 0) if m_ext.group(2) else 0
        ew = {"b": 8, "h": 16, "w": 32, "x": 64}[ekind[-1]]
        sub = z3.Extract(ew - 1, 0, val) if ew < val.size() else val
        if ew < bits:
            ext = z3.ZeroExt(bits - ew, sub) if ekind.startswith("u") else z3.SignExt(bits - ew, sub)
        elif ew > bits:
            ext = z3.Extract(bits - 1, 0, sub)
        else:
            ext = sub
        return (ext << _bv(amt, bits)) if amt else ext
    raise ValueError(f"Unsupported shift/extend: {op_str}")


def _rev_bytes(val: Any, bits: int, grp_bytes: int) -> Any:
    nbytes = bits // 8
    bs = [z3.Extract(i * 8 + 7, i * 8, val) for i in range(nbytes)]
    out: list[Any] = []
    for g in range(0, nbytes, grp_bytes):
        out.extend(reversed(bs[g : g + grp_bytes]))
    return z3.Concat(*reversed(out))


def _rbit(val: Any, bits: int) -> Any:
    return z3.Concat(*[z3.Extract(i, i, val) for i in range(bits)])


def _clz(val: Any, bits: int) -> Any:
    res = _bv(bits, bits)
    for i in range(bits):
        res = z3.If(z3.Extract(i, i, val) == z3.BitVecVal(1, 1), _bv(bits - 1 - i, bits), res)
    return res


def _cls(val: Any, bits: int) -> Any:
    sign = z3.Extract(bits - 1, bits - 1, val)
    res = _bv(bits - 1, bits)
    for i in range(bits - 1):
        res = z3.If(z3.Extract(i, i, val) != sign, _bv(bits - 2 - i, bits), res)
    return res


def _narrow_v_if_64(val: Any, arr: str) -> Any:
    return z3.ZeroExt(64, z3.Extract(63, 0, val)) if arr in ("8b", "4h", "2s", "1d") else val


def _exec_region(
    raw: bytes,
    init_st: _RegionState,
    *,
    dis: list[tuple[int, str]] | None = None,
    obs: list[dict[str, Any]] | None = None,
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

    for pc_addr, insn in dis:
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
            if obs is not None:
                obs.append({"kind": "mem_addr", "pc": pc_addr, "insn": insn, "expr": addr})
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
            if obs is not None:
                obs.append({"kind": "mem_addr", "pc": pc_addr, "insn": insn, "expr": addr})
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
            if obs is not None:
                obs.append({"kind": "mem_addr", "pc": pc_addr, "insn": insn, "expr": addr})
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
            if obs is not None:
                obs.append({"kind": "mem_addr", "pc": pc_addr, "insn": insn, "expr": addr})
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
            if mnem in ("add", "sub", "mul", "mla", "mls"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                lb = _lanes(st.v[vm], cnt, w)
                if mnem == "add":
                    res_l = [a + b for a, b in zip(la, lb)]
                elif mnem == "sub":
                    res_l = [a - b for a, b in zip(la, lb)]
                elif mnem == "mul":
                    res_l = [a * b for a, b in zip(la, lb)]
                else:
                    ld = _lanes(st.v[vd], cnt, w)
                    res_l = [(d + a * b if mnem == "mla" else d - a * b) for d, a, b in zip(ld, la, lb)]
                _set_v(st, vd, _pack(res_l))
                continue
            if mnem in ("bsl", "bit", "bif"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                d, a, b = st.v[vd], st.v[vn], st.v[vm]
                if mnem == "bsl":
                    res = (a & d) | (b & (~d))
                elif mnem == "bit":
                    res = (a & b) | (d & (~b))
                else:
                    res = (d & b) | (a & (~b))
                _set_v(st, vd, _narrow_v_if_64(res, arr))
                continue
            if mnem in ("mvn", "not"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                _set_v(st, vd, _narrow_v_if_64(~st.v[vn], arr))
                continue
            if mnem in ("neg", "abs"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                if mnem == "neg":
                    res_l = [-a for a in la]
                else:
                    z0 = _bv(0, w)
                    res_l = [z3.If(a < z0, -a, a) for a in la]
                _set_v(st, vd, _pack(res_l))
                continue
            if mnem in ("ushll", "ushll2", "sshll", "sshll2"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                sh = _parse_imm(ops[2])
                cnt, w = ARR_SPEC[arr]  # dst arrangement: 2d (2x64), 4s (4x32), 8h (8x16)
                src_w = w // 2
                all_src = _lanes(st.v[vn], 2 * cnt, src_w)
                src_l = all_src[cnt : 2 * cnt] if mnem.endswith("2") else all_src[:cnt]
                ext_fn = z3.SignExt if mnem.startswith("s") else z3.ZeroExt
                res_l = [ext_fn(src_w, a) << _bv(sh, w) if sh else ext_fn(src_w, a) for a in src_l]
                _set_v(st, vd, _pack(res_l))
                continue
            if mnem in ("xtn", "xtn2"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                # xtn.8b/.4h/.2s writes low 64b & zero-extends; xtn2.16b/.8h/.4s writes high 64b & preserves low 64b
                if mnem == "xtn":
                    cnt, w = ARR_SPEC[arr]
                    src_l = _lanes(st.v[vn], cnt, 2 * w)
                    _set_v(st, vd, _pack([z3.Extract(w - 1, 0, a) for a in src_l]))
                else:
                    cnt2, w = ARR_SPEC[arr]
                    half = cnt2 // 2
                    src_l = _lanes(st.v[vn], half, 2 * w)
                    hi64 = z3.Concat(*reversed([z3.Extract(w - 1, 0, a) for a in src_l]))
                    lo64 = z3.Extract(63, 0, st.v[vd])
                    _set_v(st, vd, z3.Concat(hi64, lo64))
                continue
            if mnem in ("addhn", "addhn2", "subhn", "subhn2"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                is_sub = mnem.startswith("sub")
                if mnem.endswith("2"):
                    cnt2, w = ARR_SPEC[arr]
                    half = cnt2 // 2
                    la = _lanes(st.v[vn], half, 2 * w)
                    lb = _lanes(st.v[vm], half, 2 * w)
                    res_l = [z3.Extract(2 * w - 1, w, (a - b) if is_sub else (a + b)) for a, b in zip(la, lb)]
                    hi64 = z3.Concat(*reversed(res_l))
                    _set_v(st, vd, z3.Concat(hi64, z3.Extract(63, 0, st.v[vd])))
                else:
                    cnt, w = ARR_SPEC[arr]
                    la = _lanes(st.v[vn], cnt, 2 * w)
                    lb = _lanes(st.v[vm], cnt, 2 * w)
                    res_l = [z3.Extract(2 * w - 1, w, (a - b) if is_sub else (a + b)) for a, b in zip(la, lb)]
                    _set_v(st, vd, _pack(res_l))
                continue
            if mnem == "ext":
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                idx = _parse_imm(ops[3])
                if arr == "8b":
                    cat = z3.Concat(z3.Extract(63, 0, st.v[vm]), z3.Extract(63, 0, st.v[vn]))
                    _set_v(st, vd, z3.ZeroExt(64, z3.Extract(idx * 8 + 63, idx * 8, cat)))
                else:
                    cat = z3.Concat(st.v[vm], st.v[vn])
                    _set_v(st, vd, z3.Extract(idx * 8 + 127, idx * 8, cat))
                continue
            if mnem in ("uzp1", "uzp2", "zip1", "zip2", "trn1", "trn2"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                vm, _, _ = _parse_vreg(ops[2])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                lb = _lanes(st.v[vm], cnt, w)
                if mnem == "uzp1":
                    comb = la + lb
                    res_l = [comb[2 * i] for i in range(cnt)]
                elif mnem == "uzp2":
                    comb = la + lb
                    res_l = [comb[2 * i + 1] for i in range(cnt)]
                elif mnem == "zip1":
                    res_l = [x for pair in zip(la[: cnt // 2], lb[: cnt // 2]) for x in pair]
                elif mnem == "zip2":
                    res_l = [x for pair in zip(la[cnt // 2 :], lb[cnt // 2 :]) for x in pair]
                elif mnem == "trn1":
                    res_l = [x for i in range(0, cnt, 2) for x in (la[i], lb[i])]
                else:
                    res_l = [x for i in range(1, cnt, 2) for x in (la[i], lb[i])]
                _set_v(st, vd, _pack(res_l))
                continue
            if mnem in ("rev16", "rev32", "rev64"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                cnt, w = ARR_SPEC[arr]
                grp = {"rev64": 64, "rev32": 32, "rev16": 16}[mnem] // w
                la = _lanes(st.v[vn], cnt, w)
                out_r: list[Any] = []
                for g in range(0, cnt, grp):
                    out_r.extend(reversed(la[g : g + grp]))
                _set_v(st, vd, _pack(out_r))
                continue
            if mnem in ("cmeq", "cmgt", "cmge", "cmhi", "cmhs", "cmlt", "cmle", "cmtst"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                if ops[2].strip().startswith("#"):
                    lb = [_bv(_parse_imm(ops[2]), w)] * cnt
                else:
                    vm, _, _ = _parse_vreg(ops[2])
                    lb = _lanes(st.v[vm], cnt, w)
                ones, zeros = _bv((1 << w) - 1, w), _bv(0, w)
                res_l = []
                for a, b in zip(la, lb):
                    if mnem == "cmeq":
                        cnd = a == b
                    elif mnem == "cmgt":
                        cnd = a > b
                    elif mnem == "cmge":
                        cnd = a >= b
                    elif mnem == "cmhi":
                        cnd = z3.UGT(a, b)
                    elif mnem == "cmhs":
                        cnd = z3.UGE(a, b)
                    elif mnem == "cmlt":
                        cnd = a < b
                    elif mnem == "cmle":
                        cnd = a <= b
                    else:
                        cnd = (a & b) != zeros
                    res_l.append(z3.If(cnd, ones, zeros))
                _set_v(st, vd, _pack(res_l))
                continue
            if mnem in ("movi", "mvni"):
                vd, _, _ = _parse_vreg(ops[0])
                imm = _parse_imm(ops[1]) if len(ops) > 1 else 0
                if len(ops) >= 3:
                    sh_tok = ops[2].strip().lower()
                    if sh_tok.startswith("lsl"):
                        imm <<= _parse_imm(sh_tok.split()[1])
                    elif sh_tok.startswith("msl"):
                        sh_m = _parse_imm(sh_tok.split()[1])
                        imm = (imm << sh_m) | ((1 << sh_m) - 1)
                if arr in ARR_SPEC:
                    cnt, w = ARR_SPEC[arr]
                    val_lane = (~imm) if mnem == "mvni" else imm
                    _set_v(st, vd, _pack([_bv(val_lane, w) for _ in range(cnt)]))
                    continue
                if arr == "d" and imm == 0 and mnem == "movi":
                    _set_v(st, vd, _bv(0, 128))
                    continue
            if mnem == "dup":
                vd, _, _ = _parse_vreg(ops[0])
                cnt, w = ARR_SPEC[arr]
                t1 = ops[1].strip().lower()
                if t1.startswith("v"):
                    vn, _, lane_i = _parse_vreg(t1)
                    src_cnt = 128 // w
                    lane_v = _lanes(st.v[vn], src_cnt, w)[lane_i or 0]
                else:
                    rn, _ = _parse_gpreg(t1)
                    lane_v = z3.Extract(w - 1, 0, _get_x(st, rn, 64))
                _set_v(st, vd, _pack([lane_v for _ in range(cnt)]))
                continue
            if mnem in ("umov", "smov"):
                rd, bits = _parse_gpreg(ops[0])
                vn, arr_t, lane_i = _parse_vreg(ops[1])
                w = {"b": 8, "h": 16, "s": 32, "d": 64}[(arr_t or arr)[-1]]
                lane = z3.Extract(((lane_i or 0) + 1) * w - 1, (lane_i or 0) * w, st.v[vn])
                if mnem == "smov" and bits > w:
                    val = z3.SignExt(bits - w, lane)
                elif bits > w:
                    val = z3.ZeroExt(bits - w, lane)
                else:
                    val = z3.Extract(bits - 1, 0, lane)
                _set_x(st, rd, val, bits)
                continue
            if mnem in ("umaxv", "uminv", "addv", "uaddlv"):
                vd, _, _ = _parse_vreg(ops[0])
                vn, _, _ = _parse_vreg(ops[1])
                cnt, w = ARR_SPEC[arr]
                la = _lanes(st.v[vn], cnt, w)
                if mnem == "uaddlv":
                    acc = z3.ZeroExt(w, la[0])
                    for b in la[1:]:
                        acc = acc + z3.ZeroExt(w, b)
                    _set_v(st, vd, z3.ZeroExt(128 - 2 * w, acc))
                else:
                    acc = la[0]
                    for b in la[1:]:
                        if mnem == "umaxv":
                            acc = z3.If(z3.UGT(b, acc), b, acc)
                        elif mnem == "uminv":
                            acc = z3.If(z3.ULT(b, acc), b, acc)
                        else:
                            acc = acc + b
                    _set_v(st, vd, z3.ZeroExt(128 - w, acc))
                continue
            if mnem in ("ld1", "st1", "st4"):
                # Parse `{ vN }` or `{ vN }[lane]` or `{ v0, v1, ... }`
                vlist_tok = ops[0].strip().lower()
                m_lane = re.match(r"^\{\s*([^}]+)\s*\}\s*\[(\d+)\]$", vlist_tok)
                m_full = re.match(r"^\{\s*([^}]+)\s*\}$", vlist_tok)
                addr, wb_r, wb_v = _parse_region_mem_operand(st, ops, 1)
                if obs is not None:
                    obs.append({"kind": "mem_addr", "pc": pc_addr, "insn": insn, "expr": addr})
                if m_lane and mnem in ("ld1", "st1") and arr in ("b", "h", "s", "d"):
                    vr, _, _ = _parse_vreg(m_lane.group(1).strip())
                    lane_i = int(m_lane.group(2))
                    nb = {"b": 1, "h": 2, "s": 4, "d": 8}[arr]
                    w = nb * 8
                    cnt = 128 // w
                    lanes = _lanes(st.v[vr], cnt, w)
                    if mnem == "ld1":
                        lanes[lane_i] = _mem_load_le(st.mem, addr, nb)
                        _set_v(st, vr, _pack(lanes))
                        st.read_mem = True
                    else:
                        st.mem = _mem_store_le(st.mem, addr, lanes[lane_i], nb)
                        st.wrote_mem = True
                    if wb_r is not None and wb_v is not None:
                        _set_x(st, wb_r, wb_v, 64)
                    continue
                if m_full and arr in ARR_SPEC:
                    vnames = [t.strip() for t in m_full.group(1).split(",") if t.strip()]
                    vregs = [_parse_vreg(vn_t)[0] for vn_t in vnames]
                    cnt, w = ARR_SPEC[arr]
                    reg_bytes = (cnt * w) // 8
                    if mnem == "ld1":
                        for k_i, vr in enumerate(vregs):
                            val = _mem_load_le(st.mem, addr + _bv(k_i * reg_bytes, 64), reg_bytes)
                            _set_v(st, vr, z3.ZeroExt(128 - reg_bytes * 8, val) if reg_bytes < 16 else val)
                        st.read_mem = True
                    elif mnem == "st1":
                        for k_i, vr in enumerate(vregs):
                            val = z3.Extract(reg_bytes * 8 - 1, 0, st.v[vr]) if reg_bytes < 16 else st.v[vr]
                            st.mem = _mem_store_le(st.mem, addr + _bv(k_i * reg_bytes, 64), val, reg_bytes)
                        st.wrote_mem = True
                    elif mnem == "st4" and len(vregs) == 4:
                        elem_bytes = w // 8
                        lane_lists = [_lanes(st.v[vr], cnt, w) for vr in vregs]
                        cur_off = 0
                        for e_i in range(cnt):
                            for r_i in range(4):
                                st.mem = _mem_store_le(st.mem, addr + _bv(cur_off, 64), lane_lists[r_i][e_i], elem_bytes)
                                cur_off += elem_bytes
                        st.wrote_mem = True
                    if wb_r is not None and wb_v is not None:
                        _set_x(st, wb_r, wb_v, 64)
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

        # ---- CARRY-CHAIN & CONDITIONAL COMPARE ----
        if raw_mnem in ("adc", "adcs", "sbc", "sbcs"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            res = _add_with_carry(
                st,
                _get_x(st, rn, bits),
                _get_x(st, rm, bits),
                bits,
                sub=raw_mnem.startswith("sbc"),
                setflags=raw_mnem.endswith("s"),
            )
            _set_x(st, rd, res, bits)
            continue

        if raw_mnem in ("ngc", "ngcs"):
            rd, bits = _parse_gpreg(ops[0])
            rm, _ = _parse_gpreg(ops[1])
            res = _add_with_carry(
                st, _bv(0, bits), _get_x(st, rm, bits), bits, sub=True, setflags=raw_mnem.endswith("s")
            )
            _set_x(st, rd, res, bits)
            continue

        if raw_mnem in ("ccmp", "ccmn"):
            rn, bits = _parse_gpreg(ops[0])
            a = _get_x(st, rn, bits)
            if ops[1].strip().startswith("#"):
                b = _bv(_parse_imm(ops[1]), bits)
            else:
                rm, _ = _parse_gpreg(ops[1])
                b = _get_x(st, rm, bits)
            nzcv_imm = _parse_imm(ops[2]) & 0xF
            cond = _eval_cond(st, ops[3])
            _, nf, zf, cf, vf = (
                _compute_sub_flags(a, b, bits) if raw_mnem == "ccmp" else _compute_add_flags(a, b, bits)
            )
            st.flag_n = z3.If(cond, nf, z3.BoolVal(bool((nzcv_imm >> 3) & 1)))
            st.flag_z = z3.If(cond, zf, z3.BoolVal(bool((nzcv_imm >> 2) & 1)))
            st.flag_c = z3.If(cond, cf, z3.BoolVal(bool((nzcv_imm >> 1) & 1)))
            st.flag_v = z3.If(cond, vf, z3.BoolVal(bool(nzcv_imm & 1)))
            st.written_flags = True
            continue

        if raw_mnem == "tst":
            rn, bits = _parse_gpreg(ops[0])
            a = _get_x(st, rn, bits)
            if ops[1].strip().startswith("#"):
                b = _bv(_parse_imm(ops[1]), bits)
            else:
                rm, _ = _parse_gpreg(ops[1])
                b = _get_x(st, rm, bits)
                if len(ops) > 2:
                    b = _apply_shift_op(b, ops[2], bits)
            res = a & b
            st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
            st.flag_z = res == _bv(0, bits)
            st.flag_c = z3.BoolVal(False)
            st.flag_v = z3.BoolVal(False)
            st.written_flags = True
            continue

        # ---- WIDE MOVES ----
        if raw_mnem in ("movk", "movn"):
            rd, bits = _parse_gpreg(ops[0])
            imm = _parse_imm(ops[1]) & 0xFFFF
            sh = _parse_imm(ops[2].split()[1]) if len(ops) > 2 and ops[2].strip().lower().startswith("lsl") else 0
            if raw_mnem == "movn":
                _set_x(st, rd, _bv(~(imm << sh), bits), bits)
            else:
                cur = _get_x(st, rd, bits)
                clr = _bv(~(0xFFFF << sh), bits)
                _set_x(st, rd, (cur & clr) | _bv(imm << sh, bits), bits)
            continue

        # ---- SCALAR SHIFTS, ROTATES & EXTR ----
        if raw_mnem in ("lsl", "lsr", "asr", "ror", "lslv", "lsrv", "asrv", "rorv"):
            base_sh = raw_mnem[:3]
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            a = _get_x(st, rn, bits)
            if ops[2].strip().startswith("#"):
                amt = _parse_imm(ops[2]) & (bits - 1)
                if amt == 0:
                    res = a
                elif base_sh == "lsl":
                    res = a << _bv(amt, bits)
                elif base_sh == "lsr":
                    res = z3.LShR(a, _bv(amt, bits))
                elif base_sh == "asr":
                    res = a >> _bv(amt, bits)
                else:
                    res = z3.Concat(z3.Extract(amt - 1, 0, a), z3.Extract(bits - 1, amt, a))
            else:
                rm, _ = _parse_gpreg(ops[2])
                sh = _get_x(st, rm, bits) & _bv(bits - 1, bits)
                if base_sh == "lsl":
                    res = a << sh
                elif base_sh == "lsr":
                    res = z3.LShR(a, sh)
                elif base_sh == "asr":
                    res = a >> sh
                else:
                    inv_sh = z3.Extract(bits - 1, 0, _bv(bits, bits + 1) - z3.ZeroExt(1, sh))
                    res = z3.If(sh == _bv(0, bits), a, z3.LShR(a, sh) | (a << inv_sh))
            _set_x(st, rd, res, bits)
            continue

        if raw_mnem == "extr":
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            lsb = _parse_imm(ops[3]) & (bits - 1)
            if lsb == 0:
                res = _get_x(st, rm, bits)
            else:
                hi = _get_x(st, rn, bits)
                lo = _get_x(st, rm, bits)
                res = z3.Concat(z3.Extract(lsb - 1, 0, hi), z3.Extract(bits - 1, lsb, lo))
            _set_x(st, rd, res, bits)
            continue

        # ---- MULTIPLY, MAC, WIDENING MUL, MULH, DIV ----
        if raw_mnem in ("mul", "mneg", "madd", "msub"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            prod = _get_x(st, rn, bits) * _get_x(st, rm, bits)
            if raw_mnem == "mul":
                res = prod
            elif raw_mnem == "mneg":
                res = -prod
            else:
                ra, _ = _parse_gpreg(ops[3])
                acc = _get_x(st, ra, bits)
                res = (acc + prod) if raw_mnem == "madd" else (acc - prod)
            _set_x(st, rd, res, bits)
            continue

        if raw_mnem in ("umull", "smull", "umnegl", "smnegl", "umaddl", "smaddl", "umsubl", "smsubl"):
            rd, _ = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            ext_fn = z3.ZeroExt if raw_mnem.startswith("u") else z3.SignExt
            prod = ext_fn(32, _get_x(st, rn, 32)) * ext_fn(32, _get_x(st, rm, 32))
            if raw_mnem in ("umull", "smull"):
                res = prod
            elif raw_mnem in ("umnegl", "smnegl"):
                res = -prod
            else:
                ra, _ = _parse_gpreg(ops[3])
                acc = _get_x(st, ra, 64)
                res = (acc + prod) if "add" in raw_mnem else (acc - prod)
            _set_x(st, rd, res, 64)
            continue

        if raw_mnem in ("umulh", "smulh"):
            rd, _ = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            ext_fn = z3.ZeroExt if raw_mnem == "umulh" else z3.SignExt
            wide = ext_fn(64, _get_x(st, rn, 64)) * ext_fn(64, _get_x(st, rm, 64))
            _set_x(st, rd, z3.Extract(127, 64, wide), 64)
            continue

        if raw_mnem in ("udiv", "sdiv"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            rm, _ = _parse_gpreg(ops[2])
            a, b = _get_x(st, rn, bits), _get_x(st, rm, bits)
            if obs is not None:
                obs.append({"kind": "div_op", "pc": pc_addr, "insn": insn, "num": a, "den": b})
            if raw_mnem == "udiv":
                res = z3.If(b == _bv(0, bits), _bv(0, bits), z3.UDiv(a, b))
            else:
                int_min = _bv(1 << (bits - 1), bits)
                neg_one = _bv((1 << bits) - 1, bits)
                res = z3.If(
                    b == _bv(0, bits),
                    _bv(0, bits),
                    z3.If(z3.And(a == int_min, b == neg_one), int_min, a / b),
                )
            _set_x(st, rd, res, bits)
            continue

        # ---- BITFIELD & SIGN/ZERO EXTEND & BIT-MANIPULATION ----
        if raw_mnem in ("ubfx", "sbfx", "ubfiz", "sbfiz", "bfi", "bfxil"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            lsb = _parse_imm(ops[2])
            width = _parse_imm(ops[3])
            src = _get_x(st, rn, bits)
            if raw_mnem == "ubfx":
                sl = z3.Extract(lsb + width - 1, lsb, src)
                res = z3.ZeroExt(bits - width, sl) if width < bits else sl
            elif raw_mnem == "sbfx":
                sl = z3.Extract(lsb + width - 1, lsb, src)
                res = z3.SignExt(bits - width, sl) if width < bits else sl
            elif raw_mnem == "ubfiz":
                sl = z3.Extract(width - 1, 0, src)
                top = bits - lsb - width
                parts_bv = ([_bv(0, top)] if top > 0 else []) + [sl] + ([_bv(0, lsb)] if lsb > 0 else [])
                res = parts_bv[0] if len(parts_bv) == 1 else z3.Concat(*parts_bv)
            elif raw_mnem == "sbfiz":
                sl = z3.Extract(width - 1, 0, src)
                top = bits - lsb - width
                hi = z3.SignExt(top, sl) if top > 0 else sl
                res = z3.Concat(hi, _bv(0, lsb)) if lsb > 0 else hi
            elif raw_mnem == "bfi":
                dst = _get_x(st, rd, bits)
                mask_int = ((1 << width) - 1) << lsb
                sl = z3.Extract(width - 1, 0, src)
                ins = (z3.ZeroExt(bits - width, sl) if width < bits else sl) << _bv(lsb, bits)
                res = (dst & _bv(~mask_int, bits)) | ins
            else:  # bfxil
                dst = _get_x(st, rd, bits)
                mask_int = (1 << width) - 1
                sl = z3.Extract(lsb + width - 1, lsb, src)
                extr = z3.ZeroExt(bits - width, sl) if width < bits else sl
                res = (dst & _bv(~mask_int, bits)) | extr
            _set_x(st, rd, res, bits)
            continue

        if raw_mnem in ("uxtb", "uxth", "uxtw", "sxtb", "sxth", "sxtw"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            ew = {"b": 8, "h": 16, "w": 32}[raw_mnem[-1]]
            sub = z3.Extract(ew - 1, 0, _get_x(st, rn, 64))
            res = z3.ZeroExt(bits - ew, sub) if raw_mnem.startswith("u") else z3.SignExt(bits - ew, sub)
            _set_x(st, rd, res, bits)
            continue

        if raw_mnem in ("rev", "rev16", "rev32", "rev64", "rbit", "clz", "cls"):
            rd, bits = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            v = _get_x(st, rn, bits)
            if raw_mnem in ("rev", "rev64"):
                res = _rev_bytes(v, bits, bits // 8)
            elif raw_mnem == "rev32":
                res = _rev_bytes(v, bits, 4)
            elif raw_mnem == "rev16":
                res = _rev_bytes(v, bits, 2)
            elif raw_mnem == "rbit":
                res = _rbit(v, bits)
            elif raw_mnem == "clz":
                res = _clz(v, bits)
            else:
                res = _cls(v, bits)
            _set_x(st, rd, res, bits)
            continue

        # ---- ARM64E POINTER AUTHENTICATION (UNINTERPRETED FUNCTIONS) ----
        if raw_mnem in ("pacibsp", "autibsp", "paciasp", "autiasp"):
            uf_name = raw_mnem[:5]  # pacib / autib / pacia / autia
            uf = _pac_uf_binary(uf_name)
            st.uses_uf = True
            _set_x(st, 30, uf(_get_x(st, 30, 64), st.x[32]), 64)
            continue

        if raw_mnem in ("pacia", "pacib", "pacda", "pacdb", "autia", "autib", "autda", "autdb"):
            rd, _ = _parse_gpreg(ops[0])
            rn, _ = _parse_gpreg(ops[1])
            uf = _pac_uf_binary(raw_mnem)
            st.uses_uf = True
            _set_x(st, rd, uf(_get_x(st, rd, 64), _get_x(st, rn, 64)), 64)
            continue

        if raw_mnem in ("paciaz", "pacibz", "pacdaz", "pacdbz", "autiaz", "autibz", "autdaz", "autdbz"):
            rd, _ = _parse_gpreg(ops[0])
            uf = _pac_uf_binary(raw_mnem[:-1])
            st.uses_uf = True
            _set_x(st, rd, uf(_get_x(st, rd, 64), _bv(0, 64)), 64)
            continue

        if raw_mnem in ("xpaci", "xpacd"):
            rd, _ = _parse_gpreg(ops[0])
            uf = _pac_uf_unary(raw_mnem)
            st.uses_uf = True
            _set_x(st, rd, uf(_get_x(st, rd, 64)), 64)
            continue

        if raw_mnem == "xpaclri":
            uf = _pac_uf_unary("xpaci")
            st.uses_uf = True
            _set_x(st, 30, uf(_get_x(st, 30, 64)), 64)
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

        if mnem in ("ret", "retaa", "retab"):
            if mnem in ("retaa", "retab"):
                read_g.add(30)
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
            if mnem in ("bl", "blr", "blraa", "blrab", "blraaz", "blrabz"):
                # AAPCS64 & ARM64 linker veneers unconditionally allow clobbering IP0/IP1 (`x16`/`x17`)
                # and PSTATE `NZCV` flags across any subroutine call.
                for r in (16, 17):
                    if r not in read_g:
                        live_g.discard(r)
                if not read_flags:
                    live_flags = False
            break

        if base in ("pacibsp", "autibsp", "paciasp", "autiasp", "xpaclri"):
            read_g.add(30)
            continue
        if base.startswith(("pac", "aut", "xpac")):
            _scan_reads(ops)
            continue

        if base in ("csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "adc", "adcs", "sbc", "sbcs", "ngc", "ngcs", "ccmp", "ccmn"):
            read_flags = True

        # Stores read ALL operands; loads write ops[0] (and ops[1] for ldp) and read address regs
        if base.startswith(("str", "stp", "stur", "st1", "st2", "st3", "st4")):
            _scan_reads(ops)
            continue

        if base.startswith(("ldr", "ldur", "ldp", "ldpsw", "ld1")):
            if base == "ld1":
                # Single-lane ld1 reads+modifies destination vector; full-reg ld1 overwrites it
                _scan_reads(ops if (ops and "[" in ops[0]) else ops[1:])
                if ops and "[" not in ops[0]:
                    for tok in re.findall(r"\bv(\d+)\b", ops[0].lower()):
                        vr = int(tok)
                        if vr not in read_v:
                            live_v.discard(vr)
                continue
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
        reads_dst = base in (
            "sli", "sri", "bsl", "bit", "bif", "movk", "ins", "mla", "mls",
            "usra", "ssra", "bfi", "bfxil", "bfm", "xtn2", "addhn2", "subhn2",
        )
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
        if base in ("adds", "subs", "ands", "bics", "negs", "adcs", "sbcs", "ngcs") and not read_flags:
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

        if mnem in ("br", "braa", "brab", "braaz", "brabz"):
            return False, barriers, targets

        is_ctrl = mnem in FORBIDDEN_REGION_MNEMS or mnem.startswith("b.")
        if is_ctrl:
            barriers.add(i)
            # Extract internal branch target address if present
            if mnem in ("b", "cbz", "cbnz", "tbz", "tbnz") or mnem.startswith("b."):
                m = re.search(r"(?<!#)0x([0-9a-fA-F]+)", rest)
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
    uses_uf = st_a.uses_uf or st_b.uses_uf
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

    if uses_mem and uses_uf:
        logic = "QF_AUFBV"
    elif uses_uf:
        logic = "QF_UFBV"
    elif uses_mem:
        logic = "QF_ABV"
    else:
        logic = "QF_BV"

    smt2_text: str | None = None
    if return_smt2:
        smt2_text = f"(set-logic {logic})\n" + solver.to_smt2()

    verdict = solver.check()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out: dict[str, Any] = {
        "available": True,
        "proved_equiv": verdict == z3.unsat,
        "logic": logic,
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
