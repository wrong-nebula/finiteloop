"""Bounded-Memory & Bounded-Loop ARM64 Z3 SMT Equivalence, Safety & CT Prover (`verifier/mem_lifter.py`).

Formally proves over `arm64-mem64-leaf`:
  uint64_t fn(const uint8_t *in_buf /* x0, 64B RO */, uint8_t *out_buf /* x1, 64B RW */, uint64_t x2, uint64_t x3)

Simultaneously checks across ALL `2^512` input buffer states (plus symbolic `out_buf` initial bytes,
symbolic `x2`/`x3`, symbolic uninitialized `x4..x30` & `v0..v31`, and symbolic initial `NZCV` flags):
  1. **Memory Safety (`bounds_proved`):** Every load stays within `in_buf[0..63]` or `out_buf[0..63]`,
     and every store stays strictly within `out_buf[0..63]` (never writes `in_buf`, never OOB).
  2. **Bit-Exact Functional Equivalence (`proved_equiv`):** `base.x0 == cand.x0` AND
     `forall i in 0..63: base.out_buf[i] == cand.out_buf[i]`.
  3. **Static Constant-Time & Secret-Independent Memory Access (`ct_static`):** Checks that neither
     branch conditions nor load/store addresses depend on secret `in_buf` bytes.
"""

from __future__ import annotations

import functools
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import z3  # type: ignore
    Z3_AVAILABLE = True
except ImportError:
    z3 = None
    Z3_AVAILABLE = False

from verifier.extended_client import is_safe_bounded_mem_arm64
from verifier.toolchain import find_clang_optional, find_objdump_optional, toolchain_env

IN_BASE = 0x10000000
OUT_BASE = 0x20000000
SP_BASE = 0x30000000
AUX_BASE = 0x40000000
SP_SIZE = 256
SP_TOP = SP_BASE + SP_SIZE
SP_REG = 32
BUF_SIZE = 64

ARR_SPEC: dict[str, tuple[int, int]] = {
    "16b": (16, 8), "8b": (8, 8),
    "8h": (8, 16), "4h": (4, 16),
    "4s": (4, 32), "2s": (2, 32),
    "2d": (2, 64), "1d": (1, 64),
}


def _normalize_capstone_arm64(mnem: str, op_str: str) -> str:
    """Normalize Capstone ARM64 syntax to canonical objdump form (`dup.16b v4, w8`, `b.ne 0x3c`)."""
    m = mnem.strip().lower()
    ops = op_str.strip()
    if not ops:
        return m
    if m == "b" or m.startswith("b.") or m in ("cbz", "cbnz", "tbz", "tbnz"):
        def _fmt_branch_target(mt: re.Match[str]) -> str:
            val = int(mt.group(2), 0)
            return f"{mt.group(1)}0x{val:x}" if val >= 0 else f"{mt.group(1)}{val}"

        ops = re.sub(r"(^|,\s*)#(0x[0-9a-fA-F]+|-?\d+)\s*$", _fmt_branch_target, ops)
        return f"{m}\t{ops}"
    if "." not in m and not m.startswith(("ld1", "st1", "ld2", "st2", "ld3", "st3", "ld4", "st4")):
        m_arr = re.search(r"\bv\d+\.(16b|8b|8h|4h|4s|2s|2d|1d|b|h|s|d)(?=\[|,|\s|$)", ops, re.I)
        if m_arr:
            arr = m_arr.group(1).lower()
            ops_clean = re.sub(
                r"(\bv\d+)\.(?:16b|8b|8h|4h|4s|2s|2d|1d|b|h|s|d)(?=\[|,|\s|$)",
                r"\1",
                ops,
                flags=re.I,
            )
            return f"{m}.{arr}\t{ops_clean}"
    return f"{m}\t{ops}"


@functools.lru_cache(maxsize=512)
def _disassemble_with_addrs_cached(raw: bytes) -> tuple[tuple[int, str], ...]:
    """Cached ARM64 disassembler via Apple `objdump`/`llvm-objdump` (macOS) or `capstone` (Linux/Colab)."""
    import sys

    clang_bin = find_clang_optional() if sys.platform == "darwin" else None
    objdump_bin = find_objdump_optional() if sys.platform == "darwin" else None
    if sys.platform == "darwin" and clang_bin and objdump_bin and Path(clang_bin).exists() and Path(objdump_bin).exists():
        with tempfile.TemporaryDirectory() as td:
            s_p = Path(td) / "fn.s"
            o_p = Path(td) / "fn.o"
            words = [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 4)]
            s_p.write_text(".text\n.p2align 2\n_fn:\n" + "\n".join(f"  .long 0x{w:08x}" for w in words) + "\n")
            clang_env = toolchain_env()
            subprocess.check_call(
                [clang_bin, "-arch", "arm64", "-c", str(s_p), "-o", str(o_p)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=clang_env,
            )
            out = subprocess.check_output([objdump_bin, "-d", "--no-show-raw-insn", str(o_p)], text=True, env=clang_env)
            res: list[tuple[int, str]] = []
            for ln in out.splitlines():
                m = re.match(r"^\s*([0-9a-fA-F]+):\s+(.*)$", ln)
                if m:
                    addr = int(m.group(1), 16)
                    insn = m.group(2).split(";")[0].split("//")[0].strip()
                    res.append((addr, insn))
            return tuple(res)

    # Cross-platform Linux/Colab fallback via Capstone ARM64 disassembler
    import capstone  # type: ignore

    md = capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_ARM)
    res_cs: list[tuple[int, str]] = []
    for insn in md.disasm(raw, 0):
        txt = _normalize_capstone_arm64(insn.mnemonic, insn.op_str)
        res_cs.append((int(insn.address), txt))
    return tuple(res_cs)


def disassemble_with_addrs(raw: bytes) -> list[tuple[int, str]]:
    """Disassemble ARM64 bytes via Apple `objdump` (macOS) or `capstone` fallback (Linux/Colab)."""
    return list(_disassemble_with_addrs_cached(raw))


def _check_solver_with_retry(solver: Any, timeout_ms: int, rlimit: int = 0) -> Any:
    """Run `solver.check()`, retrying once with 2x timeout/rlimit on `z3.unknown` (CPU contention resilience)."""
    solver.set("timeout", int(timeout_ms))
    if rlimit and rlimit > 0:
        solver.set("rlimit", int(rlimit))
    chk = solver.check()
    if chk == z3.unknown and int(timeout_ms) > 0:
        solver.set("timeout", int(timeout_ms) * 2)
        if rlimit and rlimit > 0:
            solver.set("rlimit", int(rlimit) * 2)
        chk = solver.check()
    return chk


def _bv(val: int, bits: int) -> Any:
    return z3.BitVecVal(val & ((1 << bits) - 1), bits)


def _split_top_args(s: str) -> list[str]:
    """Split comma-separated ARM64 operands while keeping `[...]` and `{...}` intact."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "[{":
            depth += 1
            cur.append(ch)
        elif ch in "]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                out.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        out.append(tok)
    return out


def _parse_imm(tok: str) -> int:
    t = tok.strip().lstrip("#").strip()
    return int(t, 0)


def _parse_gpreg(tok: str) -> tuple[int, int]:
    """Parse general-purpose register -> `(idx 0..32, bits 32|64)`. 31 = xzr/wzr, 32 = sp/wsp."""
    t = tok.strip().lower()
    if t == "xzr":
        return 31, 64
    if t == "wzr":
        return 31, 32
    if t == "sp":
        return SP_REG, 64
    if t == "wsp":
        return SP_REG, 32
    if t.startswith("x") and t[1:].isdigit():
        return int(t[1:]), 64
    if t.startswith("w") and t[1:].isdigit():
        return int(t[1:]), 32
    raise ValueError(f"Bad GP reg: {tok}")


def _parse_vreg(tok: str) -> tuple[int, str | None, int | None]:
    t = tok.strip().lower()
    m = re.match(r"^([qdsbh])(\d+)$", t)
    if m:
        kind, idx = m.group(1), int(m.group(2))
        return idx, kind, None
    m = re.match(r"^v(\d+)(?:\.(\d+[bhsd]))?(?:\[(\d+)\])?$", t)
    if m:
        return int(m.group(1)), m.group(2), int(m.group(3)) if m.group(3) is not None else None
    raise ValueError(f"Bad SIMD reg: {tok}")


def _lanes(v128: Any, cnt: int, w: int) -> list[Any]:
    return [z3.Extract((i + 1) * w - 1, i * w, v128) for i in range(cnt)]


def _pack(lanes: list[Any]) -> Any:
    val = lanes[0] if len(lanes) == 1 else z3.Concat(*reversed(lanes))
    bw = val.size()
    if bw < 128:
        return z3.ZeroExt(128 - bw, val)
    return val


# Exact FIPS-197 AES S-Box & Inverse S-Box for Apple Silicon FEAT_AES (`aese`/`aesd`/`aesmc`/`aesimc`)
_AES_SBOX = (
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
)
_AES_INV_SBOX = tuple(_AES_SBOX.index(i) for i in range(256))
_AES_SHIFT_ROWS = (0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11)
_AES_INV_SHIFT_ROWS = (0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3)


def _aes_lut_byte(b: Any, table: tuple[int, ...]) -> Any:
    c = _try_const_int(b)
    if c is not None:
        return _bv(table[c & 0xFF], 8)
    res = _bv(table[255], 8)
    for k in range(254, -1, -1):
        res = z3.If(b == _bv(k, 8), _bv(table[k], 8), res)
    return res


def _gf256_xtime(b: Any) -> Any:
    hi = z3.Extract(7, 7, b)
    sh = b << _bv(1, 8)
    return z3.If(hi == z3.BitVecVal(1, 1), sh ^ _bv(0x1B, 8), sh)


def _gf256_mul_const(b: Any, c: int) -> Any:
    acc = _bv(0, 8)
    cur = b
    for bit in range(8):
        if (c >> bit) & 1:
            acc = acc ^ cur
        if (c >> (bit + 1)) != 0:
            cur = _gf256_xtime(cur)
    return acc


def _aes_mix_columns(bs: list[Any], inv: bool = False) -> list[Any]:
    out = [_bv(0, 8)] * 16
    mat = (
        ((14, 11, 13, 9), (9, 14, 11, 13), (13, 9, 14, 11), (11, 13, 9, 14))
        if inv
        else ((2, 3, 1, 1), (1, 2, 3, 1), (1, 1, 2, 3), (3, 1, 1, 2))
    )
    for col in range(4):
        s = [bs[4 * col + r] for r in range(4)]
        for r in range(4):
            c0, c1, c2, c3 = mat[r]
            out[4 * col + r] = (
                _gf256_mul_const(s[0], c0)
                ^ _gf256_mul_const(s[1], c1)
                ^ _gf256_mul_const(s[2], c2)
                ^ _gf256_mul_const(s[3], c3)
            )
    return out


def _pmull_64x64(a: Any, b: Any) -> Any:
    """Bit-exact 64x64 -> 128-bit GF(2) carryless polynomial multiplication (`pmull.1q`)."""
    a128 = z3.ZeroExt(64, a)
    acc = _bv(0, 128)
    for i in range(64):
        bit = z3.Extract(i, i, b)
        term = a128 << _bv(i, 128) if i > 0 else a128
        acc = acc ^ z3.If(bit == z3.BitVecVal(1, 1), term, _bv(0, 128))
    return acc


def _expr_uses_secret(expr: Any, secret_x2: bool = False) -> bool:
    """Exact non-truncating Z3 AST walk checking if `expr` references secret variables (`in_*`, `mem0`, or `x2`)."""
    if not isinstance(expr, z3.ExprRef):
        return False
    seen: set[int] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        nid = node.get_id()
        if nid in seen:
            continue
        seen.add(nid)
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            name = node.decl().name()
            if name == "mem0" or (name.startswith("in_") and name[3:].isdigit()):
                return True
            if secret_x2 and name == "x2":
                return True
        else:
            for ch in node.children():
                stack.append(ch)
    return False


@dataclass
class _SymState:
    pc: int
    x: list[Any]
    v: list[Any]
    flag_n: Any
    flag_z: Any
    flag_c: Any
    flag_v: Any
    in_bytes: list[Any]
    out_bytes: list[Any]
    out_arr: Any | None  # Lazy Z3 Array fallback if symbolic offset write happens
    in_arr: Any | None = None  # Lazy Z3 Array fallback if in_rw=True symbolic offset write happens
    aux_bytes: list[Any] = field(default_factory=list)  # Optional 3rd 64B RO buffer at AUX_BASE (x2)
    stack_bytes: list[Any] = field(default_factory=list)
    in_rw: bool = False
    flat_mem: Any | None = None  # Symbolic-base unified flat memory Array(BV64, BV8) when alias-aware
    flat_read_bases: list[Any] = field(default_factory=list)
    flat_write_bases: list[Any] = field(default_factory=list)
    path_conds: list[Any] = field(default_factory=list)
    bounds_conds: list[Any] = field(default_factory=list)
    abi_conds: list[Any] = field(default_factory=list)
    secret_x2: bool = False
    secret_branch: bool = False
    secret_mem_addr: bool = False
    touched_mem: bool = False
    steps: int = 0

    def clone(self) -> "_SymState":
        return _SymState(
            pc=self.pc,
            x=list(self.x),
            v=list(self.v),
            flag_n=self.flag_n,
            flag_z=self.flag_z,
            flag_c=self.flag_c,
            flag_v=self.flag_v,
            in_bytes=list(self.in_bytes),
            out_bytes=list(self.out_bytes),
            out_arr=self.out_arr,
            in_arr=self.in_arr,
            aux_bytes=list(self.aux_bytes),
            stack_bytes=list(self.stack_bytes),
            in_rw=self.in_rw,
            flat_mem=self.flat_mem,
            flat_read_bases=list(self.flat_read_bases),
            flat_write_bases=list(self.flat_write_bases),
            path_conds=list(self.path_conds),
            bounds_conds=list(self.bounds_conds),
            abi_conds=list(self.abi_conds),
            secret_x2=self.secret_x2,
            secret_branch=self.secret_branch,
            secret_mem_addr=self.secret_mem_addr,
            touched_mem=self.touched_mem,
            steps=self.steps,
        )


def _try_const_int(expr: Any) -> int | None:
    s = z3.simplify(expr)
    if z3.is_bv_value(s):
        return int(s.as_long())
    return None


def _ensure_out_arr(st: _SymState) -> Any:
    if st.out_arr is None:
        arr = z3.K(z3.BitVecSort(64), _bv(0, 8))
        for i, b in enumerate(st.out_bytes):
            arr = z3.Store(arr, _bv(OUT_BASE + i, 64), b)
        st.out_arr = arr
    return st.out_arr


def _flat_in_bounds(addr: Any, nbytes: int, bases: list[Any]) -> Any:
    """Return Z3 Bool asserting `[addr, addr+nbytes)` lies within `[b, b+BUF_SIZE)` for some `b` in `bases`."""
    if not bases or nbytes > BUF_SIZE:
        return z3.BoolVal(False)
    lim = _bv(BUF_SIZE - nbytes, 64)
    clauses = [z3.ULE(addr - b, lim) for b in bases]
    return clauses[0] if len(clauses) == 1 else z3.Or(*clauses)


def _read_byte(st: _SymState, addr: Any) -> Any:
    st.touched_mem = True
    if st.flat_mem is not None:
        c = _try_const_int(addr)
        if c is not None and SP_BASE <= c < SP_TOP:
            return st.stack_bytes[c - SP_BASE]
        if _expr_uses_secret(addr, secret_x2=st.secret_x2):
            st.secret_mem_addr = True
        st.bounds_conds.append(_flat_in_bounds(addr, 1, st.flat_read_bases))
        return z3.Select(st.flat_mem, addr)
    c = _try_const_int(addr)
    if c is not None:
        if IN_BASE <= c < IN_BASE + BUF_SIZE:
            if st.in_arr is not None:
                return z3.simplify(z3.Select(st.in_arr, _bv(c, 64)))
            return st.in_bytes[c - IN_BASE]
        if OUT_BASE <= c < OUT_BASE + BUF_SIZE:
            if st.out_arr is not None:
                return z3.simplify(z3.Select(st.out_arr, _bv(c, 64)))
            return st.out_bytes[c - OUT_BASE]
        if st.aux_bytes and AUX_BASE <= c < AUX_BASE + BUF_SIZE:
            return st.aux_bytes[c - AUX_BASE]
        if SP_BASE <= c < SP_TOP:
            return st.stack_bytes[c - SP_BASE]
        # OOB concrete read — still record failed bounds condition
        st.bounds_conds.append(z3.BoolVal(False))
        return _bv(0, 8)
    # Symbolic address
    if _expr_uses_secret(addr, secret_x2=st.secret_x2):
        st.secret_mem_addr = True
    in_ok = z3.And(z3.UGE(addr, _bv(IN_BASE, 64)), z3.ULT(addr, _bv(IN_BASE + BUF_SIZE, 64)))
    out_ok = z3.And(z3.UGE(addr, _bv(OUT_BASE, 64)), z3.ULT(addr, _bv(OUT_BASE + BUF_SIZE, 64)))
    if st.aux_bytes:
        aux_ok = z3.And(z3.UGE(addr, _bv(AUX_BASE, 64)), z3.ULT(addr, _bv(AUX_BASE + BUF_SIZE, 64)))
        st.bounds_conds.append(z3.Or(in_ok, out_ok, aux_ok))
    else:
        aux_ok = None
        st.bounds_conds.append(z3.Or(in_ok, out_ok))
    # Build pure-bitvector If lookup (stays in fast QF_BV without Array theory overhead)
    in_off = z3.simplify(addr - _bv(IN_BASE, 64))
    in_val = _bv(0, 8)
    for i in range(BUF_SIZE - 1, -1, -1):
        in_val = z3.If(in_off == _bv(i, 64), st.in_bytes[i], in_val)
    if st.out_arr is None:
        out_off = z3.simplify(addr - _bv(OUT_BASE, 64))
        out_val = _bv(0, 8)
        for i in range(BUF_SIZE - 1, -1, -1):
            out_val = z3.If(out_off == _bv(i, 64), st.out_bytes[i], out_val)
        res = z3.If(in_ok, in_val, out_val)
    else:
        out_arr = _ensure_out_arr(st)
        res = z3.If(in_ok, in_val, z3.Select(out_arr, addr))
    if st.aux_bytes and aux_ok is not None:
        aux_off = z3.simplify(addr - _bv(AUX_BASE, 64))
        aux_val = _bv(0, 8)
        for i in range(BUF_SIZE - 1, -1, -1):
            aux_val = z3.If(aux_off == _bv(i, 64), st.aux_bytes[i], aux_val)
        res = z3.If(aux_ok, aux_val, res)
    return res


def _load_le(st: _SymState, addr: Any, nbytes: int) -> Any:
    if st.flat_mem is not None:
        st.touched_mem = True
        c = _try_const_int(addr)
        if c is not None and SP_BASE <= c and (c + nbytes) <= SP_TOP:
            bs = [st.stack_bytes[c - SP_BASE + i] for i in range(nbytes)]
            return bs[0] if nbytes == 1 else z3.Concat(*reversed(bs))
        if _expr_uses_secret(addr, secret_x2=st.secret_x2):
            st.secret_mem_addr = True
        st.bounds_conds.append(_flat_in_bounds(addr, nbytes, st.flat_read_bases))
        bs = [z3.Select(st.flat_mem, addr + _bv(i, 64)) for i in range(nbytes)]
        return bs[0] if nbytes == 1 else z3.Concat(*reversed(bs))
    c = _try_const_int(addr)
    if c is not None:
        in_ok = IN_BASE <= c and (c + nbytes) <= IN_BASE + BUF_SIZE
        out_ok = OUT_BASE <= c and (c + nbytes) <= OUT_BASE + BUF_SIZE
        aux_ok = bool(st.aux_bytes) and AUX_BASE <= c and (c + nbytes) <= AUX_BASE + BUF_SIZE
        sp_ok = SP_BASE <= c and (c + nbytes) <= SP_TOP
        if not (in_ok or out_ok or aux_ok or sp_ok):
            st.bounds_conds.append(z3.BoolVal(False))
            return _bv(0, nbytes * 8)
        bs = [_read_byte(st, _bv(c + i, 64)) for i in range(nbytes)]
        return bs[0] if nbytes == 1 else z3.Concat(*reversed(bs))
    if _expr_uses_secret(addr, secret_x2=st.secret_x2):
        st.secret_mem_addr = True
    in_ok = z3.And(z3.UGE(addr, _bv(IN_BASE, 64)), z3.ULE(addr, _bv(IN_BASE + BUF_SIZE - nbytes, 64)))
    out_ok = z3.And(z3.UGE(addr, _bv(OUT_BASE, 64)), z3.ULE(addr, _bv(OUT_BASE + BUF_SIZE - nbytes, 64)))
    if st.aux_bytes:
        aux_ok_s = z3.And(z3.UGE(addr, _bv(AUX_BASE, 64)), z3.ULE(addr, _bv(AUX_BASE + BUF_SIZE - nbytes, 64)))
        st.bounds_conds.append(z3.Or(in_ok, out_ok, aux_ok_s))
    else:
        st.bounds_conds.append(z3.Or(in_ok, out_ok))
    bs = [_read_byte(st, addr + _bv(i, 64)) for i in range(nbytes)]
    return bs[0] if nbytes == 1 else z3.Concat(*reversed(bs))


def _store_le(st: _SymState, addr: Any, val: Any, nbytes: int) -> None:
    st.touched_mem = True
    if st.flat_mem is not None:
        c = _try_const_int(addr)
        if c is not None and SP_BASE <= c and (c + nbytes) <= SP_TOP:
            for i in range(nbytes):
                st.stack_bytes[c - SP_BASE + i] = z3.Extract(i * 8 + 7, i * 8, val)
            return
        if _expr_uses_secret(addr, secret_x2=st.secret_x2):
            st.secret_mem_addr = True
        st.bounds_conds.append(_flat_in_bounds(addr, nbytes, st.flat_write_bases))
        arr = st.flat_mem
        for i in range(nbytes):
            b = z3.Extract(i * 8 + 7, i * 8, val)
            arr = z3.Store(arr, addr + _bv(i, 64), b)
        st.flat_mem = arr
        return
    c = _try_const_int(addr)
    if c is not None:
        if OUT_BASE <= c and (c + nbytes) <= OUT_BASE + BUF_SIZE:
            for i in range(nbytes):
                b = z3.Extract(i * 8 + 7, i * 8, val)
                if st.out_arr is not None:
                    st.out_arr = z3.Store(st.out_arr, _bv(c + i, 64), b)
                st.out_bytes[c - OUT_BASE + i] = b
            return
        if SP_BASE <= c and (c + nbytes) <= SP_TOP:
            for i in range(nbytes):
                st.stack_bytes[c - SP_BASE + i] = z3.Extract(i * 8 + 7, i * 8, val)
            return
        if st.in_rw and IN_BASE <= c and (c + nbytes) <= IN_BASE + BUF_SIZE:
            for i in range(nbytes):
                b = z3.Extract(i * 8 + 7, i * 8, val)
                if st.in_arr is not None:
                    st.in_arr = z3.Store(st.in_arr, _bv(c + i, 64), b)
                st.in_bytes[c - IN_BASE + i] = b
            return
        st.bounds_conds.append(z3.BoolVal(False))
        return
    if _expr_uses_secret(addr, secret_x2=st.secret_x2):
        st.secret_mem_addr = True
    out_ok = z3.And(z3.UGE(addr, _bv(OUT_BASE, 64)), z3.ULE(addr, _bv(OUT_BASE + BUF_SIZE - nbytes, 64)))
    st.bounds_conds.append(out_ok)
    arr = _ensure_out_arr(st)
    for i in range(nbytes):
        b = z3.Extract(i * 8 + 7, i * 8, val)
        arr = z3.Store(arr, addr + _bv(i, 64), b)
    st.out_arr = arr


def _extract_out_bytes(st: _SymState) -> list[Any]:
    if st.out_arr is None:
        return list(st.out_bytes)
    return [z3.simplify(z3.Select(st.out_arr, _bv(OUT_BASE + i, 64))) for i in range(BUF_SIZE)]


def _extract_in_bytes(st: _SymState) -> list[Any]:
    if st.in_arr is None:
        return list(st.in_bytes)
    return [z3.simplify(z3.Select(st.in_arr, _bv(IN_BASE + i, 64))) for i in range(BUF_SIZE)]


def _parse_mem_operand(st: _SymState, ops: list[str], start_idx: int) -> tuple[Any, int | None, Any | None]:
    """Parse ARM64 memory operand starting at `ops[start_idx]`.
    Returns `(effective_addr, writeback_reg_idx_or_None, writeback_new_val_or_None)`.
    Handles: `[xn]`, `[xn, #imm]`, `[xn, #imm]!`, `[xn], #imm`, `[xn, xm]`, `[xn, xm, lsl #s]`, `[xn, wm, uxtw #s]`.
    """
    mem_tok = ops[start_idx].strip()
    pre_idx = mem_tok.endswith("!")
    if pre_idx:
        mem_tok = mem_tok[:-1].strip()
    if not (mem_tok.startswith("[") and mem_tok.endswith("]")):
        raise ValueError(f"Expected [...] memory operand, got: {mem_tok}")
    inner = _split_top_args(mem_tok[1:-1])
    base_reg, _ = _parse_gpreg(inner[0])
    base_val = _bv(0, 64) if base_reg == 31 else st.x[base_reg]

    # Post-index: `[xn], #imm`
    if len(inner) == 1 and start_idx + 1 < len(ops) and ops[start_idx + 1].strip().startswith("#"):
        post_imm = _parse_imm(ops[start_idx + 1])
        return base_val, base_reg, base_val + _bv(post_imm, 64)

    if len(inner) == 1:
        return base_val, None, None

    off_tok = inner[1].strip()
    if off_tok.startswith("#"):
        off_val = _bv(_parse_imm(off_tok), 64)
        eff = base_val + off_val
        if pre_idx:
            return eff, base_reg, eff
        return eff, None, None

    # Register offset `[xn, xm]` or `[xn, xm, lsl #s]` or `[xn, wm, uxtw/sxtw #s]`
    idx_reg, idx_bits = _parse_gpreg(off_tok)
    idx_val = _bv(0, 64) if idx_reg == 31 else st.x[idx_reg]
    if idx_bits == 32:
        idx_val = z3.ZeroExt(32, z3.Extract(31, 0, idx_val))
    if len(inner) >= 3:
        mod = inner[2].strip().lower()
        parts = mod.split()
        if parts[0] not in ("lsl", "uxtw", "sxtw", "sxtx"):
            raise ValueError(f"Unsupported memory index modifier: `{mod}`")
        sh = _parse_imm(parts[1]) if len(parts) > 1 else 0
        if parts[0] == "sxtw":
            idx_val = z3.SignExt(32, z3.Extract(31, 0, idx_val))
        elif parts[0] == "uxtw":
            idx_val = z3.ZeroExt(32, z3.Extract(31, 0, idx_val))
        if sh:
            idx_val = idx_val << _bv(sh, 64)
    return base_val + idx_val, None, None


def _eval_mem64_paths(
    raw: bytes,
    in_bytes: list[Any],
    out_init: list[Any],
    x2_sym: Any,
    x3_sym: Any,
    uninit_tag: str = "u",
    max_steps: int = 1024,
    max_paths: int = 128,
    in_rw: bool = False,
    aux_bytes: list[Any] | None = None,
    init_x_override: list[Any] | None = None,
    init_v_override: list[Any] | None = None,
    init_flags_override: tuple[Any, Any, Any, Any] | None = None,
    init_stack_override: list[Any] | None = None,
    allow_fallthrough: bool = False,
    flat_mem_init: Any | None = None,
    flat_read_bases: list[Any] | None = None,
    flat_write_bases: list[Any] | None = None,
    base_preconds: list[Any] | None = None,
    dis_override: list[tuple[int, str]] | None = None,
    secret_x2: bool = False,
) -> dict[str, Any]:
    """Symbolically execute bounded-memory + bounded-loop ARM64 machine code."""
    dis = dis_override if dis_override is not None else disassemble_with_addrs(raw)
    if not dis:
        raise ValueError("Failed to disassemble ARM64 bytes")
    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}

    if init_x_override is not None:
        if len(init_x_override) == 33:
            init_x = list(init_x_override)
        else:
            init_x = list(init_x_override) + [
                z3.BitVec(f"{uninit_tag}_x{i}", 64) for i in range(len(init_x_override), 31)
            ] + [_bv(0, 64), _bv(SP_TOP, 64)]
    else:
        init_x = [
            _bv(IN_BASE, 64),
            _bv(OUT_BASE, 64),
            x2_sym,
            x3_sym,
        ] + [z3.BitVec(f"{uninit_tag}_x{i}", 64) for i in range(4, 31)] + [_bv(0, 64), _bv(SP_TOP, 64)]
    init_v: list[Any] = (
        list(init_v_override)
        if init_v_override is not None
        else [z3.BitVec(f"{uninit_tag}_v{i}", 128) for i in range(32)]
    )
    init_stack: list[Any] = (
        list(init_stack_override)
        if init_stack_override is not None
        else [z3.BitVec(f"{uninit_tag}_sp{i}", 8) for i in range(SP_SIZE)]
    )
    if init_flags_override is not None:
        fn0, fz0, fc0, fv0 = init_flags_override
    else:
        fn0 = z3.Bool(f"{uninit_tag}_N")
        fz0 = z3.Bool(f"{uninit_tag}_Z")
        fc0 = z3.Bool(f"{uninit_tag}_C")
        fv0 = z3.Bool(f"{uninit_tag}_V")

    root_st = _SymState(
        pc=0,
        x=list(init_x),
        v=list(init_v),
        flag_n=fn0,
        flag_z=fz0,
        flag_c=fc0,
        flag_v=fv0,
        in_bytes=list(in_bytes),
        out_bytes=list(out_init),
        out_arr=None,
        in_arr=None,
        aux_bytes=list(aux_bytes) if aux_bytes else [],
        stack_bytes=init_stack,
        in_rw=in_rw,
        flat_mem=flat_mem_init,
        flat_read_bases=list(flat_read_bases) if flat_read_bases else [],
        flat_write_bases=list(flat_write_bases) if flat_write_bases else [],
        secret_x2=secret_x2,
    )

    def get_x(st: _SymState, reg: int, bits: int) -> Any:
        if reg == 31:
            return _bv(0, bits)
        return st.x[reg] if bits == 64 else z3.Extract(31, 0, st.x[reg])

    def set_x(st: _SymState, reg: int, val: Any, bits: int) -> None:
        if reg == 31:
            return
        if bits == 32:
            v32 = val if val.size() == 32 else z3.Extract(31, 0, val)
            st.x[reg] = z3.ZeroExt(32, v32)
        else:
            st.x[reg] = val if val.size() == 64 else z3.ZeroExt(64 - val.size(), val)

    def eval_cond(st: _SymState, cc: str) -> Any:
        c = cc.strip().lower()
        if c == "eq": return st.flag_z
        if c == "ne": return z3.Not(st.flag_z)
        if c in ("cs", "hs"): return st.flag_c
        if c in ("cc", "lo"): return z3.Not(st.flag_c)
        if c == "mi": return st.flag_n
        if c == "pl": return z3.Not(st.flag_n)
        if c == "vs": return st.flag_v
        if c == "vc": return z3.Not(st.flag_v)
        if c == "hi": return z3.And(st.flag_c, z3.Not(st.flag_z))
        if c == "ls": return z3.Or(z3.Not(st.flag_c), st.flag_z)
        if c == "ge": return st.flag_n == st.flag_v
        if c == "lt": return st.flag_n != st.flag_v
        if c == "gt": return z3.And(z3.Not(st.flag_z), st.flag_n == st.flag_v)
        if c == "le": return z3.Or(st.flag_z, st.flag_n != st.flag_v)
        if c in ("al", "nv"): return z3.BoolVal(True)
        raise ValueError(f"Unknown condition: {cc}")

    def addsub_flags(st: _SymState, a: Any, b: Any, sub: bool, bits: int, setflags: bool) -> Any:
        w = bits
        res = (a - b) if sub else (a + b)
        if setflags:
            st.flag_n = z3.Extract(w - 1, w - 1, res) == z3.BitVecVal(1, 1)
            st.flag_z = (a == b) if sub else (res == _bv(0, w))
            st.flag_c = z3.UGE(a, b) if sub else z3.ULT(res, a)
            sa = z3.Extract(w - 1, w - 1, a)
            sb = z3.Extract(w - 1, w - 1, b)
            sr = z3.Extract(w - 1, w - 1, res)
            if sub:
                st.flag_v = z3.And(sa != sb, sr != sa)
            else:
                st.flag_v = z3.And(sa == sb, sr != sa)
        return res

    def parse_rhs(st: _SymState, ops: list[str], idx: int, bits: int) -> Any:
        tok = ops[idx].strip()
        if tok.startswith("#"):
            v = _bv(_parse_imm(tok), bits)
            if idx + 1 < len(ops) and ops[idx + 1].strip().lower().startswith("lsl"):
                sh = _parse_imm(ops[idx + 1].split()[1])
                v = v << _bv(sh, bits)
            return v
        r, rb = _parse_gpreg(tok)
        v = get_x(st, r, bits)
        if idx + 1 < len(ops):
            mod = ops[idx + 1].strip().lower()
            parts = mod.split()
            sh = _parse_imm(parts[1]) if len(parts) > 1 else 0
            op = parts[0]
            if op == "lsl":
                v = v << _bv(sh, bits)
            elif op == "lsr":
                v = z3.LShR(v, _bv(sh, bits))
            elif op == "asr":
                v = v >> _bv(sh, bits)
            elif op == "ror":
                s = sh % bits
                v = z3.Concat(z3.Extract(s - 1, 0, v), z3.Extract(bits - 1, s, v)) if s else v
            elif op in ("uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx"):
                ew = {"b": 8, "h": 16, "w": 32, "x": 64}[op[-1]]
                sub = z3.Extract(ew - 1, 0, v) if ew < v.size() else v
                if ew < bits:
                    ext = z3.ZeroExt(bits - ew, sub) if op.startswith("u") else z3.SignExt(bits - ew, sub)
                elif ew > bits:
                    ext = z3.Extract(bits - 1, 0, sub)
                else:
                    ext = sub
                v = (ext << _bv(sh, bits)) if sh else ext
            else:
                raise ValueError(f"Unsupported shift/extend modifier in mem64: `{mod}`")
        return v

    def resolve_target(tok: str) -> int:
        m = re.search(r"0x([0-9a-fA-F]+)", tok)
        if m:
            t_addr = int(m.group(1), 16)
        else:
            m_dec = re.match(r"^\s*#?(\d+)\s*$", tok)
            if not m_dec:
                raise ValueError(f"Cannot resolve branch target: {tok}")
            t_addr = int(m_dec.group(1), 10)
        if t_addr not in addr_to_idx:
            raise ValueError(f"Branch target 0x{t_addr:x} outside function")
        return addr_to_idx[t_addr]

    _preconds = list(base_preconds) if base_preconds else []

    def is_sat(conds: list[Any]) -> bool:
        s = z3.Solver()
        s.set("timeout", 250)
        if _preconds:
            s.add(*_preconds)
        s.add(*conds)
        return s.check() != z3.unsat

    worklist: list[_SymState] = [root_st]
    finished: list[_SymState] = []
    truncated = False

    while worklist:
        st = worklist.pop()
        while True:
            if st.pc == len(dis) and allow_fallthrough:
                finished.append(st)
                break
            if st.pc < 0 or st.pc >= len(dis):
                raise ValueError(f"PC out of bounds: {st.pc}")
            if st.steps >= max_steps:
                truncated = True
                break
            st.steps += 1
            _, insn = dis[st.pc]
            parts = insn.split(None, 1)
            raw_mnem = parts[0].lower()
            ops = _split_top_args(parts[1]) if len(parts) > 1 else []

            if raw_mnem in ("nop", "bti", "hint"):
                st.pc += 1
                continue
            if raw_mnem == "msr" and len(ops) >= 2 and ops[0].strip().lower() == "dit":
                # Apple Silicon EL0 FEAT_DIT (Data-Independent Timing) hardware mode toggle
                st.pc += 1
                continue
            if raw_mnem == "ret":
                # Require balanced stack pointer AND preservation of AAPCS64/Darwin callee-saved state
                # (`x18..x30` and low 64-bit `d8..d15` of `v8..v15`) upon return!
                if not st.x[SP_REG].eq(init_x[SP_REG]):
                    st.abi_conds.append(st.x[SP_REG] == init_x[SP_REG])
                for r_cs in range(18, 31):
                    if not st.x[r_cs].eq(init_x[r_cs]):
                        st.abi_conds.append(st.x[r_cs] == init_x[r_cs])
                for v_cs in range(8, 16):
                    if not st.v[v_cs].eq(init_v[v_cs]):
                        st.abi_conds.append(z3.Extract(63, 0, st.v[v_cs]) == z3.Extract(63, 0, init_v[v_cs]))
                st.bounds_conds.append(st.x[SP_REG] == init_x[SP_REG])
                finished.append(st)
                break

            # Unconditional branch
            if raw_mnem == "b":
                st.pc = resolve_target(ops[0])
                continue

            # Conditional branches (`b.eq`, `b.ne`, `cbz`, `cbnz`, `tbz`, `tbnz`)
            if raw_mnem.startswith("b.") or raw_mnem in ("cbz", "cbnz", "tbz", "tbnz"):
                if raw_mnem.startswith("b."):
                    cond = eval_cond(st, raw_mnem[2:])
                    tgt_pc = resolve_target(ops[0])
                elif raw_mnem in ("cbz", "cbnz"):
                    rn, bits = _parse_gpreg(ops[0])
                    val = get_x(st, rn, bits)
                    cond = (val == _bv(0, bits)) if raw_mnem == "cbz" else (val != _bv(0, bits))
                    tgt_pc = resolve_target(ops[1])
                else:
                    rn, bits = _parse_gpreg(ops[0])
                    bit = _parse_imm(ops[1])
                    val = get_x(st, rn, 64)
                    bval = z3.Extract(bit, bit, val)
                    cond = (bval == z3.BitVecVal(0, 1)) if raw_mnem == "tbz" else (bval == z3.BitVecVal(1, 1))
                    tgt_pc = resolve_target(ops[2])

                cond_s = z3.simplify(cond)
                if z3.is_true(cond_s):
                    st.pc = tgt_pc
                    continue
                if z3.is_false(cond_s):
                    st.pc += 1
                    continue

                if _expr_uses_secret(cond_s, secret_x2=st.secret_x2):
                    st.secret_branch = True

                # Check feasibility of taken vs fallthrough
                t_ok = is_sat(st.path_conds + [cond_s])
                f_ok = is_sat(st.path_conds + [z3.Not(cond_s)])
                if t_ok and not f_ok:
                    st.path_conds.append(cond_s)
                    st.pc = tgt_pc
                    continue
                if f_ok and not t_ok:
                    st.path_conds.append(z3.Not(cond_s))
                    st.pc += 1
                    continue
                if not t_ok and not f_ok:
                    break
                # Both feasible: split!
                if len(worklist) + len(finished) >= max_paths:
                    truncated = True
                    break
                st_t = st.clone()
                st_t.path_conds.append(cond_s)
                st_t.pc = tgt_pc
                worklist.append(st_t)
                st.path_conds.append(z3.Not(cond_s))
                st.pc += 1
                continue

            # ---- MEMORY LOADS & STORES ----
            if raw_mnem in ("ldr", "ldur", "ldrb", "ldurb", "ldrh", "ldurh", "ldrsb", "ldursb", "ldrsh", "ldursh", "ldrsw", "ldursw"):
                dst_tok = ops[0].strip().lower()
                addr, wb_r, wb_v = _parse_mem_operand(st, ops, 1)
                if dst_tok.startswith(("q", "d", "s", "h", "b")) and dst_tok[1:].isdigit():
                    vr, kind, _ = _parse_vreg(dst_tok)
                    nbytes = {"b": 1, "h": 2, "s": 4, "d": 8, "q": 16}[kind]
                    val = _load_le(st, addr, nbytes)
                    st.v[vr] = val if nbytes == 16 else z3.ZeroExt(128 - nbytes * 8, val)
                else:
                    rd, bits = _parse_gpreg(dst_tok)
                    if raw_mnem in ("ldrb", "ldurb"):
                        set_x(st, rd, z3.ZeroExt(bits - 8, _load_le(st, addr, 1)), bits)
                    elif raw_mnem in ("ldrh", "ldurh"):
                        set_x(st, rd, z3.ZeroExt(bits - 16, _load_le(st, addr, 2)), bits)
                    elif raw_mnem in ("ldrsb", "ldursb"):
                        set_x(st, rd, z3.SignExt(bits - 8, _load_le(st, addr, 1)), bits)
                    elif raw_mnem in ("ldrsh", "ldursh"):
                        set_x(st, rd, z3.SignExt(bits - 16, _load_le(st, addr, 2)), bits)
                    elif raw_mnem in ("ldrsw", "ldursw"):
                        set_x(st, rd, z3.SignExt(32, _load_le(st, addr, 4)), 64)
                    else:
                        set_x(st, rd, _load_le(st, addr, bits // 8), bits)
                if wb_r is not None:
                    set_x(st, wb_r, wb_v, 64)
                st.pc += 1
                continue

            if raw_mnem in ("str", "stur", "strb", "sturb", "strh", "sturh"):
                src_tok = ops[0].strip().lower()
                addr, wb_r, wb_v = _parse_mem_operand(st, ops, 1)
                if src_tok.startswith(("q", "d", "s", "h", "b")) and src_tok[1:].isdigit():
                    vr, kind, _ = _parse_vreg(src_tok)
                    nbytes = {"b": 1, "h": 2, "s": 4, "d": 8, "q": 16}[kind]
                    val = st.v[vr] if nbytes == 16 else z3.Extract(nbytes * 8 - 1, 0, st.v[vr])
                    _store_le(st, addr, val, nbytes)
                else:
                    rs, bits = _parse_gpreg(src_tok)
                    if raw_mnem in ("strb", "sturb"):
                        _store_le(st, addr, z3.Extract(7, 0, get_x(st, rs, 64)), 1)
                    elif raw_mnem in ("strh", "sturh"):
                        _store_le(st, addr, z3.Extract(15, 0, get_x(st, rs, 64)), 2)
                    else:
                        _store_le(st, addr, get_x(st, rs, bits), bits // 8)
                if wb_r is not None:
                    set_x(st, wb_r, wb_v, 64)
                st.pc += 1
                continue

            if raw_mnem == "ldpsw":
                r0, _ = _parse_gpreg(ops[0])
                r1, _ = _parse_gpreg(ops[1])
                addr, wb_r, wb_v = _parse_mem_operand(st, ops, 2)
                set_x(st, r0, z3.SignExt(32, _load_le(st, addr, 4)), 64)
                set_x(st, r1, z3.SignExt(32, _load_le(st, addr + _bv(4, 64), 4)), 64)
                if wb_r is not None:
                    set_x(st, wb_r, wb_v, 64)
                st.pc += 1
                continue

            if raw_mnem == "ldp":
                t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
                addr, wb_r, wb_v = _parse_mem_operand(st, ops, 2)
                if t0.startswith(("q", "d", "s")) and t0[1:].isdigit():
                    v0, k0, _ = _parse_vreg(t0)
                    v1, _, _ = _parse_vreg(t1)
                    nb = {"s": 4, "d": 8, "q": 16}[k0]
                    val0 = _load_le(st, addr, nb)
                    val1 = _load_le(st, addr + _bv(nb, 64), nb)
                    st.v[v0] = val0 if nb == 16 else z3.ZeroExt(128 - nb * 8, val0)
                    st.v[v1] = val1 if nb == 16 else z3.ZeroExt(128 - nb * 8, val1)
                else:
                    r0, bits = _parse_gpreg(t0)
                    r1, _ = _parse_gpreg(t1)
                    nb = bits // 8
                    set_x(st, r0, _load_le(st, addr, nb), bits)
                    set_x(st, r1, _load_le(st, addr + _bv(nb, 64), nb), bits)
                if wb_r is not None:
                    set_x(st, wb_r, wb_v, 64)
                st.pc += 1
                continue

            if raw_mnem == "stp":
                t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
                addr, wb_r, wb_v = _parse_mem_operand(st, ops, 2)
                if t0.startswith(("q", "d", "s")) and t0[1:].isdigit():
                    v0, k0, _ = _parse_vreg(t0)
                    v1, _, _ = _parse_vreg(t1)
                    nb = {"s": 4, "d": 8, "q": 16}[k0]
                    _store_le(st, addr, st.v[v0] if nb == 16 else z3.Extract(nb * 8 - 1, 0, st.v[v0]), nb)
                    _store_le(st, addr + _bv(nb, 64), st.v[v1] if nb == 16 else z3.Extract(nb * 8 - 1, 0, st.v[v1]), nb)
                else:
                    r0, bits = _parse_gpreg(t0)
                    r1, _ = _parse_gpreg(t1)
                    nb = bits // 8
                    _store_le(st, addr, get_x(st, r0, bits), nb)
                    _store_le(st, addr + _bv(nb, 64), get_x(st, r1, bits), nb)
                if wb_r is not None:
                    set_x(st, wb_r, wb_v, 64)
                st.pc += 1
                continue

            # ---- NEON VECTOR OPS (with dot suffix e.g. `eor.16b`, `xar.2d`, `umaxv.16b`) ----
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
                        lanes[lane_d or 0] = z3.Extract(w - 1, 0, get_x(st, rn, 64))
                        st.v[vd] = _pack(lanes)
                    elif t0.startswith(("w", "x")) and t1.startswith("v"):
                        rd, bits = _parse_gpreg(t0)
                        vn, _, lane_n = _parse_vreg(t1)
                        lane = _lanes(st.v[vn], cnt, w)[lane_n or 0]
                        set_x(st, rd, z3.ZeroExt(bits - w, lane) if bits > w else z3.Extract(bits - 1, 0, lane), bits)
                    elif t0.startswith("v") and t1.startswith("v"):
                        vd, _, lane_d = _parse_vreg(t0)
                        vn, _, lane_n = _parse_vreg(t1)
                        lanes_d = _lanes(st.v[vd], cnt, w)
                        lanes_n = _lanes(st.v[vn], cnt, w)
                        lanes_d[lane_d or 0] = lanes_n[lane_n or 0]
                        st.v[vd] = _pack(lanes_d)
                    else:
                        raise NotImplementedError(f"Unsupported NEON lane mov/ins: `{insn}`")
                    st.pc += 1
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
                    if arr in ("8b", "4h", "2s", "1d"):
                        res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                    st.v[vd] = res
                    st.pc += 1
                    continue
                if mnem in ("eor", "orr", "and", "bic", "orn"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    a, b = st.v[vn], st.v[vm]
                    if mnem == "eor": res = a ^ b
                    elif mnem == "orr": res = a | b
                    elif mnem == "and": res = a & b
                    elif mnem == "bic": res = a & (~b)
                    else: res = a | (~b)
                    if arr in ("8b", "4h", "2s", "1d"):
                        res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                    st.v[vd] = res
                    st.pc += 1
                    continue
                if mnem == "eor3":
                    vd, _, _ = _parse_vreg(ops[0])
                    v1, _, _ = _parse_vreg(ops[1])
                    v2, _, _ = _parse_vreg(ops[2])
                    v3, _, _ = _parse_vreg(ops[3])
                    st.v[vd] = st.v[v1] ^ st.v[v2] ^ st.v[v3]
                    st.pc += 1
                    continue
                if mnem == "bcax":
                    vd, _, _ = _parse_vreg(ops[0])
                    v1, _, _ = _parse_vreg(ops[1])
                    v2, _, _ = _parse_vreg(ops[2])
                    v3, _, _ = _parse_vreg(ops[3])
                    st.v[vd] = st.v[v1] ^ (st.v[v2] & (~st.v[v3]))
                    st.pc += 1
                    continue
                if mnem == "rax1":
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    la = _lanes(st.v[vn], 2, 64)
                    lb = _lanes(st.v[vm], 2, 64)
                    st.v[vd] = _pack(
                        [a ^ z3.Concat(z3.Extract(62, 0, b), z3.Extract(63, 63, b)) for a, b in zip(la, lb)]
                    )
                    st.pc += 1
                    continue
                if mnem == "xar":
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    sh = _parse_imm(ops[3]) & 63
                    la = _lanes(st.v[vn], 2, 64)
                    lb = _lanes(st.v[vm], 2, 64)
                    st.v[vd] = _pack(
                        [
                            (
                                z3.Concat(z3.Extract(sh - 1, 0, a ^ b), z3.Extract(63, sh, a ^ b))
                                if sh
                                else (a ^ b)
                            )
                            for a, b in zip(la, lb)
                        ]
                    )
                    st.pc += 1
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
                            top_m = (((1 << sh) - 1) << (w - sh)) if sh < w else (1 << w) - 1
                            out_l.append((d_l & _bv(top_m, w)) | z3.LShR(a, _bv(sh, w)))
                    st.v[vd] = _pack(out_l)
                    st.pc += 1
                    continue
                if mnem in ("add", "sub", "mul"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    cnt, w = ARR_SPEC[arr]
                    la, lb = _lanes(st.v[vn], cnt, w), _lanes(st.v[vm], cnt, w)
                    if mnem == "add": st.v[vd] = _pack([a + b for a, b in zip(la, lb)])
                    elif mnem == "sub": st.v[vd] = _pack([a - b for a, b in zip(la, lb)])
                    else: st.v[vd] = _pack([a * b for a, b in zip(la, lb)])
                    st.pc += 1
                    continue
                if mnem in ("rev64", "rev32", "rev16"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    cnt, w = ARR_SPEC[arr]
                    grp = {"rev64": 64, "rev32": 32, "rev16": 16}[mnem] // w
                    la = _lanes(st.v[vn], cnt, w)
                    out_r: list[Any] = []
                    for g in range(0, cnt, grp):
                        out_r.extend(reversed(la[g:g + grp]))
                    st.v[vd] = _pack(out_r)
                    st.pc += 1
                    continue
                if mnem in ("umaxv", "uminv", "addv", "uaddlv"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    cnt, w = ARR_SPEC[arr]
                    la = _lanes(st.v[vn], cnt, w)
                    acc = la[0]
                    if mnem == "uaddlv":
                        acc = z3.ZeroExt(w, la[0])
                        for b in la[1:]:
                            acc = acc + z3.ZeroExt(w, b)
                        st.v[vd] = z3.ZeroExt(128 - 2 * w, acc)
                    else:
                        for b in la[1:]:
                            if mnem == "umaxv": acc = z3.If(z3.UGT(b, acc), b, acc)
                            elif mnem == "uminv": acc = z3.If(z3.ULT(b, acc), b, acc)
                            else: acc = acc + b
                        st.v[vd] = z3.ZeroExt(128 - w, acc)
                    st.pc += 1
                    continue
                if mnem == "movi":
                    vd, _, _ = _parse_vreg(ops[0])
                    imm = _parse_imm(ops[1])
                    if len(ops) >= 3:
                        sh_tok = ops[2].strip().lower()
                        if sh_tok.startswith("lsl"):
                            imm <<= _parse_imm(sh_tok.split()[1])
                        elif sh_tok.startswith("msl"):
                            sh_m = _parse_imm(sh_tok.split()[1])
                            imm = (imm << sh_m) | ((1 << sh_m) - 1)
                        else:
                            raise ValueError(f"Unsupported movi shift operand: `{ops[2]}`")
                    cnt, w = ARR_SPEC[arr]
                    st.v[vd] = _pack([_bv(imm, w) for _ in range(cnt)])
                    st.pc += 1
                    continue
                if mnem in ("mov", "umov", "smov"):
                    t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
                    if t0.startswith(("w", "x")):
                        rd, bits = _parse_gpreg(t0)
                        vr, arr_t, lane_i = _parse_vreg(t1)
                        w = {"b": 8, "h": 16, "s": 32, "d": 64}[(arr_t or arr)[-1]]
                        lane = z3.Extract(((lane_i or 0) + 1) * w - 1, (lane_i or 0) * w, st.v[vr])
                        val = (
                            z3.SignExt(bits - w, lane)
                            if (mnem == "smov" and bits > w)
                            else (z3.ZeroExt(bits - w, lane) if bits > w else lane)
                        )
                        set_x(st, rd, val, bits)
                    else:
                        vd, _, _ = _parse_vreg(t0)
                        vn, _, _ = _parse_vreg(t1)
                        res = st.v[vn]
                        if arr in ("8b", "4h", "2s", "1d"):
                            res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                        st.v[vd] = res
                    st.pc += 1
                    continue
                if mnem in ("mvn", "not"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    cnt, w = ARR_SPEC[arr]
                    st.v[vd] = _pack([~x for x in _lanes(st.v[vn], cnt, w)])
                    st.pc += 1
                    continue
                if mnem == "dup":
                    vd, _, _ = _parse_vreg(ops[0])
                    cnt, w = ARR_SPEC[arr]
                    src_tok = ops[1].strip().lower()
                    if src_tok.startswith("v"):
                        vn, _, lane_i = _parse_vreg(src_tok)
                        li = lane_i or 0
                        lane_v = z3.Extract((li + 1) * w - 1, li * w, st.v[vn])
                    else:
                        rn, _ = _parse_gpreg(src_tok)
                        lane_v = z3.Extract(w - 1, 0, get_x(st, rn, 64))
                    st.v[vd] = _pack([lane_v for _ in range(cnt)])
                    st.pc += 1
                    continue
                if mnem in ("cmeq", "cmhi", "cmgt"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    cnt, w = ARR_SPEC[arr]
                    la = _lanes(st.v[vn], cnt, w)
                    lb = [_bv(_parse_imm(ops[2]), w)] * cnt if ops[2].startswith("#") else _lanes(st.v[_parse_vreg(ops[2])[0]], cnt, w)
                    ones, zeros = _bv(-1, w), _bv(0, w)
                    out_c = []
                    for a, b in zip(la, lb):
                        c = (a == b) if mnem == "cmeq" else (z3.UGT(a, b) if mnem == "cmhi" else (a > b))
                        out_c.append(z3.If(c, ones, zeros))
                    st.v[vd] = _pack(out_c)
                    st.pc += 1
                    continue
                if mnem in ("tbl", "tbx"):
                    vd, _, _ = _parse_vreg(ops[0])
                    tbl_tok = ops[1].strip()
                    if not (tbl_tok.startswith("{") and tbl_tok.endswith("}")):
                        raise ValueError(f"Bad tbl operand: {tbl_tok}")
                    inner = tbl_tok[1:-1].strip()
                    if "-" in inner:
                        lo_s, hi_s = [p.strip() for p in inner.split("-", 1)]
                        r0, _, _ = _parse_vreg(lo_s)
                        r1, _, _ = _parse_vreg(hi_s)
                        t_regs = [((r0 + k) & 31) for k in range(((r1 - r0) & 31) + 1)]
                    else:
                        t_regs = [_parse_vreg(p)[0] for p in inner.split(",") if p.strip()]
                    vm, _, _ = _parse_vreg(ops[2])
                    cnt, _ = ARR_SPEC[arr]
                    table_bytes: list[Any] = []
                    for tr in t_regs:
                        table_bytes.extend(_lanes(st.v[tr], 16, 8))
                    idx_lanes = _lanes(st.v[vm], cnt, 8)
                    dst_lanes = _lanes(st.v[vd], cnt, 8)
                    out_lanes: list[Any] = []
                    for i, idx_b in enumerate(idx_lanes):
                        default_b = dst_lanes[i] if mnem == "tbx" else _bv(0, 8)
                        val = default_b
                        for k in range(len(table_bytes) - 1, -1, -1):
                            val = z3.If(idx_b == _bv(k, 8), table_bytes[k], val)
                        out_lanes.append(val)
                    st.v[vd] = _pack(out_lanes)
                    st.pc += 1
                    continue
                if mnem in ("aese", "aesd"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    xored = st.v[vd] ^ st.v[vn]
                    bs = _lanes(xored, 16, 8)
                    tbl = _AES_SBOX if mnem == "aese" else _AES_INV_SBOX
                    perm = _AES_SHIFT_ROWS if mnem == "aese" else _AES_INV_SHIFT_ROWS
                    subbed = [_aes_lut_byte(b, tbl) for b in bs]
                    shifted = [subbed[perm[i]] for i in range(16)]
                    st.v[vd] = _pack(shifted)
                    st.pc += 1
                    continue
                if mnem in ("aesmc", "aesimc"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    bs = _lanes(st.v[vn], 16, 8)
                    st.v[vd] = _pack(_aes_mix_columns(bs, inv=(mnem == "aesimc")))
                    st.pc += 1
                    continue
                if mnem in ("pmull", "pmull2"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    if arr == "1q":
                        hi = 1 if mnem == "pmull2" else 0
                        a64 = z3.Extract(hi * 64 + 63, hi * 64, st.v[vn])
                        b64 = z3.Extract(hi * 64 + 63, hi * 64, st.v[vm])
                        st.v[vd] = _pmull_64x64(a64, b64)
                    elif arr == "8h":
                        off = 8 if mnem == "pmull2" else 0
                        la = _lanes(st.v[vn], 16, 8)[off:off + 8]
                        lb = _lanes(st.v[vm], 16, 8)[off:off + 8]
                        out16 = []
                        for a8, b8 in zip(la, lb):
                            a16 = z3.ZeroExt(8, a8)
                            acc = _bv(0, 16)
                            for bit_i in range(8):
                                m16 = z3.SignExt(15, z3.Extract(bit_i, bit_i, b8))
                                term = (a16 << _bv(bit_i, 16)) if bit_i > 0 else a16
                                acc = acc ^ (term & m16)
                            out16.append(acc)
                        st.v[vd] = _pack(out16)
                    else:
                        raise NotImplementedError(f"Unsupported pmull arr `{arr}` in `{insn}`")
                    st.pc += 1
                    continue
                if mnem == "ext":
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    idx_b = _parse_imm(ops[3])
                    if arr == "8b":
                        comb = _lanes(st.v[vn], 8, 8) + _lanes(st.v[vm], 8, 8)
                        st.v[vd] = _pack(comb[idx_b:idx_b + 8])
                    elif arr == "16b":
                        comb = _lanes(st.v[vn], 16, 8) + _lanes(st.v[vm], 16, 8)
                        st.v[vd] = _pack(comb[idx_b:idx_b + 16])
                    else:
                        raise NotImplementedError(f"Unsupported ext arrangement `{arr}` in `{insn}`")
                    st.pc += 1
                    continue
                if mnem == "addp":
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    cnt, w = ARR_SPEC[arr]
                    comb = _lanes(st.v[vn], cnt, w) + _lanes(st.v[vm], cnt, w)
                    st.v[vd] = _pack([comb[i] + comb[i + 1] for i in range(0, 2 * cnt, 2)])
                    st.pc += 1
                    continue
                if mnem in ("ushll", "ushll2", "sshll", "sshll2"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    sh = _parse_imm(ops[2]) if len(ops) > 2 else 0
                    cnt, dst_w = ARR_SPEC[arr]
                    src_w = dst_w // 2
                    all_src = _lanes(st.v[vn], 2 * cnt, src_w)
                    picked = all_src[cnt:2 * cnt] if mnem.endswith("2") else all_src[:cnt]
                    signed = mnem.startswith("sshll")
                    out_l = []
                    for x in picked:
                        ext_v = z3.SignExt(dst_w - src_w, x) if signed else z3.ZeroExt(dst_w - src_w, x)
                        if sh > 0:
                            ext_v = ext_v << _bv(sh, dst_w)
                        out_l.append(ext_v)
                    st.v[vd] = _pack(out_l)
                    st.pc += 1
                    continue
                if mnem in ("uzp1", "uzp2"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    vm, _, _ = _parse_vreg(ops[2])
                    cnt, w = ARR_SPEC[arr]
                    comb = _lanes(st.v[vn], cnt, w) + _lanes(st.v[vm], cnt, w)
                    start = 0 if mnem == "uzp1" else 1
                    st.v[vd] = _pack([comb[i] for i in range(start, 2 * cnt, 2)])
                    st.pc += 1
                    continue
                if mnem in ("xtn", "xtn2"):
                    vd, _, _ = _parse_vreg(ops[0])
                    vn, _, _ = _parse_vreg(ops[1])
                    if mnem == "xtn":
                        cnt, dst_w = ARR_SPEC[arr]
                        narrow = [z3.Extract(dst_w - 1, 0, x) for x in _lanes(st.v[vn], cnt, dst_w * 2)]
                        st.v[vd] = _pack(narrow)
                    else:
                        cnt2, dst_w = ARR_SPEC[arr]
                        half = cnt2 // 2
                        narrow = [z3.Extract(dst_w - 1, 0, x) for x in _lanes(st.v[vn], half, dst_w * 2)]
                        hi64 = z3.Concat(*reversed(narrow))
                        low_half = z3.Extract(63, 0, st.v[vd])
                        st.v[vd] = z3.Concat(hi64, low_half)
                    st.pc += 1
                    continue
                raise NotImplementedError(f"Unsupported NEON insn: `{insn}`")

            # ---- CROSS-DOMAIN `fmov` / `umov` ----
            if raw_mnem == "fmov":
                t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
                if t0.startswith(("w", "x")) and t1.startswith(("s", "d")):
                    rd, bits = _parse_gpreg(t0)
                    vr, _, _ = _parse_vreg(t1)
                    set_x(st, rd, z3.Extract(bits - 1, 0, st.v[vr]), bits)
                elif t0.startswith(("s", "d")) and t1.startswith(("w", "x")):
                    vr, kind, _ = _parse_vreg(t0)
                    rn, _ = _parse_gpreg(t1)
                    bw = 32 if kind == "s" else 64
                    st.v[vr] = z3.ZeroExt(128 - bw, z3.Extract(bw - 1, 0, get_x(st, rn, 64)))
                else:
                    raise NotImplementedError(f"Unsupported fmov: `{insn}`")
                st.pc += 1
                continue

            if raw_mnem in ("umov", "smov"):
                rd, bits = _parse_gpreg(ops[0])
                vr, arr_t, lane_i = _parse_vreg(ops[1])
                w = {"b": 8, "h": 16, "s": 32, "d": 64}[(arr_t or "s")[-1]]
                lane = z3.Extract(((lane_i or 0) + 1) * w - 1, (lane_i or 0) * w, st.v[vr])
                val = z3.SignExt(bits - w, lane) if (raw_mnem == "smov" and bits > w) else (z3.ZeroExt(bits - w, lane) if bits > w else lane)
                set_x(st, rd, val, bits)
                st.pc += 1
                continue

            if raw_mnem == "mov" and (ops[0].strip().lower().startswith("v") or ops[1].strip().lower().startswith("v")):
                t0, t1 = ops[0].strip().lower(), ops[1].strip().lower()
                if t0.startswith(("w", "x")):
                    rd, bits = _parse_gpreg(t0)
                    vr, arr_t, lane_i = _parse_vreg(t1)
                    w = {"b": 8, "h": 16, "s": 32, "d": 64}[(arr_t or "s")[-1]]
                    lane = z3.Extract(((lane_i or 0) + 1) * w - 1, (lane_i or 0) * w, st.v[vr])
                    set_x(st, rd, z3.ZeroExt(bits - w, lane) if bits > w else lane, bits)
                else:
                    vr, _, _ = _parse_vreg(t0)
                    vn, _, _ = _parse_vreg(t1)
                    st.v[vr] = st.v[vn]
                st.pc += 1
                continue

            # ---- SCALAR ALU / LOGIC / SHIFT / SELECT ----
            if raw_mnem in ("mov", "movz"):
                rd, bits = _parse_gpreg(ops[0])
                if ops[1].startswith("#"):
                    val = _parse_imm(ops[1])
                    if len(ops) > 2 and ops[2].strip().lower().startswith("lsl"):
                        val <<= _parse_imm(ops[2].split()[1])
                    set_x(st, rd, _bv(val, bits), bits)
                else:
                    rn, _ = _parse_gpreg(ops[1])
                    set_x(st, rd, get_x(st, rn, bits), bits)
                st.pc += 1
                continue

            if raw_mnem == "movn":
                rd, bits = _parse_gpreg(ops[0])
                val = _parse_imm(ops[1])
                if len(ops) > 2 and ops[2].strip().lower().startswith("lsl"):
                    val <<= _parse_imm(ops[2].split()[1])
                set_x(st, rd, ~_bv(val, bits), bits)
                st.pc += 1
                continue

            if raw_mnem == "movk":
                rd, bits = _parse_gpreg(ops[0])
                val = _parse_imm(ops[1]) & 0xFFFF
                sh = _parse_imm(ops[2].split()[1]) if len(ops) > 2 else 0
                clr = ~(_bv(0xFFFF, bits) << _bv(sh, bits))
                set_x(st, rd, (get_x(st, rd, bits) & clr) | (_bv(val, bits) << _bv(sh, bits)), bits)
                st.pc += 1
                continue

            if raw_mnem == "mvn":
                rd, bits = _parse_gpreg(ops[0])
                set_x(st, rd, ~parse_rhs(st, ops, 1, bits), bits)
                st.pc += 1
                continue

            if raw_mnem in ("add", "adds", "sub", "subs"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rhs = parse_rhs(st, ops, 2, bits)
                res = addsub_flags(st, get_x(st, rn, bits), rhs, sub=raw_mnem.startswith("sub"), bits=bits, setflags=raw_mnem.endswith("s"))
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem in ("cmp", "cmn"):
                rn, bits = _parse_gpreg(ops[0])
                rhs = parse_rhs(st, ops, 1, bits)
                addsub_flags(st, get_x(st, rn, bits), rhs, sub=(raw_mnem == "cmp"), bits=bits, setflags=True)
                st.pc += 1
                continue

            if raw_mnem in ("neg", "negs"):
                rd, bits = _parse_gpreg(ops[0])
                rhs = parse_rhs(st, ops, 1, bits)
                res = addsub_flags(st, _bv(0, bits), rhs, sub=True, bits=bits, setflags=raw_mnem.endswith("s"))
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem in ("and", "ands", "orr", "orn", "eor", "eon", "bic", "bics"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                a = get_x(st, rn, bits)
                b = parse_rhs(st, ops, 2, bits)
                if raw_mnem in ("and", "ands"): res = a & b
                elif raw_mnem == "orr": res = a | b
                elif raw_mnem == "orn": res = a | (~b)
                elif raw_mnem == "eor": res = a ^ b
                elif raw_mnem == "eon": res = a ^ (~b)
                else: res = a & (~b)
                if raw_mnem.endswith("s"):
                    st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
                    st.flag_z = res == _bv(0, bits)
                    st.flag_c = z3.BoolVal(False)
                    st.flag_v = z3.BoolVal(False)
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem == "tst":
                rn, bits = _parse_gpreg(ops[0])
                res = get_x(st, rn, bits) & parse_rhs(st, ops, 1, bits)
                st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
                st.flag_z = res == _bv(0, bits)
                st.flag_c = z3.BoolVal(False)
                st.flag_v = z3.BoolVal(False)
                st.pc += 1
                continue

            if raw_mnem in ("lsl", "lsr", "asr", "ror"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                a = get_x(st, rn, bits)
                if ops[2].startswith("#"):
                    sh = _parse_imm(ops[2]) & (bits - 1)
                    if raw_mnem == "lsl": res = a << _bv(sh, bits)
                    elif raw_mnem == "lsr": res = z3.LShR(a, _bv(sh, bits))
                    elif raw_mnem == "asr": res = a >> _bv(sh, bits)
                    else: res = z3.Concat(z3.Extract(sh - 1, 0, a), z3.Extract(bits - 1, sh, a)) if sh else a
                else:
                    rm, _ = _parse_gpreg(ops[2])
                    shv = get_x(st, rm, bits) & _bv(bits - 1, bits)
                    if raw_mnem == "lsl": res = a << shv
                    elif raw_mnem == "lsr": res = z3.LShR(a, shv)
                    elif raw_mnem == "asr": res = a >> shv
                    else: res = z3.LShR(a, shv) | (a << (_bv(bits, bits) - shv))
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem == "extr":
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                lsb = _parse_imm(ops[3]) & (bits - 1)
                comb = z3.Concat(get_x(st, rn, bits), get_x(st, rm, bits))
                set_x(st, rd, z3.Extract(lsb + bits - 1, lsb, comb), bits)
                st.pc += 1
                continue

            if raw_mnem in ("ubfx", "sbfx"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                lsb, width = _parse_imm(ops[2]), _parse_imm(ops[3])
                seg = z3.Extract(lsb + width - 1, lsb, get_x(st, rn, bits))
                res = z3.ZeroExt(bits - width, seg) if raw_mnem == "ubfx" else z3.SignExt(bits - width, seg)
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem in ("ubfiz", "sbfiz"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                lsb, width = _parse_imm(ops[2]), _parse_imm(ops[3])
                seg = z3.Extract(width - 1, 0, get_x(st, rn, bits))
                res = (z3.ZeroExt(bits - width, seg) if raw_mnem == "ubfiz" else z3.SignExt(bits - width, seg)) << _bv(lsb, bits)
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem == "bfi":
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                lsb, width = _parse_imm(ops[2]), _parse_imm(ops[3])
                mask = ((1 << width) - 1) << lsb
                src = z3.ZeroExt(bits - width, z3.Extract(width - 1, 0, get_x(st, rn, bits))) << _bv(lsb, bits)
                set_x(st, rd, (get_x(st, rd, bits) & _bv(~mask, bits)) | src, bits)
                st.pc += 1
                continue

            if raw_mnem == "bfxil":
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                lsb, width = _parse_imm(ops[2]), _parse_imm(ops[3])
                mask = (1 << width) - 1
                seg = z3.Extract(lsb + width - 1, lsb, get_x(st, rn, bits))
                src = z3.ZeroExt(bits - width, seg) if width < bits else seg
                set_x(st, rd, (get_x(st, rd, bits) & _bv(~mask, bits)) | src, bits)
                st.pc += 1
                continue

            if raw_mnem in ("uxtb", "uxth", "sxtb", "sxth", "sxtw"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                sw = {"uxtb": 8, "sxtb": 8, "uxth": 16, "sxth": 16, "sxtw": 32}[raw_mnem]
                seg = z3.Extract(sw - 1, 0, get_x(st, rn, 64))
                res = z3.ZeroExt(bits - sw, seg) if raw_mnem.startswith("u") else z3.SignExt(bits - sw, seg)
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem in ("umull", "smull", "umaddl", "smaddl", "umsubl", "smsubl", "umnegl", "smnegl"):
                rd, _ = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                a32 = get_x(st, rn, 32)
                b32 = get_x(st, rm, 32)
                is_signed = raw_mnem.startswith("s")
                a64 = z3.SignExt(32, a32) if is_signed else z3.ZeroExt(32, a32)
                b64 = z3.SignExt(32, b32) if is_signed else z3.ZeroExt(32, b32)
                prod = a64 * b64
                if raw_mnem in ("umull", "smull"):
                    set_x(st, rd, prod, 64)
                elif raw_mnem in ("umnegl", "smnegl"):
                    set_x(st, rd, -prod, 64)
                else:
                    ra, _ = _parse_gpreg(ops[3])
                    acc = get_x(st, ra, 64)
                    set_x(st, rd, acc + prod if "add" in raw_mnem else acc - prod, 64)
                st.pc += 1
                continue

            if raw_mnem in ("mul", "madd", "msub"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                prod = get_x(st, rn, bits) * get_x(st, rm, bits)
                if raw_mnem == "mul":
                    set_x(st, rd, prod, bits)
                else:
                    ra, _ = _parse_gpreg(ops[3])
                    set_x(st, rd, get_x(st, ra, bits) + prod if raw_mnem == "madd" else get_x(st, ra, bits) - prod, bits)
                st.pc += 1
                continue

            if raw_mnem in ("adc", "adcs", "sbc", "sbcs", "ngc", "ngcs"):
                rd, bits = _parse_gpreg(ops[0])
                is_sub = raw_mnem.startswith(("sbc", "ngc"))
                if raw_mnem.startswith("ngc"):
                    a = _bv(0, bits)
                    rm, _ = _parse_gpreg(ops[1])
                    b = get_x(st, rm, bits)
                else:
                    rn, _ = _parse_gpreg(ops[1])
                    rm, _ = _parse_gpreg(ops[2])
                    a = get_x(st, rn, bits)
                    b = get_x(st, rm, bits)
                b_eff = (~b) if is_sub else b
                cin = z3.If(st.flag_c, _bv(1, bits + 1), _bv(0, bits + 1))
                wide = z3.ZeroExt(1, a) + z3.ZeroExt(1, b_eff) + cin
                res = z3.Extract(bits - 1, 0, wide)
                if raw_mnem.endswith("s"):
                    st.flag_n = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
                    st.flag_z = res == _bv(0, bits)
                    st.flag_c = z3.Extract(bits, bits, wide) == z3.BitVecVal(1, 1)
                    sa = z3.Extract(bits - 1, bits - 1, a)
                    sb = z3.Extract(bits - 1, bits - 1, b_eff)
                    sr = z3.Extract(bits - 1, bits - 1, res)
                    st.flag_v = z3.And(sa == sb, sa != sr)
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem in ("umulh", "smulh"):
                rd, _ = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                a, b = get_x(st, rn, 64), get_x(st, rm, 64)
                if raw_mnem == "umulh":
                    prod = z3.ZeroExt(64, a) * z3.ZeroExt(64, b)
                else:
                    prod = z3.SignExt(64, a) * z3.SignExt(64, b)
                set_x(st, rd, z3.Extract(127, 64, prod), 64)
                st.pc += 1
                continue

            if raw_mnem == "mneg":
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                set_x(st, rd, -(get_x(st, rn, bits) * get_x(st, rm, bits)), bits)
                st.pc += 1
                continue

            if raw_mnem in ("ccmp", "ccmn"):
                rn, bits = _parse_gpreg(ops[0])
                a = get_x(st, rn, bits)
                b = _bv(_parse_imm(ops[1]), bits) if ops[1].startswith("#") else get_x(st, _parse_gpreg(ops[1])[0], bits)
                nzcv = _parse_imm(ops[2]) & 0xF
                cond = eval_cond(st, ops[3])
                old_n, old_z, old_c, old_v = st.flag_n, st.flag_z, st.flag_c, st.flag_v
                addsub_flags(st, a, b, sub=(raw_mnem == "ccmp"), bits=bits, setflags=True)
                st.flag_n = z3.If(cond, st.flag_n, z3.BoolVal(bool((nzcv >> 3) & 1)))
                st.flag_z = z3.If(cond, st.flag_z, z3.BoolVal(bool((nzcv >> 2) & 1)))
                st.flag_c = z3.If(cond, st.flag_c, z3.BoolVal(bool((nzcv >> 1) & 1)))
                st.flag_v = z3.If(cond, st.flag_v, z3.BoolVal(bool(nzcv & 1)))
                st.pc += 1
                continue

            if raw_mnem in ("csel", "csinc", "csinv", "csneg"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                cond = eval_cond(st, ops[3])
                tv = get_x(st, rn, bits)
                fv = get_x(st, rm, bits)
                if raw_mnem == "csinc": fv = fv + _bv(1, bits)
                elif raw_mnem == "csinv": fv = ~fv
                elif raw_mnem == "csneg": fv = -fv
                set_x(st, rd, z3.If(cond, tv, fv), bits)
                st.pc += 1
                continue

            if raw_mnem in ("cset", "csetm"):
                rd, bits = _parse_gpreg(ops[0])
                cond = eval_cond(st, ops[1])
                set_x(st, rd, z3.If(cond, _bv(1 if raw_mnem == "cset" else -1, bits), _bv(0, bits)), bits)
                st.pc += 1
                continue

            if raw_mnem in ("cinc", "cinv", "cneg"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                cond = eval_cond(st, ops[2])
                v = get_x(st, rn, bits)
                tv = (v + _bv(1, bits)) if raw_mnem == "cinc" else ((~v) if raw_mnem == "cinv" else (-v))
                set_x(st, rd, z3.If(cond, tv, v), bits)
                st.pc += 1
                continue

            if raw_mnem in ("rev", "rev32", "rev16"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                v = get_x(st, rn, bits)
                bs = [z3.Extract(i * 8 + 7, i * 8, v) for i in range(bits // 8)]
                if raw_mnem == "rev":
                    res = z3.Concat(*bs)
                elif raw_mnem == "rev16":
                    out_b = []
                    for i in range(0, len(bs), 2):
                        out_b.extend([bs[i + 1], bs[i]])
                    res = z3.Concat(*reversed(out_b))
                else:
                    out_b = []
                    for i in range(0, len(bs), 4):
                        out_b.extend(reversed(bs[i:i + 4]))
                    res = z3.Concat(*reversed(out_b))
                set_x(st, rd, res, bits)
                st.pc += 1
                continue

            if raw_mnem == "rbit":
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                v = get_x(st, rn, bits)
                set_x(st, rd, z3.Concat(*[z3.Extract(i, i, v) for i in range(bits)]), bits)
                st.pc += 1
                continue

            if raw_mnem == "clz":
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                v = get_x(st, rn, bits)
                acc = _bv(bits, bits)
                for i in range(bits):
                    acc = z3.If(z3.Extract(i, i, v) == z3.BitVecVal(1, 1), _bv(bits - 1 - i, bits), acc)
                set_x(st, rd, acc, bits)
                st.pc += 1
                continue

            raise NotImplementedError(f"Unsupported ARM64 mem64 insn: `{insn}`")

    return {
        "paths": finished,
        "truncated": truncated,
        "secret_branch": any(p.secret_branch for p in finished),
        "secret_mem_addr": any(p.secret_mem_addr for p in finished),
    }


DEFAULT_MEM64_Z3_RLIMIT = 100_000_000

VALID_ALIAS_MODES = ("disjoint", "partitions", "same_or_disjoint", "any")


def build_alias_preconds(
    deltas: list[Any],
    *,
    alias_mode: str = "same_or_disjoint",
    buf_size: int = BUF_SIZE,
) -> list[Any]:
    """Build relative-offset aliasing preconditions for 16-bit signed `deltas` (`base_i = IN_BASE + delta_i`).

    Using translation-invariant relative offsets (`delta_01`, `delta_02`) keeps `QF_ABV`
    Read-Over-Write solving in milliseconds on BOTH Z3 and Bitwuzla while covering:
      - `same_or_disjoint`: all Bell-number exact-aliasing equivalence classes (`eq_01`, `eq_02`,
        `eq_12`, `eq_012`) plus all disjoint relative pointer orderings (`b_i < b_j` and `b_i > b_j`).
      - `any`: exact aliasing, every byte-shifted partial overlap (`-63..+63`), and all disjoint orderings.
    """
    if alias_mode not in ("same_or_disjoint", "any"):
        raise ValueError(f"Symbolic base preconditions only apply to same_or_disjoint/any, got {alias_mode!r}")
    pre: list[Any] = []
    if alias_mode == "same_or_disjoint":
        if len(deltas) == 1:
            d1 = deltas[0]
            pre.append(z3.Or(d1 == _bv(0, 16), d1 == _bv(buf_size, 16), d1 == _bv(-buf_size, 16)))
        else:
            allowed = [-2 * buf_size, -buf_size, 0, buf_size, 2 * buf_size]
            for d in deltas:
                pre.append(z3.Or(*[d == _bv(v, 16) for v in allowed]))
    else:
        span = buf_size * max(1, len(deltas))
        for d in deltas:
            pre.append(d >= _bv(-span, 16))
            pre.append(d <= _bv(span, 16))
    return pre


def _classify_alias_witness(base_vals: list[int], buf_size: int = BUF_SIZE) -> str:
    """Summarize concrete pointer-aliasing relationship found in a Z3 `sat` model."""
    rels: list[str] = []
    for i in range(len(base_vals)):
        for j in range(i + 1, len(base_vals)):
            bi, bj = base_vals[i], base_vals[j]
            if bi == bj:
                rels.append(f"eq_{i}{j}")
            elif abs(bi - bj) < buf_size:
                rels.append(f"partial_overlap_{i}{j}(delta={bj - bi:+d})")
    return ",".join(rels) if rels else "disjoint"


def _prove_mem64_partitions_z3(
    base_raw: bytes,
    cand_raw: bytes,
    *,
    timeout_ms: int,
    x2_fixed: int | None,
    x3_fixed: int | None,
    max_steps: int,
    max_paths: int,
    in_rw: bool,
    x2_is_buf: bool,
    rlimit: int,
    return_smt2: bool,
) -> dict[str, Any]:
    """Prove equivalence across all legal Bell-number exact-aliasing partitions (`disjoint`, `x0==x1`, ...)."""
    if x2_is_buf:
        partitions: list[tuple[str, tuple[int, int, int]]] = [
            ("disjoint", (IN_BASE, OUT_BASE, AUX_BASE)),
            ("eq_01", (OUT_BASE, OUT_BASE, AUX_BASE)),
            ("eq_02", (IN_BASE, OUT_BASE, IN_BASE)),
            ("eq_12", (IN_BASE, OUT_BASE, OUT_BASE)),
            ("eq_012", (OUT_BASE, OUT_BASE, OUT_BASE)),
        ]
    else:
        partitions = [
            ("disjoint", (IN_BASE, OUT_BASE, -1)),
            ("eq_01", (OUT_BASE, OUT_BASE, -1)),
        ]

    def _smt_and(items: list[Any]) -> Any:
        if not items:
            return z3.BoolVal(True)
        return items[0] if len(items) == 1 else z3.And(*items)

    def _smt_or(items: list[Any]) -> Any:
        if not items:
            return z3.BoolVal(False)
        return items[0] if len(items) == 1 else z3.Or(*items)

    checked: list[str] = []
    smt2_map: dict[str, str] = {}
    base_ct_all = True
    cand_ct_all = True
    cand_secret_branch = False
    cand_secret_mem_addr = False

    # Disassemble once and reuse across all alias partitions
    dis_b = disassemble_with_addrs(base_raw)
    dis_c = disassemble_with_addrs(cand_raw)

    for pname, (b0, b1, b2) in partitions:
        in_bytes = [z3.BitVec(f"in_{i}", 8) for i in range(BUF_SIZE)]
        out_init = [z3.BitVec(f"out_{i}", 8) for i in range(BUF_SIZE)]
        aux_bytes = [z3.BitVec(f"aux_{i}", 8) for i in range(BUF_SIZE)] if x2_is_buf else None
        x2_sym = _bv(b2, 64) if x2_is_buf else (_bv(x2_fixed, 64) if x2_fixed is not None else z3.BitVec("x2", 64))
        x3_sym = _bv(x3_fixed, 64) if x3_fixed is not None else z3.BitVec("x3", 64)
        init_x = [_bv(b0, 64), _bv(b1, 64), x2_sym, x3_sym]
        # Only mark in_rw if base_0 == IN_BASE and in_rw was requested
        eff_in_rw = bool(in_rw)

        try:
            res_b = _eval_mem64_paths(
                base_raw, in_bytes, out_init, x2_sym, x3_sym,
                uninit_tag="base", max_steps=max_steps, max_paths=max_paths,
                in_rw=eff_in_rw, aux_bytes=aux_bytes, init_x_override=init_x,
                dis_override=dis_b,
            )
            res_c = _eval_mem64_paths(
                cand_raw, in_bytes, out_init, x2_sym, x3_sym,
                uninit_tag="cand", max_steps=max_steps, max_paths=max_paths,
                in_rw=eff_in_rw, aux_bytes=aux_bytes, init_x_override=init_x,
                dis_override=dis_c,
            )
        except Exception as exc:
            return {
                "available": True,
                "proved_equiv": False,
                "alias_mode": "partitions",
                "failing_partition": pname,
                "status": f"unsupported_mem64:{exc}",
            }

        if res_b["truncated"] or res_c["truncated"] or not res_b["paths"] or not res_c["paths"]:
            return {
                "available": True,
                "proved_equiv": False,
                "alias_mode": "partitions",
                "failing_partition": pname,
                "status": "bounded_unroll_truncated",
            }

        # Bounds & ABI callee-saved/SP preservation check
        s_bnd = z3.Solver()
        bad_bnd = [
            _smt_and([*p.path_conds, z3.Not(_smt_and(list(p.bounds_conds) + list(p.abi_conds)))])
            for p in res_c["paths"] if (p.bounds_conds or p.abi_conds)
        ]
        if bad_bnd:
            s_bnd.add(_smt_or(bad_bnd))
            chk_b = _check_solver_with_retry(s_bnd, timeout_ms, rlimit)
            if chk_b != z3.unsat:
                return {
                    "available": True,
                    "proved_equiv": False,
                    "bounds_proved": False,
                    "alias_mode": "partitions",
                    "failing_partition": pname,
                    "partitions_checked": checked,
                    "rlimit": int(rlimit),
                    "status": "memory_oob_violation" if chk_b == z3.sat else "bounds_timeout",
                }

        # Equivalence check
        solver = z3.Solver()
        pair_mismatches = []
        for pb in res_b["paths"]:
            ob = _extract_out_bytes(pb)
            ib = _extract_in_bytes(pb) if eff_in_rw else None
            for pc in res_c["paths"]:
                oc = _extract_out_bytes(pc)
                diffs = [pb.x[0] != pc.x[0]] + [a != b for a, b in zip(ob, oc)]
                if eff_in_rw and ib is not None:
                    ic = _extract_in_bytes(pc)
                    diffs.extend(a != b for a, b in zip(ib, ic))
                pair_mismatches.append(_smt_and([*pb.path_conds, *pc.path_conds, _smt_or(diffs)]))
        solver.add(_smt_or(pair_mismatches))
        if return_smt2:
            body = solver.to_smt2()
            logic = "QF_ABV" if "Array" in body else "QF_BV"
            smt2_map[pname] = f"(set-logic {logic})\n" + body
        chk = _check_solver_with_retry(solver, timeout_ms, rlimit)
        if chk != z3.unsat:
            out_fail: dict[str, Any] = {
                "available": True,
                "proved_equiv": False,
                "bounds_proved": True,
                "alias_mode": "partitions",
                "failing_partition": pname,
                "partitions_checked": checked,
                "rlimit": int(rlimit),
                "status": f"alias_counterexample_found:{pname}" if chk == z3.sat else f"z3_timeout:{pname}",
            }
            if chk == z3.sat:
                m = solver.model()
                out_fail["counterexample"] = {
                    "alias_partition": pname,
                    "in_hex": bytes(int(m.evaluate(b, model_completion=True).as_long()) for b in in_bytes).hex(),
                    "init_out_hex": bytes(int(m.evaluate(b, model_completion=True).as_long()) for b in out_init).hex(),
                    "x2": int(m.evaluate(x2_sym, model_completion=True).as_long()),
                    "x3": int(m.evaluate(x3_sym, model_completion=True).as_long()),
                }
            if pname in smt2_map:
                out_fail["smt2"] = smt2_map[pname]
            return out_fail

        checked.append(pname)
        base_ct_all = base_ct_all and (not (res_b["secret_branch"] or res_b["secret_mem_addr"]))
        cand_ct_all = cand_ct_all and (not (res_c["secret_branch"] or res_c["secret_mem_addr"]))
        cand_secret_branch = cand_secret_branch or bool(res_c["secret_branch"])
        cand_secret_mem_addr = cand_secret_mem_addr or bool(res_c["secret_mem_addr"])

    out_ok: dict[str, Any] = {
        "available": True,
        "proved_equiv": True,
        "bounds_proved": True,
        "alias_mode": "partitions",
        "partitions_checked": checked,
        "status": f"proved_mem64_equiv_all_alias_partitions({len(checked)})",
        "rlimit": int(rlimit),
        "base_ct_static": base_ct_all,
        "cand_ct_static": cand_ct_all,
        "cand_secret_branch": cand_secret_branch,
        "cand_secret_mem_addr": cand_secret_mem_addr,
    }
    if smt2_map:
        out_ok["smt2_partitions"] = smt2_map
        out_ok["smt2"] = smt2_map.get("eq_01") or smt2_map.get("disjoint")
    return out_ok


def _prove_mem64_symbolic_bases_z3(
    base_raw: bytes,
    cand_raw: bytes,
    *,
    alias_mode: str,
    timeout_ms: int,
    x2_fixed: int | None,
    x3_fixed: int | None,
    max_steps: int,
    max_paths: int,
    in_rw: bool,
    x2_is_buf: bool,
    rlimit: int,
    return_smt2: bool,
) -> dict[str, Any]:
    """Single unified `QF_ABV` symbolic-base proof across arbitrary (`any`) or C-object (`same_or_disjoint`) pointer aliasing."""
    mem0 = z3.Array("mem0", z3.BitVecSort(64), z3.BitVecSort(8))
    base_0 = _bv(IN_BASE, 64)
    delta_01 = z3.BitVec("delta_01", 16)
    base_1 = base_0 + z3.SignExt(48, delta_01)
    bases: list[Any] = [base_0, base_1]
    deltas: list[Any] = [delta_01]
    if x2_is_buf:
        delta_02 = z3.BitVec("delta_02", 16)
        base_2 = base_0 + z3.SignExt(48, delta_02)
        bases.append(base_2)
        deltas.append(delta_02)
        x2_sym = base_2
    else:
        x2_sym = _bv(x2_fixed, 64) if x2_fixed is not None else z3.BitVec("x2", 64)
    x3_sym = _bv(x3_fixed, 64) if x3_fixed is not None else z3.BitVec("x3", 64)

    preconds = build_alias_preconds(deltas, alias_mode=alias_mode, buf_size=BUF_SIZE)
    read_bases = list(bases)
    write_bases = [base_0, base_1] if in_rw else [base_1]
    init_x = [base_0, base_1, x2_sym, x3_sym]
    dummy = [_bv(0, 8)] * BUF_SIZE

    try:
        res_b = _eval_mem64_paths(
            base_raw, dummy, dummy, x2_sym, x3_sym,
            uninit_tag="base", max_steps=max_steps, max_paths=max_paths,
            in_rw=in_rw, init_x_override=init_x,
            flat_mem_init=mem0, flat_read_bases=read_bases, flat_write_bases=write_bases,
            base_preconds=preconds,
        )
        res_c = _eval_mem64_paths(
            cand_raw, dummy, dummy, x2_sym, x3_sym,
            uninit_tag="cand", max_steps=max_steps, max_paths=max_paths,
            in_rw=in_rw, init_x_override=init_x,
            flat_mem_init=mem0, flat_read_bases=read_bases, flat_write_bases=write_bases,
            base_preconds=preconds,
        )
    except Exception as exc:
        return {"available": True, "proved_equiv": False, "alias_mode": alias_mode, "status": f"unsupported_mem64:{exc}"}

    if res_b["truncated"] or res_c["truncated"] or not res_b["paths"] or not res_c["paths"]:
        return {
            "available": True,
            "proved_equiv": False,
            "alias_mode": alias_mode,
            "status": "bounded_unroll_truncated",
            "base_paths": len(res_b["paths"]),
            "cand_paths": len(res_c["paths"]),
        }

    def _smt_and(items: list[Any]) -> Any:
        if not items:
            return z3.BoolVal(True)
        return items[0] if len(items) == 1 else z3.And(*items)

    def _smt_or(items: list[Any]) -> Any:
        if not items:
            return z3.BoolVal(False)
        return items[0] if len(items) == 1 else z3.Or(*items)

    # 1. Prove memory bounds & ABI callee-saved/SP preservation for candidate across all aliasing layouts
    s_bnd = z3.Solver()
    s_bnd.set("timeout", int(timeout_ms))
    if rlimit and rlimit > 0:
        s_bnd.set("rlimit", int(rlimit))
    bad_bnd_clauses = [
        _smt_and([*p.path_conds, z3.Not(_smt_and(list(p.bounds_conds) + list(p.abi_conds)))])
        for p in res_c["paths"] if (p.bounds_conds or p.abi_conds)
    ]
    bounds_proved = True
    smt2_bounds: str | None = None
    if bad_bnd_clauses:
        s_bnd.add(*preconds)
        s_bnd.add(_smt_or(bad_bnd_clauses))
        if return_smt2:
            smt2_bounds = "(set-logic QF_ABV)\n" + s_bnd.to_smt2()
        chk_b = _check_solver_with_retry(s_bnd, timeout_ms, rlimit)
        if chk_b != z3.unsat:
            return {
                "available": True,
                "proved_equiv": False,
                "bounds_proved": False,
                "alias_mode": alias_mode,
                "rlimit": int(rlimit),
                "status": "memory_oob_violation" if chk_b == z3.sat else "bounds_timeout",
            }

    # 2. Prove bit-exact equivalence (`x0` AND every byte at symbolic `probe_addr` in `BV64`)
    # Using an unconstrained `probe_addr` avoids array extensionality so BOTH Z3 and Bitwuzla replay cleanly.
    probe_addr = z3.BitVec("probe_addr", 64)
    solver = z3.Solver()
    solver.add(*preconds)

    pair_mismatches = []
    for pb in res_b["paths"]:
        for pc in res_c["paths"]:
            diff = z3.Or(
                pb.x[0] != pc.x[0],
                z3.Select(pb.flat_mem, probe_addr) != z3.Select(pc.flat_mem, probe_addr),
            )
            pair_mismatches.append(_smt_and([*pb.path_conds, *pc.path_conds, diff]))
    solver.add(_smt_or(pair_mismatches))

    smt2_equiv: str | None = None
    if return_smt2:
        smt2_equiv = "(set-logic QF_ABV)\n" + solver.to_smt2()

    chk = _check_solver_with_retry(solver, timeout_ms, rlimit)
    if chk == z3.unsat:
        out_r: dict[str, Any] = {
            "available": True,
            "proved_equiv": True,
            "bounds_proved": bounds_proved,
            "alias_mode": alias_mode,
            "status": f"proved_mem64_symbolic_base_equiv({alias_mode})",
            "rlimit": int(rlimit),
            "base_paths": len(res_b["paths"]),
            "cand_paths": len(res_c["paths"]),
            "base_ct_static": not (res_b["secret_branch"] or res_b["secret_mem_addr"]),
            "cand_ct_static": not (res_c["secret_branch"] or res_c["secret_mem_addr"]),
            "cand_secret_branch": res_c["secret_branch"],
            "cand_secret_mem_addr": res_c["secret_mem_addr"],
        }
        if smt2_equiv is not None:
            out_r["smt2"] = smt2_equiv
        if smt2_bounds is not None:
            out_r["smt2_bounds"] = smt2_bounds
        return out_r

    if chk == z3.sat:
        m = solver.model()
        bvals = [int(m.evaluate(b, model_completion=True).as_long()) for b in bases]
        p_addr = int(m.evaluate(probe_addr, model_completion=True).as_long())
        alias_rel = _classify_alias_witness(bvals, BUF_SIZE)
        ce: dict[str, Any] = {
            "alias_relation": alias_rel,
            "base_0": f"0x{bvals[0]:016x}",
            "base_1": f"0x{bvals[1]:016x}",
            "probe_addr": f"0x{p_addr:016x}",
            "x2": int(m.evaluate(x2_sym, model_completion=True).as_long()),
            "x3": int(m.evaluate(x3_sym, model_completion=True).as_long()),
        }
        if len(bvals) > 2:
            ce["base_2"] = f"0x{bvals[2]:016x}"
        out_r = {
            "available": True,
            "proved_equiv": False,
            "bounds_proved": bounds_proved,
            "alias_mode": alias_mode,
            "rlimit": int(rlimit),
            "status": f"alias_counterexample_found:{alias_rel}",
            "counterexample": ce,
        }
        if smt2_equiv is not None:
            out_r["smt2"] = smt2_equiv
        return out_r

    return {
        "available": True,
        "proved_equiv": False,
        "bounds_proved": bounds_proved,
        "alias_mode": alias_mode,
        "rlimit": int(rlimit),
        "status": "z3_timeout",
    }


def prove_mem64_equiv_z3(
    base_raw: bytes,
    cand_raw: bytes,
    timeout_ms: int = 5000,
    x2_fixed: int | None = None,
    x3_fixed: int | None = None,
    max_steps: int = 1024,
    max_paths: int = 128,
    in_rw: bool = False,
    x2_is_buf: bool = False,
    rlimit: int = DEFAULT_MEM64_Z3_RLIMIT,
    return_smt2: bool = False,
    alias_mode: str = "disjoint",
) -> dict[str, Any]:
    """Formally prove BOTH memory safety AND bit-exact equivalence (`x0` + memory).

    `alias_mode`:
      - `"disjoint"` (default): legacy disjoint fixed-base buffers (`x0=IN_BASE, x1=OUT_BASE, x2=AUX_BASE`).
      - `"partitions"`: proves all Bell-number exact-aliasing partitions (`disjoint`, `x0==x1`, ...).
      - `"same_or_disjoint"`: unified `QF_ABV` symbolic-base proof for legal C object aliasing
        (each pair of pointer args is either identical `fn(p, p)` or disjoint).
      - `"any"`: unified `QF_ABV` symbolic-base proof with ZERO aliasing assumptions (includes arbitrary
        byte-shifted partial overlaps like `fn(p, p + 4)`).
    """
    if not Z3_AVAILABLE:
        return {"available": False, "proved_equiv": False, "status": "z3_not_installed"}
    if alias_mode not in VALID_ALIAS_MODES:
        raise ValueError(f"Unknown alias_mode {alias_mode!r}; expected one of {VALID_ALIAS_MODES}")

    ok1, why1 = is_safe_bounded_mem_arm64(base_raw)
    ok2, why2 = is_safe_bounded_mem_arm64(cand_raw)
    if not ok1 or not ok2:
        return {"available": True, "proved_equiv": False, "status": f"unsafe_control_flow:{why1},{why2}"}

    if alias_mode == "partitions":
        return _prove_mem64_partitions_z3(
            base_raw, cand_raw,
            timeout_ms=timeout_ms, x2_fixed=x2_fixed, x3_fixed=x3_fixed,
            max_steps=max_steps, max_paths=max_paths,
            in_rw=in_rw, x2_is_buf=x2_is_buf, rlimit=rlimit, return_smt2=return_smt2,
        )
    if alias_mode in ("same_or_disjoint", "any"):
        return _prove_mem64_symbolic_bases_z3(
            base_raw, cand_raw,
            alias_mode=alias_mode,
            timeout_ms=timeout_ms, x2_fixed=x2_fixed, x3_fixed=x3_fixed,
            max_steps=max_steps, max_paths=max_paths,
            in_rw=in_rw, x2_is_buf=x2_is_buf, rlimit=rlimit, return_smt2=return_smt2,
        )

    in_bytes = [z3.BitVec(f"in_{i}", 8) for i in range(BUF_SIZE)]
    out_init = [z3.BitVec(f"out_{i}", 8) for i in range(BUF_SIZE)]
    aux_bytes = [z3.BitVec(f"aux_{i}", 8) for i in range(BUF_SIZE)] if x2_is_buf else None
    if x2_is_buf:
        x2_sym = _bv(AUX_BASE, 64)
    else:
        x2_sym = _bv(x2_fixed, 64) if x2_fixed is not None else z3.BitVec("x2", 64)
    x3_sym = _bv(x3_fixed, 64) if x3_fixed is not None else z3.BitVec("x3", 64)

    try:
        res_b = _eval_mem64_paths(base_raw, in_bytes, out_init, x2_sym, x3_sym, uninit_tag="base", max_steps=max_steps, max_paths=max_paths, in_rw=in_rw, aux_bytes=aux_bytes)
        res_c = _eval_mem64_paths(cand_raw, in_bytes, out_init, x2_sym, x3_sym, uninit_tag="cand", max_steps=max_steps, max_paths=max_paths, in_rw=in_rw, aux_bytes=aux_bytes)
    except Exception as exc:
        return {"available": True, "proved_equiv": False, "status": f"unsupported_mem64:{exc}"}

    if res_b["truncated"] or res_c["truncated"] or not res_b["paths"] or not res_c["paths"]:
        return {
            "available": True,
            "proved_equiv": False,
            "status": "bounded_unroll_truncated",
            "base_paths": len(res_b["paths"]),
            "cand_paths": len(res_c["paths"]),
        }

    def _smt_and(items: list[Any]) -> Any:
        if not items:
            return z3.BoolVal(True)
        return items[0] if len(items) == 1 else z3.And(*items)

    def _smt_or(items: list[Any]) -> Any:
        if not items:
            return z3.BoolVal(False)
        return items[0] if len(items) == 1 else z3.Or(*items)

    # 1. Prove memory bounds & ABI callee-saved/SP preservation for candidate across all paths
    s_bnd = z3.Solver()
    s_bnd.set("timeout", int(timeout_ms))
    if rlimit and rlimit > 0:
        s_bnd.set("rlimit", int(rlimit))
    bad_bnd_clauses = []
    for p in res_c["paths"]:
        all_c = list(p.bounds_conds) + list(p.abi_conds)
        if all_c:
            bad_bnd_clauses.append(_smt_and([*p.path_conds, z3.Not(_smt_and(all_c))]))
    bounds_proved = True
    smt2_bounds: str | None = None
    if bad_bnd_clauses:
        s_bnd.add(_smt_or(bad_bnd_clauses))
        if return_smt2:
            b_body = s_bnd.to_smt2()
            b_logic = "QF_ABV" if "Array" in b_body else "QF_BV"
            smt2_bounds = f"(set-logic {b_logic})\n" + b_body
        chk_b = _check_solver_with_retry(s_bnd, timeout_ms, rlimit)
        if chk_b != z3.unsat:
            bounds_proved = False
            return {
                "available": True,
                "proved_equiv": False,
                "bounds_proved": False,
                "rlimit": int(rlimit),
                "status": "memory_oob_violation" if chk_b == z3.sat else "bounds_timeout",
            }

    # 2. Prove equivalence across every feasible `(base_path, cand_path)` pair
    solver = z3.Solver()
    pair_mismatches = []
    for pb in res_b["paths"]:
        ob = _extract_out_bytes(pb)
        ib = _extract_in_bytes(pb) if in_rw else None
        for pc in res_c["paths"]:
            oc = _extract_out_bytes(pc)
            diff_clauses = [pb.x[0] != pc.x[0]] + [a != b for a, b in zip(ob, oc)]
            if in_rw and ib is not None:
                ic = _extract_in_bytes(pc)
                diff_clauses.extend(a != b for a, b in zip(ib, ic))
            pair_mismatches.append(_smt_and([*pb.path_conds, *pc.path_conds, _smt_or(diff_clauses)]))

    solver.add(_smt_or(pair_mismatches))
    smt2_equiv: str | None = None
    if return_smt2:
        e_body = solver.to_smt2()
        e_logic = "QF_ABV" if "Array" in e_body else "QF_BV"
        smt2_equiv = f"(set-logic {e_logic})\n" + e_body
    chk = _check_solver_with_retry(solver, timeout_ms, rlimit)
    if chk == z3.unsat:
        out_r: dict[str, Any] = {
            "available": True,
            "proved_equiv": True,
            "bounds_proved": bounds_proved,
            "alias_mode": "disjoint",
            "status": "proved_mem64_equiv_and_safe_all_2_512",
            "rlimit": int(rlimit),
            "base_paths": len(res_b["paths"]),
            "cand_paths": len(res_c["paths"]),
            "base_ct_static": not (res_b["secret_branch"] or res_b["secret_mem_addr"]),
            "cand_ct_static": not (res_c["secret_branch"] or res_c["secret_mem_addr"]),
            "cand_secret_branch": res_c["secret_branch"],
            "cand_secret_mem_addr": res_c["secret_mem_addr"],
        }
        if smt2_equiv is not None:
            out_r["smt2"] = smt2_equiv
        if smt2_bounds is not None:
            out_r["smt2_bounds"] = smt2_bounds
        return out_r
    if chk == z3.sat:
        m = solver.model()
        ce_in = bytes(int(m.evaluate(b, model_completion=True).as_long()) for b in in_bytes)
        ce_out_init = bytes(int(m.evaluate(b, model_completion=True).as_long()) for b in out_init)
        out_r = {
            "available": True,
            "proved_equiv": False,
            "bounds_proved": bounds_proved,
            "rlimit": int(rlimit),
            "status": "counterexample_found",
            "counterexample": {
                "in_hex": ce_in.hex(),
                "init_out_hex": ce_out_init.hex(),
                "x2": int(m.evaluate(x2_sym, model_completion=True).as_long()),
                "x3": int(m.evaluate(x3_sym, model_completion=True).as_long()),
            },
        }
        if smt2_equiv is not None:
            out_r["smt2"] = smt2_equiv
        return out_r
    return {"available": True, "proved_equiv": False, "bounds_proved": bounds_proved, "rlimit": int(rlimit), "status": "z3_timeout"}


def prove_branched_scalar_equiv_z3(
    base_raw: bytes,
    cand_raw: bytes,
    timeout_ms: int = 3000,
    max_steps: int = 256,
    max_paths: int = 64,
    rlimit: int = DEFAULT_MEM64_Z3_RLIMIT,
    return_smt2: bool = False,
) -> dict[str, Any]:
    """Formally prove equivalence across all 2^384 `(x0..x5)` inputs for intra-function branched scalar leaves (no memory accesses)."""
    if not Z3_AVAILABLE:
        return {"available": False, "proved_equiv": False, "status": "z3_not_installed"}

    ok1, why1 = is_safe_bounded_mem_arm64(base_raw)
    ok2, why2 = is_safe_bounded_mem_arm64(cand_raw)
    if not ok1 or not ok2:
        return {"available": True, "proved_equiv": False, "status": f"unsafe_control_flow:{why1},{why2}"}

    xs = [z3.BitVec(f"x{i}", 64) for i in range(6)]
    dummy_in = [_bv(0, 8) for _ in range(BUF_SIZE)]
    dummy_out = [_bv(0, 8) for _ in range(BUF_SIZE)]
    try:
        res_b = _eval_mem64_paths(
            base_raw, dummy_in, dummy_out, xs[2], xs[3],
            uninit_tag="base", max_steps=max_steps, max_paths=max_paths, init_x_override=xs,
        )
        res_c = _eval_mem64_paths(
            cand_raw, dummy_in, dummy_out, xs[2], xs[3],
            uninit_tag="cand", max_steps=max_steps, max_paths=max_paths, init_x_override=xs,
        )
    except Exception as exc:
        return {"available": True, "proved_equiv": False, "status": f"unsupported_branched_scalar:{exc}"}

    if res_b["truncated"] or res_c["truncated"] or not res_b["paths"] or not res_c["paths"]:
        return {"available": True, "proved_equiv": False, "status": "bounded_unroll_truncated"}

    # Refuse if either side actually touched memory
    if any(p.touched_mem for p in res_b["paths"]) or any(p.touched_mem for p in res_c["paths"]):
        return {"available": True, "proved_equiv": False, "status": "unexpected_memory_access"}

    # Prove AAPCS64/Darwin ABI callee-saved (`x18..x30`, `d8..d15`) and balanced `sp` preservation
    abi_bad = []
    for pc in res_c["paths"]:
        all_abi = list(pc.bounds_conds) + list(pc.abi_conds)
        if all_abi:
            conj = all_abi[0] if len(all_abi) == 1 else z3.And(*all_abi)
            terms = [*pc.path_conds, z3.Not(conj)]
            abi_bad.append(terms[0] if len(terms) == 1 else z3.And(*terms))
    if abi_bad:
        s_abi = z3.Solver()
        s_abi.set("timeout", int(timeout_ms))
        if rlimit and rlimit > 0:
            s_abi.set("rlimit", int(rlimit))
        s_abi.add(abi_bad[0] if len(abi_bad) == 1 else z3.Or(*abi_bad))
        chk_abi = s_abi.check()
        if chk_abi != z3.unsat:
            return {
                "available": True,
                "proved_equiv": False,
                "rlimit": int(rlimit),
                "status": "abi_callee_saved_or_sp_violation" if chk_abi == z3.sat else "abi_check_timeout",
            }

    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    if rlimit and rlimit > 0:
        solver.set("rlimit", int(rlimit))
    pair_mismatches = []
    for pb in res_b["paths"]:
        for pc in res_c["paths"]:
            terms = [*pb.path_conds, *pc.path_conds, pb.x[0] != pc.x[0]]
            pair_mismatches.append(terms[0] if len(terms) == 1 else z3.And(*terms))
    solver.add(pair_mismatches[0] if len(pair_mismatches) == 1 else z3.Or(*pair_mismatches))
    smt2_equiv: str | None = None
    if return_smt2:
        body = solver.to_smt2()
        logic = "QF_ABV" if "Array" in body else "QF_BV"
        smt2_equiv = f"(set-logic {logic})\n" + body
    chk = solver.check()
    if chk == z3.unsat:
        out_r: dict[str, Any] = {
            "available": True,
            "proved_equiv": True,
            "status": "proved_branched_scalar_equiv_all_2_384",
            "rlimit": int(rlimit),
            "base_paths": len(res_b["paths"]),
            "cand_paths": len(res_c["paths"]),
        }
        if smt2_equiv is not None:
            out_r["smt2"] = smt2_equiv
        return out_r
    if chk == z3.sat:
        m = solver.model()
        ce = [int(m.evaluate(v, model_completion=True).as_long()) for v in xs]
        out_r = {
            "available": True,
            "proved_equiv": False,
            "status": "counterexample_found",
            "rlimit": int(rlimit),
            "counterexample": {"inputs": ce},
        }
        if smt2_equiv is not None:
            out_r["smt2"] = smt2_equiv
        return out_r
    return {"available": True, "proved_equiv": False, "rlimit": int(rlimit), "status": "z3_timeout"}


def analyze_mem64_z3(
    raw: bytes,
    timeout_ms: int = 5000,
    x2_fixed: int | None = None,
    x3_fixed: int | None = None,
    secret_x2: bool = False,
    max_steps: int = 1024,
    max_paths: int = 128,
    in_rw: bool = False,
    x2_is_buf: bool = False,
) -> dict[str, Any]:
    """Single-function CryptoGate Z3 audit: proves memory safety + detects secret-dependent branches, secret memory addresses, and variable-time opcodes."""
    if not Z3_AVAILABLE:
        return {"available": False, "ct_static": False, "bounds_proved": False, "status": "z3_not_installed"}

    ok, why = is_safe_bounded_mem_arm64(raw)
    if not ok:
        return {"available": True, "ct_static": False, "bounds_proved": False, "status": f"unsafe_control_flow:{why}"}

    dis = disassemble_with_addrs(raw)
    var_time_ops = [
        insn for _, insn in dis
        if insn.split(None, 1)[0].lower() in ("udiv", "sdiv", "fdiv", "fsqrt")
    ]
    dit_on = any(insn.lower().startswith("msr") and "dit" in insn.lower() and "#0x1" in insn.lower() for _, insn in dis)
    dit_off = any(insn.lower().startswith("msr") and "dit" in insn.lower() and "#0x0" in insn.lower() for _, insn in dis)
    dit_hardened = bool(dit_on and dit_off)

    in_bytes = [z3.BitVec(f"in_{i}", 8) for i in range(BUF_SIZE)]
    out_init = [z3.BitVec(f"out_{i}", 8) for i in range(BUF_SIZE)]
    aux_bytes = [z3.BitVec(f"aux_{i}", 8) for i in range(BUF_SIZE)] if x2_is_buf else None
    if x2_is_buf:
        x2_sym = _bv(AUX_BASE, 64)
    else:
        x2_sym = _bv(x2_fixed, 64) if x2_fixed is not None else z3.BitVec("x2", 64)
    x3_sym = _bv(x3_fixed, 64) if x3_fixed is not None else z3.BitVec("x3", 64)

    try:
        res = _eval_mem64_paths(
            raw, in_bytes, out_init, x2_sym, x3_sym,
            uninit_tag="audit", max_steps=max_steps, max_paths=max_paths,
            in_rw=in_rw, aux_bytes=aux_bytes, secret_x2=secret_x2,
        )
    except Exception as exc:
        return {
            "available": True,
            "ct_static": False,
            "bounds_proved": False,
            "var_time_ops": var_time_ops,
            "status": f"unsupported_mem64:{exc}",
        }

    if res["truncated"] or not res["paths"]:
        return {
            "available": True,
            "ct_static": False,
            "bounds_proved": False,
            "var_time_ops": var_time_ops,
            "paths": len(res["paths"]),
            "status": "bounded_unroll_truncated",
        }

    # Check if any path condition depends on secret_x2 if requested
    secret_branch = bool(res["secret_branch"])
    secret_mem_addr = bool(res["secret_mem_addr"])
    if secret_x2:
        for p in res["paths"]:
            if any(_expr_uses_secret(c, secret_x2=True) for c in p.path_conds):
                secret_branch = True

    # Prove memory bounds across all paths
    s_bnd = z3.Solver()
    s_bnd.set("timeout", int(timeout_ms))
    bad_clauses = [
        z3.And(*p.path_conds, z3.Not(z3.And(*p.bounds_conds)))
        for p in res["paths"] if p.bounds_conds
    ]
    bounds_proved = True
    if bad_clauses:
        s_bnd.add(z3.Or(*bad_clauses))
        chk = s_bnd.check()
        if chk != z3.unsat:
            bounds_proved = False

    ct_static = (not secret_branch) and (not secret_mem_addr) and (len(var_time_ops) == 0)
    violations: list[str] = []
    if not bounds_proved:
        violations.append("memory_oob_violation")
    if secret_branch:
        violations.append("secret_dependent_branch")
    if secret_mem_addr:
        violations.append("secret_dependent_memory_address")
    if var_time_ops:
        violations.append(f"variable_time_opcode:{var_time_ops[0].split()[0]}")

    return {
        "available": True,
        "ct_static": ct_static,
        "bounds_proved": bounds_proved,
        "paths": len(res["paths"]),
        "secret_branch": secret_branch,
        "secret_mem_addr": secret_mem_addr,
        "var_time_ops": var_time_ops,
        "dit_hardened": dit_hardened,
        "violations": violations,
        "status": "ct_and_bounds_safe" if (ct_static and bounds_proved) else ",".join(violations),
    }
