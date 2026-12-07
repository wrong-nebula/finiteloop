#!/usr/bin/env python3
"""TCB-Isolated ARM64 Scalar/Vector IEEE-754 Scientific Correctness Verifier (`verifier/sci_fp_z3.py`).

Extends FiniteLoop's `QF_BVFP` formal verification kernel for open-source scientific software
auditing (`./anc sci-audit`):

  1. **Scalar & Mixed-ABI IEEE-754 ARM64 CFG Lifter (`arm64-f64-reg`, `arm64-f32-reg`, mixed GPR+FP):**
     - Lifts compiled ARM64 Mach-O `.o` symbols (including constant-pool loads from
       `__TEXT,__literal4` / `__literal8` / `__const`, local `[sp, #imm]` stack slots,
       and acyclic forward-branched CFGs for `if (isnan(x))` / domain checks) into portable
       SMT-LIB2 v2.6 `QF_BVFP` / `QF_BV`.
     - Covers IEEE-754 `fadd`, `fsub`, `fmul`, `fnmul`, `fdiv`, `fsqrt`, `fneg`, `fabs`,
       `fmadd`, `fmsub`, `fnmadd`, `fnmsub`, `fmin`, `fmax`, `fminnm`, `fmaxnm`,
       `fcmp`, `fcmpe`, `fccmp`, `fccmpe`, `fcsel`, `fcvt`, `frint*`, `scvtf`, `ucvtf`,
       and exact ARMv8-A saturating `fcvt{z,n,m,p,a}{s,u}` (NaN -> 0).
  2. **Reverse-Mode `SAT` Bug-Hunting & Formal `UNSAT` Certification:**
     - `diff-c` / `diff-obj`: Compare two compiled variants (e.g., `-O1 -fno-fast-math` vs
       `-O3 -ffast-math`, scalar fallback vs NEON, or textbook reference vs library kernel)
       under `ieee_strict`, `ieee_val`, `exact_bits`, or `ulp:<k>` predicates.
     - `check-spec`: Formally verify compiled scientific kernels against mathematical invariants
       (`nan_propagates`, `symmetric_2`, `nonnegative`, `unit_interval`, `finite_on_bounded`,
       `monotone_inc`) — synthesizing exact failing IEEE-754 bit-patterns when violated (`SAT`),
       or proving absence of bugs (`UNSAT`) with exportable dual-solver `.smt2` certificates
       (`Z3` + `Bitwuzla`).
  3. **Live Apple Silicon Confirmation:**
     - Confirms synthesized `SAT` counterexamples on native Apple Silicon hardware
       (`M1DiffOracle` for relocation-free leaves, or compiled native harness when relocations exist).

Strictly TCB-isolated: stdlib + `z3` + `verifier/` TCB helpers ONLY (zero imports from
`anc_opt`, `cryptogate`, `mlx_compiler`, or `eval`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import z3

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.neon_lifter import (  # noqa: E402
    ARR_SPEC,
    _bv,
    _bv_to_fp,
    _fp_lane_spec,
    _fp_sort,
    _fp_src_lanes,
    _fp_to_int_arm64,
    _lanes,
    _pack,
    _parse_float_imm_bits,
    _parse_imm,
    _parse_vreg,
)
from verifier.smt_cert import replay_smt2_certificate  # noqa: E402
from verifier.toolchain import find_clang, find_objdump, toolchain_env  # noqa: E402
from verifier.trust_boundary import get_assumptions_and_departures  # noqa: E402

MH_MAGIC_64 = 0xFEEDFACF
CPU_TYPE_ARM64 = 0x0100000C
LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x02

DEFAULT_SCI_FP_RLIMIT = 50_000_000
DEFAULT_SCI_FP_TIMEOUT_MS = 10_000
MAX_CFG_PATHS = 64
MAX_CFG_STEPS = 256


# ---------------------------------------------------------------------------
# 1. IEEE-754 Formatting Helpers
# ---------------------------------------------------------------------------

def u64_to_f64(bits: int) -> float:
    return float(struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0])


def f64_to_u64(val: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", float(val)))[0])


def u32_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def f32_to_u32(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def format_fp_bits(bits: int, width: int) -> dict[str, Any]:
    """Human + machine-readable breakdown of an IEEE-754 binary32 or binary64 bit pattern."""
    if width == 32:
        bits &= 0xFFFFFFFF
        sign = (bits >> 31) & 1
        exp = (bits >> 23) & 0xFF
        frac = bits & 0x7FFFFF
        val = u32_to_f32(bits)
        hex_s = f"0x{bits:08x}"
        exp_max = 0xFF
    else:
        bits &= 0xFFFFFFFFFFFFFFFF
        sign = (bits >> 63) & 1
        exp = (bits >> 52) & 0x7FF
        frac = bits & 0xFFFFFFFFFFFFF
        val = u64_to_f64(bits)
        hex_s = f"0x{bits:016x}"
        exp_max = 0x7FF

    if exp == exp_max:
        kind = "nan" if frac != 0 else ("-inf" if sign else "+inf")
    elif exp == 0:
        kind = ("-0.0" if sign else "+0.0") if frac == 0 else "subnormal"
    else:
        kind = "normal"

    return {
        "bits_hex": hex_s,
        "bits_u": bits,
        "width": width,
        "kind": kind,
        "value_repr": repr(val) if not math.isnan(val) else ("-nan" if sign else "nan"),
        "value_json": None if (math.isnan(val) or math.isinf(val)) else val,
    }


def _fp_is_nan_bits(bits: int, width: int) -> bool:
    if width == 32:
        return (((bits >> 23) & 0xFF) == 0xFF) and ((bits & 0x7FFFFF) != 0)
    return (((bits >> 52) & 0x7FF) == 0x7FF) and ((bits & 0xFFFFFFFFFFFFF) != 0)


# ---------------------------------------------------------------------------
# 2. Mach-O `.o` Parser with Constant-Pool & Relocation Resolution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SciSymbol:
    name: str
    vmaddr: int
    size: int
    raw: bytes
    has_relocs: bool
    # Maps instruction byte offset (relative to symbol start) -> resolved target section bytes (if constant load)
    const_loads: dict[int, tuple[int, bytes]]
    disasm: list[tuple[int, str]]


@dataclass(frozen=True)
class _MachOSection:
    sectname: str
    segname: str
    addr: int
    size: int
    offset: int
    reloff: int
    nreloc: int
    data: bytes


def _parse_macho_sections_and_syms(
    obj_path: Path,
) -> tuple[list[_MachOSection], list[tuple[str, int, int]]]:
    data = obj_path.read_bytes()
    if len(data) < 32:
        raise ValueError(f"Mach-O object too small: {obj_path}")
    magic, cputype, _cpusub, _ft, ncmds, _scmds, _flags, _res = struct.unpack_from("<IIIIIIII", data, 0)
    if magic != MH_MAGIC_64 or cputype != CPU_TYPE_ARM64:
        raise ValueError(f"Expected ARM64 Mach-O 64-bit object: {obj_path}")

    sections: list[_MachOSection] = []
    symoff = nsyms = stroff = strsize = 0
    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmd == LC_SEGMENT_64:
            nsects = struct.unpack_from("<I", data, off + 64)[0]
            soff = off + 72
            for _ in range(nsects):
                s_name = data[soff : soff + 16].split(b"\x00", 1)[0].decode("latin1")
                seg_name = data[soff + 16 : soff + 32].split(b"\x00", 1)[0].decode("latin1")
                s_addr, s_size = struct.unpack_from("<QQ", data, soff + 32)
                s_off, _align, s_reloff, s_nreloc = struct.unpack_from("<IIII", data, soff + 48)
                s_data = data[s_off : s_off + s_size] if s_off > 0 and s_size > 0 else b""
                sections.append(
                    _MachOSection(
                        sectname=s_name,
                        segname=seg_name,
                        addr=s_addr,
                        size=s_size,
                        offset=s_off,
                        reloff=s_reloff,
                        nreloc=s_nreloc,
                        data=s_data,
                    )
                )
                soff += 80
        elif cmd == LC_SYMTAB:
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", data, off + 8)
        off += cmdsize

    strtab = data[stroff : stroff + strsize]
    syms: list[tuple[str, int, int]] = []  # (name, n_sect_1based, n_value)
    for i in range(nsyms):
        n_strx, n_type, n_sect, _n_desc, n_value = struct.unpack_from("<IBBHQ", data, symoff + i * 16)
        if (n_type & 0xE0) != 0:  # N_STAB debug sym
            continue
        if (n_type & 0x0E) != 0x0E:  # N_SECT only
            continue
        end = strtab.find(b"\x00", n_strx)
        name = strtab[n_strx : (end if end >= 0 else len(strtab))].decode("latin1")
        syms.append((name, n_sect, n_value))
    return sections, syms


_DIS_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*(?:[0-9a-fA-F]{8}\s+)?\t?(.*)$")
_SYM_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:$")


def parse_macho_sci_obj(obj_path: Path) -> list[SciSymbol]:
    """Parse an ARM64 Mach-O `.o` file, extracting functions and constant-pool targets."""
    sections, syms = _parse_macho_sections_and_syms(obj_path)
    text_idx: int | None = None
    for idx, s in enumerate(sections, start=1):
        if s.segname == "__TEXT" and s.sectname == "__text":
            text_idx = idx
            break
    if text_idx is None:
        return []
    text_sec = sections[text_idx - 1]
    obj_bytes = obj_path.read_bytes()

    # Build symbol table lookup by index (1-based sections + 0-based sym table)
    raw_sym_list: list[tuple[str, int, int]] = []
    # Re-read raw symbol order for r_extern=1 relocations
    off = 32
    ncmds = struct.unpack_from("<I", obj_bytes, 16)[0]
    symoff = nsyms = stroff = strsize = 0
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", obj_bytes, off)
        if cmd == LC_SYMTAB:
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", obj_bytes, off + 8)
            break
        off += cmdsize
    strtab = obj_bytes[stroff : stroff + strsize]
    for i in range(nsyms):
        n_strx, _n_type, n_sect, _n_desc, n_value = struct.unpack_from("<IBBHQ", obj_bytes, symoff + i * 16)
        end = strtab.find(b"\x00", n_strx)
        name = strtab[n_strx : (end if end >= 0 else len(strtab))].decode("latin1")
        raw_sym_list.append((name, n_sect, n_value))

    # Map text_offset -> relocation info (r_type, target_sect_1based, target_vmaddr)
    text_relocs: dict[int, tuple[int, int, int]] = {}
    for i in range(text_sec.nreloc):
        r_addr, r_info = struct.unpack_from("<iI", obj_bytes, text_sec.reloff + i * 8)
        if r_addr < 0:
            continue
        r_symnum = r_info & 0xFFFFFF
        r_extern = (r_info >> 27) & 1
        r_type = (r_info >> 28) & 0xF
        if r_extern == 1 and r_symnum < len(raw_sym_list):
            _nm, t_sect, t_val = raw_sym_list[r_symnum]
            text_relocs[r_addr] = (r_type, t_sect, t_val)
        elif r_extern == 0 and 1 <= r_symnum <= len(sections):
            t_sec = sections[r_symnum - 1]
            text_relocs[r_addr] = (r_type, r_symnum, t_sec.addr)

    # Disassemble the entire `__TEXT,__text` once with addresses
    env = toolchain_env()
    out = subprocess.check_output(
        [find_objdump(), "-d", "--no-show-raw-insn", str(obj_path)],
        text=True,
        env=env,
    )
    addr_to_insn: dict[int, str] = {}
    for ln in out.splitlines():
        if _SYM_HDR_RE.match(ln):
            continue
        m = re.match(r"^\s*([0-9a-fA-F]+):\s*\t(.*)$", ln)
        if m:
            addr_to_insn[int(m.group(1), 16)] = m.group(2).strip()

    # Collect text symbols (skip local `ltmp*` aliases when a real `_foo` exists at the same vmaddr)
    text_syms_by_addr: dict[int, str] = {}
    for name, n_sect, n_val in syms:
        if n_sect != text_idx:
            continue
        if n_val not in text_syms_by_addr or (
            text_syms_by_addr[n_val].startswith("ltmp") and not name.startswith("ltmp")
        ):
            text_syms_by_addr[n_val] = name

    sorted_addrs = sorted(text_syms_by_addr.keys())
    results: list[SciSymbol] = []
    for idx_s, start_addr in enumerate(sorted_addrs):
        name = text_syms_by_addr[start_addr]
        if name.startswith("ltmp"):
            continue
        end_addr = sorted_addrs[idx_s + 1] if idx_s + 1 < len(sorted_addrs) else (text_sec.addr + text_sec.size)
        rel_start = start_addr - text_sec.addr
        rel_end = end_addr - text_sec.addr
        raw = text_sec.data[rel_start:rel_end]
        # Trim trailing NOPs
        while len(raw) >= 8 and raw[-4:] == b"\x1f\x20\x03\xd5":
            raw = raw[:-4]

        sym_disasm: list[tuple[int, str]] = []
        const_loads: dict[int, tuple[int, bytes]] = {}
        has_relocs = False
        # Track `adrp` target section/addr per register for PAGE21 + PAGEOFF12 pairing
        adrp_state: dict[str, tuple[int, int]] = {}  # reg -> (sect_idx, target_addr)
        linked_adrp_page: dict[str, int] = {}  # reg -> linked page VA (for .so / .dylib)

        for off_in_sym in range(0, len(raw), 4):
            abs_addr = start_addr + off_in_sym
            sec_off = rel_start + off_in_sym
            insn = addr_to_insn.get(abs_addr, "")
            sym_disasm.append((off_in_sym, insn))

            clean_pc = insn.split(";")[0].strip().lower()
            if sec_off in text_relocs:
                has_relocs = True
                r_type, t_sect, t_val = text_relocs[sec_off]
                # ARM64_RELOC_PAGE21 = 3, ARM64_RELOC_PAGEOFF12 = 4
                if r_type == 3 and clean_pc.startswith("adrp"):
                    reg = clean_pc.split()[1].rstrip(",")
                    adrp_state[reg] = (t_sect, t_val)
                elif r_type == 4 and 1 <= t_sect <= len(sections):
                    t_sec = sections[t_sect - 1]
                    addend = 0
                    m_imm = re.search(r"#(0x[0-9a-f]+|\d+)\]", clean_pc)
                    if m_imm:
                        addend = int(m_imm.group(1), 0)
                    sec_byte_off = (t_val - t_sec.addr) + addend
                    if 0 <= sec_byte_off < len(t_sec.data):
                        const_loads[off_in_sym] = (t_sect, t_sec.data[sec_byte_off : sec_byte_off + 16])
            else:
                # Linked Mach-O `.so` / `.dylib`: `adrp x8, 0x...` + `ldr d0, [x8, #0x...]`
                m_adrp = re.match(r"^adrp\s+(x\d+),\s*0x([0-9a-f]+)", clean_pc)
                if m_adrp:
                    linked_adrp_page[m_adrp.group(1)] = int(m_adrp.group(2), 16)
                else:
                    m_ldr_pg = re.match(
                        r"^ldr\s+([sdqwx]\d+),\s*\[\s*(x\d+)(?:\s*,\s*#(0x[0-9a-f]+|\d+))?\s*\]$",
                        clean_pc,
                    )
                    if m_ldr_pg and m_ldr_pg.group(2) in linked_adrp_page:
                        base_pg = linked_adrp_page[m_ldr_pg.group(2)]
                        pg_off = int(m_ldr_pg.group(3), 0) if m_ldr_pg.group(3) else 0
                        target_va = base_pg + pg_off
                        for s_idx, sec in enumerate(sections, start=1):
                            if sec.addr <= target_va < sec.addr + len(sec.data):
                                boff = target_va - sec.addr
                                const_loads[off_in_sym] = (s_idx, sec.data[boff : boff + 16])
                                break

            # Also handle PC-relative literal pool loads (`ldr d0, 0x...`) within text or constant sections
            m_lit = re.match(r"^ldr\s+([sdqwx]\d+),\s*0x([0-9a-f]+)$", clean_pc)
            if m_lit and off_in_sym not in const_loads:
                target_va = int(m_lit.group(2), 16)
                for s_idx, sec in enumerate(sections, start=1):
                    if sec.addr <= target_va < sec.addr + len(sec.data):
                        boff = target_va - sec.addr
                        const_loads[off_in_sym] = (s_idx, sec.data[boff : boff + 16])
                        break

        results.append(
            SciSymbol(
                name=name,
                vmaddr=start_addr,
                size=len(raw),
                raw=raw,
                has_relocs=has_relocs,
                const_loads=const_loads,
                disasm=sym_disasm,
            )
        )
    return results


def compile_c_to_macho(c_code: str, flags: list[str], out_obj: Path) -> Path:
    """Compile a C source snippet to an ARM64 Mach-O `.o` file via `verifier.toolchain`."""
    c_path = out_obj.with_suffix(".c")
    c_path.write_text(c_code)
    cmd = [find_clang(), "-arch", "arm64", "-mcpu=apple-m1", *flags, "-c", str(c_path), "-o", str(out_obj)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=toolchain_env())
    if p.returncode != 0:
        raise RuntimeError(f"clang compile failed ({' '.join(flags)}):\n{p.stderr.strip()}")
    return out_obj


# ---------------------------------------------------------------------------
# 3. Scalar/Vector IEEE-754 + Mixed-GPR Acyclic CFG Z3 Lifter
# ---------------------------------------------------------------------------

def _parse_gpr(tok: str) -> tuple[int, int]:
    """Parse `wN`/`xN`/`wzr`/`xzr`/`sp` -> `(idx, width)` where `idx=31` for zr/sp."""
    t = tok.strip().lower()
    if t in ("wzr", "wsp"):
        return 31, 32
    if t in ("xzr", "sp"):
        return 31, 64
    if re.match(r"^w\d+$", t):
        return int(t[1:]), 32
    if re.match(r"^x\d+$", t):
        return int(t[1:]), 64
    raise ValueError(f"Not a GPR operand: `{tok}`")


def _shift_bv(val: Any, shift_tok: str, width: int) -> Any:
    s = shift_tok.strip().lower()
    parts = s.split()
    if len(parts) == 2 and parts[0] in ("lsl", "lsr", "asr"):
        amt = _parse_imm(parts[1])
        if amt == 0:
            return val
        if parts[0] == "lsl":
            return val << _bv(amt, width)
        if parts[0] == "lsr":
            return z3.LShR(val, _bv(amt, width))
        return val >> _bv(amt, width)
    raise NotImplementedError(f"Unsupported shift modifier `{shift_tok}`")


@dataclass
class _SymState:
    pc: int
    guard: Any  # z3.BoolRef
    v: list[Any]  # 32 x BitVec(128)
    x: list[Any]  # 32 x BitVec(64)
    sp_delta: int
    stack: dict[int, Any]  # byte offset relative to initial SP -> BitVec(8)
    flag_n: Any
    flag_z: Any
    flag_c: Any
    flag_v: Any
    visited: frozenset[int] = frozenset()


def lift_arm64_fp_cfg(
    sym: SciSymbol,
    v_in: list[Any],
    x_in: list[Any],
    *,
    ret_type: str = "f64",
    uninit_tag: str = "u",
    fp_axioms: dict[str, Any] | None = None,
    fp_bv_cache: dict[tuple[int, int], Any] | None = None,
    max_paths: int = MAX_CFG_PATHS,
    max_steps: int = MAX_CFG_STEPS,
) -> tuple[Any, dict[str, Any]]:
    """Symbolically lift an acyclic ARM64 scalar/vector FP + GPR CFG into a single Z3 expression.

    Supports:
      - `ret_type`: `"f64"` (`d0`, 64b), `"f32"` (`s0`, 32b), `"i64"`/`"u64"` (`x0`, 64b),
        `"i32"`/`"u32"` (`w0`, 32b), `"v128"` (`v0`, 128b).
      - Acyclic forward branches (`b`, `b.<cc>`, `cbz`, `cbnz`, `tbz`, `tbnz`), local `[sp, #imm]`
        slots, and Mach-O constant-pool loads (`adrp`+`ldr` / PC-relative `ldr`).
    Fail-closed on backward branches (loops), external `bl` calls, unsupported instructions,
    or exceeding `max_paths`/`max_steps`.
    """
    if not sym.disasm:
        raise ValueError(f"Empty disassembly for symbol `{sym.name}`")

    pc_to_idx = {off: idx for idx, (off, _) in enumerate(sym.disasm)}
    sym_base = sym.vmaddr

    def _fp_to_bv(fp: Any, w: int) -> Any:
        qnan = 0x7FC00000 if w == 32 else 0x7FF8000000000000
        if fp_axioms is None:
            return z3.If(z3.fpIsNaN(fp), _bv(qnan, w), z3.fpToIEEEBV(fp))
        fp_s = z3.simplify(fp)
        key = (fp_s.get_id(), w)
        if fp_bv_cache is not None and key in fp_bv_cache:
            return fp_bv_cache[key]
        name = f"fpbv_{len(fp_axioms)}"
        r = z3.BitVec(name, w)
        fp_axioms[name] = z3.Implies(z3.Not(z3.fpIsNaN(fp_s)), z3.fpBVToFP(r, _fp_sort(w)) == fp_s)
        res = z3.If(z3.fpIsNaN(fp_s), _bv(qnan, w), r)
        if fp_bv_cache is not None:
            fp_bv_cache[key] = res
        return res

    def _extract_ret(st: _SymState) -> Any:
        if ret_type == "f64":
            return z3.Extract(63, 0, st.v[0])
        if ret_type == "f32":
            return z3.Extract(31, 0, st.v[0])
        if ret_type in ("i64", "u64"):
            return st.x[0]
        if ret_type in ("i32", "u32"):
            return z3.Extract(31, 0, st.x[0])
        if ret_type == "v128":
            return st.v[0]
        raise ValueError(f"Unsupported ret_type `{ret_type}`")

    def _eval_cond(st: _SymState, cc: str) -> Any:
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
        raise NotImplementedError(f"Unsupported condition code `{cc}`")

    def _read_gpr(st: _SymState, tok: str, width: int) -> Any:
        t = tok.strip().lower()
        if t in ("wzr", "xzr"):
            return _bv(0, width)
        idx, _ = _parse_gpr(t)
        return z3.Extract(width - 1, 0, st.x[idx]) if width < 64 else st.x[idx]

    def _write_gpr(st: _SymState, tok: str, val: Any, width: int) -> None:
        t = tok.strip().lower()
        if t in ("wzr", "xzr"):
            return
        idx, _ = _parse_gpr(t)
        st.x[idx] = z3.ZeroExt(64 - width, val) if width < 64 else val

    def _set_addsub_flags(st: _SymState, a: Any, b: Any, res: Any, width: int, is_sub: bool) -> None:
        st.flag_n = z3.Extract(width - 1, width - 1, res) == z3.BitVecVal(1, 1)
        st.flag_z = res == _bv(0, width)
        if is_sub:
            st.flag_c = z3.UGE(a, b)
            sa = z3.Extract(width - 1, width - 1, a)
            sb = z3.Extract(width - 1, width - 1, b)
            sr = z3.Extract(width - 1, width - 1, res)
            st.flag_v = z3.And(sa != sb, sr != sa)
        else:
            ext = z3.ZeroExt(1, a) + z3.ZeroExt(1, b)
            st.flag_c = z3.Extract(width, width, ext) == z3.BitVecVal(1, 1)
            sa = z3.Extract(width - 1, width - 1, a)
            sb = z3.Extract(width - 1, width - 1, b)
            sr = z3.Extract(width - 1, width - 1, res)
            st.flag_v = z3.And(sa == sb, sr != sa)

    def _resolve_target_off(tok: str) -> int:
        t = tok.strip().lower()
        # objdump prints `0x24 <_fn+0x24>` or `0x24`
        m = re.match(r"^(?:0x)?([0-9a-f]+)", t)
        if not m:
            raise NotImplementedError(f"Unparseable branch target `{tok}`")
        target_va = int(m.group(1), 16)
        rel = target_va - sym_base
        if rel not in pc_to_idx:
            raise NotImplementedError(f"Branch target 0x{target_va:x} outside symbol `{sym.name}`")
        return rel

    def _store_stack(st: _SymState, sp_off: int, val_bv: Any, nbytes: int) -> None:
        base = st.sp_delta + sp_off
        for bi in range(nbytes):
            st.stack[base + bi] = z3.Extract(bi * 8 + 7, bi * 8, val_bv)

    def _load_stack(st: _SymState, sp_off: int, nbytes: int) -> Any:
        base = st.sp_delta + sp_off
        bs = []
        for bi in range(nbytes):
            addr = base + bi
            if addr not in st.stack:
                raise NotImplementedError(f"Read from uninitialized stack slot sp+{addr}")
            bs.append(st.stack[addr])
        return bs[0] if len(bs) == 1 else z3.Concat(*reversed(bs))

    init_v = [v_in[i] if i < len(v_in) else z3.BitVec(f"{uninit_tag}_v{i}", 128) for i in range(32)]
    init_x = [x_in[i] if i < len(x_in) else z3.BitVec(f"{uninit_tag}_x{i}", 64) for i in range(32)]
    init_state = _SymState(
        pc=sym.disasm[0][0],
        guard=z3.BoolVal(True),
        v=init_v,
        x=init_x,
        sp_delta=0,
        stack={},
        flag_n=z3.Bool(f"{uninit_tag}_N"),
        flag_z=z3.Bool(f"{uninit_tag}_Z"),
        flag_c=z3.Bool(f"{uninit_tag}_C"),
        flag_v=z3.Bool(f"{uninit_tag}_V"),
    )

    def _clone(st: _SymState, new_pc: int, new_guard: Any) -> _SymState:
        return _SymState(
            pc=new_pc,
            guard=new_guard,
            v=list(st.v),
            x=list(st.x),
            sp_delta=st.sp_delta,
            stack=dict(st.stack),
            flag_n=st.flag_n,
            flag_z=st.flag_z,
            flag_c=st.flag_c,
            flag_v=st.flag_v,
            visited=st.visited,
        )

    worklist: list[tuple[_SymState, int]] = [(init_state, 0)]
    completed: list[tuple[Any, Any]] = []  # (guard, ret_expr)
    total_branches = 0

    while worklist:
        if len(completed) + len(worklist) > max_paths:
            raise NotImplementedError(f"CFG exceeded max_paths={max_paths} in `{sym.name}`")
        st, steps = worklist.pop()
        while True:
            if steps >= max_steps:
                raise NotImplementedError(f"CFG exceeded max_steps={max_steps} in `{sym.name}`")
            steps += 1
            if st.pc not in pc_to_idx:
                raise NotImplementedError(f"PC 0x{st.pc:x} fell off end of `{sym.name}`")
            idx = pc_to_idx[st.pc]
            off_in_sym, raw_line = sym.disasm[idx]
            if off_in_sym in st.visited:
                raise NotImplementedError(f"CFG cycle (loop) detected at 0x{off_in_sym:x} in `{sym.name}`")
            st.visited = st.visited | {off_in_sym}
            next_pc = sym.disasm[idx + 1][0] if idx + 1 < len(sym.disasm) else -1

            clean = raw_line.split(";")[0].strip()
            if not clean:
                st.pc = next_pc
                continue

            parts = clean.split(None, 1)
            raw_mnem = parts[0].lower()
            default_arr: str | None = None
            if "." in raw_mnem and not raw_mnem.startswith("b."):
                mnem, suf = raw_mnem.split(".", 1)
                if suf in ARR_SPEC:
                    default_arr = suf
                elif suf in ("b", "h", "s", "d"):
                    default_arr = {"b": "16b", "h": "8h", "s": "4s", "d": "2d"}[suf]
                else:
                    mnem = raw_mnem
            else:
                mnem = raw_mnem
            ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
            # Rejoin bracketed memory operand like `[sp, #0x10]`
            merged_ops: list[str] = []
            i_op = 0
            while i_op < len(ops):
                cur = ops[i_op]
                if "[" in cur and "]" not in cur:
                    buf = [cur]
                    i_op += 1
                    while i_op < len(ops):
                        buf.append(ops[i_op])
                        if "]" in ops[i_op]:
                            break
                        i_op += 1
                    merged_ops.append(", ".join(buf))
                else:
                    merged_ops.append(cur)
                i_op += 1
            ops = merged_ops

            def vreg(tok: str) -> tuple[int, str | None, int | None]:
                r, a, ln = _parse_vreg(tok)
                return r, (a or default_arr), ln

            # --- Control flow ---
            if mnem == "ret":
                completed.append((st.guard, _extract_ret(st)))
                break
            if mnem in ("nop", "bti", "hint", "autiasp", "paciasp"):
                st.pc = next_pc
                continue
            if mnem == "b" and len(ops) == 1:
                tgt = _resolve_target_off(ops[0])
                if tgt in st.visited:
                    raise NotImplementedError(f"Backward branch (loop) at 0x{off_in_sym:x} -> 0x{tgt:x}")
                st.pc = tgt
                continue
            if mnem.startswith("b.") and len(ops) == 1:
                cc = mnem.split(".", 1)[1]
                tgt = _resolve_target_off(ops[0])
                if tgt in st.visited:
                    raise NotImplementedError(f"Backward conditional branch at 0x{off_in_sym:x} -> 0x{tgt:x}")
                cond = _eval_cond(st, cc)
                total_branches += 1
                worklist.append((_clone(st, tgt, z3.And(st.guard, cond)), steps))
                st = _clone(st, next_pc, z3.And(st.guard, z3.Not(cond)))
                continue
            if mnem in ("cbz", "cbnz") and len(ops) == 2:
                tgt = _resolve_target_off(ops[1])
                if tgt in st.visited:
                    raise NotImplementedError(f"Backward {mnem} at 0x{off_in_sym:x} -> 0x{tgt:x}")
                _, iw = _parse_gpr(ops[0])
                gv = _read_gpr(st, ops[0], iw)
                cond = (gv == _bv(0, iw)) if mnem == "cbz" else (gv != _bv(0, iw))
                total_branches += 1
                worklist.append((_clone(st, tgt, z3.And(st.guard, cond)), steps))
                st = _clone(st, next_pc, z3.And(st.guard, z3.Not(cond)))
                continue
            if mnem in ("tbz", "tbnz") and len(ops) == 3:
                tgt = _resolve_target_off(ops[2])
                if tgt in st.visited:
                    raise NotImplementedError(f"Backward {mnem} at 0x{off_in_sym:x} -> 0x{tgt:x}")
                bit = _parse_imm(ops[1])
                gv = _read_gpr(st, ops[0], 64)
                b_ext = z3.Extract(bit, bit, gv)
                cond = (b_ext == z3.BitVecVal(0, 1)) if mnem == "tbz" else (b_ext == z3.BitVecVal(1, 1))
                total_branches += 1
                worklist.append((_clone(st, tgt, z3.And(st.guard, cond)), steps))
                st = _clone(st, next_pc, z3.And(st.guard, z3.Not(cond)))
                continue

            # --- Constant pool `adrp` + `ldr` ---
            if mnem == "adrp":
                # Handled at the consuming `ldr` via `sym.const_loads`
                st.pc = next_pc
                continue
            if mnem == "ldr" and off_in_sym in sym.const_loads and len(ops) == 2:
                _t_sect, cbytes = sym.const_loads[off_in_sym]
                dst_t = ops[0].strip().lower()
                if dst_t.startswith("d"):
                    rd, _, _ = vreg(dst_t)
                    val_u64 = struct.unpack_from("<Q", cbytes, 0)[0]
                    st.v[rd] = _pack([_bv(val_u64, 64)])
                elif dst_t.startswith("s"):
                    rd, _, _ = vreg(dst_t)
                    val_u32 = struct.unpack_from("<I", cbytes, 0)[0]
                    st.v[rd] = _pack([_bv(val_u32, 32)])
                elif dst_t.startswith("q"):
                    rd, _, _ = vreg(dst_t)
                    lo, hi = struct.unpack_from("<QQ", cbytes, 0)
                    st.v[rd] = z3.Concat(_bv(hi, 64), _bv(lo, 64))
                elif dst_t.startswith("x"):
                    val_u64 = struct.unpack_from("<Q", cbytes, 0)[0]
                    _write_gpr(st, dst_t, _bv(val_u64, 64), 64)
                elif dst_t.startswith("w"):
                    val_u32 = struct.unpack_from("<I", cbytes, 0)[0]
                    _write_gpr(st, dst_t, _bv(val_u32, 32), 32)
                else:
                    raise NotImplementedError(f"Unsupported constant-pool ldr destination `{dst_t}`")
                st.pc = next_pc
                continue

            # --- Local stack frame (`sub sp, sp, #N`, `add sp, sp, #N`, `str`/`ldr` `[sp, #imm]`) ---
            if mnem in ("sub", "add") and len(ops) == 3 and ops[0].lower() == "sp" and ops[1].lower() == "sp":
                imm = _parse_imm(ops[2])
                st.sp_delta += (-imm if mnem == "sub" else imm)
                st.pc = next_pc
                continue
            if mnem in ("str", "ldr") and len(ops) == 2:
                m_sp = re.match(r"^\[\s*sp(?:\s*,\s*#(-?(?:0x[0-9a-fA-F]+|\d+)))?\s*\]$", ops[1].strip().lower())
                if m_sp:
                    sp_off = int(m_sp.group(1), 0) if m_sp.group(1) else 0
                    reg_t = ops[0].strip().lower()
                    if reg_t.startswith("d"):
                        r_i, _, _ = vreg(reg_t)
                        if mnem == "str":
                            _store_stack(st, sp_off, z3.Extract(63, 0, st.v[r_i]), 8)
                        else:
                            st.v[r_i] = _pack([_load_stack(st, sp_off, 8)])
                    elif reg_t.startswith("s"):
                        r_i, _, _ = vreg(reg_t)
                        if mnem == "str":
                            _store_stack(st, sp_off, z3.Extract(31, 0, st.v[r_i]), 4)
                        else:
                            st.v[r_i] = _pack([_load_stack(st, sp_off, 4)])
                    elif reg_t.startswith("q"):
                        r_i, _, _ = vreg(reg_t)
                        if mnem == "str":
                            _store_stack(st, sp_off, st.v[r_i], 16)
                        else:
                            st.v[r_i] = _load_stack(st, sp_off, 16)
                    elif reg_t.startswith("x"):
                        if mnem == "str":
                            _store_stack(st, sp_off, _read_gpr(st, reg_t, 64), 8)
                        else:
                            _write_gpr(st, reg_t, _load_stack(st, sp_off, 8), 64)
                    elif reg_t.startswith("w"):
                        if mnem == "str":
                            _store_stack(st, sp_off, _read_gpr(st, reg_t, 32), 4)
                        else:
                            _write_gpr(st, reg_t, _load_stack(st, sp_off, 4), 32)
                    else:
                        raise NotImplementedError(f"Unsupported stack {mnem}: `{clean}`")
                    st.pc = next_pc
                    continue

            # --- Scalar GPR moves & bitwise/arithmetic ---
            if mnem in ("mov", "movz", "movn") and len(ops) >= 2 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                o1 = ops[1].strip().lower()
                if o1.startswith("#"):
                    imm = _parse_imm(o1)
                    shift = 0
                    if len(ops) >= 3 and "lsl" in ops[2].lower():
                        shift = _parse_imm(ops[2].lower().replace("lsl", "").strip())
                    val_i = (imm << shift)
                    if mnem == "movn":
                        val_i = ~val_i
                    _write_gpr(st, ops[0], _bv(val_i, iw), iw)
                else:
                    _write_gpr(st, ops[0], _read_gpr(st, o1, iw), iw)
                st.pc = next_pc
                continue

            if mnem == "movk" and len(ops) >= 2 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                imm = _parse_imm(ops[1]) & 0xFFFF
                shift = 0
                if len(ops) >= 3 and "lsl" in ops[2].lower():
                    shift = _parse_imm(ops[2].lower().replace("lsl", "").strip())
                cur = _read_gpr(st, ops[0], iw)
                mask = (~(0xFFFF << shift)) & ((1 << iw) - 1)
                _write_gpr(st, ops[0], (cur & _bv(mask, iw)) | _bv(imm << shift, iw), iw)
                st.pc = next_pc
                continue

            if mnem in ("add", "sub", "adds", "subs") and len(ops) >= 3 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[1], iw)
                if ops[2].startswith("#"):
                    imm = _parse_imm(ops[2])
                    if len(ops) >= 4 and "lsl" in ops[3].lower():
                        imm <<= _parse_imm(ops[3].lower().replace("lsl", "").strip())
                    b = _bv(imm, iw)
                else:
                    b = _read_gpr(st, ops[2], iw)
                    if len(ops) >= 4:
                        b = _shift_bv(b, ops[3], iw)
                is_sub = mnem.startswith("sub")
                res = (a - b) if is_sub else (a + b)
                _write_gpr(st, ops[0], res, iw)
                if mnem.endswith("s"):
                    _set_addsub_flags(st, a, b, res, iw, is_sub)
                st.pc = next_pc
                continue

            if mnem in ("cmp", "cmn") and len(ops) >= 2 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[0], iw)
                if ops[1].startswith("#"):
                    imm = _parse_imm(ops[1])
                    if len(ops) >= 3 and "lsl" in ops[2].lower():
                        imm <<= _parse_imm(ops[2].lower().replace("lsl", "").strip())
                    b = _bv(imm, iw)
                else:
                    b = _read_gpr(st, ops[1], iw)
                    if len(ops) >= 3:
                        b = _shift_bv(b, ops[2], iw)
                is_sub = mnem == "cmp"
                res = (a - b) if is_sub else (a + b)
                _set_addsub_flags(st, a, b, res, iw, is_sub)
                st.pc = next_pc
                continue

            if mnem in ("and", "ands", "orr", "eor", "bic", "orn", "eon") and len(ops) >= 3 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[1], iw)
                b = _bv(_parse_imm(ops[2]), iw) if ops[2].startswith("#") else _read_gpr(st, ops[2], iw)
                if len(ops) >= 4:
                    b = _shift_bv(b, ops[3], iw)
                if mnem in ("and", "ands"):
                    res = a & b
                elif mnem == "orr":
                    res = a | b
                elif mnem == "eor":
                    res = a ^ b
                elif mnem == "bic":
                    res = a & (~b)
                elif mnem == "orn":
                    res = a | (~b)
                else:
                    res = a ^ (~b)
                _write_gpr(st, ops[0], res, iw)
                if mnem == "ands":
                    st.flag_n = z3.Extract(iw - 1, iw - 1, res) == z3.BitVecVal(1, 1)
                    st.flag_z = res == _bv(0, iw)
                    st.flag_c = z3.BoolVal(False)
                    st.flag_v = z3.BoolVal(False)
                st.pc = next_pc
                continue

            if mnem == "tst" and len(ops) >= 2 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[0], iw)
                b = _bv(_parse_imm(ops[1]), iw) if ops[1].startswith("#") else _read_gpr(st, ops[1], iw)
                res = a & b
                st.flag_n = z3.Extract(iw - 1, iw - 1, res) == z3.BitVecVal(1, 1)
                st.flag_z = res == _bv(0, iw)
                st.flag_c = z3.BoolVal(False)
                st.flag_v = z3.BoolVal(False)
                st.pc = next_pc
                continue

            if mnem in ("lsl", "lsr", "asr") and len(ops) == 3 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[1], iw)
                sh = _bv(_parse_imm(ops[2]) % iw, iw) if ops[2].startswith("#") else (_read_gpr(st, ops[2], iw) & _bv(iw - 1, iw))
                if mnem == "lsl":
                    res = a << sh
                elif mnem == "lsr":
                    res = z3.LShR(a, sh)
                else:
                    res = a >> sh
                _write_gpr(st, ops[0], res, iw)
                st.pc = next_pc
                continue

            if mnem in ("ubfx", "sbfx") and len(ops) == 4 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                src = _read_gpr(st, ops[1], iw)
                lsb = _parse_imm(ops[2])
                width_b = _parse_imm(ops[3])
                ext = z3.Extract(lsb + width_b - 1, lsb, src)
                res = z3.SignExt(iw - width_b, ext) if mnem == "sbfx" else z3.ZeroExt(iw - width_b, ext)
                _write_gpr(st, ops[0], res, iw)
                st.pc = next_pc
                continue

            if mnem in ("sxtw", "uxtw") and len(ops) == 2 and ops[0].lower().startswith("x"):
                src = _read_gpr(st, ops[1], 32)
                res = z3.SignExt(32, src) if mnem == "sxtw" else z3.ZeroExt(32, src)
                _write_gpr(st, ops[0], res, 64)
                st.pc = next_pc
                continue

            if mnem in ("neg", "negs") and len(ops) == 2 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                b = _read_gpr(st, ops[1], iw)
                res = -b
                _write_gpr(st, ops[0], res, iw)
                if mnem == "negs":
                    _set_addsub_flags(st, _bv(0, iw), b, res, iw, True)
                st.pc = next_pc
                continue

            if mnem == "mul" and len(ops) == 3 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                _write_gpr(st, ops[0], _read_gpr(st, ops[1], iw) * _read_gpr(st, ops[2], iw), iw)
                st.pc = next_pc
                continue

            if mnem == "cneg" and len(ops) == 3 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[1], iw)
                cond = _eval_cond(st, ops[2])
                _write_gpr(st, ops[0], z3.If(cond, -a, a), iw)
                st.pc = next_pc
                continue

            if mnem in ("cset", "csetm") and len(ops) == 2 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                cond = _eval_cond(st, ops[1])
                tv = _bv(1, iw) if mnem == "cset" else _bv((1 << iw) - 1, iw)
                _write_gpr(st, ops[0], z3.If(cond, tv, _bv(0, iw)), iw)
                st.pc = next_pc
                continue

            if mnem in ("csel", "csinc", "csinv", "csneg") and len(ops) == 4 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[1], iw)
                b = _read_gpr(st, ops[2], iw)
                cond = _eval_cond(st, ops[3])
                if mnem == "csinc":
                    fb = b + _bv(1, iw)
                elif mnem == "csinv":
                    fb = ~b
                elif mnem == "csneg":
                    fb = -b
                else:
                    fb = b
                _write_gpr(st, ops[0], z3.If(cond, a, fb), iw)
                st.pc = next_pc
                continue

            if mnem in ("ccmp", "ccmn") and len(ops) == 4 and ops[0].lower().startswith(("w", "x")):
                _, iw = _parse_gpr(ops[0])
                a = _read_gpr(st, ops[1 - 1], iw)
                b = _bv(_parse_imm(ops[1]), iw) if ops[1].startswith("#") else _read_gpr(st, ops[1], iw)
                nzcv = _parse_imm(ops[2])
                cond = _eval_cond(st, ops[3])
                is_sub = (mnem == "ccmp")
                res = (a - b) if is_sub else (a + b)
                old_n, old_z, old_c, old_v = st.flag_n, st.flag_z, st.flag_c, st.flag_v
                _set_addsub_flags(st, a, b, res, iw, is_sub)
                new_n, new_z, new_c, new_v = st.flag_n, st.flag_z, st.flag_c, st.flag_v
                st.flag_n = z3.If(cond, new_n, z3.BoolVal(bool((nzcv >> 3) & 1)))
                st.flag_z = z3.If(cond, new_z, z3.BoolVal(bool((nzcv >> 2) & 1)))
                st.flag_c = z3.If(cond, new_c, z3.BoolVal(bool((nzcv >> 1) & 1)))
                st.flag_v = z3.If(cond, new_v, z3.BoolVal(bool(nzcv & 1)))
                st.pc = next_pc
                continue

            # --- Vector/FP move & fmov ---
            if mnem == "mov" and len(ops) == 2 and ops[0].lower().startswith(("v", "q", "d", "s")):
                rd, arr_d, lane_d = vreg(ops[0])
                if lane_d is None and ops[0].lower().startswith(("v", "q")):
                    rn, _, _ = vreg(ops[1])
                    st.v[rd] = z3.ZeroExt(64, z3.Extract(63, 0, st.v[rn])) if arr_d in ("8b", "4h", "2s", "1d") else st.v[rn]
                    st.pc = next_pc
                    continue
                if ops[0].lower().startswith(("d", "s")):
                    w = 64 if ops[0].lower().startswith("d") else 32
                    rn, _, ln_src = vreg(ops[1])
                    ln_i = ln_src or 0
                    st.v[rd] = _pack([z3.Extract((ln_i + 1) * w - 1, ln_i * w, st.v[rn])])
                    st.pc = next_pc
                    continue

            if mnem == "fmov" and len(ops) == 2:
                o0, o1 = ops[0].strip().lower(), ops[1].strip().lower()
                if o0.startswith(("w", "x")):
                    _, iw = _parse_gpr(o0)
                    rn, _, _ = vreg(o1)
                    _write_gpr(st, o0, z3.Extract(iw - 1, 0, st.v[rn]), iw)
                    st.pc = next_pc
                    continue
                rd, _, _ = vreg(o0)
                cnt, w, _is_sc = _fp_lane_spec(o0, default_arr)
                if o1.startswith("#"):
                    imm_bits = _parse_float_imm_bits(o1, w)
                    st.v[rd] = _pack([_bv(imm_bits, w) for _ in range(cnt)])
                elif o1 in ("wzr", "xzr"):
                    st.v[rd] = _bv(0, 128)
                elif o1.startswith(("w", "x")):
                    st.v[rd] = _pack([_read_gpr(st, o1, w)])
                else:
                    rn, _, _ = vreg(o1)
                    st.v[rd] = _pack(_lanes(st.v[rn], cnt, w))
                st.pc = next_pc
                continue

            # --- IEEE-754 FP unary ops ---
            if mnem in ("fneg", "fabs", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta", "frintx", "frinti") and len(ops) == 2:
                rd, _, _ = vreg(ops[0])
                cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[1], st.v, cnt, w, is_sc, default_arr)
                sign_bit = 1 << (w - 1)
                rm_map = {
                    "frintn": z3.RNE(),
                    "frintp": z3.RTP(),
                    "frintm": z3.RTN(),
                    "frintz": z3.RTZ(),
                    "frinta": z3.RNA(),
                    "frintx": z3.RNE(),
                    "frinti": z3.RNE(),
                }
                out_fu = []
                for a in la:
                    if mnem == "fneg":
                        out_fu.append(a ^ _bv(sign_bit, w))
                    elif mnem == "fabs":
                        out_fu.append(a & _bv(sign_bit - 1, w))
                    elif mnem == "fsqrt":
                        out_fu.append(_fp_to_bv(z3.fpSqrt(z3.RNE(), _bv_to_fp(a, w)), w))
                    else:
                        out_fu.append(_fp_to_bv(z3.fpRoundToIntegral(rm_map[mnem], _bv_to_fp(a, w)), w))
                st.v[rd] = _pack(out_fu)
                st.pc = next_pc
                continue

            # --- IEEE-754 FP binary ops ---
            if mnem in ("fadd", "fsub", "fabd", "fmul", "fnmul", "fdiv", "fminnm", "fmaxnm", "fmin", "fmax") and len(ops) == 3:
                rd, _, _ = vreg(ops[0])
                cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[1], st.v, cnt, w, is_sc, default_arr)
                lb = _fp_src_lanes(ops[2], st.v, cnt, w, is_sc, default_arr)
                rne = z3.RNE()
                fp_sort = _fp_sort(w)
                out_fb = []
                for a_bv, b_bv in zip(la, lb):
                    a, b = _bv_to_fp(a_bv, w), _bv_to_fp(b_bv, w)
                    if mnem == "fadd":
                        r = z3.fpAdd(rne, a, b)
                    elif mnem == "fsub":
                        r = z3.fpSub(rne, a, b)
                    elif mnem == "fabd":
                        r = z3.fpAbs(z3.fpSub(rne, a, b))
                    elif mnem == "fmul":
                        r = z3.fpMul(rne, a, b)
                    elif mnem == "fnmul":
                        r = z3.fpNeg(z3.fpMul(rne, a, b))
                    elif mnem == "fdiv":
                        r = z3.fpDiv(rne, a, b)
                    elif mnem in ("fminnm", "fmin"):
                        both_zero = z3.And(z3.fpIsZero(a), z3.fpIsZero(b))
                        any_neg_zero = z3.Or(
                            z3.And(z3.fpIsZero(a), z3.fpIsNegative(a)),
                            z3.And(z3.fpIsZero(b), z3.fpIsNegative(b)),
                        )
                        base_r = z3.If(
                            both_zero,
                            z3.If(any_neg_zero, z3.fpMinusZero(fp_sort), z3.fpPlusZero(fp_sort)),
                            z3.fpMin(a, b),
                        )
                        if mnem == "fmin":
                            r = z3.If(z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b)), z3.fpNaN(fp_sort), base_r)
                        else:
                            # ARMv8-A FMINNM (IEEE 754-2008 minNum): drops qNaN when paired with a number,
                            # but propagates/quietens any signaling NaN (quiet bit == 0).
                            qbit = {16: 9, 32: 22, 64: 51}[w]
                            any_snan = z3.Or(
                                z3.And(z3.fpIsNaN(a), z3.Extract(qbit, qbit, a_bv) == z3.BitVecVal(0, 1)),
                                z3.And(z3.fpIsNaN(b), z3.Extract(qbit, qbit, b_bv) == z3.BitVecVal(0, 1)),
                            )
                            r = z3.If(any_snan, z3.fpNaN(fp_sort), base_r)
                    else:
                        both_zero = z3.And(z3.fpIsZero(a), z3.fpIsZero(b))
                        any_pos_zero = z3.Or(
                            z3.And(z3.fpIsZero(a), z3.fpIsPositive(a)),
                            z3.And(z3.fpIsZero(b), z3.fpIsPositive(b)),
                        )
                        base_r = z3.If(
                            both_zero,
                            z3.If(any_pos_zero, z3.fpPlusZero(fp_sort), z3.fpMinusZero(fp_sort)),
                            z3.fpMax(a, b),
                        )
                        if mnem == "fmax":
                            r = z3.If(z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b)), z3.fpNaN(fp_sort), base_r)
                        else:
                            qbit = {16: 9, 32: 22, 64: 51}[w]
                            any_snan = z3.Or(
                                z3.And(z3.fpIsNaN(a), z3.Extract(qbit, qbit, a_bv) == z3.BitVecVal(0, 1)),
                                z3.And(z3.fpIsNaN(b), z3.Extract(qbit, qbit, b_bv) == z3.BitVecVal(0, 1)),
                            )
                            r = z3.If(any_snan, z3.fpNaN(fp_sort), base_r)
                    out_fb.append(_fp_to_bv(r, w))
                st.v[rd] = _pack(out_fb)
                st.pc = next_pc
                continue

            # --- Scalar & Vector FMA ---
            if mnem in ("fmla", "fmls") and len(ops) == 3:
                rd, _, _ = vreg(ops[0])
                cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
                ld = _lanes(st.v[rd], cnt, w)
                la = _fp_src_lanes(ops[1], st.v, cnt, w, is_sc, default_arr)
                lb = _fp_src_lanes(ops[2], st.v, cnt, w, is_sc, default_arr)
                out_fma = []
                for d_bv, a_bv, b_bv in zip(ld, la, lb):
                    df, af, bf = _bv_to_fp(d_bv, w), _bv_to_fp(a_bv, w), _bv_to_fp(b_bv, w)
                    if mnem == "fmls":
                        af = z3.fpNeg(af)
                    out_fma.append(_fp_to_bv(z3.fpFMA(z3.RNE(), af, bf, df), w))
                st.v[rd] = _pack(out_fma)
                st.pc = next_pc
                continue

            if mnem in ("fmadd", "fmsub", "fnmadd", "fnmsub") and len(ops) == 4:
                rd, _, _ = vreg(ops[0])
                cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[1], st.v, cnt, w, is_sc, default_arr)
                lb = _fp_src_lanes(ops[2], st.v, cnt, w, is_sc, default_arr)
                lc = _fp_src_lanes(ops[3], st.v, cnt, w, is_sc, default_arr)
                af, bf, cf = _bv_to_fp(la[0], w), _bv_to_fp(lb[0], w), _bv_to_fp(lc[0], w)
                if mnem == "fmadd":
                    rf = z3.fpFMA(z3.RNE(), af, bf, cf)
                elif mnem == "fmsub":
                    rf = z3.fpFMA(z3.RNE(), z3.fpNeg(af), bf, cf)
                elif mnem == "fnmadd":
                    rf = z3.fpFMA(z3.RNE(), z3.fpNeg(af), bf, z3.fpNeg(cf))
                else:
                    rf = z3.fpFMA(z3.RNE(), af, bf, z3.fpNeg(cf))
                st.v[rd] = _pack([_fp_to_bv(rf, w)])
                st.pc = next_pc
                continue

            # --- FP <-> FP & Int <-> FP conversions ---
            if mnem == "fcvt" and len(ops) == 2:
                rd, _, _ = vreg(ops[0])
                _, wd, _ = _fp_lane_spec(ops[0], default_arr)
                rn, _, _ = vreg(ops[1])
                _, wn, _ = _fp_lane_spec(ops[1], default_arr)
                src_fp = _bv_to_fp(z3.Extract(wn - 1, 0, st.v[rn]), wn)
                dst_fp = z3.fpToFP(z3.RNE(), src_fp, _fp_sort(wd))
                st.v[rd] = _pack([_fp_to_bv(dst_fp, wd)])
                st.pc = next_pc
                continue

            if mnem in ("scvtf", "ucvtf") and len(ops) == 2:
                rd, _, _ = vreg(ops[0])
                cnt, wd, is_sc = _fp_lane_spec(ops[0], default_arr)
                o1 = ops[1].strip().lower()
                to_fp = z3.fpSignedToFP if mnem == "scvtf" else z3.fpUnsignedToFP
                if is_sc and o1.startswith(("w", "x")):
                    _, iw = _parse_gpr(o1)
                    st.v[rd] = _pack([_fp_to_bv(to_fp(z3.RNE(), _read_gpr(st, o1, iw), _fp_sort(wd)), wd)])
                else:
                    rn, _, _ = vreg(o1)
                    la = _lanes(st.v[rn], cnt, wd)
                    st.v[rd] = _pack([_fp_to_bv(to_fp(z3.RNE(), a, _fp_sort(wd)), wd) for a in la])
                st.pc = next_pc
                continue

            if mnem in (
                "fcvtzs", "fcvtzu", "fcvtns", "fcvtnu",
                "fcvtms", "fcvtmu", "fcvtps", "fcvtpu",
                "fcvtas", "fcvtau",
            ) and len(ops) == 2:
                rm_tbl = {"z": z3.RTZ(), "n": z3.RNE(), "m": z3.RTN(), "p": z3.RTP(), "a": z3.RNA()}
                rm = rm_tbl[mnem[4]]
                signed = mnem[5] == "s"
                o0, o1 = ops[0].strip().lower(), ops[1].strip().lower()
                if o0.startswith(("w", "x")):
                    _, iw = _parse_gpr(o0)
                    _, wn, _ = _fp_lane_spec(o1, default_arr)
                    la = _fp_src_lanes(o1, st.v, 1, wn, True, default_arr)
                    res_iv = _fp_to_int_arm64(_bv_to_fp(la[0], wn), wn, rm, iw, signed)
                    _write_gpr(st, o0, res_iv, iw)
                else:
                    rd, _, _ = vreg(o0)
                    cnt, w, is_sc = _fp_lane_spec(o0, default_arr)
                    la = _fp_src_lanes(o1, st.v, cnt, w, is_sc, default_arr)
                    st.v[rd] = _pack([_fp_to_int_arm64(_bv_to_fp(a, w), w, rm, w, signed) for a in la])
                st.pc = next_pc
                continue

            # --- FP compares & conditional select ---
            if mnem in ("fcmp", "fcmpe") and len(ops) == 2:
                _, w, _ = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[0], st.v, 1, w, True, default_arr)
                lb = _fp_src_lanes(ops[1], st.v, 1, w, True, default_arr)
                a, b = _bv_to_fp(la[0], w), _bv_to_fp(lb[0], w)
                unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
                lt = z3.And(z3.Not(unord), z3.fpLT(a, b))
                eq = z3.And(z3.Not(unord), z3.fpEQ(a, b))
                gt = z3.And(z3.Not(unord), z3.fpGT(a, b))
                st.flag_n = lt
                st.flag_z = eq
                st.flag_c = z3.Or(eq, gt, unord)
                st.flag_v = unord
                st.pc = next_pc
                continue

            if mnem in ("fccmp", "fccmpe") and len(ops) == 4:
                _, w, _ = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[0], st.v, 1, w, True, default_arr)
                lb = _fp_src_lanes(ops[1], st.v, 1, w, True, default_arr)
                nzcv_imm = _parse_imm(ops[2]) & 0xF
                cond = _eval_cond(st, ops[3])
                a, b = _bv_to_fp(la[0], w), _bv_to_fp(lb[0], w)
                unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
                lt = z3.And(z3.Not(unord), z3.fpLT(a, b))
                eq = z3.And(z3.Not(unord), z3.fpEQ(a, b))
                gt = z3.And(z3.Not(unord), z3.fpGT(a, b))
                st.flag_n = z3.If(cond, lt, z3.BoolVal(bool((nzcv_imm >> 3) & 1)))
                st.flag_z = z3.If(cond, eq, z3.BoolVal(bool((nzcv_imm >> 2) & 1)))
                st.flag_c = z3.If(cond, z3.Or(eq, gt, unord), z3.BoolVal(bool((nzcv_imm >> 1) & 1)))
                st.flag_v = z3.If(cond, unord, z3.BoolVal(bool(nzcv_imm & 1)))
                st.pc = next_pc
                continue

            if mnem == "fcsel" and len(ops) == 4:
                rd, _, _ = vreg(ops[0])
                _, w, _ = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[1], st.v, 1, w, True, default_arr)
                lb = _fp_src_lanes(ops[2], st.v, 1, w, True, default_arr)
                cond = _eval_cond(st, ops[3])
                st.v[rd] = _pack([z3.If(cond, la[0], lb[0])])
                st.pc = next_pc
                continue

            if mnem in ("fcmeq", "fcmgt", "fcmge", "fcmlt", "fcmle") and len(ops) == 3:
                rd, _, _ = vreg(ops[0])
                cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[1], st.v, cnt, w, is_sc, default_arr)
                lb = _fp_src_lanes(ops[2], st.v, cnt, w, is_sc, default_arr)
                ones, zeros = _bv(-1, w), _bv(0, w)
                out_fc = []
                for a_bv, b_bv in zip(la, lb):
                    a, b = _bv_to_fp(a_bv, w), _bv_to_fp(b_bv, w)
                    if mnem == "fcmeq":
                        cnd = z3.fpEQ(a, b)
                    elif mnem == "fcmgt":
                        cnd = z3.fpGT(a, b)
                    elif mnem == "fcmge":
                        cnd = z3.fpGEQ(a, b)
                    elif mnem == "fcmlt":
                        cnd = z3.fpLT(a, b)
                    else:
                        cnd = z3.fpLEQ(a, b)
                    out_fc.append(z3.If(cnd, ones, zeros))
                st.v[rd] = _pack(out_fc)
                st.pc = next_pc
                continue

            # --- Vector bitwise helpers (`bsl`, `and`, `orr`, `eor`, `bic`, `movi`) ---
            if mnem == "movi" and len(ops) >= 2:
                rd, arr, _ = vreg(ops[0])
                cnt, w = ARR_SPEC[arr or "16b"]
                imm = _parse_imm(ops[1])
                st.v[rd] = _pack([_bv(imm, w) for _ in range(cnt)])
                st.pc = next_pc
                continue
            if mnem == "bsl" and len(ops) == 3:
                rd, _, _ = vreg(ops[0])
                rn, _, _ = vreg(ops[1])
                rm_i, _, _ = vreg(ops[2])
                st.v[rd] = (st.v[rd] & st.v[rn]) | ((~st.v[rd]) & st.v[rm_i])
                st.pc = next_pc
                continue
            if mnem == "bit" and len(ops) == 3:
                rd, _, _ = vreg(ops[0])
                rn, _, _ = vreg(ops[1])
                rm_i, _, _ = vreg(ops[2])
                st.v[rd] = (st.v[rm_i] & st.v[rn]) | ((~st.v[rm_i]) & st.v[rd])
                st.pc = next_pc
                continue
            if mnem == "bif" and len(ops) == 3:
                rd, _, _ = vreg(ops[0])
                rn, _, _ = vreg(ops[1])
                rm_i, _, _ = vreg(ops[2])
                st.v[rd] = ((~st.v[rm_i]) & st.v[rn]) | (st.v[rm_i] & st.v[rd])
                st.pc = next_pc
                continue
            if mnem in ("and", "orr", "eor", "bic") and len(ops) == 3 and ops[0].lower().startswith(("v", "q")):
                rd, _, _ = vreg(ops[0])
                rn, _, _ = vreg(ops[1])
                rm_i, _, _ = vreg(ops[2])
                if mnem == "and":
                    st.v[rd] = st.v[rn] & st.v[rm_i]
                elif mnem == "orr":
                    st.v[rd] = st.v[rn] | st.v[rm_i]
                elif mnem == "eor":
                    st.v[rd] = st.v[rn] ^ st.v[rm_i]
                else:
                    st.v[rd] = st.v[rn] & (~st.v[rm_i])
                st.pc = next_pc
                continue

            raise NotImplementedError(f"Unsupported instruction in `{sym.name}` at +0x{off_in_sym:x}: `{clean}`")

    if not completed:
        raise ValueError(f"No terminating return path found in `{sym.name}`")

    # Combine guarded return expressions into one ITE tree
    expr = completed[-1][1]
    for guard, ret_e in reversed(completed[:-1]):
        expr = z3.If(guard, ret_e, expr)
    meta = {
        "symbol": sym.name,
        "bytes": sym.size,
        "paths": len(completed),
        "branches": total_branches,
        "has_relocs": sym.has_relocs,
        "const_loads": len(sym.const_loads),
    }
    return expr, meta


# ---------------------------------------------------------------------------
# 4. Comparison Predicates & Live Silicon Witness Confirmation
# ---------------------------------------------------------------------------

def _fp_mismatch_predicate(a_bv: Any, b_bv: Any, width: int, cmp_mode: str) -> Any:
    """Build Z3 BoolRef that is TRUE iff outputs `(a_bv, b_bv)` disagree under `cmp_mode`."""
    if cmp_mode == "exact_bits":
        return a_bv != b_bv

    a_fp = _bv_to_fp(a_bv, width)
    b_fp = _bv_to_fp(b_bv, width)
    a_nan = z3.fpIsNaN(a_fp)
    b_nan = z3.fpIsNaN(b_fp)
    nan_mismatch = a_nan != b_nan
    both_non_nan = z3.And(z3.Not(a_nan), z3.Not(b_nan))

    if cmp_mode == "ieee_strict":
        # Non-NaNs must match bit-for-bit (including +0.0 vs -0.0); both-NaN is equivalent
        return z3.Or(nan_mismatch, z3.And(both_non_nan, a_bv != b_bv))

    if cmp_mode == "ieee_val":
        # +0.0 == -0.0 allowed; NaN-vs-non-NaN is still a bug
        return z3.Or(nan_mismatch, z3.And(both_non_nan, z3.Not(z3.fpEQ(a_fp, b_fp))))

    if cmp_mode.startswith("ulp:"):
        max_ulp = int(cmp_mode.split(":", 1)[1])
        # Map IEEE-754 bits to sign-magnitude monotonic ordered integer space for exact ULP distance:
        # sign=0 -> 0x8000... | bits; sign=1 -> ~bits
        sign_mask = _bv(1 << (width - 1), width)
        a_neg = z3.Extract(width - 1, width - 1, a_bv) == z3.BitVecVal(1, 1)
        b_neg = z3.Extract(width - 1, width - 1, b_bv) == z3.BitVecVal(1, 1)
        a_ord = z3.If(a_neg, ~a_bv, a_bv | sign_mask)
        b_ord = z3.If(b_neg, ~b_bv, b_bv | sign_mask)
        diff = z3.If(z3.UGE(a_ord, b_ord), a_ord - b_ord, b_ord - a_ord)
        # Also flag Inf vs finite mismatch explicitly
        inf_mismatch = z3.fpIsInf(a_fp) != z3.fpIsInf(b_fp)
        inf_sign_mismatch = z3.And(z3.fpIsInf(a_fp), z3.fpIsInf(b_fp), a_neg != b_neg)
        return z3.Or(
            nan_mismatch,
            inf_mismatch,
            inf_sign_mismatch,
            z3.And(both_non_nan, z3.UGT(diff, _bv(max_ulp, width))),
        )

    raise ValueError(f"Unknown cmp_mode `{cmp_mode}` (use ieee_strict, ieee_val, exact_bits, or ulp:<k>)")


def _collect_live_fp_axioms(roots: list[Any], fp_axioms: dict[str, Any]) -> list[Any]:
    if not fp_axioms:
        return []
    seen_ids: set[int] = set()
    found: set[str] = set()

    def scan(nodes: list[Any]) -> set[str]:
        out: set[str] = set()
        stack = list(nodes)
        while stack:
            n = stack.pop()
            nid = n.get_id()
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            if z3.is_const(n) and n.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                nm = n.decl().name()
                if nm in fp_axioms:
                    out.add(nm)
            else:
                stack.extend(n.children())
        return out

    frontier = scan(roots)
    while frontier:
        found.update(frontier)
        nxt = scan([fp_axioms[nm] for nm in frontier])
        frontier = nxt - found
    return [fp_axioms[nm] for nm in sorted(found)]


def confirm_witness_on_m1(
    sym: SciSymbol,
    fp_inputs_bits: list[int],
    gpr_inputs: list[int],
    *,
    fp_width: int = 64,
    ret_type: str = "f64",
) -> dict[str, Any]:
    """Execute `sym` on real Apple Silicon hardware with the exact synthesized bit-patterns."""
    if sym.has_relocs:
        return {"confirmed": False, "reason": "symbol_has_relocs_use_linked_harness"}
    try:
        from verifier.diff_oracle import M1DiffOracle, is_apple_silicon_oracle_supported
    except Exception as exc:
        return {"confirmed": False, "reason": f"oracle_unavailable:{exc}"}
    if not is_apple_silicon_oracle_supported():
        return {"confirmed": False, "reason": "not_apple_silicon"}

    v_arg = [b & ((1 << fp_width) - 1) for b in fp_inputs_bits]
    x_arg = [g & 0xFFFFFFFFFFFFFFFF for g in gpr_inputs]
    with M1DiffOracle() as oracle:
        res = oracle.execute(sym.raw, x=x_arg, v=v_arg, has_ret=True)
    if not res.ok or res.crashed:
        return {"confirmed": False, "crashed": res.crashed, "signal": res.sig, "error": res.error}
    if ret_type == "f64":
        out_bits = res.v[0] & 0xFFFFFFFFFFFFFFFF
        return {"confirmed": True, "ret_type": ret_type, "output": format_fp_bits(out_bits, 64)}
    if ret_type == "f32":
        out_bits = res.v[0] & 0xFFFFFFFF
        return {"confirmed": True, "ret_type": ret_type, "output": format_fp_bits(out_bits, 32)}
    if ret_type in ("i64", "u64"):
        out_bits = res.x[0] & 0xFFFFFFFFFFFFFFFF
        return {"confirmed": True, "ret_type": ret_type, "output_u64": out_bits, "output_hex": f"0x{out_bits:016x}"}
    if ret_type in ("i32", "u32"):
        out_bits = res.x[0] & 0xFFFFFFFF
        return {"confirmed": True, "ret_type": ret_type, "output_u32": out_bits, "output_hex": f"0x{out_bits:08x}"}
    return {"confirmed": True, "ret_type": ret_type, "v0_hex": f"0x{res.v[0]:032x}"}


# ---------------------------------------------------------------------------
# 5. Unified QF_BVFP Solver Backend (Bitwuzla + Z3) & Core Audit APIs
# ---------------------------------------------------------------------------

_SMT_BV_VAL_RE = re.compile(r"\(\s*([A-Za-z0-9_]+)\s+(#b[01]+|#x[0-9a-fA-F]+)\s*\)")


def _strip_trailing_check_sat(smt2_body: str) -> str:
    lines = [ln for ln in smt2_body.splitlines() if ln.strip() != "(check-sat)"]
    return "\n".join(lines).strip() + "\n"


def _solve_smt_with_backend(
    solver: z3.Solver,
    query_vars: list[Any],
    logic: str,
    *,
    solver_backend: str = "auto",
    timeout_ms: int = DEFAULT_SCI_FP_TIMEOUT_MS,
) -> tuple[str, dict[str, int], str, str]:
    """Solve `solver` using Bitwuzla (preferred for `QF_BVFP` when installed) or Z3.

    Returns `(verdict, model_vals, backend_used, clean_smt2_cert)` where `verdict` is
    `"unsat"`, `"sat"`, or `"unknown"`.
    """
    raw_body = _strip_trailing_check_sat(solver.to_smt2())
    clean_smt2 = f"(set-logic {logic})\n{raw_body}(check-sat)\n"
    bw_bin = shutil.which("bitwuzla")
    use_bitwuzla = (
        solver_backend == "bitwuzla"
        or (solver_backend == "auto" and logic == "QF_BVFP" and bw_bin is not None)
    )

    if use_bitwuzla and bw_bin is not None:
        var_names = [v.decl().name() for v in query_vars]
        gv_clause = f"(get-value ({' '.join(var_names)}))\n" if var_names else ""
        query_smt2 = f"(set-option :produce-models true)\n(set-logic {logic})\n{raw_body}(check-sat)\n{gv_clause}"
        try:
            p = subprocess.run(
                [bw_bin],
                input=query_smt2,
                capture_output=True,
                text=True,
                timeout=max(1.0, timeout_ms / 1000.0),
            )
            out_lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
            first = out_lines[0].lower() if out_lines else "unknown"
            if first == "unsat":
                return "unsat", {}, "bitwuzla", clean_smt2
            if first == "sat":
                vals: dict[str, int] = {}
                for m in _SMT_BV_VAL_RE.finditer(p.stdout):
                    nm, lit = m.group(1), m.group(2)
                    vals[nm] = int(lit[2:], 2 if lit.startswith("#b") else 16)
                return "sat", vals, "bitwuzla", clean_smt2
        except subprocess.TimeoutExpired:
            if solver_backend == "bitwuzla":
                return "unknown", {}, "bitwuzla", clean_smt2
        # Fall through to Z3 in auto mode if Bitwuzla returned unknown/failed

    chk = solver.check()
    if chk == z3.unsat:
        return "unsat", {}, "z3", clean_smt2
    if chk == z3.sat:
        m = solver.model()
        vals = {v.decl().name(): int(m.evaluate(v, model_completion=True).as_long()) for v in query_vars}
        return "sat", vals, "z3", clean_smt2
    return "unknown", {}, "z3", clean_smt2


def diff_symbols_z3(
    ref_sym: SciSymbol,
    tgt_sym: SciSymbol,
    *,
    n_fp_args: int = 2,
    fp_width: int = 64,
    n_gpr_args: int = 0,
    ret_type: str = "f64",
    cmp_mode: str = "ieee_strict",
    finite_inputs_only: bool = False,
    solver_backend: str = "auto",
    timeout_ms: int = DEFAULT_SCI_FP_TIMEOUT_MS,
    rlimit: int = DEFAULT_SCI_FP_RLIMIT,
    confirm_m1: bool = True,
    emit_smt2_path: Path | None = None,
    replay_bitwuzla: bool = False,
    strict_cert: bool = False,
) -> dict[str, Any]:
    """Compare two compiled ARM64 scientific kernels via `QF_BVFP` (SAT = bug witness, UNSAT = equiv)."""
    t0 = time.perf_counter()
    fp_syms = [z3.BitVec(f"d{i}" if fp_width == 64 else f"s{i}", fp_width) for i in range(n_fp_args)]
    v_in = [z3.ZeroExt(128 - fp_width, f) for f in fp_syms]
    x_in = [z3.BitVec(f"x{i}", 64) for i in range(n_gpr_args)]

    fp_axioms: dict[str, Any] = {}
    fp_bv_cache: dict[tuple[int, int], Any] = {}
    try:
        ref_out, ref_meta = lift_arm64_fp_cfg(
            ref_sym, v_in, x_in, ret_type=ret_type, uninit_tag="ref", fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
        tgt_out, tgt_meta = lift_arm64_fp_cfg(
            tgt_sym, v_in, x_in, ret_type=ret_type, uninit_tag="tgt", fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
    except Exception as exc:
        return {
            "ok": False,
            "verdict": "unsupported",
            "error": str(exc),
            "ref_symbol": ref_sym.name,
            "tgt_symbol": tgt_sym.name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ref_s = z3.simplify(ref_out)
    tgt_s = z3.simplify(tgt_out)

    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    if rlimit > 0:
        solver.set("rlimit", int(rlimit))

    if finite_inputs_only:
        for f_bv in fp_syms:
            f_fp = _bv_to_fp(f_bv, fp_width)
            solver.add(z3.Not(z3.fpIsNaN(f_fp)), z3.Not(z3.fpIsInf(f_fp)))

    ret_w = 64 if ret_type in ("f64", "i64", "u64") else (128 if ret_type == "v128" else 32)
    ret_ref_var = z3.BitVec("ret_ref", ret_w)
    ret_tgt_var = z3.BitVec("ret_tgt", ret_w)
    solver.add(ret_ref_var == ref_s)
    solver.add(ret_tgt_var == tgt_s)

    if ret_type in ("f64", "f32"):
        mismatch = _fp_mismatch_predicate(ret_ref_var, ret_tgt_var, ret_w, cmp_mode)
    else:
        mismatch = ret_ref_var != ret_tgt_var

    for ax in _collect_live_fp_axioms([ref_s, tgt_s, mismatch], fp_axioms):
        solver.add(ax)
    solver.add(mismatch)

    preview_smt = solver.to_smt2()
    logic = "QF_BVFP" if ("FloatingPoint" in preview_smt or "fp." in preview_smt) else "QF_BV"
    query_vars = [*fp_syms, *x_in, ret_ref_var, ret_tgt_var]
    verdict, model_vals, backend_used, smt2_text = _solve_smt_with_backend(
        solver, query_vars, logic, solver_backend=solver_backend, timeout_ms=timeout_ms
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result: dict[str, Any] = {
        "ref_symbol": ref_sym.name,
        "tgt_symbol": tgt_sym.name,
        "abi": {"n_fp_args": n_fp_args, "fp_width": fp_width, "n_gpr_args": n_gpr_args, "ret_type": ret_type},
        "cmp_mode": cmp_mode,
        "finite_inputs_only": finite_inputs_only,
        "ref_meta": ref_meta,
        "tgt_meta": tgt_meta,
        "logic": logic,
        "solver_backend": backend_used,
        "rlimit": int(rlimit),
        "elapsed_ms": elapsed_ms,
        "smt2_sha256": hashlib.sha256(smt2_text.encode("utf-8")).hexdigest(),
    }

    if verdict == "unsat":
        result["ok"] = True
        result["verdict"] = "equiv_proved_unsat"
        if emit_smt2_path is not None or replay_bitwuzla or strict_cert:
            sec = "auto" if (replay_bitwuzla or strict_cert) else "none"
            result["certificate"] = replay_smt2_certificate(
                smt2_text,
                save_path=emit_smt2_path,
                secondary_solver=sec,
                strict_cert=strict_cert,
            )
            if strict_cert and not result["certificate"]["ok"]:
                result["ok"] = False
                result["verdict"] = "strict_cert_failed"
        return result

    if verdict == "sat":
        fp_vals = [model_vals.get(f.decl().name(), 0) for f in fp_syms]
        gpr_vals = [model_vals.get(g.decl().name(), 0) for g in x_in]
        ref_val = model_vals.get("ret_ref", 0)
        tgt_val = model_vals.get("ret_tgt", 0)

        witness: dict[str, Any] = {
            "fp_inputs": [format_fp_bits(b, fp_width) for b in fp_vals],
            "gpr_inputs": [f"0x{g:016x}" for g in gpr_vals],
        }
        if ret_type in ("f64", "f32"):
            witness["ref_output_smt"] = format_fp_bits(ref_val, ret_w)
            witness["tgt_output_smt"] = format_fp_bits(tgt_val, ret_w)
        else:
            witness["ref_output_smt"] = f"0x{ref_val:x}"
            witness["tgt_output_smt"] = f"0x{tgt_val:x}"

        if confirm_m1:
            m1_ref = confirm_witness_on_m1(ref_sym, fp_vals, gpr_vals, fp_width=fp_width, ret_type=ret_type)
            m1_tgt = confirm_witness_on_m1(tgt_sym, fp_vals, gpr_vals, fp_width=fp_width, ret_type=ret_type)
            m1_disagrees = False
            if m1_ref.get("confirmed") and m1_tgt.get("confirmed"):
                if ret_type in ("f64", "f32"):
                    rb = m1_ref["output"]["bits_u"]
                    tb = m1_tgt["output"]["bits_u"]
                    if cmp_mode == "exact_bits":
                        m1_disagrees = rb != tb
                    else:
                        r_nan, t_nan = _fp_is_nan_bits(rb, ret_w), _fp_is_nan_bits(tb, ret_w)
                        if r_nan != t_nan:
                            m1_disagrees = True
                        elif not r_nan and not t_nan:
                            if cmp_mode == "ieee_val":
                                rv = u64_to_f64(rb) if ret_w == 64 else u32_to_f32(rb)
                                tv = u64_to_f64(tb) if ret_w == 64 else u32_to_f32(tb)
                                m1_disagrees = rv != tv
                            else:
                                m1_disagrees = rb != tb
                else:
                    m1_disagrees = m1_ref != m1_tgt
            witness["m1_silicon"] = {"ref": m1_ref, "tgt": m1_tgt, "disagreement_confirmed": m1_disagrees}

        if emit_smt2_path is not None:
            emit_smt2_path.parent.mkdir(parents=True, exist_ok=True)
            emit_smt2_path.write_text(smt2_text)
            result["smt2_path"] = str(emit_smt2_path)

        result["ok"] = False
        result["verdict"] = "divergence_witness_sat"
        result["witness"] = witness
        return result

    if emit_smt2_path is not None:
        emit_smt2_path.parent.mkdir(parents=True, exist_ok=True)
        emit_smt2_path.write_text(smt2_text)
        result["smt2_path"] = str(emit_smt2_path)
    result["ok"] = False
    result["verdict"] = "smt_unknown_or_timeout"
    return result


VALID_SCI_SPECS = (
    "nan_propagates",
    "symmetric_2",
    "nonnegative",
    "unit_interval",
    "finite_on_bounded",
    "monotone_inc",
    "no_nan_to_zero_int",
)


def check_scientific_spec_z3(
    sym: SciSymbol,
    spec_name: str,
    *,
    n_fp_args: int = 1,
    fp_width: int = 64,
    n_gpr_args: int = 0,
    ret_type: str = "f64",
    bound: float = 1e150,
    solver_backend: str = "auto",
    timeout_ms: int = DEFAULT_SCI_FP_TIMEOUT_MS,
    rlimit: int = DEFAULT_SCI_FP_RLIMIT,
    confirm_m1: bool = True,
    emit_smt2_path: Path | None = None,
    replay_bitwuzla: bool = False,
    strict_cert: bool = False,
) -> dict[str, Any]:
    """Formally check a compiled ARM64 scientific kernel against a mathematical invariant (`SAT` = bug)."""
    if spec_name not in VALID_SCI_SPECS:
        raise ValueError(f"Unknown spec `{spec_name}`. Valid: {', '.join(VALID_SCI_SPECS)}")
    t0 = time.perf_counter()
    fp_sort = _fp_sort(fp_width)
    ret_w = 64 if ret_type in ("f64", "i64", "u64") else 32
    ret_sort = _fp_sort(ret_w) if ret_type in ("f64", "f32") else None

    fp_syms = [z3.BitVec(f"d{i}" if fp_width == 64 else f"s{i}", fp_width) for i in range(n_fp_args)]
    v_in = [z3.ZeroExt(128 - fp_width, f) for f in fp_syms]
    x_in = [z3.BitVec(f"x{i}", 64) for i in range(n_gpr_args)]

    fp_axioms: dict[str, Any] = {}
    fp_bv_cache: dict[tuple[int, int], Any] = {}
    try:
        out_expr, meta = lift_arm64_fp_cfg(
            sym, v_in, x_in, ret_type=ret_type, uninit_tag="s1", fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
    except Exception as exc:
        return {"ok": False, "verdict": "unsupported", "spec": spec_name, "error": str(exc)}

    out_s = z3.simplify(out_expr)
    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    if rlimit > 0:
        solver.set("rlimit", int(rlimit))

    ret_var = z3.BitVec("ret_out", ret_w)
    solver.add(ret_var == out_s)
    extra_roots: list[Any] = [out_s]
    fp_inputs_as_fp = [_bv_to_fp(f, fp_width) for f in fp_syms]
    extra_query_vars: list[Any] = []

    if spec_name == "nan_propagates":
        if ret_sort is None:
            raise ValueError("`nan_propagates` requires FP return type (f64 or f32)")
        any_nan = z3.Or(*[z3.fpIsNaN(f) for f in fp_inputs_as_fp])
        out_fp = _bv_to_fp(ret_var, ret_w)
        violation = z3.And(any_nan, z3.Not(z3.fpIsNaN(out_fp)))
    elif spec_name == "symmetric_2":
        if n_fp_args < 2:
            raise ValueError("`symmetric_2` requires n_fp_args >= 2")
        v_swapped = [v_in[1], v_in[0], *v_in[2:]]
        out_swap, _ = lift_arm64_fp_cfg(
            sym, v_swapped, x_in, ret_type=ret_type, uninit_tag="s2", fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
        out_swap_s = z3.simplify(out_swap)
        extra_roots.append(out_swap_s)
        ret_swap_var = z3.BitVec("ret_swap", ret_w)
        solver.add(ret_swap_var == out_swap_s)
        extra_query_vars.append(ret_swap_var)
        if ret_sort is not None:
            violation = _fp_mismatch_predicate(ret_var, ret_swap_var, ret_w, "ieee_val")
        else:
            violation = ret_var != ret_swap_var
    elif spec_name == "nonnegative":
        if ret_sort is None:
            raise ValueError("`nonnegative` requires FP return type")
        out_fp = _bv_to_fp(ret_var, ret_w)
        all_non_nan = z3.And(*[z3.Not(z3.fpIsNaN(f)) for f in fp_inputs_as_fp])
        violation = z3.And(all_non_nan, z3.Not(z3.fpIsNaN(out_fp)), z3.fpLT(out_fp, z3.fpPlusZero(ret_sort)))
    elif spec_name == "unit_interval":
        if ret_sort is None:
            raise ValueError("`unit_interval` requires FP return type")
        out_fp = _bv_to_fp(ret_var, ret_w)
        all_non_nan = z3.And(*[z3.Not(z3.fpIsNaN(f)) for f in fp_inputs_as_fp])
        zero_fp = z3.fpPlusZero(ret_sort)
        one_fp = z3.FPVal(1.0, ret_sort)
        violation = z3.And(
            all_non_nan,
            z3.Not(z3.fpIsNaN(out_fp)),
            z3.Or(z3.fpLT(out_fp, zero_fp), z3.fpGT(out_fp, one_fp)),
        )
    elif spec_name == "finite_on_bounded":
        if ret_sort is None:
            raise ValueError("`finite_on_bounded` requires FP return type")
        out_fp = _bv_to_fp(ret_var, ret_w)
        hi_b = z3.FPVal(float(bound), fp_sort)
        lo_b = z3.FPVal(-float(bound), fp_sort)
        in_bounds = z3.And(*[
            z3.And(z3.Not(z3.fpIsNaN(f)), z3.Not(z3.fpIsInf(f)), z3.fpGEQ(f, lo_b), z3.fpLEQ(f, hi_b))
            for f in fp_inputs_as_fp
        ])
        violation = z3.And(in_bounds, z3.Or(z3.fpIsNaN(out_fp), z3.fpIsInf(out_fp)))
    elif spec_name == "monotone_inc":
        if ret_sort is None:
            raise ValueError("`monotone_inc` requires FP return type")
        f2 = z3.BitVec("d0_b" if fp_width == 64 else "s0_b", fp_width)
        v_in2 = [z3.ZeroExt(128 - fp_width, f2), *v_in[1:]]
        out2, _ = lift_arm64_fp_cfg(
            sym, v_in2, x_in, ret_type=ret_type, uninit_tag="s2", fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
        out2_s = z3.simplify(out2)
        extra_roots.append(out2_s)
        ret2_var = z3.BitVec("ret_out_b", ret_w)
        solver.add(ret2_var == out2_s)
        extra_query_vars.extend([f2, ret2_var])
        x1_fp, x2_fp = fp_inputs_as_fp[0], _bv_to_fp(f2, fp_width)
        y1_fp, y2_fp = _bv_to_fp(ret_var, ret_w), _bv_to_fp(ret2_var, ret_w)
        valid_pair = z3.And(
            z3.Not(z3.fpIsNaN(x1_fp)),
            z3.Not(z3.fpIsNaN(x2_fp)),
            z3.fpLEQ(x1_fp, x2_fp),
            z3.Not(z3.fpIsNaN(y1_fp)),
            z3.Not(z3.fpIsNaN(y2_fp)),
        )
        violation = z3.And(valid_pair, z3.fpGT(y1_fp, y2_fp))
    else:  # no_nan_to_zero_int
        if ret_sort is not None:
            raise ValueError("`no_nan_to_zero_int` requires integer return type (i32/u32/i64/u64)")
        any_nan = z3.Or(*[z3.fpIsNaN(f) for f in fp_inputs_as_fp])
        violation = z3.And(any_nan, ret_var == _bv(0, ret_w))

    extra_roots.append(violation)
    for ax in _collect_live_fp_axioms(extra_roots, fp_axioms):
        solver.add(ax)
    solver.add(violation)

    preview_smt = solver.to_smt2()
    logic = "QF_BVFP" if ("FloatingPoint" in preview_smt or "fp." in preview_smt) else "QF_BV"
    query_vars = [*fp_syms, *x_in, ret_var, *extra_query_vars]
    verdict, model_vals, backend_used, smt2_text = _solve_smt_with_backend(
        solver, query_vars, logic, solver_backend=solver_backend, timeout_ms=timeout_ms
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result: dict[str, Any] = {
        "symbol": sym.name,
        "spec": spec_name,
        "abi": {"n_fp_args": n_fp_args, "fp_width": fp_width, "n_gpr_args": n_gpr_args, "ret_type": ret_type},
        "meta": meta,
        "logic": logic,
        "solver_backend": backend_used,
        "rlimit": int(rlimit),
        "elapsed_ms": elapsed_ms,
        "smt2_sha256": hashlib.sha256(smt2_text.encode("utf-8")).hexdigest(),
    }

    if verdict == "unsat":
        result["ok"] = True
        result["verdict"] = "spec_proved_unsat"
        if emit_smt2_path is not None or replay_bitwuzla or strict_cert:
            sec = "auto" if (replay_bitwuzla or strict_cert) else "none"
            result["certificate"] = replay_smt2_certificate(
                smt2_text,
                save_path=emit_smt2_path,
                secondary_solver=sec,
                strict_cert=strict_cert,
            )
            if strict_cert and not result["certificate"]["ok"]:
                result["ok"] = False
                result["verdict"] = "strict_cert_failed"
        return result

    if verdict == "sat":
        fp_vals = [model_vals.get(f.decl().name(), 0) for f in fp_syms]
        gpr_vals = [model_vals.get(g.decl().name(), 0) for g in x_in]
        out_val = model_vals.get("ret_out", 0)
        witness: dict[str, Any] = {
            "fp_inputs": [format_fp_bits(b, fp_width) for b in fp_vals],
            "gpr_inputs": [f"0x{g:016x}" for g in gpr_vals],
            "output_smt": format_fp_bits(out_val, ret_w) if ret_sort is not None else f"0x{out_val:x}",
        }
        if confirm_m1:
            witness["m1_silicon"] = confirm_witness_on_m1(
                sym, fp_vals, gpr_vals, fp_width=fp_width, ret_type=ret_type
            )
        if emit_smt2_path is not None:
            emit_smt2_path.parent.mkdir(parents=True, exist_ok=True)
            emit_smt2_path.write_text(smt2_text)
            result["smt2_path"] = str(emit_smt2_path)
        result["ok"] = False
        result["verdict"] = "spec_violated_sat"
        result["witness"] = witness
        return result

    if emit_smt2_path is not None:
        emit_smt2_path.parent.mkdir(parents=True, exist_ok=True)
        emit_smt2_path.write_text(smt2_text)
        result["smt2_path"] = str(emit_smt2_path)
    result["ok"] = False
    result["verdict"] = "smt_unknown_or_timeout"
    return result


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint (`./anc sci-audit`)
# ---------------------------------------------------------------------------

def _pick_symbol(syms: list[SciSymbol], name: str | None) -> SciSymbol:
    if not syms:
        raise ValueError("No ARM64 symbols found in Mach-O object")
    if name is None:
        return syms[0]
    for s in syms:
        if s.name == name or s.name == f"_{name}":
            return s
    avail = ", ".join(s.name for s in syms)
    raise ValueError(f"Symbol `{name}` not found. Available: {avail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="anc sci-audit",
        description="TCB-Isolated ARM64 Scalar/Vector IEEE-754 Scientific Correctness Verifier (`verifier/sci_fp_z3.py`)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--n-fp-args", type=int, default=2, help="Number of FP args (d0.. / s0..)")
        p.add_argument("--fp-width", type=int, choices=(32, 64), default=64, help="FP input lane width (32 or 64)")
        p.add_argument("--n-gpr-args", type=int, default=0, help="Number of GPR args (x0..)")
        p.add_argument("--ret-type", choices=("f64", "f32", "i64", "u64", "i32", "u32", "v128"), default="f64")
        p.add_argument("--solver", choices=("auto", "bitwuzla", "z3"), default="auto", help="SMT backend (auto uses Bitwuzla for QF_BVFP when available)")
        p.add_argument("--timeout-ms", type=int, default=DEFAULT_SCI_FP_TIMEOUT_MS)
        p.add_argument("--rlimit", type=int, default=DEFAULT_SCI_FP_RLIMIT)
        p.add_argument("--no-m1", action="store_true", help="Skip live Apple Silicon M1 witness confirmation")
        p.add_argument("--emit-smt2", type=Path, default=None, help="Write portable SMT-LIB2 v2.6 certificate")
        p.add_argument("--replay-bitwuzla", action="store_true", help="Replay UNSAT certificate in Bitwuzla")
        p.add_argument("--strict-cert", action="store_true", help="Fail closed unless independent solver confirms UNSAT")
        p.add_argument("--json", action="store_true", help="Emit strict machine-readable JSON")

    p_dc = sub.add_parser("diff-c", help="Compare C source(s) across optimization flags or two implementations")
    p_dc.add_argument("--c-file", type=Path, default=None, help="Single C file compiled under --ref-flags vs --tgt-flags")
    p_dc.add_argument("--c-code", type=str, default=None, help="Inline C code compiled under --ref-flags vs --tgt-flags")
    p_dc.add_argument("--ref-c", type=str, default=None, help="Inline reference C code")
    p_dc.add_argument("--tgt-c", type=str, default=None, help="Inline target C code")
    p_dc.add_argument("--ref-flags", type=str, default="-O1 -fno-fast-math -ffp-contract=off")
    p_dc.add_argument("--tgt-flags", type=str, default="-O3 -ffast-math")
    p_dc.add_argument("--symbol", type=str, default=None)
    p_dc.add_argument("--cmp-mode", type=str, default="ieee_strict", help="ieee_strict, ieee_val, exact_bits, or ulp:<k>")
    p_dc.add_argument("--finite-only", action="store_true", help="Restrict inputs to finite IEEE-754 numbers")
    _add_common(p_dc)

    p_do = sub.add_parser("diff-obj", help="Compare a symbol across two compiled ARM64 Mach-O `.o` files")
    p_do.add_argument("ref_obj", type=Path)
    p_do.add_argument("tgt_obj", type=Path)
    p_do.add_argument("--symbol", type=str, default=None)
    p_do.add_argument("--cmp-mode", type=str, default="ieee_strict")
    p_do.add_argument("--finite-only", action="store_true")
    _add_common(p_do)

    p_sp = sub.add_parser("check-spec", help="Verify a compiled C/Mach-O kernel against a mathematical invariant")
    p_sp.add_argument("--c-file", type=Path, default=None)
    p_sp.add_argument("--c-code", type=str, default=None)
    p_sp.add_argument("--obj", type=Path, default=None)
    p_sp.add_argument("--flags", type=str, default="-O2")
    p_sp.add_argument("--symbol", type=str, default=None)
    p_sp.add_argument("--spec", choices=VALID_SCI_SPECS, required=True)
    p_sp.add_argument("--bound", type=float, default=1e150, help="Input magnitude bound for finite_on_bounded")
    _add_common(p_sp)

    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="anc_sci_fp_") as td:
        tdp = Path(td)
        if args.cmd == "diff-c":
            ref_src = args.ref_c or args.c_code or (args.c_file.read_text() if args.c_file else None)
            tgt_src = args.tgt_c or args.c_code or (args.c_file.read_text() if args.c_file else None)
            if not ref_src or not tgt_src:
                raise SystemExit("Provide --c-code / --c-file or both --ref-c and --tgt-c")
            ref_o = compile_c_to_macho(ref_src, args.ref_flags.split(), tdp / "ref.o")
            tgt_o = compile_c_to_macho(tgt_src, args.tgt_flags.split(), tdp / "tgt.o")
            ref_sym = _pick_symbol(parse_macho_sci_obj(ref_o), args.symbol)
            tgt_sym = _pick_symbol(parse_macho_sci_obj(tgt_o), args.symbol)
            payload = diff_symbols_z3(
                ref_sym,
                tgt_sym,
                n_fp_args=args.n_fp_args,
                fp_width=args.fp_width,
                n_gpr_args=args.n_gpr_args,
                ret_type=args.ret_type,
                cmp_mode=args.cmp_mode,
                finite_inputs_only=args.finite_only,
                solver_backend=args.solver,
                timeout_ms=args.timeout_ms,
                rlimit=args.rlimit,
                confirm_m1=not args.no_m1,
                emit_smt2_path=args.emit_smt2,
                replay_bitwuzla=args.replay_bitwuzla,
                strict_cert=args.strict_cert,
            )
        elif args.cmd == "diff-obj":
            ref_sym = _pick_symbol(parse_macho_sci_obj(args.ref_obj), args.symbol)
            tgt_sym = _pick_symbol(parse_macho_sci_obj(args.tgt_obj), args.symbol)
            payload = diff_symbols_z3(
                ref_sym,
                tgt_sym,
                n_fp_args=args.n_fp_args,
                fp_width=args.fp_width,
                n_gpr_args=args.n_gpr_args,
                ret_type=args.ret_type,
                cmp_mode=args.cmp_mode,
                finite_inputs_only=args.finite_only,
                solver_backend=args.solver,
                timeout_ms=args.timeout_ms,
                rlimit=args.rlimit,
                confirm_m1=not args.no_m1,
                emit_smt2_path=args.emit_smt2,
                replay_bitwuzla=args.replay_bitwuzla,
                strict_cert=args.strict_cert,
            )
        else:  # check-spec
            if args.obj is not None:
                sym = _pick_symbol(parse_macho_sci_obj(args.obj), args.symbol)
            else:
                src = args.c_code or (args.c_file.read_text() if args.c_file else None)
                if not src:
                    raise SystemExit("Provide --obj, --c-code, or --c-file")
                obj_p = compile_c_to_macho(src, args.flags.split(), tdp / "target.o")
                sym = _pick_symbol(parse_macho_sci_obj(obj_p), args.symbol)
            payload = check_scientific_spec_z3(
                sym,
                args.spec,
                n_fp_args=args.n_fp_args,
                fp_width=args.fp_width,
                n_gpr_args=args.n_gpr_args,
                ret_type=args.ret_type,
                bound=args.bound,
                solver_backend=args.solver,
                timeout_ms=args.timeout_ms,
                rlimit=args.rlimit,
                confirm_m1=not args.no_m1,
                emit_smt2_path=args.emit_smt2,
                replay_bitwuzla=args.replay_bitwuzla,
                strict_cert=args.strict_cert,
            )

    payload["assumptions_and_departures"] = get_assumptions_and_departures()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== FINITELOOP SCI-AUDIT ({args.cmd}) ===")
        print(f"VERDICT: {payload.get('verdict')} ({payload.get('elapsed_ms')} ms, logic={payload.get('logic')})")
        if "witness" in payload:
            print("SYNTHESIZED COUNTEREXAMPLE WITNESS:")
            print(json.dumps(payload["witness"], indent=2))
        if "certificate" in payload:
            print("CERTIFICATE REPLAY:", json.dumps(payload["certificate"], indent=2))

    if payload.get("ok"):
        return 0
    if payload.get("verdict") in ("divergence_witness_sat", "spec_violated_sat"):
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
