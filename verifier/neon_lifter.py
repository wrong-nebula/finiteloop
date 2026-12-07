"""Deterministic ARM64 128-bit NEON AdvSIMD -> Z3 SMT (`2^512`) Formal Equivalence Prover (`verifier/neon_lifter.py`).

Formally proves bit-exact 128-bit equivalence across ALL `2^512` `(v0, v1, v2, v3)` inputs for
straight-line pure-register Apple Silicon NEON leaf functions — or synthesizes an exact 128-bit
counterexample (`{v0, v1, v2, v3, expected_lo_hi, actual_lo_hi}`).

Supports full lane-wise AdvSIMD integer/bitwise/shift/compare/saturating/min-max/permute/unary ops:
  - Bitwise: `and`, `orr`, `eor`, `bic`, `orn`, `mvn`/`not`, `bsl`, `bit`, `bif`, `mov`, `movi`, `mvni`
  - Arithmetic: `add`, `sub`, `mul`, `mla`, `mls`, `neg`, `abs`, `smin`, `umin`, `smax`, `umax`,
                `sabd`, `uabd`, `sqadd`, `uqadd`, `sqsub`, `uqsub`, `shadd`, `uhadd`, `srhadd`, `urhadd`,
                `addp`, `sminp`, `uminp`, `smaxp`, `umaxp`
  - Shifts: `shl`, `ushr`, `sshr`, `sli`, `sri`, `ushl`, `sshl`
  - Compares: `cmeq`, `cmgt`, `cmge`, `cmhi`, `cmhs`, `cmtst`, `cmlt`, `cmle`
  - Permutes/Bit-ops: `rev16`, `rev32`, `rev64`, `ext`, `zip1`, `zip2`, `uzp1`, `uzp2`, `trn1`, `trn2`,
                      `dup`, `rbit`, `cnt`, `clz`, `cls`, `tbl` (1-reg)
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.neon_client import is_pure_neon_leaf_arm64  # noqa: E402
from verifier.toolchain import find_clang, find_objdump, toolchain_env  # noqa: E402

_OBJDUMP_INSN_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s*\t(.*)$")


def disassemble_arm64(raw: bytes) -> list[str]:
    """Self-contained TCB ARM64 disassembler using system `clang` + `objdump` (zero `mlx_compiler` imports)."""
    with tempfile.TemporaryDirectory() as td:
        s_path = Path(td) / "fn.s"
        o_path = Path(td) / "fn.o"
        words = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]
        asm_body = ".text\n.p2align 2\n_fn:\n" + "".join(f"  .long 0x{w:08x}\n" for w in words)
        s_path.write_text(asm_body)
        env = toolchain_env()
        subprocess.run(
            [find_clang(), "-arch", "arm64", "-c", str(s_path), "-o", str(o_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        out = subprocess.check_output([find_objdump(), "-d", "--no-show-raw-insn", str(o_path)], text=True, env=env)
        return [m.group(1).strip() for ln in out.splitlines() if (m := _OBJDUMP_INSN_RE.match(ln))]

try:
    import z3  # type: ignore
    Z3_AVAILABLE = True
except Exception:
    z3 = None
    Z3_AVAILABLE = False


ARR_SPEC: dict[str, tuple[int, int]] = {
    "16b": (16, 8),
    "8b": (8, 8),
    "8h": (8, 16),
    "4h": (4, 16),
    "4s": (4, 32),
    "2s": (2, 32),
    "2d": (2, 64),
    "1d": (1, 64),
}


def _parse_vreg(tok: str) -> tuple[int, str | None, int | None]:
    """Parse `v0.16b`, `v1.4s[2]`, `q0`, `d0`, `b0`, etc. -> `(reg_idx, arr, lane)`."""
    t = tok.strip().lower()
    m = re.match(r"^v(\d+)(?:\.(\d+[bhsd]))?(?:\[(\d+)\])?$", t)
    if m:
        return int(m.group(1)), m.group(2), (int(m.group(3)) if m.group(3) is not None else None)
    m2 = re.match(r"^([qdhbs])(\d+)$", t)
    if m2:
        kind, idx = m2.group(1), int(m2.group(2))
        arr = {"q": "16b", "d": "8b", "s": "4s", "h": "4h", "b": "8b"}[kind]
        return idx, arr, (0 if kind in ("s", "h", "b") else None)
    raise ValueError(f"Unsupported NEON operand: {tok}")


def _parse_imm(tok: str) -> int:
    t = tok.strip().lower().lstrip("#")
    return int(t, 0)


def _lanes(v: Any, count: int, width: int) -> list[Any]:
    return [z3.Extract((i + 1) * width - 1, i * width, v) for i in range(count)]


def _pack(lanes: list[Any], total_bits: int = 128) -> Any:
    if len(lanes) == 1:
        res = lanes[0]
    else:
        res = z3.Concat(*reversed(lanes))
    cur = res.size()
    if cur < total_bits:
        return z3.ZeroExt(total_bits - cur, res)
    return res


def _bv(val: int, width: int) -> Any:
    return z3.BitVecVal(val & ((1 << width) - 1), width)


def _sat_add_signed(a: Any, b: Any, w: int) -> Any:
    ae = z3.SignExt(1, a)
    be = z3.SignExt(1, b)
    s = ae + be
    smax = z3.BitVecVal((1 << (w - 1)) - 1, w + 1)
    smin = z3.BitVecVal((1 << w) - (1 << (w - 1)), w + 1)  # -(2^(w-1)) in w+1 bits
    # Signed representation of -2^(w-1) in w+1 bits:
    smin = z3.BitVecVal(-(1 << (w - 1)) & ((1 << (w + 1)) - 1), w + 1)
    clamped = z3.If(s > smax, smax, z3.If(s < smin, smin, s))
    return z3.Extract(w - 1, 0, clamped)


def _sat_sub_signed(a: Any, b: Any, w: int) -> Any:
    ae = z3.SignExt(1, a)
    be = z3.SignExt(1, b)
    s = ae - be
    smax = z3.BitVecVal((1 << (w - 1)) - 1, w + 1)
    smin = z3.BitVecVal(-(1 << (w - 1)) & ((1 << (w + 1)) - 1), w + 1)
    clamped = z3.If(s > smax, smax, z3.If(s < smin, smin, s))
    return z3.Extract(w - 1, 0, clamped)


def _sat_add_unsigned(a: Any, b: Any, w: int) -> Any:
    s = z3.ZeroExt(1, a) + z3.ZeroExt(1, b)
    umax = z3.BitVecVal((1 << w) - 1, w + 1)
    return z3.Extract(w - 1, 0, z3.If(z3.UGT(s, umax), umax, s))


def _sat_sub_unsigned(a: Any, b: Any, w: int) -> Any:
    return z3.If(z3.ULT(a, b), _bv(0, w), a - b)


def _popcount_byte(b: Any) -> Any:
    total = _bv(0, 8)
    for bit in range(8):
        total = total + z3.ZeroExt(7, z3.Extract(bit, bit, b))
    return total


def _rbit_byte(b: Any) -> Any:
    return z3.Concat(*[z3.Extract(bit, bit, b) for bit in range(8)])


def _clz_lane(x: Any, w: int) -> Any:
    res = _bv(w, w)
    for i in range(w):
        # Iterate LSB -> MSB so highest set bit wins
        bit = z3.Extract(i, i, x)
        res = z3.If(bit == z3.BitVecVal(1, 1), _bv(w - 1 - i, w), res)
    return res


def _cls_lane(x: Any, w: int) -> Any:
    sign = z3.Extract(w - 1, w - 1, x)
    res = _bv(w - 1, w)
    for i in range(w - 1):
        bit = z3.Extract(i, i, x)
        res = z3.If(bit != sign, _bv(w - 2 - i, w), res)
    return res


def _parse_float_imm_bits(tok: str, bits: int) -> int:
    val = float(tok.strip().lstrip("#"))
    if bits == 32:
        return struct.unpack("<I", struct.pack("<f", val))[0]
    return struct.unpack("<Q", struct.pack("<d", val))[0]


def _fp_sort(w: int) -> Any:
    return z3.Float32() if w == 32 else z3.Float64()


def _bv_to_fp(bv: Any, w: int) -> Any:
    return z3.fpBVToFP(bv, _fp_sort(w))


def _fp_to_bv(fp: Any, w: int) -> Any:
    qnan = 0x7FC00000 if w == 32 else 0x7FF8000000000000
    return z3.If(z3.fpIsNaN(fp), _bv(qnan, w), z3.fpToIEEEBV(fp))


def _fp_lane_spec(op0: str, default_arr: str | None) -> tuple[int, int, bool]:
    """Return `(count, lane_bits, is_scalar)` for a scalar `sN`/`dN` or vector `vN.2s/.4s/.2d` operand."""
    t = op0.strip().lower()
    if re.match(r"^s\d+$", t):
        return 1, 32, True
    if re.match(r"^d\d+$", t):
        return 1, 64, True
    _, arr, _ = _parse_vreg(t)
    arr = arr or default_arr
    if arr == "2s":
        return 2, 32, False
    if arr == "4s":
        return 4, 32, False
    if arr == "2d":
        return 2, 64, False
    if arr == "1d":
        return 1, 64, True
    raise NotImplementedError(f"Unsupported FP arrangement `{arr}` on `{op0}`")


def _fp_src_lanes(op: str, v_regs: list[Any], cnt: int, w: int, is_scalar: bool, default_arr: str | None) -> list[Any]:
    """Extract `cnt` bitvector lanes of width `w` from a scalar/vector/indexed FP operand."""
    t = op.strip().lower()
    if t.startswith("#"):
        imm_bits = _parse_float_imm_bits(t, w)
        return [_bv(imm_bits, w) for _ in range(cnt)]
    rn, arr, lane = _parse_vreg(t)
    if lane is not None and not re.match(r"^[sd]\d+$", t):
        # Indexed element broadcast, e.g. `v2.s[1]` or `v2[1]` with default_arr
        val = z3.Extract((lane + 1) * w - 1, lane * w, v_regs[rn])
        return [val for _ in range(cnt)]
    return _lanes(v_regs[rn], cnt, w)


def _fp_to_int_arm64(a_fp: Any, fp_w: int, rm: Any, int_w: int, signed: bool) -> Any:
    """Exact ARMv8-A `FCVT{Z,N,M,P,A}{S,U}` semantics (saturating + NaN -> 0, portable SMT-LIB2 v2.6)."""
    fp_sort = _fp_sort(fp_w)
    r = z3.fpRoundToIntegral(rm, a_fp)
    if signed:
        lo_bound = z3.FPVal(-float(1 << (int_w - 1)), fp_sort)
        hi_bound = z3.FPVal(float(1 << (int_w - 1)), fp_sort)
        int_min = _bv(1 << (int_w - 1), int_w)
        int_max = _bv((1 << (int_w - 1)) - 1, int_w)
        in_range = z3.fpToSBV(rm, a_fp, z3.BitVecSort(int_w))
        return z3.If(
            z3.fpIsNaN(a_fp),
            _bv(0, int_w),
            z3.If(
                z3.fpLT(r, lo_bound),
                int_min,
                z3.If(z3.fpGEQ(r, hi_bound), int_max, in_range),
            ),
        )
    zero_fp = z3.fpPlusZero(fp_sort)
    hi_bound = z3.FPVal(float(1 << int_w), fp_sort)
    uint_max = _bv((1 << int_w) - 1, int_w)
    in_range = z3.fpToUBV(rm, a_fp, z3.BitVecSort(int_w))
    return z3.If(
        z3.fpIsNaN(a_fp),
        _bv(0, int_w),
        z3.If(
            z3.fpLT(r, zero_fp),
            _bv(0, int_w),
            z3.If(z3.fpGEQ(r, hi_bound), uint_max, in_range),
        ),
    )


def _eval_neon_symbolic(
    raw: bytes,
    v_in: list[Any],
    uninit_tag: str = "u",
    ret_regs: tuple[int, ...] = (0,),
    fp_axioms: dict[str, Any] | None = None,
    fp_bv_cache: dict[tuple[int, int], Any] | None = None,
    dis_override: list[str] | None = None,
    x_in: list[Any] | None = None,
    return_gpr: int | None = None,
) -> Any:
    """Symbolically execute a straight-line NEON/scalar-FP leaf function in Z3, returning `v[0]`, a tuple of `v[r]`, or `x[return_gpr]`."""
    dis = dis_override if dis_override is not None else disassemble_arm64(raw)
    if not dis:
        raise ValueError("Failed to disassemble NEON bytes")

    def _fp_to_bv(fp: Any, w: int) -> Any:
        qnan = 0x7FC00000 if w == 32 else 0x7FF8000000000000
        if fp_axioms is None:
            return z3.If(z3.fpIsNaN(fp), _bv(qnan, w), z3.fpToIEEEBV(fp))
        # Pure standard SMT-LIB2 v2.6 QF_BVFP encoding (accepted by Z3, Bitwuzla, & cvc5):
        # For non-NaN IEEE-754 values, `((_ to_fp eb sb) r) = fp` (structural sort equality)
        # uniquely determines every bit of `r`, including +0.0 vs -0.0; NaNs canonicalize to ARM64 QNaN.
        # Simplify pure Extract(Concat(...)) wrappers first so semantically identical FP terms
        # in baseline & candidate share the same witness variable by congruence.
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

    n_in = len(v_in)
    v = [v_in[i] if i < n_in else z3.BitVec(f"{uninit_tag}_v{i}", 128) for i in range(32)]
    x = [_bv(0, 64) for _ in range(32)]
    x_written: set[int] = set()
    if x_in is not None:
        for i, xv in enumerate(x_in):
            x[i] = xv
            x_written.add(i)
    flag_n: Any = z3.Bool(f"{uninit_tag}_N")
    flag_z: Any = z3.Bool(f"{uninit_tag}_Z")
    flag_c: Any = z3.Bool(f"{uninit_tag}_C")
    flag_v: Any = z3.Bool(f"{uninit_tag}_V")

    def eval_cond(cc: str) -> Any:
        c = cc.strip().lower()
        if c == "eq":
            return flag_z
        if c == "ne":
            return z3.Not(flag_z)
        if c in ("cs", "hs"):
            return flag_c
        if c in ("cc", "lo"):
            return z3.Not(flag_c)
        if c == "mi":
            return flag_n
        if c == "pl":
            return z3.Not(flag_n)
        if c == "vs":
            return flag_v
        if c == "vc":
            return z3.Not(flag_v)
        if c == "hi":
            return z3.And(flag_c, z3.Not(flag_z))
        if c == "ls":
            return z3.Or(z3.Not(flag_c), flag_z)
        if c == "ge":
            return flag_n == flag_v
        if c == "lt":
            return flag_n != flag_v
        if c == "gt":
            return z3.And(z3.Not(flag_z), flag_n == flag_v)
        if c == "le":
            return z3.Or(flag_z, flag_n != flag_v)
        if c in ("al", "nv"):
            return z3.BoolVal(True)
        raise NotImplementedError(f"Unsupported condition code `{cc}`")

    def read_gpr(tok: str, width: int) -> Any:
        t = tok.strip().lower()
        if t in ("wzr", "xzr"):
            return _bv(0, width)
        rn = int(t[1:])
        if rn not in x_written:
            raise NotImplementedError(f"Mixed GPR+NEON input ABI: reads unwritten `{tok}`")
        return z3.Extract(width - 1, 0, x[rn]) if width < 64 else x[rn]

    for line in dis:
        clean = line.split(";")[0].strip()
        if not clean:
            continue
        parts = clean.split(None, 1)
        raw_mnem = parts[0].lower()
        default_arr: str | None = None
        if "." in raw_mnem:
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

        def vreg(tok: str) -> tuple[int, str | None, int | None]:
            r, a, ln = _parse_vreg(tok)
            return r, (a or default_arr), ln

        if mnem in ("ret", "nop", "bti"):
            if mnem == "ret":
                if return_gpr is not None:
                    return x[return_gpr]
                return v[ret_regs[0]] if len(ret_regs) == 1 else tuple(v[r] for r in ret_regs)
            continue

        # Scalar immediate helper (`mov w8, #imm` / `mov x8, #imm` / `movz` / `movk` / `orr w8, wzr, #imm`)
        if mnem in ("mov", "movz") and ops and (ops[0].startswith("w") or ops[0].startswith("x")):
            rd = int(ops[0][1:])
            if ops[1].startswith("#"):
                imm = _parse_imm(ops[1])
                shift = 0
                if len(ops) >= 3 and "lsl" in ops[2].lower():
                    shift = _parse_imm(ops[2].lower().replace("lsl", "").strip())
                x[rd] = _bv((imm << shift), 64)
                x_written.add(rd)
                continue
            elif ops[1] in ("wzr", "xzr"):
                x[rd] = _bv(0, 64)
                x_written.add(rd)
                continue
        if mnem == "movk" and ops and (ops[0].startswith("w") or ops[0].startswith("x")):
            rd = int(ops[0][1:])
            imm = _parse_imm(ops[1]) & 0xFFFF
            shift = 0
            if len(ops) >= 3 and "lsl" in ops[2].lower():
                shift = _parse_imm(ops[2].lower().replace("lsl", "").strip())
            mask = ~(0xFFFF << shift) & 0xFFFFFFFFFFFFFFFF
            x[rd] = (x[rd] & _bv(mask, 64)) | _bv(imm << shift, 64)
            x_written.add(rd)
            continue

        # Vector move / bitwise
        if mnem == "mov" and ops and (ops[0].startswith("v") or ops[0].startswith("q")):
            rd, arr_d, lane_d = vreg(ops[0])
            if lane_d is None:
                rn, arr_n, _ = vreg(ops[1])
                if arr_d in ("8b", "4h", "2s", "1d"):
                    v[rd] = z3.ZeroExt(64, z3.Extract(63, 0, v[rn]))
                else:
                    v[rd] = v[rn]
                continue
            # Element move `mov.s v0[1], v1[2]` or `mov.d v0[1], x8`
            if default_arr in ("16b", "8h", "4s", "2d"):
                cnt, w = ARR_SPEC[default_arr]
                ld = _lanes(v[rd], cnt, w)
                if ops[1].startswith("w") or ops[1].startswith("x"):
                    val = read_gpr(ops[1], w)
                else:
                    rn, _an, ln_src = vreg(ops[1])
                    ls = _lanes(v[rn], cnt, w)
                    val = ls[ln_src or 0]
                ld[lane_d] = val
                v[rd] = _pack(ld)
                continue

        if mnem == "ins" and ops:
            rd, arr_d, lane_d = vreg(ops[0])
            cnt, w = ARR_SPEC[arr_d or "4s"]
            ld = _lanes(v[rd], cnt, w)
            if ops[1].startswith("w") or ops[1].startswith("x"):
                val = read_gpr(ops[1], w)
            else:
                rn, _an, ln_src = vreg(ops[1])
                ls = _lanes(v[rn], cnt, w)
                val = ls[ln_src or 0]
            ld[lane_d or 0] = val
            v[rd] = _pack(ld)
            continue

        if mnem == "movi":
            rd, arr, _ = vreg(ops[0])
            cnt, w = ARR_SPEC[arr or "16b"]
            imm = _parse_imm(ops[1])
            if len(ops) >= 3:
                s = ops[2].lower()
                if "lsl" in s:
                    imm = imm << _parse_imm(s.replace("lsl", "").strip())
                elif "msl" in s:
                    sh = _parse_imm(s.replace("msl", "").strip())
                    imm = (imm << sh) | ((1 << sh) - 1)
            v[rd] = _pack([_bv(imm, w) for _ in range(cnt)])
            continue

        if mnem == "mvni":
            rd, arr, _ = vreg(ops[0])
            cnt, w = ARR_SPEC[arr or "4s"]
            imm = _parse_imm(ops[1])
            if len(ops) >= 3:
                s = ops[2].lower()
                if "lsl" in s:
                    imm = imm << _parse_imm(s.replace("lsl", "").strip())
                elif "msl" in s:
                    sh = _parse_imm(s.replace("msl", "").strip())
                    imm = (imm << sh) | ((1 << sh) - 1)
            v[rd] = _pack([_bv(~imm, w) for _ in range(cnt)])
            continue

        if mnem == "dup":
            rd, arr_d, _ = vreg(ops[0])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            if ops[1].startswith("w") or ops[1].startswith("x"):
                val = read_gpr(ops[1], w)
            else:
                rn, _arr_n, lane_n = vreg(ops[1])
                idx = lane_n or 0
                val = z3.Extract((idx + 1) * w - 1, idx * w, v[rn])
            v[rd] = _pack([val for _ in range(cnt)])
            continue

        if mnem in ("and", "orr", "eor", "bic", "orn"):
            rd, arr_d, _ = vreg(ops[0])
            if len(ops) == 2 or ops[1].startswith("#"):
                cnt, w = ARR_SPEC[arr_d or "4s"]
                imm = _parse_imm(ops[1])
                if len(ops) >= 3 and "lsl" in ops[2].lower():
                    imm = imm << _parse_imm(ops[2].lower().replace("lsl", "").strip())
                mask = _pack([_bv(imm, w) for _ in range(cnt)])
                res = (v[rd] | mask) if mnem == "orr" else (v[rd] & ~mask)
                if arr_d in ("8b", "4h", "2s", "1d"):
                    res = z3.ZeroExt(64, z3.Extract(63, 0, res))
                v[rd] = res
                continue
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            a, b = v[rn], v[rm]
            if mnem == "and":
                res = a & b
            elif mnem == "orr":
                res = a | b
            elif mnem == "eor":
                res = a ^ b
            elif mnem == "bic":
                res = a & ~b
            else:
                res = a | ~b
            if arr_d in ("8b", "4h", "2s", "1d"):
                res = z3.ZeroExt(64, z3.Extract(63, 0, res))
            v[rd] = res
            continue

        if mnem in ("mvn", "not"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            res = ~v[rn]
            if arr_d in ("8b", "4h", "2s", "1d"):
                res = z3.ZeroExt(64, z3.Extract(63, 0, res))
            v[rd] = res
            continue

        if mnem in ("bsl", "bit", "bif"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            d, n, m_v = v[rd], v[rn], v[rm]
            if mnem == "bsl":
                res = (d & n) | (~d & m_v)
            elif mnem == "bit":
                res = (m_v & n) | (~m_v & d)
            else:
                res = (~m_v & n) | (m_v & d)
            if arr_d in ("8b", "4h", "2s", "1d"):
                res = z3.ZeroExt(64, z3.Extract(63, 0, res))
            v[rd] = res
            continue

        if mnem in ("eor3", "bcax"):
            # Apple Silicon ARMv8.2-SHA3 ternary NEON instructions!
            rd, _, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            ra, _, _ = vreg(ops[3])
            if mnem == "eor3":
                v[rd] = v[rn] ^ v[rm] ^ v[ra]
            else:  # bcax: vd = vn ^ (vm & ~va)
                v[rd] = v[rn] ^ (v[rm] & ~v[ra])
            continue

        if mnem == "rax1":
            # ARMv8.2-SHA3 `rax1 vd.2d, vn.2d, vm.2d`: vn ^ ROL64(vm, 1)
            rd, _, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            la = _lanes(v[rn], 2, 64)
            lb = _lanes(v[rm], 2, 64)
            v[rd] = _pack([a ^ z3.Concat(z3.Extract(62, 0, b), z3.Extract(63, 63, b)) for a, b in zip(la, lb)])
            continue

        if mnem == "xar":
            # ARMv8.2-SHA3 `xar vd.2d, vn.2d, vm.2d, #imm`: ROR64(vn ^ vm, imm)
            rd, _, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            sh = _parse_imm(ops[3]) & 63
            la = _lanes(v[rn] ^ v[rm], 2, 64)
            out_x = [
                (z3.Concat(z3.Extract(sh - 1, 0, a), z3.Extract(63, sh, a)) if sh else a)
                for a in la
            ]
            v[rd] = _pack(out_x)
            continue

        if mnem == "ext":
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            idx = _parse_imm(ops[3])
            nb = 8 if arr_d == "8b" else 16
            bn = _lanes(v[rn], nb, 8)
            bm = _lanes(v[rm], nb, 8)
            comb = bn + bm
            v[rd] = _pack(comb[idx : idx + nb])
            continue

        if mnem in ("zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            la = _lanes(v[rn], cnt, w)
            lb = _lanes(v[rm], cnt, w)
            half = cnt // 2
            if mnem == "zip1":
                out = [x for pair in zip(la[:half], lb[:half]) for x in pair]
            elif mnem == "zip2":
                out = [x for pair in zip(la[half:], lb[half:]) for x in pair]
            elif mnem == "uzp1":
                comb = la + lb
                out = comb[0::2]
            elif mnem == "uzp2":
                comb = la + lb
                out = comb[1::2]
            elif mnem == "trn1":
                out = [x for pair in zip(la[0::2], lb[0::2]) for x in pair]
            else:
                out = [x for pair in zip(la[1::2], lb[1::2]) for x in pair]
            v[rd] = _pack(out)
            continue

        if mnem in ("rev16", "rev32", "rev64"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            grp_bits = int(mnem[3:])
            grp = grp_bits // w
            ls = _lanes(v[rn], cnt, w)
            out: list[Any] = []
            for i in range(0, cnt, grp):
                out.extend(reversed(ls[i : i + grp]))
            v[rd] = _pack(out)
            continue

        if mnem == "tbl":
            rd, arr_d, _ = vreg(ops[0])
            tbl_tok = ops[1].replace("{", "").replace("}", "").strip()
            rn, _, _ = vreg(tbl_tok)
            rm, _, _ = vreg(ops[2])
            cnt, _ = ARR_SPEC[arr_d or "16b"]
            table = _lanes(v[rn], 16, 8)
            indices = _lanes(v[rm], cnt, 8)
            out_b: list[Any] = []
            for idx_bv in indices:
                val = _bv(0, 8)
                for k in range(16):
                    val = z3.If(idx_bv == _bv(k, 8), table[k], val)
                out_b.append(val)
            v[rd] = _pack(out_b)
            continue

        # Lane-wise unary ops
        if mnem in ("abs", "neg", "cnt", "rbit", "clz", "cls"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            ls = _lanes(v[rn], cnt, w)
            out_u: list[Any] = []
            for a in ls:
                if mnem == "abs":
                    out_u.append(z3.If(a < _bv(0, w), -a, a))
                elif mnem == "neg":
                    out_u.append(-a)
                elif mnem == "cnt":
                    out_u.append(_popcount_byte(a))
                elif mnem == "rbit":
                    out_u.append(_rbit_byte(a))
                elif mnem == "clz":
                    out_u.append(_clz_lane(a, w))
                else:
                    out_u.append(_cls_lane(a, w))
            v[rd] = _pack(out_u)
            continue

        # Immediate shifts (`shl`, `ushr`, `sshr`, `sli`, `sri`, `usra`, `ssra`)
        if mnem in ("shl", "ushr", "sshr", "sli", "sri", "usra", "ssra") and len(ops) == 3 and ops[2].startswith("#"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            sh = _parse_imm(ops[2])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            ld = _lanes(v[rd], cnt, w)
            la = _lanes(v[rn], cnt, w)
            out_s: list[Any] = []
            for d_l, a in zip(ld, la):
                if mnem == "shl":
                    out_s.append(a << sh)
                elif mnem == "ushr":
                    out_s.append(z3.LShR(a, sh))
                elif mnem == "sshr":
                    out_s.append(a >> sh)
                elif mnem == "usra":
                    out_s.append(d_l + z3.LShR(a, sh))
                elif mnem == "ssra":
                    out_s.append(d_l + (a >> sh))
                elif mnem == "sli":
                    mask = (1 << sh) - 1
                    out_s.append((d_l & _bv(mask, w)) | (a << sh))
                else:  # sri
                    top_mask = ((1 << w) - 1) ^ ((1 << (w - sh)) - 1) if sh < w else ((1 << w) - 1)
                    out_s.append((d_l & _bv(top_mask, w)) | z3.LShR(a, sh))
            v[rd] = _pack(out_s)
            continue

        # Variable vector shifts (`ushl`, `sshl`)
        if mnem in ("ushl", "sshl"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            la = _lanes(v[rn], cnt, w)
            lb = _lanes(v[rm], cnt, w)
            out_vs: list[Any] = []
            for a, b in zip(la, lb):
                sh8 = z3.Extract(7, 0, b)
                sh_w = z3.SignExt(w - 8, sh8) if w > 8 else sh8
                neg_sh = -sh_w
                if mnem == "ushl":
                    r_pos = z3.If(sh_w >= _bv(w, w), _bv(0, w), a << sh_w)
                    r_neg = z3.If(neg_sh >= _bv(w, w), _bv(0, w), z3.LShR(a, neg_sh))
                else:
                    r_pos = z3.If(sh_w >= _bv(w, w), _bv(0, w), a << sh_w)
                    r_neg = z3.If(neg_sh >= _bv(w, w), a >> (w - 1), a >> neg_sh)
                out_vs.append(z3.If(sh8 >= z3.BitVecVal(0, 8), r_pos, r_neg))
            v[rd] = _pack(out_vs)
            continue

        # Compare instructions (register or `#0`)
        if mnem in ("cmeq", "cmgt", "cmge", "cmhi", "cmhs", "cmtst", "cmlt", "cmle"):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            la = _lanes(v[rn], cnt, w)
            if ops[2].startswith("#"):
                lb = [_bv(_parse_imm(ops[2]), w) for _ in range(cnt)]
            else:
                rm, _, _ = vreg(ops[2])
                lb = _lanes(v[rm], cnt, w)
            ones = _bv(-1, w)
            zeros = _bv(0, w)
            out_c: list[Any] = []
            for a, b in zip(la, lb):
                if mnem == "cmeq":
                    cond = a == b
                elif mnem == "cmgt":
                    cond = a > b
                elif mnem == "cmge":
                    cond = a >= b
                elif mnem == "cmhi":
                    cond = z3.UGT(a, b)
                elif mnem == "cmhs":
                    cond = z3.UGE(a, b)
                elif mnem == "cmtst":
                    cond = (a & b) != zeros
                elif mnem == "cmlt":
                    cond = a < b
                else:
                    cond = a <= b
                out_c.append(z3.If(cond, ones, zeros))
            v[rd] = _pack(out_c)
            continue

        # Lane-wise binary arithmetic & pairwise ops
        if mnem in (
            "add", "sub", "mul", "mla", "mls",
            "smin", "umin", "smax", "umax", "sabd", "uabd",
            "sqadd", "uqadd", "sqsub", "uqsub", "shadd", "uhadd", "srhadd", "urhadd",
            "addp", "sminp", "uminp", "smaxp", "umaxp",
        ):
            rd, arr_d, _ = vreg(ops[0])
            rn, _, _ = vreg(ops[1])
            rm, _, _ = vreg(ops[2])
            cnt, w = ARR_SPEC[arr_d or "16b"]
            ld = _lanes(v[rd], cnt, w)
            la = _lanes(v[rn], cnt, w)
            lb = _lanes(v[rm], cnt, w)

            if mnem in ("addp", "sminp", "uminp", "smaxp", "umaxp"):
                comb = la + lb
                out_p: list[Any] = []
                for i in range(0, 2 * cnt, 2):
                    a, b = comb[i], comb[i + 1]
                    if mnem == "addp":
                        out_p.append(a + b)
                    elif mnem == "sminp":
                        out_p.append(z3.If(a < b, a, b))
                    elif mnem == "uminp":
                        out_p.append(z3.If(z3.ULT(a, b), a, b))
                    elif mnem == "smaxp":
                        out_p.append(z3.If(a > b, a, b))
                    else:
                        out_p.append(z3.If(z3.UGT(a, b), a, b))
                v[rd] = _pack(out_p)
                continue

            out_b2: list[Any] = []
            for d_l, a, b in zip(ld, la, lb):
                if mnem == "add":
                    out_b2.append(a + b)
                elif mnem == "sub":
                    out_b2.append(a - b)
                elif mnem == "mul":
                    out_b2.append(a * b)
                elif mnem == "mla":
                    out_b2.append(d_l + (a * b))
                elif mnem == "mls":
                    out_b2.append(d_l - (a * b))
                elif mnem == "smin":
                    out_b2.append(z3.If(a < b, a, b))
                elif mnem == "umin":
                    out_b2.append(z3.If(z3.ULT(a, b), a, b))
                elif mnem == "smax":
                    out_b2.append(z3.If(a > b, a, b))
                elif mnem == "umax":
                    out_b2.append(z3.If(z3.UGT(a, b), a, b))
                elif mnem == "sabd":
                    diff = z3.SignExt(1, a) - z3.SignExt(1, b)
                    adiff = z3.If(diff < z3.BitVecVal(0, w + 1), -diff, diff)
                    out_b2.append(z3.Extract(w - 1, 0, adiff))
                elif mnem == "uabd":
                    out_b2.append(z3.If(z3.UGE(a, b), a - b, b - a))
                elif mnem == "sqadd":
                    out_b2.append(_sat_add_signed(a, b, w))
                elif mnem == "uqadd":
                    out_b2.append(_sat_add_unsigned(a, b, w))
                elif mnem == "sqsub":
                    out_b2.append(_sat_sub_signed(a, b, w))
                elif mnem == "uqsub":
                    out_b2.append(_sat_sub_unsigned(a, b, w))
                elif mnem == "shadd":
                    out_b2.append(z3.Extract(w, 1, z3.SignExt(1, a) + z3.SignExt(1, b)))
                elif mnem == "uhadd":
                    out_b2.append(z3.Extract(w, 1, z3.ZeroExt(1, a) + z3.ZeroExt(1, b)))
                elif mnem == "srhadd":
                    out_b2.append(z3.Extract(w, 1, z3.SignExt(1, a) + z3.SignExt(1, b) + z3.BitVecVal(1, w + 1)))
                elif mnem == "urhadd":
                    out_b2.append(z3.Extract(w, 1, z3.ZeroExt(1, a) + z3.ZeroExt(1, b) + z3.BitVecVal(1, w + 1)))
            v[rd] = _pack(out_b2)
            continue

        # Scalar element move `mov s0, v1.s[2]` / `mov d0, v1.d[1]` / `mov.d d0, v1[1]`
        if mnem == "mov" and ops and re.match(r"^[sdhb]\d+$", ops[0].strip().lower()):
            rd, _, _ = vreg(ops[0])
            w = {"b": 8, "h": 16, "s": 32, "d": 64}[ops[0].strip().lower()[0]]
            rn, _, ln_src = vreg(ops[1])
            idx = ln_src or 0
            val = z3.Extract((idx + 1) * w - 1, idx * w, v[rn])
            v[rd] = z3.ZeroExt(128 - w, val)
            continue

        # Floating-point move (`fmov`)
        if mnem == "fmov" and len(ops) == 2:
            o0, o1 = ops[0].strip().lower(), ops[1].strip().lower()
            if o0.startswith(("w", "x")):
                rd_x = int(o0[1:])
                rn, _, _ = vreg(o1)
                bits = 32 if o0.startswith("w") else 64
                x[rd_x] = z3.ZeroExt(64 - bits, z3.Extract(bits - 1, 0, v[rn])) if bits == 32 else z3.Extract(63, 0, v[rn])
                x_written.add(rd_x)
                continue
            rd, _, _ = vreg(o0)
            cnt, w, is_sc = _fp_lane_spec(o0, default_arr)
            if o1.startswith("#"):
                imm_bits = _parse_float_imm_bits(o1, w)
                v[rd] = _pack([_bv(imm_bits, w) for _ in range(cnt)])
                continue
            if o1 in ("wzr", "xzr"):
                v[rd] = _bv(0, 128)
                continue
            if o1.startswith(("w", "x")):
                v[rd] = _pack([read_gpr(o1, w)])
                continue
            rn, _, _ = vreg(o1)
            v[rd] = _pack(_lanes(v[rn], cnt, w))
            continue

        # IEEE-754 FP unary ops (`fneg`, `fabs`, `fsqrt`, `frintn`, `frintp`, `frintm`, `frintz`, `frinta`, `frintx`, `frinti`)
        if mnem in ("fneg", "fabs", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta", "frintx", "frinti") and len(ops) == 2:
            rd, _, _ = vreg(ops[0])
            cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[1], v, cnt, w, is_sc, default_arr)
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
            out_fu: list[Any] = []
            for a in la:
                if mnem == "fneg":
                    out_fu.append(a ^ _bv(sign_bit, w))
                elif mnem == "fabs":
                    out_fu.append(a & _bv(sign_bit - 1, w))
                elif mnem == "fsqrt":
                    out_fu.append(_fp_to_bv(z3.fpSqrt(z3.RNE(), _bv_to_fp(a, w)), w))
                else:
                    out_fu.append(_fp_to_bv(z3.fpRoundToIntegral(rm_map[mnem], _bv_to_fp(a, w)), w))
            v[rd] = _pack(out_fu)
            continue

        # IEEE-754 FP binary ops (`fadd`, `fsub`, `fmul`, `fnmul`, `fdiv`, `fminnm`, `fmaxnm`, `fmin`, `fmax`)
        if mnem in ("fadd", "fsub", "fmul", "fnmul", "fdiv", "fminnm", "fmaxnm", "fmin", "fmax") and len(ops) == 3:
            rd, _, _ = vreg(ops[0])
            cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[1], v, cnt, w, is_sc, default_arr)
            lb = _fp_src_lanes(ops[2], v, cnt, w, is_sc, default_arr)
            rne = z3.RNE()
            out_fb: list[Any] = []
            for a_bv, b_bv in zip(la, lb):
                a, b = _bv_to_fp(a_bv, w), _bv_to_fp(b_bv, w)
                if mnem == "fadd":
                    r = z3.fpAdd(rne, a, b)
                elif mnem == "fsub":
                    r = z3.fpSub(rne, a, b)
                elif mnem == "fmul":
                    r = z3.fpMul(rne, a, b)
                elif mnem == "fnmul":
                    r = z3.fpNeg(z3.fpMul(rne, a, b))
                elif mnem == "fdiv":
                    r = z3.fpDiv(rne, a, b)
                elif mnem in ("fminnm", "fmin"):
                    # ARMv8-A FPMin/FPMinNum deterministically return -0.0 on {+0.0, -0.0}
                    # (unlike SMT-LIB2 `fp.min`, which leaves signed-zero ties unspecified);
                    # `fmin` propagates any NaN, while `fminnm` drops qNaN but propagates sNaN.
                    fp_sort = z3.Float32() if w == 32 else z3.Float64()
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
                        qbit = {16: 9, 32: 22, 64: 51}[w]
                        any_snan = z3.Or(
                            z3.And(z3.fpIsNaN(a), z3.Extract(qbit, qbit, a_bv) == z3.BitVecVal(0, 1)),
                            z3.And(z3.fpIsNaN(b), z3.Extract(qbit, qbit, b_bv) == z3.BitVecVal(0, 1)),
                        )
                        r = z3.If(any_snan, z3.fpNaN(fp_sort), base_r)
                else:
                    # ARMv8-A FPMax/FPMaxNum deterministically return +0.0 on {+0.0, -0.0};
                    # `fmax` propagates any NaN, while `fmaxnm` drops qNaN but propagates sNaN.
                    fp_sort = z3.Float32() if w == 32 else z3.Float64()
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
            v[rd] = _pack(out_fb)
            continue

        # Pairwise FP add (`faddp d0, v0.2d` scalar reduction OR `faddp v0.4s, v1.4s, v2.4s`)
        if mnem == "faddp":
            rd, _, _ = vreg(ops[0])
            rne = z3.RNE()
            if len(ops) == 2:
                _, w, _ = _fp_lane_spec(ops[0], default_arr)
                rn, _, _ = vreg(ops[1])
                la = _lanes(v[rn], 2, w)
                res = _fp_to_bv(z3.fpAdd(rne, _bv_to_fp(la[0], w), _bv_to_fp(la[1], w)), w)
                v[rd] = _pack([res])
                continue
            if len(ops) == 3:
                cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
                la = _fp_src_lanes(ops[1], v, cnt, w, is_sc, default_arr)
                lb = _fp_src_lanes(ops[2], v, cnt, w, is_sc, default_arr)
                comb = la + lb
                out_fp = [
                    _fp_to_bv(z3.fpAdd(rne, _bv_to_fp(comb[i], w), _bv_to_fp(comb[i + 1], w)), w)
                    for i in range(0, 2 * cnt, 2)
                ]
                v[rd] = _pack(out_fp)
                continue

        # Vector FMA (`fmla`, `fmls`)
        if mnem in ("fmla", "fmls") and len(ops) == 3:
            rd, _, _ = vreg(ops[0])
            cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
            ld = _lanes(v[rd], cnt, w)
            la = _fp_src_lanes(ops[1], v, cnt, w, is_sc, default_arr)
            lb = _fp_src_lanes(ops[2], v, cnt, w, is_sc, default_arr)
            rne = z3.RNE()
            out_fma: list[Any] = []
            for d_bv, a_bv, b_bv in zip(ld, la, lb):
                df, af, bf = _bv_to_fp(d_bv, w), _bv_to_fp(a_bv, w), _bv_to_fp(b_bv, w)
                if mnem == "fmls":
                    af = z3.fpNeg(af)
                out_fma.append(_fp_to_bv(z3.fpFMA(rne, af, bf, df), w))
            v[rd] = _pack(out_fma)
            continue

        # Scalar 4-op FMA (`fmadd`, `fmsub`, `fnmadd`, `fnmsub`)
        if mnem in ("fmadd", "fmsub", "fnmadd", "fnmsub") and len(ops) == 4:
            rd, _, _ = vreg(ops[0])
            cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[1], v, cnt, w, is_sc, default_arr)
            lb = _fp_src_lanes(ops[2], v, cnt, w, is_sc, default_arr)
            lc = _fp_src_lanes(ops[3], v, cnt, w, is_sc, default_arr)
            rne = z3.RNE()
            af, bf, cf = _bv_to_fp(la[0], w), _bv_to_fp(lb[0], w), _bv_to_fp(lc[0], w)
            if mnem == "fmadd":
                rf = z3.fpFMA(rne, af, bf, cf)
            elif mnem == "fmsub":
                rf = z3.fpFMA(rne, z3.fpNeg(af), bf, cf)
            elif mnem == "fnmadd":
                rf = z3.fpFMA(rne, z3.fpNeg(af), bf, z3.fpNeg(cf))
            else:  # fnmsub
                rf = z3.fpFMA(rne, af, bf, z3.fpNeg(cf))
            v[rd] = _pack([_fp_to_bv(rf, w)])
            continue

        # Scalar/Vector FP conversion (`fcvt d0, s0` / `fcvt s0, d0`)
        if mnem == "fcvt" and len(ops) == 2:
            rd, _, _ = vreg(ops[0])
            _, wd, _ = _fp_lane_spec(ops[0], default_arr)
            rn, _, _ = vreg(ops[1])
            _, wn, _ = _fp_lane_spec(ops[1], default_arr)
            src_fp = _bv_to_fp(z3.Extract(wn - 1, 0, v[rn]), wn)
            dst_fp = z3.fpToFP(z3.RNE(), src_fp, _fp_sort(wd))
            v[rd] = _pack([_fp_to_bv(dst_fp, wd)])
            continue

        # Vector FP compares (`fcmeq`, `fcmgt`, `fcmge`, `fcmlt`, `fcmle`)
        if mnem in ("fcmeq", "fcmgt", "fcmge", "fcmlt", "fcmle") and len(ops) == 3:
            rd, _, _ = vreg(ops[0])
            cnt, w, is_sc = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[1], v, cnt, w, is_sc, default_arr)
            lb = _fp_src_lanes(ops[2], v, cnt, w, is_sc, default_arr)
            ones, zeros = _bv(-1, w), _bv(0, w)
            out_fc: list[Any] = []
            for a_bv, b_bv in zip(la, lb):
                a, b = _bv_to_fp(a_bv, w), _bv_to_fp(b_bv, w)
                if mnem == "fcmeq":
                    cond = z3.fpEQ(a, b)
                elif mnem == "fcmgt":
                    cond = z3.fpGT(a, b)
                elif mnem == "fcmge":
                    cond = z3.fpGEQ(a, b)
                elif mnem == "fcmlt":
                    cond = z3.fpLT(a, b)
                else:
                    cond = z3.fpLEQ(a, b)
                out_fc.append(z3.If(cond, ones, zeros))
            v[rd] = _pack(out_fc)
            continue

        # Scalar FP compare (`fcmp s0, s1` / `fcmp d0, #0.0`) -> ARMv8 NZCV flags
        if mnem in ("fcmp", "fcmpe") and len(ops) == 2:
            _, w, _ = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[0], v, 1, w, True, default_arr)
            lb = _fp_src_lanes(ops[1], v, 1, w, True, default_arr)
            a, b = _bv_to_fp(la[0], w), _bv_to_fp(lb[0], w)
            unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
            lt = z3.And(z3.Not(unord), z3.fpLT(a, b))
            eq = z3.And(z3.Not(unord), z3.fpEQ(a, b))
            gt = z3.And(z3.Not(unord), z3.fpGT(a, b))
            flag_n = lt
            flag_z = eq
            flag_c = z3.Or(eq, gt, unord)
            flag_v = unord
            continue

        # Scalar/Vector Int -> IEEE-754 FP conversion (`scvtf`, `ucvtf`)
        if mnem in ("scvtf", "ucvtf") and len(ops) == 2:
            rd, _, _ = vreg(ops[0])
            cnt, wd, is_sc = _fp_lane_spec(ops[0], default_arr)
            o1 = ops[1].strip().lower()
            to_fp = z3.fpSignedToFP if mnem == "scvtf" else z3.fpUnsignedToFP
            if is_sc and o1.startswith(("w", "x")):
                iw = 32 if o1.startswith("w") else 64
                src_bv = read_gpr(o1, iw)
                v[rd] = _pack([_fp_to_bv(to_fp(z3.RNE(), src_bv, _fp_sort(wd)), wd)])
                continue
            rn, _, _ = vreg(o1)
            la = _lanes(v[rn], cnt, wd)
            v[rd] = _pack([_fp_to_bv(to_fp(z3.RNE(), a, _fp_sort(wd)), wd) for a in la])
            continue

        # Scalar/Vector IEEE-754 FP -> Int conversion (`fcvt{z,n,m,p,a}{s,u}`)
        if mnem in (
            "fcvtzs", "fcvtzu", "fcvtns", "fcvtnu",
            "fcvtms", "fcvtmu", "fcvtps", "fcvtpu",
            "fcvtas", "fcvtau",
        ) and len(ops) == 2:
            rm_char, sign_char = mnem[4], mnem[5]
            rm_tbl = {"z": z3.RTZ(), "n": z3.RNE(), "m": z3.RTN(), "p": z3.RTP(), "a": z3.RNA()}
            rm = rm_tbl[rm_char]
            signed = sign_char == "s"
            o0 = ops[0].strip().lower()
            o1 = ops[1].strip().lower()
            if o0.startswith(("w", "x")):
                rd_x = int(o0[1:])
                iw = 32 if o0.startswith("w") else 64
                _, wn, _ = _fp_lane_spec(o1, default_arr)
                la = _fp_src_lanes(o1, v, 1, wn, True, default_arr)
                res_iv = _fp_to_int_arm64(_bv_to_fp(la[0], wn), wn, rm, iw, signed)
                x[rd_x] = z3.ZeroExt(64 - iw, res_iv) if iw == 32 else res_iv
                x_written.add(rd_x)
                continue
            rd, _, _ = vreg(o0)
            cnt, w, is_sc = _fp_lane_spec(o0, default_arr)
            la = _fp_src_lanes(o1, v, cnt, w, is_sc, default_arr)
            v[rd] = _pack([_fp_to_int_arm64(_bv_to_fp(a, w), w, rm, w, signed) for a in la])
            continue

        # Scalar FP conditional compare (`fccmp d0, d1, #nzcv, cond`) -> ARMv8 NZCV flags
        if mnem in ("fccmp", "fccmpe") and len(ops) == 4:
            _, w, _ = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[0], v, 1, w, True, default_arr)
            lb = _fp_src_lanes(ops[1], v, 1, w, True, default_arr)
            nzcv_imm = _parse_imm(ops[2]) & 0xF
            cond = eval_cond(ops[3])
            a, b = _bv_to_fp(la[0], w), _bv_to_fp(lb[0], w)
            unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
            lt = z3.And(z3.Not(unord), z3.fpLT(a, b))
            eq = z3.And(z3.Not(unord), z3.fpEQ(a, b))
            gt = z3.And(z3.Not(unord), z3.fpGT(a, b))
            imm_n = z3.BoolVal(bool((nzcv_imm >> 3) & 1))
            imm_z = z3.BoolVal(bool((nzcv_imm >> 2) & 1))
            imm_c = z3.BoolVal(bool((nzcv_imm >> 1) & 1))
            imm_v = z3.BoolVal(bool(nzcv_imm & 1))
            flag_n = z3.If(cond, lt, imm_n)
            flag_z = z3.If(cond, eq, imm_z)
            flag_c = z3.If(cond, z3.Or(eq, gt, unord), imm_c)
            flag_v = z3.If(cond, unord, imm_v)
            continue

        # Scalar FP conditional select (`fcsel d0, d1, d2, gt`)
        if mnem == "fcsel" and len(ops) == 4:
            rd, _, _ = vreg(ops[0])
            _, w, _ = _fp_lane_spec(ops[0], default_arr)
            la = _fp_src_lanes(ops[1], v, 1, w, True, default_arr)
            lb = _fp_src_lanes(ops[2], v, 1, w, True, default_arr)
            cond = eval_cond(ops[3])
            v[rd] = _pack([z3.If(cond, la[0], lb[0])])
            continue

        # Scalar GPR `cset` / `csetm` / `csel` after `fcmp` (writes GPR; tracks x_written)
        if mnem in ("cset", "csetm") and len(ops) == 2 and ops[0].startswith(("w", "x")):
            rd_x = int(ops[0][1:])
            iw = 32 if ops[0].startswith("w") else 64
            cond = eval_cond(ops[1])
            true_v = _bv(1, iw) if mnem == "cset" else _bv((1 << iw) - 1, iw)
            res = z3.If(cond, true_v, _bv(0, iw))
            x[rd_x] = z3.ZeroExt(64 - iw, res) if iw == 32 else res
            x_written.add(rd_x)
            continue

        if mnem == "csel" and len(ops) == 4 and ops[0].startswith(("w", "x")):
            rd_x = int(ops[0][1:])
            iw = 32 if ops[0].startswith("w") else 64
            a_g = read_gpr(ops[1], iw)
            b_g = read_gpr(ops[2], iw)
            cond = eval_cond(ops[3])
            res = z3.If(cond, a_g, b_g)
            x[rd_x] = z3.ZeroExt(64 - iw, res) if iw == 32 else res
            x_written.add(rd_x)
            continue

        raise NotImplementedError(f"Unsupported NEON instruction: `{clean}`")

    if return_gpr is not None:
        return x[return_gpr]
    return v[ret_regs[0]] if len(ret_regs) == 1 else tuple(v[r] for r in ret_regs)


DEFAULT_NEON_Z3_RLIMIT = 50_000_000


def prove_neon_equiv_z3(
    baseline_raw: bytes,
    candidate_raw: bytes,
    timeout_ms: int = 2500,
    ret_regs: tuple[int, ...] = (0,),
    n_input_regs: int = 4,
    ret_bits: int = 128,
    rlimit: int = DEFAULT_NEON_Z3_RLIMIT,
    return_smt2: bool = False,
) -> dict[str, Any]:
    """Formally prove bit-exact equivalence across ALL `2^(128*n_input_regs)` `(v0..v{n-1})` inputs via Z3.

    Supports single 128-bit NEON return (`ret_regs=(0,)`), 256-bit pair returns (`ret_regs=(0, 1)`),
    and 4-register HFA returns such as `CGRect` (`ret_regs=(0, 1, 2, 3), ret_bits=64`).
    """
    if not Z3_AVAILABLE:
        return {"available": False, "proved_equiv": False, "status": "z3_not_installed"}
    if baseline_raw == candidate_raw and not return_smt2:
        return {"available": True, "proved_equiv": True, "status": "identical_bytes", "ret_regs": list(ret_regs), "rlimit": int(rlimit)}
    ok1, why1 = is_pure_neon_leaf_arm64(baseline_raw)
    ok2, why2 = is_pure_neon_leaf_arm64(candidate_raw)
    if not ok1 or not ok2:
        return {"available": True, "proved_equiv": False, "status": f"not_pure_neon:{why1},{why2}"}

    v_in = [z3.BitVec(f"v{i}", 128) for i in range(n_input_regs)]
    fp_axioms: dict[str, Any] = {}
    fp_bv_cache: dict[tuple[int, int], Any] = {}
    try:
        out_base = _eval_neon_symbolic(
            baseline_raw, v_in, uninit_tag="base", ret_regs=ret_regs, fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
        out_cand = _eval_neon_symbolic(
            candidate_raw, v_in, uninit_tag="cand", ret_regs=ret_regs, fp_axioms=fp_axioms, fp_bv_cache=fp_bv_cache
        )
    except Exception as exc:
        return {"available": True, "proved_equiv": False, "status": f"unsupported_neon:{exc}"}

    ob_t = out_base if isinstance(out_base, tuple) else (out_base,)
    oc_t = out_cand if isinstance(out_cand, tuple) else (out_cand,)
    if ret_bits < 128:
        ob_cmp = tuple(z3.Extract(ret_bits - 1, 0, e) for e in ob_t)
        oc_cmp = tuple(z3.Extract(ret_bits - 1, 0, e) for e in oc_t)
    else:
        ob_cmp, oc_cmp = ob_t, oc_t

    # Simplify pure bitvector lane projections (`Extract(Concat(...))`) so dead-lane FP witnesses
    # are pruned out of the cone of influence before emitting QF_BVFP axioms.
    ob_simp = tuple(z3.simplify(e) for e in ob_cmp)
    oc_simp = tuple(z3.simplify(e) for e in oc_cmp)

    def _collect_fpbv_names(roots: list[Any]) -> set[str]:
        seen_ids: set[int] = set()
        found: set[str] = set()
        stack = list(roots)
        while stack:
            node = stack.pop()
            nid = node.get_id()
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                nm = node.decl().name()
                if nm in fp_axioms:
                    found.add(nm)
            else:
                stack.extend(node.children())
        return found

    live_fp_names: set[str] = set()
    if fp_axioms:
        # Only need axioms for symbols referenced in outputs that actually differ syntactically
        live_roots = [e for b, c in zip(ob_simp, oc_simp) if not b.eq(c) for e in (b, c)]
        frontier = _collect_fpbv_names(live_roots)
        while frontier:
            live_fp_names.update(frontier)
            nxt: set[str] = set()
            for nm in frontier:
                nxt.update(_collect_fpbv_names([fp_axioms[nm]]))
            frontier = nxt - live_fp_names

    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    if rlimit and rlimit > 0:
        solver.set("rlimit", int(rlimit))
    for nm in sorted(live_fp_names):
        solver.add(fp_axioms[nm])
    diffs = [b != c for b, c in zip(ob_simp, oc_simp)]
    solver.add(diffs[0] if len(diffs) == 1 else z3.Or(*diffs))
    smt2_cert: str | None = None
    if return_smt2:
        body = solver.to_smt2()
        logic = "QF_BVFP" if ("FloatingPoint" in body or "fp." in body) else "QF_BV"
        smt2_cert = f"(set-logic {logic})\n" + body
    chk = solver.check()
    if chk == z3.unsat:
        dom_bits = 128 * n_input_regs
        tag = f"proved_equiv_all_2_{dom_bits}" if ret_regs == (0,) else f"proved_equiv_all_2_{dom_bits}_regs_{'_'.join(str(r) for r in ret_regs)}"
        out_d: dict[str, Any] = {"available": True, "proved_equiv": True, "status": tag, "ret_regs": list(ret_regs), "rlimit": int(rlimit)}
        if smt2_cert is not None:
            out_d["smt2"] = smt2_cert
        return out_d
    if chk == z3.sat:
        m = solver.model()
        def split128(val_expr: Any) -> list[int]:
            iv = int(m.evaluate(val_expr, model_completion=True).as_long())
            return [iv & 0xFFFFFFFFFFFFFFFF, (iv >> 64) & 0xFFFFFFFFFFFFFFFF]
        in_flat: list[int] = []
        for vi in v_in:
            in_flat.extend(split128(vi))
        out_d = {
            "available": True,
            "proved_equiv": False,
            "status": "counterexample_found",
            "ret_regs": list(ret_regs),
            "rlimit": int(rlimit),
            "counterexample": {
                "inputs_u64x8": in_flat,
                "expected_u64x2": split128(ob_t[0]) if len(ob_t) == 1 else [split128(e) for e in ob_t],
                "actual_u64x2": split128(oc_t[0]) if len(oc_t) == 1 else [split128(e) for e in oc_t],
            },
        }
        if smt2_cert is not None:
            out_d["smt2"] = smt2_cert
        return out_d
    return {"available": True, "proved_equiv": False, "status": "z3_timeout", "rlimit": int(rlimit)}


def _lanes_match_ieee(z3_lo: int, z3_hi: int, m1_lo: int, m1_hi: int) -> bool:
    """Bit-exact check allowing canonical qNaN vs hardware NaN payload in FP32/FP64 lanes."""
    if z3_lo == m1_lo and z3_hi == m1_hi:
        return True
    # Check if every differing 64-bit or 32-bit lane is a canonical Z3 qNaN paired with an IEEE NaN on silicon
    for zv, mv in ((z3_lo, m1_lo), (z3_hi, m1_hi)):
        if zv == mv:
            continue
        is_f64_nan_pair = (zv == 0x7FF8000000000000) and (((mv >> 52) & 0x7FF) == 0x7FF) and ((mv & ((1 << 52) - 1)) != 0)
        if is_f64_nan_pair:
            continue
        # Try 32-bit float lanes inside the 64-bit half
        ok32 = True
        for sh in (0, 32):
            z32 = (zv >> sh) & 0xFFFFFFFF
            m32 = (mv >> sh) & 0xFFFFFFFF
            if z32 == m32:
                continue
            if not (z32 == 0x7FC00000 and ((m32 >> 23) & 0xFF) == 0xFF and (m32 & 0x7FFFFF) != 0):
                ok32 = False
                break
        if not ok32:
            return False
    return True


def selfcheck_neon_lifter_on_m1(samples: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Validate Z3 symbolic NEON evaluator against real Apple M1 silicon (`neon_jit_verifier`)."""
    from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors

    pool = NeonVerifierPool(num_workers=1)
    vecs = default_neon_test_vectors(8)
    ok_n = fail_n = unsup_n = 0
    failures: list[str] = []
    try:
        for name, raw in samples:
            vr = pool.verify_one(raw.hex(), vecs, expected=None, bench_iters=0, return_outputs=True)
            if vr.crashed or not vr.outputs:
                fail_n += 1
                failures.append(f"{name}: m1_crash")
                continue
            try:
                v_syms = [z3.BitVec(f"v{i}", 128) for i in range(4)]
                sym_out = _eval_neon_symbolic(raw, v_syms)
            except Exception as exc:
                unsup_n += 1
                failures.append(f"{name}: unsup ({exc})")
                continue
            matched = True
            for vec, (m1_lo, m1_hi) in zip(vecs, vr.outputs):
                subs = [
                    (v_syms[k], z3.BitVecVal((vec[2 * k + 1] << 64) | vec[2 * k], 128))
                    for k in range(4)
                ]
                simp = z3.simplify(z3.substitute(sym_out, subs))
                if z3.is_bv_value(simp):
                    ev = int(simp.as_long())
                else:
                    s_ev = z3.Solver()
                    s_ev.set("timeout", 1500)
                    s_ev.add(simp == z3.BitVecVal((m1_hi << 64) | m1_lo, 128))
                    if s_ev.check() == z3.sat:
                        ev = (m1_hi << 64) | m1_lo
                    else:
                        s2 = z3.Solver()
                        s2.set("timeout", 2500)
                        if s2.check() == z3.sat:
                            val = s2.model().evaluate(simp, model_completion=True)
                            if z3.is_bv_value(val):
                                ev = int(val.as_long())
                            else:
                                matched = False
                                failures.append(f"{name}: non_concrete_z3_eval")
                                break
                        else:
                            matched = False
                            failures.append(f"{name}: z3_eval_timeout")
                            break
                z3_lo = ev & 0xFFFFFFFFFFFFFFFF
                z3_hi = (ev >> 64) & 0xFFFFFFFFFFFFFFFF
                if not _lanes_match_ieee(z3_lo, z3_hi, m1_lo, m1_hi):
                    matched = False
                    failures.append(f"{name}: mismatch z3=({z3_lo:#x},{z3_hi:#x}) vs m1=({m1_lo:#x},{m1_hi:#x})")
                    break
            if matched:
                ok_n += 1
            else:
                fail_n += 1
    finally:
        pool.close()
    return {"checked": len(samples), "ok": ok_n, "failed": fail_n, "unsupported": unsup_n, "failures": failures[:10]}
