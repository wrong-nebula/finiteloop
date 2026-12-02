"""CryptoGate Leaky-to-Constant-Time Auto-Repair & Synthesis (`cryptogate/repair.py`).

Takes a leaky ARM64 cryptographic kernel (scalar `arm64-u64-reg` or `arm64-mem64-leaf`),
diagnoses its side-channel leak via CryptoGate Layer 1+2, synthesizes a branchless
constant-time replacement, and certifies equivalence + constant-time execution via:
  - Layer 1: Z3 secret-taint & memory-bounds proof
  - Layer 2: Live Apple Silicon `MAP_JIT` + `dudect` Welch's `t`-test (`|t| <= 4.5`)
  - Layer 3: Formal Z3 SMT equivalence proof (`2^384` scalar / `2^512` mem64)
"""

from __future__ import annotations

import time
from typing import Any

from cryptogate.engine import (
    _default_scalar_vectors,
    audit_kernel,
    compile_c_to_arm64_bytes,
)
from verifier.client import ARM64VerifierPool
from verifier.extended_client import ExtendedVerifierPool, default_mem64_vectors
from verifier.mem_lifter import Z3_AVAILABLE, disassemble_with_addrs

if Z3_AVAILABLE:
    import z3


# ---------------------------------------------------------------------------
# 1. Branched-Scalar Z3 2^384 Equivalence Prover (for leaky -> CT scalar proofs)
# ---------------------------------------------------------------------------

def _eval_scalar_branched_z3(raw: bytes, xs: list[Any], uninit_tag: str = "u") -> Any:
    """Symbolically execute a scalar `uint64_t fn(x0..x5)` ARM64 function that may
    contain forward conditional branches (`cbz`/`cbnz`/`tbz`/`tbnz`/`b.cc`/`b`),
    returning a single Z3 BitVec(64) expression for `x0`."""
    from verifier.mem_lifter import _bv, _parse_gpreg, _parse_imm, _split_top_args

    dis = disassemble_with_addrs(raw)
    if not dis:
        raise ValueError("Failed to disassemble scalar ARM64 bytes")
    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}

    init_x = list(xs) + [z3.BitVec(f"{uninit_tag}_x{i}", 64) for i in range(6, 31)] + [_bv(0, 64)]
    init_state = {
        "pc": 0,
        "x": init_x,
        "n": z3.Bool(f"{uninit_tag}_N"),
        "z": z3.Bool(f"{uninit_tag}_Z"),
        "c": z3.Bool(f"{uninit_tag}_C"),
        "v": z3.Bool(f"{uninit_tag}_V"),
        "conds": [],
    }

    def gx(st: dict[str, Any], r: int, bits: int) -> Any:
        if r == 31:
            return _bv(0, bits)
        return st["x"][r] if bits == 64 else z3.Extract(31, 0, st["x"][r])

    def sx(st: dict[str, Any], r: int, val: Any, bits: int) -> None:
        if r == 31:
            return
        if bits == 32:
            v32 = val if val.size() == 32 else z3.Extract(31, 0, val)
            st["x"][r] = z3.ZeroExt(32, v32)
        else:
            st["x"][r] = val if val.size() == 64 else z3.ZeroExt(64 - val.size(), val)

    def clone(st: dict[str, Any]) -> dict[str, Any]:
        return {
            "pc": st["pc"],
            "x": list(st["x"]),
            "n": st["n"],
            "z": st["z"],
            "c": st["c"],
            "v": st["v"],
            "conds": list(st["conds"]),
        }

    def eval_cc(st: dict[str, Any], cc: str) -> Any:
        c = cc.strip().lower()
        if c == "eq": return st["z"]
        if c == "ne": return z3.Not(st["z"])
        if c in ("cs", "hs"): return st["c"]
        if c in ("cc", "lo"): return z3.Not(st["c"])
        if c == "mi": return st["n"]
        if c == "pl": return z3.Not(st["n"])
        if c == "vs": return st["v"]
        if c == "vc": return z3.Not(st["v"])
        if c == "hi": return z3.And(st["c"], z3.Not(st["z"]))
        if c == "ls": return z3.Or(z3.Not(st["c"]), st["z"])
        if c == "ge": return st["n"] == st["v"]
        if c == "lt": return st["n"] != st["v"]
        if c == "gt": return z3.And(z3.Not(st["z"]), st["n"] == st["v"])
        if c == "le": return z3.Or(st["z"], st["n"] != st["v"])
        raise ValueError(f"Unknown cc: {cc}")

    def addsub(st: dict[str, Any], a: Any, b: Any, sub: bool, bits: int, sf: bool) -> Any:
        res = (a - b) if sub else (a + b)
        if sf:
            st["n"] = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
            st["z"] = (a == b) if sub else (res == _bv(0, bits))
            st["c"] = z3.UGE(a, b) if sub else z3.ULT(res, a)
            sa = z3.Extract(bits - 1, bits - 1, a)
            sb = z3.Extract(bits - 1, bits - 1, b)
            sr = z3.Extract(bits - 1, bits - 1, res)
            st["v"] = z3.And(sa != sb, sr != sa) if sub else z3.And(sa == sb, sr != sa)
        return res

    def rhs(st: dict[str, Any], ops: list[str], idx: int, bits: int) -> Any:
        tok = ops[idx].strip()
        if tok.startswith("#"):
            v = _bv(_parse_imm(tok), bits)
            if idx + 1 < len(ops) and ops[idx + 1].strip().lower().startswith("lsl"):
                v = v << _bv(_parse_imm(ops[idx + 1].split()[1]), bits)
            return v
        r, _ = _parse_gpreg(tok)
        v = gx(st, r, bits)
        if idx + 1 < len(ops):
            parts = ops[idx + 1].strip().lower().split()
            sh = _parse_imm(parts[1]) if len(parts) > 1 else 0
            if parts[0] == "lsl": v = v << _bv(sh, bits)
            elif parts[0] == "lsr": v = z3.LShR(v, _bv(sh, bits))
            elif parts[0] == "asr": v = v >> _bv(sh, bits)
            elif parts[0] == "ror": v = z3.RotateRight(v, sh)
        return v

    def target_idx(tok: str) -> int:
        import re
        m = re.search(r"0x([0-9a-fA-F]+)", tok)
        if not m:
            raise ValueError(f"Bad branch target: {tok}")
        return addr_to_idx[int(m.group(1), 16)]

    finished: list[tuple[list[Any], Any]] = []
    work = [(init_state, 0)]
    while work:
        st, steps = work.pop()
        while True:
            if steps > 128 or st["pc"] >= len(dis):
                raise ValueError("Scalar symbolic path exceeded step limit")
            steps += 1
            _, insn = dis[st["pc"]]
            parts = insn.split(None, 1)
            mnem = parts[0].lower()
            ops = _split_top_args(parts[1]) if len(parts) > 1 else []

            if mnem == "ret":
                finished.append((st["conds"], st["x"][0]))
                break
            if mnem == "nop":
                st["pc"] += 1
                continue
            if mnem == "b":
                st["pc"] = target_idx(ops[0])
                continue
            if mnem.startswith("b."):
                cond = eval_cc(st, mnem[2:])
                tgt = target_idx(ops[0])
                t_st = clone(st)
                t_st["pc"] = tgt
                t_st["conds"].append(cond)
                st["pc"] += 1
                st["conds"].append(z3.Not(cond))
                work.append((t_st, steps))
                continue
            if mnem in ("cbz", "cbnz"):
                r, bits = _parse_gpreg(ops[0])
                v = gx(st, r, bits)
                cond = (v == _bv(0, bits)) if mnem == "cbz" else (v != _bv(0, bits))
                tgt = target_idx(ops[1])
                t_st = clone(st)
                t_st["pc"] = tgt
                t_st["conds"].append(cond)
                st["pc"] += 1
                st["conds"].append(z3.Not(cond))
                work.append((t_st, steps))
                continue
            if mnem in ("tbz", "tbnz"):
                r, bits = _parse_gpreg(ops[0])
                bit = _parse_imm(ops[1])
                v = gx(st, r, 64)
                b = z3.Extract(bit, bit, v)
                cond = (b == z3.BitVecVal(0, 1)) if mnem == "tbz" else (b == z3.BitVecVal(1, 1))
                tgt = target_idx(ops[2])
                t_st = clone(st)
                t_st["pc"] = tgt
                t_st["conds"].append(cond)
                st["pc"] += 1
                st["conds"].append(z3.Not(cond))
                work.append((t_st, steps))
                continue
            if mnem in ("mov", "movz"):
                rd, bits = _parse_gpreg(ops[0])
                sx(st, rd, rhs(st, ops, 1, bits), bits)
                st["pc"] += 1
                continue
            if mnem == "movn":
                rd, bits = _parse_gpreg(ops[0])
                sx(st, rd, ~rhs(st, ops, 1, bits), bits)
                st["pc"] += 1
                continue
            if mnem == "mvn":
                rd, bits = _parse_gpreg(ops[0])
                sx(st, rd, ~rhs(st, ops, 1, bits), bits)
                st["pc"] += 1
                continue
            if mnem in ("add", "adds", "sub", "subs"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                res = addsub(st, gx(st, rn, bits), rhs(st, ops, 2, bits), mnem.startswith("sub"), bits, mnem.endswith("s"))
                sx(st, rd, res, bits)
                st["pc"] += 1
                continue
            if mnem in ("cmp", "cmn"):
                rn, bits = _parse_gpreg(ops[0])
                addsub(st, gx(st, rn, bits), rhs(st, ops, 1, bits), mnem == "cmp", bits, True)
                st["pc"] += 1
                continue
            if mnem in ("neg", "negs"):
                rd, bits = _parse_gpreg(ops[0])
                res = addsub(st, _bv(0, bits), rhs(st, ops, 1, bits), True, bits, mnem == "negs")
                sx(st, rd, res, bits)
                st["pc"] += 1
                continue
            if mnem in ("and", "ands", "orr", "eor", "bic", "orn", "eon", "tst"):
                if mnem == "tst":
                    rn, bits = _parse_gpreg(ops[0])
                    res = gx(st, rn, bits) & rhs(st, ops, 1, bits)
                    st["n"] = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
                    st["z"] = res == _bv(0, bits)
                    st["c"] = z3.BoolVal(False)
                    st["v"] = z3.BoolVal(False)
                else:
                    rd, bits = _parse_gpreg(ops[0])
                    rn, _ = _parse_gpreg(ops[1])
                    a, b = gx(st, rn, bits), rhs(st, ops, 2, bits)
                    if mnem in ("and", "ands"): res = a & b
                    elif mnem == "orr": res = a | b
                    elif mnem == "eor": res = a ^ b
                    elif mnem == "bic": res = a & (~b)
                    elif mnem == "orn": res = a | (~b)
                    else: res = a ^ (~b)
                    sx(st, rd, res, bits)
                    if mnem == "ands":
                        st["n"] = z3.Extract(bits - 1, bits - 1, res) == z3.BitVecVal(1, 1)
                        st["z"] = res == _bv(0, bits)
                        st["c"] = z3.BoolVal(False)
                        st["v"] = z3.BoolVal(False)
                st["pc"] += 1
                continue
            if mnem in ("csel", "csinc", "csinv", "csneg"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                rm, _ = _parse_gpreg(ops[2])
                c = eval_cc(st, ops[3])
                a, b = gx(st, rn, bits), gx(st, rm, bits)
                if mnem == "csel": res = z3.If(c, a, b)
                elif mnem == "csinc": res = z3.If(c, a, b + _bv(1, bits))
                elif mnem == "csinv": res = z3.If(c, a, ~b)
                else: res = z3.If(c, a, -b)
                sx(st, rd, res, bits)
                st["pc"] += 1
                continue
            if mnem in ("cset", "csetm"):
                rd, bits = _parse_gpreg(ops[0])
                c = eval_cc(st, ops[1])
                sx(st, rd, z3.If(c, _bv(-1 if mnem == "csetm" else 1, bits), _bv(0, bits)), bits)
                st["pc"] += 1
                continue
            if mnem in ("lsl", "lsr", "asr", "ror"):
                rd, bits = _parse_gpreg(ops[0])
                rn, _ = _parse_gpreg(ops[1])
                a = gx(st, rn, bits)
                if ops[2].startswith("#"):
                    sh = _parse_imm(ops[2]) & (bits - 1)
                    if mnem == "lsl": res = a << _bv(sh, bits)
                    elif mnem == "lsr": res = z3.LShR(a, _bv(sh, bits))
                    elif mnem == "asr": res = a >> _bv(sh, bits)
                    else: res = z3.RotateRight(a, sh)
                else:
                    rm, _ = _parse_gpreg(ops[2])
                    shv = gx(st, rm, bits) & _bv(bits - 1, bits)
                    if mnem == "lsl": res = a << shv
                    elif mnem == "lsr": res = z3.LShR(a, shv)
                    elif mnem == "asr": res = a >> shv
                    else: res = z3.RotateRight(a, shv)
                sx(st, rd, res, bits)
                st["pc"] += 1
                continue
            raise NotImplementedError(f"Unsupported scalar insn: `{insn}`")

    if not finished:
        raise ValueError("No return path in scalar function")
    expr = finished[-1][1]
    for conds, val in reversed(finished[:-1]):
        expr = z3.If(z3.And(*conds) if conds else z3.BoolVal(True), val, expr)
    return expr


def prove_scalar_branched_equiv_z3(ref_raw: bytes, cand_raw: bytes, timeout_ms: int = 3000) -> dict[str, Any]:
    """Prove bit-exact equivalence across all `2^384` inputs between a (possibly branched/leaky)
    scalar ARM64 reference and a branchless constant-time candidate."""
    if not Z3_AVAILABLE:
        return {"available": False, "proved_equiv": False, "status": "z3_not_installed"}
    xs = [z3.BitVec(f"x{i}", 64) for i in range(6)]
    try:
        eb = _eval_scalar_branched_z3(ref_raw, xs, "ref")
        ec = _eval_scalar_branched_z3(cand_raw, xs, "cand")
    except Exception as exc:
        return {"available": True, "proved_equiv": False, "status": f"unsupported_scalar:{exc}"}
    s = z3.Solver()
    s.set("timeout", int(timeout_ms))
    s.add(eb != ec)
    chk = s.check()
    if chk == z3.unsat:
        return {"available": True, "proved_equiv": True, "status": "proved_equiv_all_2_384_branched"}
    if chk == z3.sat:
        m = s.model()
        ce = [int(m.evaluate(v, model_completion=True).as_long()) for v in xs]
        return {"available": True, "proved_equiv": False, "status": "counterexample_found", "counterexample": ce}
    return {"available": True, "proved_equiv": False, "status": "z3_timeout"}


# ---------------------------------------------------------------------------
# 2. Constant-Time Replacement Banks (Scalar & Mem64 Cryptographic Primitives)
# ---------------------------------------------------------------------------

_SCALAR_CT_CANDIDATES_C: list[tuple[str, str]] = [
    ("ct_select_x0_ne_0", "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2) { return x0 ? x1 : x2; }"),
    ("ct_select_x0_eq_0", "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2) { return x0 == 0 ? x1 : x2; }"),
    ("ct_select_lsb", "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2) { return (x0 & 1ULL) ? x1 : x2; }"),
    ("ct_select_x0_eq_x1", "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) { return (x0 == x1) ? x2 : x3; }"),
    ("ct_eq_u64", "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 == x1) ? 1ULL : 0ULL; }"),
    ("ct_ne_u64", "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 != x1) ? 1ULL : 0ULL; }"),
    ("ct_min_u64", "uint64_t fn(uint64_t x0, uint64_t x1) { return x0 < x1 ? x0 : x1; }"),
    ("ct_max_u64", "uint64_t fn(uint64_t x0, uint64_t x1) { return x0 > x1 ? x0 : x1; }"),
    ("ct_min_i64", "uint64_t fn(uint64_t x0, uint64_t x1) { return (int64_t)x0 < (int64_t)x1 ? x0 : x1; }"),
    ("ct_max_i64", "uint64_t fn(uint64_t x0, uint64_t x1) { return (int64_t)x0 > (int64_t)x1 ? x0 : x1; }"),
    ("ct_abs_i64", "uint64_t fn(uint64_t x0) { int64_t s = (int64_t)x0; return (uint64_t)(s < 0 ? -s : s); }"),
    ("ct_sub_sat_u64", "uint64_t fn(uint64_t x0, uint64_t x1) { return x0 > x1 ? (x0 - x1) : 0ULL; }"),
    ("ct_cond_xor_lsb", "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2) { return x0 ^ ((-(x2 & 1ULL)) & x1); }"),
]

_MEM64_CT_CANDIDATES_C: list[tuple[str, str]] = [
    (
        "ct_memcmp_32_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)out_buf; (void)x2; (void)x3;
            uint8x16_t d0 = veorq_u8(vld1q_u8(in_buf),      vld1q_u8(in_buf + 32));
            uint8x16_t d1 = veorq_u8(vld1q_u8(in_buf + 16), vld1q_u8(in_buf + 48));
            uint8_t m = vmaxvq_u8(vorrq_u8(d0, d1));
            return (m != 0) ? 1ULL : 0ULL;
        }
        """,
    ),
    (
        "ct_memcmp_32_eq1_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)out_buf; (void)x2; (void)x3;
            uint8x16_t d0 = veorq_u8(vld1q_u8(in_buf),      vld1q_u8(in_buf + 32));
            uint8x16_t d1 = veorq_u8(vld1q_u8(in_buf + 16), vld1q_u8(in_buf + 48));
            uint8_t m = vmaxvq_u8(vorrq_u8(d0, d1));
            return (m == 0) ? 1ULL : 0ULL;
        }
        """,
    ),
    (
        "ct_cswap_32_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)x3;
            uint8_t m = (uint8_t)(-(int64_t)(x2 & 1ULL));
            uint8x16_t mask = vdupq_n_u8(m);
            uint8x16_t a0 = vld1q_u8(in_buf);
            uint8x16_t a1 = vld1q_u8(in_buf + 16);
            uint8x16_t b0 = vld1q_u8(in_buf + 32);
            uint8x16_t b1 = vld1q_u8(in_buf + 48);
            vst1q_u8(out_buf,      vbslq_u8(mask, b0, a0));
            vst1q_u8(out_buf + 16, vbslq_u8(mask, b1, a1));
            vst1q_u8(out_buf + 32, vbslq_u8(mask, a0, b0));
            vst1q_u8(out_buf + 48, vbslq_u8(mask, a1, b1));
            return x2 & 1ULL;
        }
        """,
    ),
    (
        "ct_cswap_32_ret0_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)x3;
            uint8_t m = (uint8_t)(-(int64_t)(x2 & 1ULL));
            uint8x16_t mask = vdupq_n_u8(m);
            uint8x16_t a0 = vld1q_u8(in_buf);
            uint8x16_t a1 = vld1q_u8(in_buf + 16);
            uint8x16_t b0 = vld1q_u8(in_buf + 32);
            uint8x16_t b1 = vld1q_u8(in_buf + 48);
            vst1q_u8(out_buf,      vbslq_u8(mask, b0, a0));
            vst1q_u8(out_buf + 16, vbslq_u8(mask, b1, a1));
            vst1q_u8(out_buf + 32, vbslq_u8(mask, a0, b0));
            vst1q_u8(out_buf + 48, vbslq_u8(mask, a1, b1));
            return 0ULL;
        }
        """,
    ),
    (
        "ct_select_buf_32_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)x3;
            uint8_t m = (uint8_t)(-(int64_t)(x2 & 1ULL));
            uint8x16_t mask = vdupq_n_u8(m);
            uint8x16_t a0 = vld1q_u8(in_buf);
            uint8x16_t a1 = vld1q_u8(in_buf + 16);
            uint8x16_t b0 = vld1q_u8(in_buf + 32);
            uint8x16_t b1 = vld1q_u8(in_buf + 48);
            vst1q_u8(out_buf,      vbslq_u8(mask, b0, a0));
            vst1q_u8(out_buf + 16, vbslq_u8(mask, b1, a1));
            return 0ULL;
        }
        """,
    ),
    (
        "ct_sbox16_48_tbl_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)x2; (void)x3;
            uint8x16_t sbox = vld1q_u8(in_buf);
            uint8x16_t mask = vdupq_n_u8(15);
            for (int k = 0; k < 3; k++) {
                uint8x16_t idx = vandq_u8(vld1q_u8(in_buf + 16 + k * 16), mask);
                vst1q_u8(out_buf + k * 16, vqtbl1q_u8(sbox, idx));
            }
            return 0ULL;
        }
        """,
    ),
    (
        "ct_is_all_zero_64_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)out_buf; (void)x2; (void)x3;
            uint8x16_t acc = vorrq_u8(
                vorrq_u8(vld1q_u8(in_buf),      vld1q_u8(in_buf + 16)),
                vorrq_u8(vld1q_u8(in_buf + 32), vld1q_u8(in_buf + 48))
            );
            return (vmaxvq_u8(acc) == 0) ? 1ULL : 0ULL;
        }
        """,
    ),
    (
        "gf256_pmull8_neon",
        """
        #include <arm_neon.h>
        #include <stdint.h>
        uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
            (void)x2; (void)x3;
            poly8x8_t a = vld1_p8((const poly8_t *)(in_buf + 0));
            poly8x8_t b = vld1_p8((const poly8_t *)(in_buf + 8));
            poly16x8_t r = vmull_p8(a, b);
            vst1q_u8(out_buf, vreinterpretq_u8_p16(r));
            return 0ULL;
        }
        """,
    ),
]

_MEM64_CT_CANDIDATES_ASM: list[tuple[str, str]] = [
    (
        "u256_add_carry_adcs",
        """
        ldp x8, x9, [x0]
        ldp x10, x11, [x0, #0x20]
        adds x8, x8, x10
        adcs x9, x9, x11
        stp x8, x9, [x1]
        ldp x8, x9, [x0, #0x10]
        ldp x10, x11, [x0, #0x30]
        adcs x8, x8, x10
        adcs x9, x9, x11
        stp x8, x9, [x1, #0x10]
        adc x0, xzr, xzr
        ret
        """,
    ),
    (
        "u256_sub_borrow_sbcs",
        """
        ldp x8, x9, [x0]
        ldp x10, x11, [x0, #0x20]
        subs x8, x8, x10
        sbcs x9, x9, x11
        stp x8, x9, [x1]
        ldp x8, x9, [x0, #0x10]
        ldp x10, x11, [x0, #0x30]
        sbcs x8, x8, x10
        sbcs x9, x9, x11
        stp x8, x9, [x1, #0x10]
        cset x0, lo
        ret
        """,
    ),
    (
        "ct_sbox16_48_tbl_compact",
        """
        ldr q0, [x0], #16
        movi.16b v1, #0xf
        mov x8, #3
    1:
        ldr q2, [x0], #16
        and.16b v2, v2, v1
        tbl.16b v2, {v0}, v2
        str q2, [x1], #16
        subs x8, x8, #1
        b.ne 1b
        mov x0, #0
        ret
        """,
    ),
    (
        "ct_verify16_umaxv4s_neon",
        """
        ldr q0, [x0]
        ldr q1, [x1]
        eor.16b v0, v0, v1
        umaxv.4s s0, v0
        fmov w8, s0
        cmp w8, #0
        csetm w0, ne
        ret
        """,
    ),
    (
        "ct_verify32_umaxv4s_neon",
        """
        ldp q0, q1, [x0]
        ldp q2, q3, [x1]
        eor.16b v0, v0, v2
        eor.16b v1, v1, v3
        orr.16b v0, v0, v1
        umaxv.4s s0, v0
        fmov w8, s0
        cmp w8, #0
        csetm w0, ne
        ret
        """,
    ),
    (
        "ct_verify64_umaxv4s_neon",
        """
        ldp q0, q1, [x0]
        ldp q2, q3, [x0, #0x20]
        ldp q4, q5, [x1]
        ldp q6, q7, [x1, #0x20]
        eor.16b v0, v0, v4
        eor.16b v1, v1, v5
        eor.16b v2, v2, v6
        eor.16b v3, v3, v7
        orr.16b v0, v0, v1
        orr.16b v2, v2, v3
        orr.16b v0, v0, v2
        umaxv.4s s0, v0
        fmov w8, s0
        cmp w8, #0
        csetm w0, ne
        ret
        """,
    ),
    (
        "secp256k1_scalar_eq_neon",
        """
        ldp q0, q1, [x0]
        ldp q2, q3, [x1]
        eor.16b v0, v0, v2
        eor.16b v1, v1, v3
        orr.16b v0, v0, v1
        umaxv.4s s0, v0
        fmov w8, s0
        cmp w8, #0
        cset w0, eq
        ret
        """,
    ),
    (
        "secp256k1_scalar_is_zero_neon",
        """
        ldp q0, q1, [x0]
        orr.16b v0, v0, v1
        umaxv.4s s0, v0
        fmov w8, s0
        cmp w8, #0
        cset w0, eq
        ret
        """,
    ),
]

# Read-Write `x0` + `x1` (`in_rw=True`) curve/field & scalar kernels (all branchless CT,
# formally proved via Z3 + Bitwuzla across all 2^512/2^640 buffer states + x2/x3).
_MEM64_RW_CANDIDATES_ASM: list[tuple[str, str]] = [
    (
        "monocypher_fe_cswap_neon",
        """
        neg w8, w2
        dup.4s v6, w8
        ldp q0, q1, [x0]
        ldr d2, [x0, #0x20]
        ldp q3, q4, [x1]
        ldr d5, [x1, #0x20]
        eor.16b v7, v0, v3
        eor.16b v16, v1, v4
        eor.8b v17, v2, v5
        and.16b v7, v7, v6
        and.16b v16, v16, v6
        and.8b v17, v17, v6
        eor.16b v0, v0, v7
        eor.16b v1, v1, v16
        eor.8b v2, v2, v17
        eor.16b v3, v3, v7
        eor.16b v4, v4, v16
        eor.8b v5, v5, v17
        stp q0, q1, [x0]
        str d2, [x0, #0x20]
        stp q3, q4, [x1]
        str d5, [x1, #0x20]
        ret
        """,
    ),
    (
        "fe_ccopy_40b_neon",
        """
        neg w8, w2
        dup.4s v4, w8
        mov.16b v5, v4
        mov.16b v6, v4
        ldp q0, q1, [x0]
        ldr d7, [x0, #0x20]
        ldp q2, q3, [x1]
        ldr d16, [x1, #0x20]
        bsl.16b v4, v2, v0
        bsl.16b v5, v3, v1
        bsl.8b v6, v16, v7
        stp q4, q5, [x0]
        str d6, [x0, #0x20]
        ret
        """,
    ),
    (
        "eddsa_trim_scalar_u64",
        """
        ldp x8, x9, [x1]
        ldp x10, x11, [x1, #0x10]
        and x8, x8, #0xfffffffffffffff8
        and x11, x11, #0x3fffffffffffffff
        orr x11, x11, #0x4000000000000000
        stp x8, x9, [x0]
        stp x10, x11, [x0, #0x10]
        ret
        """,
    ),
    (
        "secp256k1_scalar_cmov_neon",
        """
        sxtw x8, w2
        neg x8, x8
        dup.2d v4, x8
        mov.16b v5, v4
        ldp q0, q1, [x0]
        ldp q2, q3, [x1]
        bsl.16b v4, v2, v0
        bsl.16b v5, v3, v1
        stp q4, q5, [x0]
        ret
        """,
    ),
    (
        "secp256k1_fe_cmov_neon",
        """
        sxtw x8, w2
        neg x8, x8
        dup.2d v4, x8
        mov.16b v5, v4
        ldp q0, q1, [x0]
        ldp q2, q3, [x1]
        bsl.16b v4, v2, v0
        bsl.16b v5, v3, v1
        stp q4, q5, [x0]
        ldr x9, [x0, #0x20]
        ldr x10, [x1, #0x20]
        eor x10, x10, x9
        and x10, x10, x8
        eor x9, x9, x10
        str x9, [x0, #0x20]
        ret
        """,
    ),
    (
        "secp256k1_fe_add_neon",
        """
        ldp q0, q1, [x0]
        ldp q2, q3, [x1]
        add.2d v0, v0, v2
        add.2d v1, v1, v3
        stp q0, q1, [x0]
        ldr x8, [x0, #0x20]
        ldr x9, [x1, #0x20]
        add x8, x8, x9
        str x8, [x0, #0x20]
        ret
        """,
    ),
    (
        "chacha20_quarter_round_68b",
        """
        ldp w8, w9, [x0]
        ldp w10, w11, [x0, #8]
        add w8, w8, w9
        eor w11, w11, w8
        ror w11, w11, #16
        add w10, w10, w11
        eor w9, w9, w10
        ror w9, w9, #20
        add w8, w8, w9
        eor w11, w11, w8
        ror w11, w11, #24
        add w10, w10, w11
        eor w9, w9, w10
        ror w9, w9, #25
        stp w8, w9, [x0]
        stp w10, w11, [x0, #8]
        ret
        """,
    ),
    (
        "chacha20_rounds_scalar_zerostack_4way",
        """
        ldp w2, w3, [x1]
        ldp w4, w5, [x1, #8]
        ldp w6, w7, [x1, #16]
        ldp w8, w9, [x1, #24]
        ldp w10, w11, [x1, #32]
        ldp w12, w13, [x1, #40]
        ldp w14, w15, [x1, #48]
        ldp w16, w1, [x1, #56]
        mov w17, #10
1:
        add w2, w2, w6
        add w3, w3, w7
        add w4, w4, w8
        add w5, w5, w9
        eor w14, w14, w2
        eor w15, w15, w3
        eor w16, w16, w4
        eor w1, w1, w5
        ror w14, w14, #16
        ror w15, w15, #16
        ror w16, w16, #16
        ror w1, w1, #16
        add w10, w10, w14
        add w11, w11, w15
        add w12, w12, w16
        add w13, w13, w1
        eor w6, w6, w10
        eor w7, w7, w11
        eor w8, w8, w12
        eor w9, w9, w13
        ror w6, w6, #20
        ror w7, w7, #20
        ror w8, w8, #20
        ror w9, w9, #20
        add w2, w2, w6
        add w3, w3, w7
        add w4, w4, w8
        add w5, w5, w9
        eor w14, w14, w2
        eor w15, w15, w3
        eor w16, w16, w4
        eor w1, w1, w5
        ror w14, w14, #24
        ror w15, w15, #24
        ror w16, w16, #24
        ror w1, w1, #24
        add w10, w10, w14
        add w11, w11, w15
        add w12, w12, w16
        add w13, w13, w1
        eor w6, w6, w10
        eor w7, w7, w11
        eor w8, w8, w12
        eor w9, w9, w13
        ror w6, w6, #25
        ror w7, w7, #25
        ror w8, w8, #25
        ror w9, w9, #25

        add w2, w2, w7
        add w3, w3, w8
        add w4, w4, w9
        add w5, w5, w6
        eor w1, w1, w2
        eor w14, w14, w3
        eor w15, w15, w4
        eor w16, w16, w5
        ror w1, w1, #16
        ror w14, w14, #16
        ror w15, w15, #16
        ror w16, w16, #16
        add w12, w12, w1
        add w13, w13, w14
        add w10, w10, w15
        add w11, w11, w16
        eor w7, w7, w12
        eor w8, w8, w13
        eor w9, w9, w10
        eor w6, w6, w11
        ror w7, w7, #20
        ror w8, w8, #20
        ror w9, w9, #20
        ror w6, w6, #20
        add w2, w2, w7
        add w3, w3, w8
        add w4, w4, w9
        add w5, w5, w6
        eor w1, w1, w2
        eor w14, w14, w3
        eor w15, w15, w4
        eor w16, w16, w5
        ror w1, w1, #24
        ror w14, w14, #24
        ror w15, w15, #24
        ror w16, w16, #24
        add w12, w12, w1
        add w13, w13, w14
        add w10, w10, w15
        add w11, w11, w16
        eor w7, w7, w12
        eor w8, w8, w13
        eor w9, w9, w10
        eor w6, w6, w11
        ror w7, w7, #25
        ror w8, w8, #25
        ror w9, w9, #25
        ror w6, w6, #25

        subs w17, w17, #1
        b.ne 1b
        stp w2, w3, [x0]
        stp w4, w5, [x0, #8]
        stp w6, w7, [x0, #16]
        stp w8, w9, [x0, #24]
        stp w10, w11, [x0, #32]
        stp w12, w13, [x0, #40]
        stp w14, w15, [x0, #48]
        stp w16, w1, [x0, #56]
        ret
        """,
    ),
    (
        "chacha20_rounds_neon_loop",
        """
        ldp q0, q1, [x1]
        ldp q2, q3, [x1, #32]
        mov w8, #10
1:
        add.4s v0, v0, v1
        eor.16b v3, v3, v0
        rev32.8h v3, v3
        add.4s v2, v2, v3
        eor.16b v1, v1, v2
        shl.4s v4, v1, #12
        sri.4s v4, v1, #20
        add.4s v0, v0, v4
        eor.16b v3, v3, v0
        shl.4s v5, v3, #8
        sri.4s v5, v3, #24
        add.4s v2, v2, v5
        eor.16b v1, v4, v2
        shl.4s v4, v1, #7
        sri.4s v4, v1, #25

        ext.16b v1, v4, v4, #4
        ext.16b v2, v2, v2, #8
        ext.16b v3, v5, v5, #12

        add.4s v0, v0, v1
        eor.16b v3, v3, v0
        rev32.8h v3, v3
        add.4s v2, v2, v3
        eor.16b v1, v1, v2
        shl.4s v4, v1, #12
        sri.4s v4, v1, #20
        add.4s v0, v0, v4
        eor.16b v3, v3, v0
        shl.4s v5, v3, #8
        sri.4s v5, v3, #24
        add.4s v2, v2, v5
        eor.16b v1, v4, v2
        shl.4s v4, v1, #7
        sri.4s v4, v1, #25

        ext.16b v1, v4, v4, #12
        ext.16b v2, v2, v2, #8
        ext.16b v3, v5, v5, #4

        subs w8, w8, #1
        b.ne 1b
        stp q0, q1, [x0]
        stp q2, q3, [x0, #32]
        ret
        """,
    ),
]

# 3-buffer (`x0` RW + `x1` RO + `x2` RO, `in_rw=True, x2_is_buf=True`) crypto primitives:
# Monocypher AEAD context init (NEON 328B->28B / 336B->36B) & 256-bit multi-limb field math.
_MEM64_RW3_CANDIDATES_ASM: list[tuple[str, str]] = [
    (
        "monocypher_aead_init_djb_neon",
        """
        ldp q0, q1, [x1]
        ldr x8, [x2]
        str xzr, [x0]
        stur q0, [x0, #8]
        stur q1, [x0, #24]
        str x8, [x0, #40]
        ret
        """,
    ),
    (
        "monocypher_aead_init_ietf_neon",
        """
        ldp q0, q1, [x1]
        ldr w8, [x2]
        ldur x9, [x2, #4]
        lsl x8, x8, #32
        str x8, [x0]
        stur q0, [x0, #8]
        stur q1, [x0, #24]
        str x9, [x0, #40]
        ret
        """,
    ),
    (
        "u256_add_3buf_adds_adcs",
        """
        ldp x8, x9, [x1]
        ldp x10, x11, [x2]
        adds x8, x8, x10
        adcs x9, x9, x11
        stp x8, x9, [x0]
        ldp x8, x9, [x1, #16]
        ldp x10, x11, [x2, #16]
        adcs x8, x8, x10
        adcs x9, x9, x11
        stp x8, x9, [x0, #16]
        cset x0, hs
        ret
        """,
    ),
    (
        "u256_sub_3buf_subs_sbcs",
        """
        ldp x8, x9, [x1]
        ldp x10, x11, [x2]
        subs x8, x8, x10
        sbcs x9, x9, x11
        stp x8, x9, [x0]
        ldp x8, x9, [x1, #16]
        ldp x10, x11, [x2, #16]
        sbcs x8, x8, x10
        sbcs x9, x9, x11
        stp x8, x9, [x0, #16]
        cset x0, lo
        ret
        """,
    ),
]

# Scalar FEAT_DIT constant-time mask/select superopt patterns (Mbed-TLS / BoringSSL idioms)
_SCALAR_CT_SUPEROPT_ASM: list[tuple[str, str]] = [
    ("ct_u32_lt_mask64_csetm", "cmp w0, w1\ncsetm x0, lo\nret"),
    ("ct_u32_lt_mask32_csetm", "cmp w0, w1\ncsetm w0, lo\nret"),
    ("ct_u64_lt_mask_csetm", "cmp x0, x1\ncsetm x0, lo\nret"),
    ("ct_u32_eq_mask32_csetm", "cmp w0, w1\ncsetm w0, eq\nret"),
    ("ct_u32_eq_mask64_csetm", "cmp w0, w1\ncsetm x0, eq\nret"),
    ("ct_u64_eq_mask_csetm", "cmp x0, x1\ncsetm x0, eq\nret"),
    ("ct_u32_if_bic_orr", "and w8, w1, w0\nbic w9, w2, w0\norr w0, w8, w9\nret"),
    ("ct_u64_if_bic_orr", "and x8, x1, x0\nbic x9, x2, x0\norr x0, x8, x9\nret"),
    ("ct_u32_bool_mask64_csetm", "cmp w0, #0\ncsetm x0, ne\nret"),
    ("ct_u32_bool_mask32_csetm", "cmp w0, #0\ncsetm w0, ne\nret"),
]


def _assemble_arm64_snippet(asm_body: str) -> bytes:
    import subprocess
    import tempfile
    from pathlib import Path
    from cryptogate.engine import extract_obj_symbols

    from verifier.toolchain import find_clang, toolchain_env

    with tempfile.TemporaryDirectory() as td:
        s_p, o_p = Path(td) / "cand.s", Path(td) / "cand.o"
        s_p.write_text(f".text\n.global _fn\n.p2align 2\n_fn:\n{asm_body}\n")
        subprocess.check_call(
            [find_clang(), "-arch", "arm64", "-mcpu=apple-m1", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=toolchain_env(),
        )
        return next(iter(extract_obj_symbols(o_p).values()))


_COMPILED_SCALAR_CACHE: list[tuple[str, bytes]] | None = None
_COMPILED_SCALAR_SUPEROPT_CACHE: list[tuple[str, bytes]] | None = None
_COMPILED_MEM64_CACHE: list[tuple[str, bytes]] | None = None
_COMPILED_MEM64_RW_CACHE: list[tuple[str, bytes]] | None = None
_COMPILED_MEM64_RW3_CACHE: list[tuple[str, bytes]] | None = None


def _get_scalar_bank() -> list[tuple[str, bytes]]:
    global _COMPILED_SCALAR_CACHE
    if _COMPILED_SCALAR_CACHE is None:
        hdr = "#include <stdint.h>\n"
        _COMPILED_SCALAR_CACHE = [
            (nm, compile_c_to_arm64_bytes(hdr + src, opt="-O2"))
            for nm, src in _SCALAR_CT_CANDIDATES_C
        ]
    return _COMPILED_SCALAR_CACHE


def _get_scalar_superopt_bank() -> list[tuple[str, bytes]]:
    global _COMPILED_SCALAR_SUPEROPT_CACHE
    if _COMPILED_SCALAR_SUPEROPT_CACHE is None:
        _COMPILED_SCALAR_SUPEROPT_CACHE = [
            (nm, _assemble_arm64_snippet(body)) for nm, body in _SCALAR_CT_SUPEROPT_ASM
        ]
    return _COMPILED_SCALAR_SUPEROPT_CACHE


def _get_mem64_bank() -> list[tuple[str, bytes]]:
    global _COMPILED_MEM64_CACHE
    if _COMPILED_MEM64_CACHE is None:
        bank = [
            (nm, compile_c_to_arm64_bytes(src, opt="-O2", extra_flags=("-mcpu=apple-m1",)))
            for nm, src in _MEM64_CT_CANDIDATES_C
        ]
        bank.extend((nm, _assemble_arm64_snippet(body)) for nm, body in _MEM64_CT_CANDIDATES_ASM)
        _COMPILED_MEM64_CACHE = bank
    return _COMPILED_MEM64_CACHE


def _get_mem64_rw_bank() -> list[tuple[str, bytes]]:
    global _COMPILED_MEM64_RW_CACHE
    if _COMPILED_MEM64_RW_CACHE is None:
        _COMPILED_MEM64_RW_CACHE = [
            (nm, _assemble_arm64_snippet(body)) for nm, body in _MEM64_RW_CANDIDATES_ASM
        ]
    return _COMPILED_MEM64_RW_CACHE


def _get_mem64_rw3_bank() -> list[tuple[str, bytes]]:
    global _COMPILED_MEM64_RW3_CACHE
    if _COMPILED_MEM64_RW3_CACHE is None:
        _COMPILED_MEM64_RW3_CACHE = [
            (nm, _assemble_arm64_snippet(body)) for nm, body in _MEM64_RW3_CANDIDATES_ASM
        ]
    return _COMPILED_MEM64_RW3_CACHE


def repair_leaky_kernel(
    leaky_raw: bytes,
    abi: str = "mem64",
    name: str = "leaky_kernel",
    run_dudect: bool = True,
    dudect_rounds: int = 160,
    secret_x2: bool = False,
    custom_candidates: list[tuple[str, bytes]] | None = None,
    alias_mode: str = "partitions",
) -> dict[str, Any]:
    """Diagnose a leaky ARM64 kernel and synthesize + certify a formally equivalent CT replacement."""
    t0 = time.perf_counter()
    abi = abi.lower().strip()

    # Step 1: Audit the original leaky kernel
    before_cert = audit_kernel(
        leaky_raw,
        abi=abi,
        ref_raw=None,
        name=f"{name}_before",
        run_dudect=run_dudect,
        dudect_rounds=dudect_rounds,
        secret_x2=secret_x2,
    )
    if before_cert["certified"]:
        return {
            "name": name,
            "abi": abi,
            "repaired": False,
            "already_certified": True,
            "before": before_cert,
            "after": before_cert,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # Step 2: Fast Apple Silicon MAP_JIT screening across CT synthesis bank
    if abi == "scalar":
        bank = list(custom_candidates or []) + _get_scalar_bank()
        pool_s = ARM64VerifierPool(num_workers=1)
        matched_cands: list[tuple[str, bytes]] = []
        try:
            vecs = _default_scalar_vectors()
            rb = pool_s.verify_one(leaky_raw.hex(), vecs, expected=None, bench_iters=1500, return_outputs=True)
            if not rb.ok or rb.crashed or rb.outputs is None:
                return {
                    "name": name,
                    "abi": abi,
                    "repaired": False,
                    "status": "reference_jit_failed",
                    "before": before_cert,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            for cand_name, cand_raw in bank:
                rc = pool_s.verify_one(cand_raw.hex(), vecs, expected=rb.outputs, bench_iters=100)
                if rc.ok and not rc.crashed and rc.passed == rc.total:
                    matched_cands.append((cand_name, cand_raw))
        finally:
            pool_s.close()

        for cand_name, cand_raw in matched_cands:
            z3_br = prove_scalar_branched_equiv_z3(leaky_raw, cand_raw, timeout_ms=4000)
            if not z3_br.get("proved_equiv"):
                continue
            after_cert = audit_kernel(
                cand_raw,
                abi="scalar",
                ref_raw=None,  # branched ref proved via prove_scalar_branched_equiv_z3
                name=f"{name}_repaired_{cand_name}",
                run_dudect=run_dudect,
                dudect_rounds=dudect_rounds,
            )
            # Attach the formal 2^384 branched-ref -> CT equivalence proof & speedup
            after_cert["layers"]["layer3_z3_equiv"] = {"checked": True, **z3_br}
            after_cert["ref_bytes"] = len(leaky_raw)
            after_cert["size_delta_pct"] = round((len(cand_raw) - len(leaky_raw)) / len(leaky_raw) * 100.0, 1)
            ref_ns = before_cert["layers"]["layer2_silicon_dudect"].get("cand_ns")
            cand_ns = after_cert["layers"]["layer2_silicon_dudect"].get("cand_ns")
            if ref_ns and cand_ns and cand_ns > 0:
                after_cert["layers"]["layer2_silicon_dudect"]["ref_ns"] = ref_ns
                after_cert["layers"]["layer2_silicon_dudect"]["speedup_x"] = round(ref_ns / cand_ns, 2)
            if after_cert["certified"]:
                return {
                    "name": name,
                    "abi": abi,
                    "repaired": True,
                    "strategy": cand_name,
                    "before": before_cert,
                    "after": after_cert,
                    "repaired_hex": cand_raw.hex(),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

    elif abi == "mem64":
        bank = list(custom_candidates or []) + _get_mem64_bank()
        pool_m = ExtendedVerifierPool(num_workers=1)
        try:
            vecs = default_mem64_vectors(12)
            rb = pool_m.verify_mem64(leaky_raw.hex(), vecs, bench_iters=1000, return_outputs=True)
            if not rb.ok or rb.crashed or rb.outputs is None:
                return {
                    "name": name,
                    "abi": abi,
                    "repaired": False,
                    "status": "reference_jit_failed",
                    "before": before_cert,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            matched_cands = []
            for cand_name, cand_raw in bank:
                rc = pool_m.verify_mem64(cand_raw.hex(), vecs, expected=rb.outputs, bench_iters=100)
                if rc.ok and not rc.crashed and rc.passed == rc.total:
                    matched_cands.append((cand_name, cand_raw))

            for cand_name, cand_raw in matched_cands:
                after_cert = audit_kernel(
                    cand_raw,
                    abi="mem64",
                    ref_raw=leaky_raw,
                    name=f"{name}_repaired_{cand_name}",
                    run_dudect=run_dudect,
                    dudect_rounds=dudect_rounds,
                    secret_x2=secret_x2,
                    alias_mode=alias_mode,
                    ext_pool=pool_m,
                )
                if after_cert["certified"]:
                    return {
                        "name": name,
                        "abi": abi,
                        "repaired": True,
                        "strategy": cand_name,
                        "before": before_cert,
                        "after": after_cert,
                        "repaired_hex": cand_raw.hex(),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }
        finally:
            pool_m.close()

    return {
        "name": name,
        "abi": abi,
        "repaired": False,
        "status": "no_verified_ct_candidate_found",
        "before": before_cert,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
