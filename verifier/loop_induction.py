"""Sound Lockstep Loop-Induction Prover for ARM64 Fixed-Trip Cryptographic Loops.

Monolithically unrolling a 20-round cryptographic permutation (e.g. ChaCha20
`K=10` double-rounds, Salsa20 `K=10` double-rounds) into a single `QF_BV`
formula is intentionally intractable for SAT/SMT solvers.

Instead, for two functions `base` and `cand` sharing a canonical fixed-trip
loop structure `P -> (L)^K -> E`, we prove full `K`-iteration equivalence over
all `2^512` 64-byte inputs by discharging four sound Z3 obligations:

  1. Structural Lockstep Decomposition:
     Both `base` and `cand` have exactly one branch: a backward `b.ne <hdr>`
     preceded by `subs <cnt>, <cnt>, #1`, initialized in the prologue by
     `mov/movz <cnt>, #K` with identical `K_base == K_cand >= 1`. The loop body
     performs zero memory accesses, zero calls, zero writes to `<cnt>`, and
     never reads `NZCV` flags before defining them.
  2. Exact State-Bijection Base Case (`K = 0`, Z3 `UNSAT`):
     Prologue `P` reads only the 64-byte state `S` (zero buffer writes),
     epilogue `E` writes only the 64-byte state `S` (zero buffer reads), and
     `∀ S ∈ {0,1}^512. E(P(S)) == S` for both `base` and `cand`.
  3. Loop-Closure / No-Hidden-State Invariant (Z3 `UNSAT` for both):
     For every live-in register `r ∈ live_in(L) \\ {cnt}`, running one body
     step `st_L = L(P(S))`, storing `M_1 = E(st_L)`, and reloading
     `st_reloaded = P(M_1)` reproduces the exact register state:
     `∀ S. st_L[r] == st_reloaded[r]`. This mathematically proves no hidden
     cross-iteration register or scratch state can leak across iterations, so
     `E(L^K(P(S))) == F^K(S)` where `F(S) = E(L(P(S)))`.
  4. Single-Step Inductive Equivalence (`K = 1`, Z3 `UNSAT` + optional Bitwuzla):
     `∀ S ∈ {0,1}^512. F_base(S) == F_cand(S)` (plus matching `x0` return,
     preserved callee-saved registers & `sp`, memory bounds, and static CT).

By mathematical induction on `k = 1..K`, obligations (1)–(4) imply exact
bit-for-bit equivalence of the full `K`-iteration binaries for all `2^512` inputs.
"""

from __future__ import annotations

import re
import struct
import time
from dataclasses import dataclass
from typing import Any

import z3

from verifier.mem_lifter import (
    BUF_SIZE,
    IN_BASE,
    OUT_BASE,
    SP_SIZE,
    SP_TOP,
    _bv,
    _eval_mem64_paths,
    _extract_in_bytes,
    _extract_out_bytes,
    _parse_gpreg,
    _parse_imm,
    _parse_vreg,
    _split_top_args,
    disassemble_with_addrs,
    prove_mem64_equiv_z3,
)

MEM_MNEM_PREFIXES = ("ldr", "ldp", "ldur", "ldpsw", "ld1", "str", "stp", "stur", "st1")
BRANCH_MNEMS = ("b", "bl", "blr", "br", "cbz", "cbnz", "tbz", "tbnz")
FLAG_READ_MNEMS = ("csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "adc", "adcs", "sbc", "sbcs")
FLAG_WRITE_MNEMS = ("adds", "subs", "ands", "bics", "cmp", "cmn", "tst", "adcs", "sbcs")


@dataclass
class FixedTripLoop:
    trip_count: int
    cnt_reg_idx: int
    cnt_bits: int
    mov_idx: int
    hdr_idx: int
    subs_idx: int
    be_idx: int
    prologue_raw: bytes
    body_raw: bytes
    epilogue_raw: bytes
    one_iter_raw: bytes
    zero_iter_raw: bytes
    dis: list[tuple[int, str]]


def _encode_movz_imm1(reg_idx: int, bits: int) -> bytes:
    """Encode ARM64 `movz wN/xN, #1` (sf=1 for 64-bit, sf=0 for 32-bit, hw=0, imm16=1)."""
    sf = 1 if bits == 64 else 0
    word = (sf << 31) | (0b10 << 29) | (0b100101 << 23) | (0 << 21) | (1 << 5) | (reg_idx & 0x1F)
    return struct.pack("<I", word)


def _body_reads_flags_before_write(body_dis: list[tuple[int, str]]) -> bool:
    flags_defined = False
    for _, insn in body_dis:
        mnem = insn.split(None, 1)[0].lower()
        base = mnem.split(".")[0]
        if base in FLAG_READ_MNEMS or mnem.startswith("b."):
            if not flags_defined:
                return True
        if base in FLAG_WRITE_MNEMS:
            flags_defined = True
    return False


def _collect_body_read_regs(body_dis: list[tuple[int, str]]) -> tuple[set[int], set[int]]:
    """Conservatively collect GPRs and VREGs read anywhere in `body_dis` before unconditional overwrite."""
    written_g: set[int] = set()
    written_v: set[int] = set()
    live_g: set[int] = set()
    live_v: set[int] = set()

    for _, insn in body_dis:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        base = mnem.split(".")[0]
        ops = _split_top_args(parts[1]) if len(parts) > 1 else []
        if not ops:
            continue

        # Destination operand is ops[0] for all non-memory pure ALU/NEON instructions.
        # Note: `sli`, `sri`, `bsl`, `bit`, `bif`, `movk`, `ins` ALSO read ops[0]!
        reads_dst = base in ("sli", "sri", "bsl", "bit", "bif", "movk", "ins", "mla", "mls", "usra", "ssra")
        if base == "mov" and "." in mnem and "[" in ops[0]:
            reads_dst = True

        src_ops = ops if reads_dst else ops[1:]
        for op in src_ops:
            t = op.strip().lower()
            if not t or t.startswith("#"):
                continue
            if re.match(r"^[xw](\d+|zr)$", t):
                r, _ = _parse_gpreg(t)
                if r < 31 and r not in written_g:
                    live_g.add(r)
            elif re.match(r"^[vqdshb]\d+", t):
                vr, _, _ = _parse_vreg(t)
                if vr not in written_v:
                    live_v.add(vr)

        dst = ops[0].strip().lower()
        if not reads_dst:
            if re.match(r"^[xw](\d+|zr)$", dst):
                r, _ = _parse_gpreg(dst)
                if r < 31:
                    written_g.add(r)
            elif re.match(r"^[vqdshb]\d+", dst):
                vr, _, _ = _parse_vreg(dst)
                written_v.add(vr)

    return live_g, live_v


def extract_fixed_trip_loop(raw: bytes) -> FixedTripLoop | None:
    """Decompose a single fixed-trip-count `P -> (L)^K -> E` ARM64 loop, or return None."""
    if not raw or len(raw) % 4 != 0 or len(raw) < 20:
        return None
    dis = disassemble_with_addrs(raw)
    if not dis or dis[-1][1].strip().lower() != "ret":
        return None
    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}

    branches: list[tuple[int, str, str]] = []
    for i, (_, insn) in enumerate(dis):
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        if mnem in BRANCH_MNEMS or mnem.startswith("b."):
            branches.append((i, mnem, parts[1] if len(parts) > 1 else ""))

    if len(branches) != 1:
        return None
    be_idx, be_mnem, be_arg = branches[0]
    if be_mnem != "b.ne" or be_idx < 2:
        return None

    m_tgt = re.search(r"0x([0-9a-fA-F]+)", be_arg)
    if not m_tgt:
        return None
    tgt_addr = int(m_tgt.group(1), 16)
    if tgt_addr not in addr_to_idx:
        return None
    hdr_idx = addr_to_idx[tgt_addr]
    if not (1 <= hdr_idx < be_idx - 1):
        return None

    # Check `subs <cnt>, <cnt>, #1` immediately before `b.ne`
    subs_idx = be_idx - 1
    subs_parts = dis[subs_idx][1].split(None, 1)
    if subs_parts[0].lower() != "subs" or len(subs_parts) < 2:
        return None
    subs_ops = _split_top_args(subs_parts[1])
    if len(subs_ops) != 3:
        return None
    try:
        rd_c, bits_c = _parse_gpreg(subs_ops[0])
        rn_c, _ = _parse_gpreg(subs_ops[1])
        dec_imm = _parse_imm(subs_ops[2])
    except Exception:
        return None
    if rd_c != rn_c or rd_c >= 31 or dec_imm != 1:
        return None

    # Verify loop body [hdr_idx, subs_idx) has ZERO memory accesses, ZERO counter writes,
    # and ZERO flag reads before flag writes.
    body_dis = dis[hdr_idx:subs_idx]
    if not body_dis:
        return None
    if _body_reads_flags_before_write(body_dis):
        return None

    for _, insn in body_dis:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        if mnem.startswith(MEM_MNEM_PREFIXES) or mnem in ("ret", "svc", "brk", "adr", "adrp"):
            return None
        ops = _split_top_args(parts[1]) if len(parts) > 1 else []
        if ops:
            dst = ops[0].strip().lower()
            if re.match(r"^[xw]\d+$", dst):
                r_dst, _ = _parse_gpreg(dst)
                if r_dst == rd_c:
                    return None

    # Find constant loop-count initialization `mov/movz <cnt>, #K` in prologue [0, hdr_idx)
    mov_idx: int | None = None
    mov_bits = bits_c
    trip_count: int | None = None
    for i in range(hdr_idx):
        parts = dis[i][1].split(None, 1)
        mnem = parts[0].lower()
        ops = _split_top_args(parts[1]) if len(parts) > 1 else []
        if not ops:
            continue
        dst = ops[0].strip().lower()
        if re.match(r"^[xw]\d+$", dst):
            r_dst, b_dst = _parse_gpreg(dst)
            if r_dst == rd_c:
                if mnem in ("mov", "movz") and len(ops) == 2 and ops[1].strip().startswith("#"):
                    try:
                        val = _parse_imm(ops[1])
                    except Exception:
                        return None
                    mov_idx = i
                    mov_bits = b_dst
                    trip_count = val
                else:
                    # Counter overwritten by non-constant instruction after mov
                    mov_idx = None
                    trip_count = None

    if mov_idx is None or trip_count is None or not (1 <= trip_count <= 1024):
        return None

    # Patch `mov <cnt>, #K` -> `mov <cnt>, #1` to produce exact 1-iteration witness
    one_buf = bytearray(raw)
    one_buf[mov_idx * 4 : mov_idx * 4 + 4] = _encode_movz_imm1(rd_c, mov_bits)

    prologue_raw = raw[: hdr_idx * 4]
    body_raw = raw[hdr_idx * 4 : subs_idx * 4]
    epilogue_raw = raw[(be_idx + 1) * 4 :]
    zero_iter_raw = prologue_raw + epilogue_raw

    return FixedTripLoop(
        trip_count=trip_count,
        cnt_reg_idx=rd_c,
        cnt_bits=mov_bits,
        mov_idx=mov_idx,
        hdr_idx=hdr_idx,
        subs_idx=subs_idx,
        be_idx=be_idx,
        prologue_raw=prologue_raw,
        body_raw=body_raw,
        epilogue_raw=epilogue_raw,
        one_iter_raw=bytes(one_buf),
        zero_iter_raw=zero_iter_raw,
        dis=dis,
    )


def _check_prologue_epilogue_purity(loop: FixedTripLoop) -> tuple[bool, str, str]:
    """Verify prologue only reads from one buffer (no writes to x0/x1) and epilogue only writes one buffer.

    Returns `(ok, src_role, dst_role)` where roles are `"x0"` or `"x1"`.
    """
    src_regs: set[str] = set()
    dst_regs: set[str] = set()
    for _, insn in loop.dis[: loop.hdr_idx]:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        ops = parts[1].lower() if len(parts) > 1 else ""
        if mnem.startswith(("str", "stp", "stur", "st1")):
            if "[sp" not in ops:
                return False, "", ""
        elif mnem.startswith(("ldr", "ldp", "ldur", "ldpsw", "ld1")):
            if "[x0" in ops:
                src_regs.add("x0")
            elif "[x1" in ops:
                src_regs.add("x1")
            elif "[sp" not in ops:
                return False, "", ""

    for _, insn in loop.dis[loop.be_idx + 1 :]:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        ops = parts[1].lower() if len(parts) > 1 else ""
        if mnem.startswith(("ldr", "ldp", "ldur", "ldpsw", "ld1")):
            if "[sp" not in ops:
                return False, "", ""
        elif mnem.startswith(("str", "stp", "stur", "st1")):
            if "[x0" in ops:
                dst_regs.add("x0")
            elif "[x1" in ops:
                dst_regs.add("x1")
            elif "[sp" not in ops:
                return False, "", ""

    if len(src_regs) != 1 or len(dst_regs) != 1:
        return False, "", ""
    return True, next(iter(src_regs)), next(iter(dst_regs))


def _check_single_loop_closure_and_bijection(
    loop: FixedTripLoop,
    *,
    src_role: str,
    dst_role: str,
    in_rw: bool,
    timeout_ms: int = 4000,
) -> tuple[bool, str]:
    """Verify Obligations (2) & (3) for one loop:
      - `∀ S. E(P(S)) == S` (exact 64B state bijection)
      - `∀ S, ∀ r ∈ live_in(L)\\{cnt}. st_L[r] == st_reloaded[r]` (no hidden loop state)
    """
    state_in = [z3.BitVec(f"S_{i}", 8) for i in range(BUF_SIZE)]
    other_init = [z3.BitVec(f"O_{i}", 8) for i in range(BUF_SIZE)]
    x2_sym = z3.BitVec("ind_x2", 64)
    x3_sym = z3.BitVec("ind_x3", 64)

    # In mem_lifter: x0 = IN_BASE, x1 = OUT_BASE.
    if src_role == "x1" and dst_role == "x0":
        in_bytes_0 = list(other_init)
        out_bytes_0 = list(state_in)
    elif src_role == "x0" and dst_role == "x1":
        in_bytes_0 = list(state_in)
        out_bytes_0 = list(other_init)
    elif src_role == "x0" and dst_role == "x0":
        in_bytes_0 = list(state_in)
        out_bytes_0 = list(other_init)
    else:
        return False, f"unsupported_io_roles:{src_role}->{dst_role}"

    def extract_dst(st: Any) -> list[Any]:
        return _extract_in_bytes(st) if dst_role == "x0" else _extract_out_bytes(st)

    # 1. Run Prologue P(S)
    res_p = _eval_mem64_paths(
        loop.prologue_raw,
        in_bytes_0,
        out_bytes_0,
        x2_sym,
        x3_sym,
        uninit_tag="p0",
        in_rw=in_rw,
        allow_fallthrough=True,
    )
    if res_p["truncated"] or len(res_p["paths"]) != 1:
        return False, "prologue_non_single_path"
    st_p = res_p["paths"][0]
    if res_p["secret_branch"] or res_p["secret_mem_addr"]:
        return False, "prologue_not_ct"

    # 2. Check Base Case: E(P(S)) == S (and stack pointer restored)
    res_z = _eval_mem64_paths(
        loop.zero_iter_raw,
        in_bytes_0,
        out_bytes_0,
        x2_sym,
        x3_sym,
        uninit_tag="z0",
        in_rw=in_rw,
    )
    if res_z["truncated"] or len(res_z["paths"]) != 1:
        return False, "zero_iter_non_single_path"
    st_z = res_z["paths"][0]
    dst_z = extract_dst(st_z)

    s_bij = z3.Solver()
    s_bij.set("timeout", timeout_ms)
    bij_diffs = [dst_z[i] != state_in[i] for i in range(BUF_SIZE)]
    bij_diffs.append(st_z.x[32] != _bv(SP_TOP, 64))
    s_bij.add(z3.Or(*bij_diffs))
    if s_bij.check() != z3.unsat:
        return False, "state_bijection_failed"

    # 3. Run Body L on st_p (with fresh symbolic flags so body cannot rely on prologue flags!)
    fresh_flags = (z3.Bool("bN"), z3.Bool("bZ"), z3.Bool("bC"), z3.Bool("bV"))
    res_l = _eval_mem64_paths(
        loop.body_raw,
        st_p.in_bytes,
        st_p.out_bytes,
        x2_sym,
        x3_sym,
        uninit_tag="l0",
        in_rw=in_rw,
        init_x_override=st_p.x,
        init_v_override=st_p.v,
        init_flags_override=fresh_flags,
        init_stack_override=st_p.stack_bytes,
        allow_fallthrough=True,
    )
    if res_l["truncated"] or len(res_l["paths"]) != 1:
        return False, "body_non_single_path"
    st_l = res_l["paths"][0]

    # 4. Run Epilogue E on st_l -> M_1
    res_e = _eval_mem64_paths(
        loop.epilogue_raw,
        st_l.in_bytes,
        st_l.out_bytes,
        x2_sym,
        x3_sym,
        uninit_tag="e0",
        in_rw=in_rw,
        init_x_override=st_l.x,
        init_v_override=st_l.v,
        init_flags_override=(st_l.flag_n, st_l.flag_z, st_l.flag_c, st_l.flag_v),
        init_stack_override=st_l.stack_bytes,
    )
    if res_e["truncated"] or len(res_e["paths"]) != 1:
        return False, "epilogue_non_single_path"
    st_e = res_e["paths"][0]
    m1 = extract_dst(st_e)

    # 5. Reload M_1 through Prologue P(M_1) with fresh uninitialized scratch regs `p1`!
    if src_role == "x1":
        re_in, re_out = list(other_init), list(m1)
    else:
        re_in, re_out = list(m1), list(other_init)
    res_re = _eval_mem64_paths(
        loop.prologue_raw,
        re_in,
        re_out,
        x2_sym,
        x3_sym,
        uninit_tag="p1",
        in_rw=in_rw,
        allow_fallthrough=True,
    )
    if res_re["truncated"] or len(res_re["paths"]) != 1:
        return False, "reload_non_single_path"
    st_re = res_re["paths"][0]

    # 6. Check Loop-Closure: every live-in register of L (other than cnt_reg) matches st_reloaded!
    live_g, live_v = _collect_body_read_regs(loop.dis[loop.hdr_idx : loop.subs_idx])
    live_g.discard(loop.cnt_reg_idx)

    # Determine whether each live GPR is read as 32-bit only or 64-bit in the body
    body_text = "\n".join(insn.lower() for _, insn in loop.dis[loop.hdr_idx : loop.subs_idx])
    closure_diffs: list[Any] = []
    for r in sorted(live_g):
        uses_64 = bool(re.search(rf"\bx{r}\b", body_text))
        if uses_64:
            closure_diffs.append(st_l.x[r] != st_re.x[r])
        else:
            closure_diffs.append(z3.Extract(31, 0, st_l.x[r]) != z3.Extract(31, 0, st_re.x[r]))
    for v in sorted(live_v):
        closure_diffs.append(st_l.v[v] != st_re.v[v])
    # Also ensure SP after body matches SP after prologue
    closure_diffs.append(st_l.x[32] != st_re.x[32])

    if closure_diffs:
        s_cls = z3.Solver()
        s_cls.set("timeout", timeout_ms)
        s_cls.add(z3.Or(*closure_diffs))
        if s_cls.check() != z3.unsat:
            return False, "loop_closure_hidden_state_detected"

    return True, "ok"


def prove_mem64_loop_inductive_equiv_z3(
    base_raw: bytes,
    cand_raw: bytes,
    *,
    in_rw: bool = True,
    timeout_ms: int = 15000,
    return_smt2: bool = False,
) -> dict[str, Any]:
    """Formally prove full `K`-iteration equivalence of two fixed-trip ARM64 loops via sound induction."""
    t0 = time.perf_counter()
    loop_b = extract_fixed_trip_loop(base_raw)
    loop_c = extract_fixed_trip_loop(cand_raw)
    if loop_b is None or loop_c is None:
        return {
            "available": True,
            "proved_equiv": False,
            "status": "not_canonical_fixed_trip_loop",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if loop_b.trip_count != loop_c.trip_count:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"trip_count_mismatch:{loop_b.trip_count}!={loop_c.trip_count}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ok_pb, src_b, dst_b = _check_prologue_epilogue_purity(loop_b)
    ok_pc, src_c, dst_c = _check_prologue_epilogue_purity(loop_c)
    if not (ok_pb and ok_pc) or src_b != src_c or dst_b != dst_c:
        return {
            "available": True,
            "proved_equiv": False,
            "status": "prologue_epilogue_io_mismatch",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    eff_in_rw = in_rw or (dst_b == "x0")

    ok_cb, why_cb = _check_single_loop_closure_and_bijection(
        loop_b, src_role=src_b, dst_role=dst_b, in_rw=eff_in_rw, timeout_ms=min(5000, timeout_ms)
    )
    if not ok_cb:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"base_{why_cb}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ok_cc, why_cc = _check_single_loop_closure_and_bijection(
        loop_c, src_role=src_c, dst_role=dst_c, in_rw=eff_in_rw, timeout_ms=min(5000, timeout_ms)
    )
    if not ok_cc:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"cand_{why_cc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Obligation (4): Single-step inductive equivalence `∀ S ∈ {0,1}^512. F_base(S) == F_cand(S)`
    step_res = prove_mem64_equiv_z3(
        loop_b.one_iter_raw,
        loop_c.one_iter_raw,
        timeout_ms=timeout_ms,
        in_rw=eff_in_rw,
        return_smt2=return_smt2,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not step_res.get("proved_equiv"):
        return {
            **step_res,
            "proved_equiv": False,
            "status": f"inductive_step_failed:{step_res.get('status')}",
            "induction_trip_count": loop_b.trip_count,
            "elapsed_ms": elapsed_ms,
        }

    out: dict[str, Any] = {
        **step_res,
        "proved_equiv": True,
        "proof_method": "lockstep_loop_induction",
        "induction_trip_count": loop_b.trip_count,
        "induction_io": f"{src_b}->{dst_b}",
        "status": f"proved_mem64_loop_induction_k{loop_b.trip_count}_all_2_512",
        "elapsed_ms": elapsed_ms,
    }
    return out
