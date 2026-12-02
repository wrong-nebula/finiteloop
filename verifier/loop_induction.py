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

import math
import re
import struct
import time
from dataclasses import dataclass
from typing import Any

import z3

from verifier.mem_lifter import (
    AUX_BASE,
    BUF_SIZE,
    IN_BASE,
    OUT_BASE,
    SP_SIZE,
    SP_TOP,
    VALID_ALIAS_MODES,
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

LOAD_MNEM_PREFIXES = ("ldr", "ldp", "ldur", "ldpsw", "ld1")
STORE_MNEM_PREFIXES = ("str", "stp", "stur", "st1")
MEM_MNEM_PREFIXES = LOAD_MNEM_PREFIXES + STORE_MNEM_PREFIXES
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
    raw: bytes = b""
    rk_reg_idx: int | None = None
    rk_load_spans: tuple[tuple[int, int], ...] = ()

    def with_trip_count(self, m: int) -> bytes:
        """Return a copy of the function binary with the loop count patched to `m` (`1 <= m <= 65535`)."""
        if not (1 <= m <= 0xFFFF):
            raise ValueError(f"Unsupported grouped trip count: {m}")
        base_bytes = self.raw if self.raw else self.one_iter_raw
        buf = bytearray(base_bytes)
        buf[self.mov_idx * 4 : self.mov_idx * 4 + 4] = _encode_movz_imm(self.cnt_reg_idx, self.cnt_bits, m)
        return bytes(buf)


def _encode_movz_imm(reg_idx: int, bits: int, imm: int) -> bytes:
    """Encode ARM64 `movz wN/xN, #imm` (sf=1 for 64-bit, sf=0 for 32-bit, hw=0)."""
    sf = 1 if bits == 64 else 0
    word = (sf << 31) | (0b10 << 29) | (0b100101 << 23) | (0 << 21) | ((imm & 0xFFFF) << 5) | (reg_idx & 0x1F)
    return struct.pack("<I", word)


def _encode_movz_imm1(reg_idx: int, bits: int) -> bytes:
    return _encode_movz_imm(reg_idx, bits, 1)


def _mem_load_width(mnem: str, ops: list[str]) -> int | None:
    """Exact byte width read by an ARM64 load instruction."""
    base = mnem.split(".")[0].lower()
    if base in ("ldrb", "ldurb", "ldrsb"):
        return 1
    if base in ("ldrh", "ldurh", "ldrsh"):
        return 2
    if base == "ldrsw":
        return 4
    if base == "ldpsw":
        return 8
    if base in ("ldr", "ldur") and ops:
        t = ops[0].strip().lower()
        if t.startswith(("w", "s")):
            return 4
        if t.startswith(("x", "d")):
            return 8
        if t.startswith("q"):
            return 16
        if t.startswith("b"):
            return 1
        if t.startswith("h"):
            return 2
        return None
    if base == "ldp" and len(ops) >= 2:
        t = ops[0].strip().lower()
        if t.startswith(("w", "s")):
            return 8
        if t.startswith(("x", "d")):
            return 16
        if t.startswith("q"):
            return 32
        return None
    if base == "ld1" and ops:
        m = re.match(r"\{\s*(.+?)\s*\}", ops[0].strip(), re.I)
        if m:
            regs = [x.strip().lower() for x in m.group(1).split(",") if x.strip()]
            if not regs:
                return None
            arr = regs[0].split(".")[-1] if "." in regs[0] else ""
            if arr in ("16b", "8h", "4s", "2d"):
                return 16 * len(regs)
            if arr in ("8b", "4h", "2s", "1d"):
                return 8 * len(regs)
    return None


def _parse_fixed_rk_load(mnem: str, ops: list[str]) -> tuple[int, int, int, int] | None:
    """Parse a constant-offset load from a GPR base register.

    Returns `(base_reg_idx, rel_off, width_bytes, post_delta)` where:
      - `rel_off` is the byte offset accessed relative to `base_reg` BEFORE the instruction
      - `post_delta` is the writeback increment applied to `base_reg` AFTER the instruction
    Returns `None` for any register-indexed, SP-based, or unsupported addressing mode.
    """
    width = _mem_load_width(mnem, ops)
    if width is None:
        return None
    base = mnem.split(".")[0].lower()
    mem_idx = 2 if base in ("ldp", "ldpsw") else 1
    if mem_idx >= len(ops):
        return None
    mem_str = ops[mem_idx].strip().lower()
    if not mem_str.startswith("["):
        return None
    pre_index = mem_str.endswith("!")
    if pre_index:
        mem_str = mem_str[:-1].strip()
    if not mem_str.endswith("]"):
        return None
    inner = [x.strip() for x in mem_str[1:-1].split(",")]
    if not inner or not re.match(r"^x\d+$", inner[0]):
        return None
    base_reg, _ = _parse_gpreg(inner[0])
    if base_reg >= 31:
        return None

    # Post-index: `[xR], #imm`
    if mem_idx + 1 < len(ops):
        if len(inner) != 1 or pre_index:
            return None
        p_str = ops[mem_idx + 1].strip()
        if not p_str.startswith("#"):
            return None
        try:
            post_delta = _parse_imm(p_str)
        except Exception:
            return None
        return base_reg, 0, width, post_delta

    # `[xR]` or `[xR, #imm]` or `[xR, #imm]!`
    if len(inner) == 1:
        if pre_index:
            return None
        return base_reg, 0, width, 0
    if len(inner) == 2 and inner[1].startswith("#"):
        try:
            imm = _parse_imm(inner[1])
        except Exception:
            return None
        return base_reg, imm, width, (imm if pre_index else 0)
    return None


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

        if base.startswith(LOAD_MNEM_PREFIXES):
            dst_cnt = 2 if base in ("ldp", "ldpsw") else 1
            for op in ops[dst_cnt:]:
                for tok in re.findall(r"\b[xw]\d+\b", op.lower()):
                    r, _ = _parse_gpreg(tok)
                    if r < 31 and r not in written_g:
                        live_g.add(r)
            for d_op in ops[:dst_cnt]:
                for tok in re.findall(r"\b(?:[xw]\d+|[vqdshb]\d+)\b", d_op.lower()):
                    if tok.startswith(("x", "w")):
                        r, _ = _parse_gpreg(tok)
                        if r < 31:
                            written_g.add(r)
                    else:
                        vr, _, _ = _parse_vreg(tok)
                        written_v.add(vr)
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

    # Verify loop body [hdr_idx, subs_idx) has ZERO stores, ZERO counter writes,
    # ZERO flag reads before flag writes, and at most ONE read-only round-constant
    # pointer base register (fixed immediate offsets only, constant stride).
    body_dis = dis[hdr_idx:subs_idx]
    if not body_dis:
        return None
    if _body_reads_flags_before_write(body_dis):
        return None

    rk_reg_idx: int | None = None
    for _, insn in body_dis:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        base = mnem.split(".")[0]
        if base.startswith(LOAD_MNEM_PREFIXES):
            ops = _split_top_args(parts[1]) if len(parts) > 1 else []
            parsed = _parse_fixed_rk_load(mnem, ops)
            if parsed is None:
                return None
            if parsed[0] in (0, 1, rd_c):
                return None
            if rk_reg_idx is None:
                rk_reg_idx = parsed[0]
            elif rk_reg_idx != parsed[0]:
                return None

    rk_cur_off = 0
    rk_spans: list[tuple[int, int]] = []

    for _, insn in body_dis:
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        base = mnem.split(".")[0]
        if mnem.startswith(STORE_MNEM_PREFIXES) or mnem in ("ret", "svc", "brk", "adr", "adrp"):
            return None
        ops = _split_top_args(parts[1]) if len(parts) > 1 else []
        if base.startswith(LOAD_MNEM_PREFIXES):
            parsed = _parse_fixed_rk_load(mnem, ops)
            if parsed is None:
                return None
            base_reg, rel_off, width, post_delta = parsed
            # Round-constant table pointer can never be x0/x1 (state buffers) or cnt_reg
            if base_reg in (0, 1, rd_c):
                return None
            if rk_reg_idx is None:
                rk_reg_idx = base_reg
            elif rk_reg_idx != base_reg:
                return None
            # Also ensure load destination doesn't clobber cnt_reg or rk_reg_idx
            dst_cnt = 2 if base in ("ldp", "ldpsw") else 1
            for d_op in ops[:dst_cnt]:
                for tok in re.findall(r"\b[xw]\d+\b", d_op.lower()):
                    r_d, _ = _parse_gpreg(tok)
                    if r_d in (rd_c, rk_reg_idx):
                        return None
            lo = rk_cur_off + rel_off
            rk_spans.append((lo, lo + width))
            rk_cur_off += post_delta
            continue

        if ops:
            dst = ops[0].strip().lower()
            if re.match(r"^[xw]\d+$", dst):
                r_dst, _ = _parse_gpreg(dst)
                if r_dst == rd_c:
                    return None
                if rk_reg_idx is not None and r_dst == rk_reg_idx:
                    # Only allow `add/sub xR, xR, #imm` pointer advance
                    if base in ("add", "sub") and len(ops) == 3 and ops[2].strip().startswith("#"):
                        try:
                            rn_idx, _ = _parse_gpreg(ops[1])
                            imm_v = _parse_imm(ops[2])
                        except Exception:
                            return None
                        if rn_idx != rk_reg_idx:
                            return None
                        rk_cur_off += imm_v if base == "add" else -imm_v
                    else:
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
        raw=raw,
        rk_reg_idx=rk_reg_idx,
        rk_load_spans=tuple(rk_spans),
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
) -> tuple[bool, str, int]:
    """Verify Obligations (2) & (3) for one loop:
      - `∀ S. E(P(S)) == S` (exact 64B state bijection)
      - `∀ S, ∀ R, ∀ r ∈ live_in(L)\\{cnt, rk}. st_L[r] == st_reloaded[r]` (no hidden loop state)
      - If `loop.rk_reg_idx is not None`:
          * `st_P[rk_reg] == AUX_BASE`
          * `st_L[rk_reg] == st_P[rk_reg] + stride` for a constant `0 < stride <= 64`
          * Every body load span `[lo, hi)` lies strictly within `[0, stride)` (zero over-read!)

    Returns `(ok, reason, rk_stride)` where `rk_stride == 0` for register-only loops.
    """
    state_in = [z3.BitVec(f"S_{i}", 8) for i in range(BUF_SIZE)]
    other_init = [z3.BitVec(f"O_{i}", 8) for i in range(BUF_SIZE)]
    has_rk = loop.rk_reg_idx is not None
    rk_bytes = [z3.BitVec(f"rk_{i}", 8) for i in range(BUF_SIZE)] if has_rk else None
    x2_sym = _bv(AUX_BASE, 64) if has_rk else z3.BitVec("ind_x2", 64)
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
        return False, f"unsupported_io_roles:{src_role}->{dst_role}", 0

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
        aux_bytes=rk_bytes,
        allow_fallthrough=True,
    )
    if res_p["truncated"] or len(res_p["paths"]) != 1:
        return False, "prologue_non_single_path", 0
    st_p = res_p["paths"][0]
    if res_p["secret_branch"] or res_p["secret_mem_addr"]:
        return False, "prologue_not_ct", 0

    # 2. Check Base Case: E(P(S)) == S (and stack pointer restored)
    res_z = _eval_mem64_paths(
        loop.zero_iter_raw,
        in_bytes_0,
        out_bytes_0,
        x2_sym,
        x3_sym,
        uninit_tag="z0",
        in_rw=in_rw,
        aux_bytes=rk_bytes,
    )
    if res_z["truncated"] or len(res_z["paths"]) != 1:
        return False, "zero_iter_non_single_path", 0
    st_z = res_z["paths"][0]
    dst_z = extract_dst(st_z)

    s_bij = z3.Solver()
    s_bij.set("timeout", timeout_ms)
    bij_diffs = [dst_z[i] != state_in[i] for i in range(BUF_SIZE)]
    bij_diffs.append(st_z.x[32] != _bv(SP_TOP, 64))
    s_bij.add(z3.Or(*bij_diffs))
    if s_bij.check() != z3.unsat:
        return False, "state_bijection_failed", 0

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
        aux_bytes=st_p.aux_bytes if has_rk else None,
        init_x_override=st_p.x,
        init_v_override=st_p.v,
        init_flags_override=fresh_flags,
        init_stack_override=st_p.stack_bytes,
        allow_fallthrough=True,
    )
    if res_l["truncated"] or len(res_l["paths"]) != 1:
        return False, "body_non_single_path", 0
    if res_l["secret_branch"] or res_l["secret_mem_addr"]:
        return False, "body_not_ct", 0
    st_l = res_l["paths"][0]
    if st_l.bounds_conds:
        s_lb = z3.Solver()
        s_lb.set("timeout", timeout_ms)
        s_lb.add(z3.Not(z3.And(*st_l.bounds_conds)))
        if s_lb.check() != z3.unsat:
            return False, "body_rk_oob", 0

    rk_stride = 0
    if has_rk:
        assert loop.rk_reg_idx is not None
        # Prove rk_reg starts at AUX_BASE after prologue P
        s_rk0 = z3.Solver()
        s_rk0.set("timeout", timeout_ms)
        s_rk0.add(st_p.x[loop.rk_reg_idx] != _bv(AUX_BASE, 64))
        if s_rk0.check() != z3.unsat:
            return False, "rk_ptr_not_x2_base", 0

        # Prove rk_reg advances by an exact constant stride in (0, BUF_SIZE]
        delta = z3.simplify(st_l.x[loop.rk_reg_idx] - st_p.x[loop.rk_reg_idx])
        if not z3.is_bv_value(delta):
            return False, "rk_stride_not_constant", 0
        rk_stride = int(delta.as_long())
        if not (0 < rk_stride <= BUF_SIZE):
            return False, f"rk_stride_out_of_range:{rk_stride}", 0

        s_rks = z3.Solver()
        s_rks.set("timeout", timeout_ms)
        s_rks.add(st_l.x[loop.rk_reg_idx] != st_p.x[loop.rk_reg_idx] + _bv(rk_stride, 64))
        if s_rks.check() != z3.unsat:
            return False, "rk_stride_not_proved", 0

        # Over-read soundness guard: every load in the body must lie in [0, rk_stride)
        if not loop.rk_load_spans:
            return False, "rk_no_load_spans", 0
        for lo, hi in loop.rk_load_spans:
            if lo < 0 or hi <= lo or hi > rk_stride:
                return False, f"rk_load_exceeds_stride:[{lo},{hi})_vs_{rk_stride}", 0

    # 4. Run Epilogue E on st_l -> M_1
    res_e = _eval_mem64_paths(
        loop.epilogue_raw,
        st_l.in_bytes,
        st_l.out_bytes,
        x2_sym,
        x3_sym,
        uninit_tag="e0",
        in_rw=in_rw,
        aux_bytes=st_l.aux_bytes if has_rk else None,
        init_x_override=st_l.x,
        init_v_override=st_l.v,
        init_flags_override=(st_l.flag_n, st_l.flag_z, st_l.flag_c, st_l.flag_v),
        init_stack_override=st_l.stack_bytes,
    )
    if res_e["truncated"] or len(res_e["paths"]) != 1:
        return False, "epilogue_non_single_path", 0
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
        aux_bytes=rk_bytes,
        allow_fallthrough=True,
    )
    if res_re["truncated"] or len(res_re["paths"]) != 1:
        return False, "reload_non_single_path", 0
    st_re = res_re["paths"][0]

    # 6. Check Loop-Closure: every live-in register of L (other than cnt_reg and proved-stride rk_reg)
    # matches st_reloaded!
    live_g, live_v = _collect_body_read_regs(loop.dis[loop.hdr_idx : loop.subs_idx])
    live_g.discard(loop.cnt_reg_idx)
    if loop.rk_reg_idx is not None:
        live_g.discard(loop.rk_reg_idx)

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
            return False, "loop_closure_hidden_state_detected", 0

    return True, "ok", rk_stride


def prove_mem64_loop_inductive_equiv_z3(
    base_raw: bytes,
    cand_raw: bytes,
    *,
    in_rw: bool = True,
    timeout_ms: int = 15000,
    return_smt2: bool = False,
    max_unroll_ratio: int = 4,
    alias_mode: str = "disjoint",
) -> dict[str, Any]:
    """Formally prove full `K`-iteration equivalence of two fixed-trip ARM64 loops via sound induction.

    Supports:
      - Lockstep loops (`K_base == K_cand`)
      - Unroll-factor mismatches via `gcd`-grouped step induction (`K_base = g*m_b`, `K_cand = g*m_c`,
        `max(m_b, m_c) <= max_unroll_ratio`)
      - Read-only round-constant / round-key tables (`x2` pointer advancing by constant stride per step,
        universally quantified over ALL `2^512` round-constant slices `R` and ALL `2^512` states `S`).
      - `alias_mode`: supports `"disjoint"`, `"partitions"`, `"same_or_disjoint"`, and `"any"`.
        Obligations (1)–(3) prove that prologue `P` performs zero non-stack stores, loop body `L`
        performs zero stores, and epilogue `E` performs zero non-stack loads while overwriting all
        64 bytes of `dst` (`E(P(S)) == S`), so every load from `src`/`rk` strictly precedes every
        store to `dst`. Obligation (4) then proves grouped-step equivalence under the caller's exact
        `alias_mode` (`prove_mem64_equiv_z3(..., alias_mode=alias_mode)`), ensuring both pointer-
        value and aliasing soundness.
    """
    if alias_mode not in VALID_ALIAS_MODES:
        raise ValueError(f"Unknown alias_mode {alias_mode!r}; expected one of {VALID_ALIAS_MODES}")
    t0 = time.perf_counter()
    loop_b = extract_fixed_trip_loop(base_raw)
    loop_c = extract_fixed_trip_loop(cand_raw)
    if loop_b is None or loop_c is None:
        return {
            "available": True,
            "proved_equiv": False,
            "alias_mode": alias_mode,
            "status": "not_canonical_fixed_trip_loop",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    g = math.gcd(loop_b.trip_count, loop_c.trip_count)
    m_b = loop_b.trip_count // g
    m_c = loop_c.trip_count // g
    if max(m_b, m_c) > max_unroll_ratio:
        return {
            "available": True,
            "proved_equiv": False,
            "alias_mode": alias_mode,
            "status": f"trip_count_mismatch:{loop_b.trip_count}!={loop_c.trip_count}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    has_rk_b = loop_b.rk_reg_idx is not None
    has_rk_c = loop_c.rk_reg_idx is not None
    if has_rk_b != has_rk_c:
        return {
            "available": True,
            "proved_equiv": False,
            "alias_mode": alias_mode,
            "status": "rk_table_usage_mismatch",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    has_rk = has_rk_b

    ok_pb, src_b, dst_b = _check_prologue_epilogue_purity(loop_b)
    ok_pc, src_c, dst_c = _check_prologue_epilogue_purity(loop_c)
    if not (ok_pb and ok_pc) or src_b != src_c or dst_b != dst_c:
        return {
            "available": True,
            "proved_equiv": False,
            "alias_mode": alias_mode,
            "status": "prologue_epilogue_io_mismatch",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    eff_in_rw = in_rw or (dst_b == "x0")

    ok_cb, why_cb, stride_b = _check_single_loop_closure_and_bijection(
        loop_b, src_role=src_b, dst_role=dst_b, in_rw=eff_in_rw, timeout_ms=min(5000, timeout_ms)
    )
    if not ok_cb:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"base_{why_cb}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ok_cc, why_cc, stride_c = _check_single_loop_closure_and_bijection(
        loop_c, src_role=src_c, dst_role=dst_c, in_rw=eff_in_rw, timeout_ms=min(5000, timeout_ms)
    )
    if not ok_cc:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"cand_{why_cc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    group_rk_stride = 0
    if has_rk:
        if m_b * stride_b != m_c * stride_c:
            return {
                "available": True,
                "proved_equiv": False,
                "status": f"rk_grouped_stride_mismatch:{m_b}*{stride_b}!={m_c}*{stride_c}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        group_rk_stride = m_b * stride_b
        if not (0 < group_rk_stride <= BUF_SIZE):
            return {
                "available": True,
                "proved_equiv": False,
                "status": f"rk_grouped_stride_too_large:{group_rk_stride}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    # Obligation (4): Grouped-step inductive equivalence under the caller's exact `alias_mode`:
    # `∀ S ∈ {0,1}^512 [, ∀ R ∈ {0,1}^512]. F_base^{m_b}(S[, R]) == F_cand^{m_c}(S[, R])`
    step_base_raw = loop_b.with_trip_count(m_b)
    step_cand_raw = loop_c.with_trip_count(m_c)
    step_res = prove_mem64_equiv_z3(
        step_base_raw,
        step_cand_raw,
        timeout_ms=timeout_ms,
        in_rw=eff_in_rw,
        x2_is_buf=has_rk,
        return_smt2=return_smt2,
        alias_mode=alias_mode,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not step_res.get("proved_equiv"):
        return {
            **step_res,
            "proved_equiv": False,
            "status": f"inductive_step_failed:{step_res.get('status')}",
            "induction_trip_count": loop_b.trip_count,
            "induction_gcd": g,
            "induction_step_base": m_b,
            "induction_step_cand": m_c,
            "elapsed_ms": elapsed_ms,
        }

    if has_rk:
        status = f"proved_mem64_rk_loop_induction_gcd{g}_step{m_b}vs{m_c}_stride{group_rk_stride}_all_2_1024"
    elif m_b == 1 and m_c == 1:
        status = f"proved_mem64_loop_induction_k{loop_b.trip_count}_all_2_512"
    else:
        status = f"proved_mem64_loop_induction_gcd{g}_step{m_b}vs{m_c}_all_2_512"

    out: dict[str, Any] = {
        **step_res,
        "proved_equiv": True,
        "alias_mode": alias_mode,
        "proof_method": "rk_table_loop_induction" if has_rk else ("gcd_step_loop_induction" if (m_b > 1 or m_c > 1) else "lockstep_loop_induction"),
        "induction_trip_count": loop_b.trip_count,
        "induction_trip_count_cand": loop_c.trip_count,
        "induction_gcd": g,
        "induction_step_base": m_b,
        "induction_step_cand": m_c,
        "induction_rk_stride": group_rk_stride,
        "induction_io": f"{src_b}->{dst_b}",
        "status": status,
        "elapsed_ms": elapsed_ms,
    }
    return out
