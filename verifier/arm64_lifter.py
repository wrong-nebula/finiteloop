"""Pure-Leaf ARM64 Bit-Exact Lifter (C + Optional Z3 BitVec Formal Prover + M1 `selfcheck` Oracle).

Inspired by `fast-decomp`'s hardware-oracle `selfcheck` philosophy, tailored directly to ANC's
`arm64-u64-reg` pure-register leaf ABI:
    uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5);

Supports two backends from ONE exact ARM64 bit-decoder (branchless straight-line leaf subset):
  1. `lift_arm64_to_c(raw)`: Deterministic SSA-style C body (zero external deps), verifiable bit-for-bit
     against real Apple Silicon (`MAP_JIT`) via `selfcheck_lifter(...)`.
  2. `prove_arm64_equiv_z3(base_raw, cand_raw)`: Exhaustive `2^384` formal bitvector equivalence proof
     via `z3-solver` (if installed) — returns `proved_equiv=True` on `unsat`, or an exact `(x0..x5)`
     counterexample on `sat`!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.client import ARM64_NOP, ARM64_RET

_Z3_LOCK = threading.Lock()
MASK64 = 0xFFFFFFFFFFFFFFFF
MASK32 = 0xFFFFFFFF


def _ror(val: int, shift: int, width: int) -> int:
    shift %= width
    mask = (1 << width) - 1
    val &= mask
    return ((val >> shift) | ((val << (width - shift)) & mask)) & mask


def decode_bitmask_imm(sf: int, N: int, immr: int, imms: int) -> int | None:
    """Exact ARMv8 `DecodeBitMasks(N, imms, immr)` returning the 32-bit or 64-bit logical immediate."""
    # Find highest set bit of (N : NOT(imms))
    combined = (N << 6) | ((~imms) & 0x3F)
    if combined == 0:
        return None
    length = combined.bit_length() - 1
    if length < 1:
        return None
    esize = 1 << length
    levels = esize - 1
    s = imms & levels
    r = immr & levels
    if s == levels:
        return None
    welem = (1 << (s + 1)) - 1
    elem = _ror(welem, r, esize)
    width = 64 if sf else 32
    if esize > width:
        return None
    out = 0
    for shift in range(0, width, esize):
        out |= elem << shift
    return out & (MASK64 if sf else MASK32)


@dataclass
class DecodedOp:
    kind: str
    args: dict[str, Any]


def decode_arm64_insn(w: int) -> DecodedOp | None:
    """Decode a single branchless pure-leaf ARM64 instruction word into a normalized IR op.

    Returns None if the opcode is outside the supported straight-line subset (e.g. branches, memory,
    obscure system ops) so callers fail closed — never guessing semantics!
    """
    if w == ARM64_RET:
        return DecodedOp("ret", {})
    if w == ARM64_NOP or (w & 0xFFFFFF3F) == 0xD503241F:
        return DecodedOp("nop", {})

    sf = (w >> 31) & 1
    rd = w & 0x1F
    rn = (w >> 5) & 0x1F
    rm = (w >> 16) & 0x1F
    op0 = (w >> 25) & 0xF

    # --- Data processing -- Immediate (100x) ---
    if (op0 & 0xE) == 0x8:
        op1 = (w >> 23) & 0x7
        # Add/Sub immediate: op1 == 0b010 ONLY (op1 == 0b011 is FEAT_MTE ADDG/SUBG / unallocated on M1)
        if op1 == 0x2:
            sub = (w >> 30) & 1
            setflags = (w >> 29) & 1
            sh = (w >> 22) & 1
            imm12 = (w >> 10) & 0xFFF
            # In AArch64 addsub_imm, rn==31 is ALWAYS SP/WSP, and rd==31 is SP/WSP when setflags==0.
            # Pure register-only leaf functions must not read or clobber SP.
            if rn == 31 or (setflags == 0 and rd == 31):
                return None
            imm = imm12 << (12 if sh else 0)
            return DecodedOp("addsub_imm", {"sf": sf, "sub": sub, "setflags": setflags, "rd": rd, "rn": rn, "imm": imm})

        # Logical immediate: op1 == 0b100
        if op1 == 0x4:
            opc = (w >> 29) & 0x3  # 0=AND, 1=ORR, 2=EOR, 3=ANDS
            N = (w >> 22) & 1
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            if sf == 0 and N != 0:
                return None
            # In AArch64 logic_imm, rd==31 writes SP/WSP when opc != 3 (AND/ORR/EOR), only XZR for ANDS (opc==3).
            if opc != 3 and rd == 31:
                return None
            imm = decode_bitmask_imm(sf, N, immr, imms)
            if imm is None:
                return None
            return DecodedOp("logic_imm", {"sf": sf, "opc": opc, "rd": rd, "rn": rn, "imm": imm})

        # Move wide immediate: op1 == 0b101 (MOVN=0, MOVZ=2, MOVK=3)
        if op1 == 0x5:
            opc = (w >> 29) & 0x3
            hw = (w >> 21) & 0x3
            imm16 = (w >> 5) & 0xFFFF
            if sf == 0 and hw >= 2:
                return None
            if opc in (0, 2, 3):
                return DecodedOp("mov_wide", {"sf": sf, "opc": opc, "hw": hw, "rd": rd, "imm16": imm16})
            return None

        # Bitfield: op1 == 0b110 (SBFM=0, BFM=1, UBFM=2)
        if op1 == 0x6:
            opc = (w >> 29) & 0x3
            N = (w >> 22) & 1
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            if N != sf or opc == 3 or (sf == 0 and (immr >= 32 or imms >= 32)):
                return None
            return DecodedOp("bitfield", {"sf": sf, "opc": opc, "rd": rd, "rn": rn, "immr": immr, "imms": imms})

        # Extract: op1 == 0b111 (EXTR / ROR)
        if op1 == 0x7:
            op21 = (w >> 29) & 0x3
            N = (w >> 22) & 1
            o0 = (w >> 21) & 1
            imms = (w >> 10) & 0x3F
            if op21 == 0 and N == sf and o0 == 0 and not (sf == 0 and imms >= 32):
                return DecodedOp("extr", {"sf": sf, "rd": rd, "rn": rn, "rm": rm, "lsb": imms})
            return None

        return None

    # --- Data processing -- Register (x101 -> op0 in {5, 13}) ---
    if (op0 & 0x7) == 0x5:
        op1 = (w >> 28) & 1
        op2 = (w >> 21) & 0xF
        # Logical (shifted register): op1==0, bit24==0
        if op1 == 0 and ((w >> 24) & 1) == 0:
            opc = (w >> 29) & 0x3  # 0=AND/BIC, 1=ORR/ORN, 2=EOR/EON, 3=ANDS/BICS
            shift_t = (w >> 22) & 0x3  # 0=LSL, 1=LSR, 2=ASR, 3=ROR
            invert = (w >> 21) & 1
            imm6 = (w >> 10) & 0x3F
            if sf == 0 and imm6 >= 32:
                return None
            return DecodedOp("logic_reg", {
                "sf": sf, "opc": opc, "invert": invert, "shift_t": shift_t, "amount": imm6,
                "rd": rd, "rn": rn, "rm": rm,
            })

        # Add/Sub (shifted register): op1==0, bit24==1, bit21==0
        if op1 == 0 and ((w >> 24) & 1) == 1 and ((w >> 21) & 1) == 0:
            sub = (w >> 30) & 1
            setflags = (w >> 29) & 1
            shift_t = (w >> 22) & 0x3
            imm6 = (w >> 10) & 0x3F
            if shift_t == 3 or (sf == 0 and imm6 >= 32):
                return None
            return DecodedOp("addsub_reg", {
                "sf": sf, "sub": sub, "setflags": setflags, "shift_t": shift_t, "amount": imm6,
                "rd": rd, "rn": rn, "rm": rm,
            })

        # Add/Sub (extended register): op1==0, bit24==1, bit21==1, bits[23:22]==00
        if op1 == 0 and ((w >> 24) & 1) == 1 and ((w >> 21) & 0x7) == 0x1:
            sub = (w >> 30) & 1
            setflags = (w >> 29) & 1
            option = (w >> 13) & 0x7
            imm3 = (w >> 10) & 0x7
            if imm3 > 4:
                return None
            # In AArch64 addsub_ext, rn==31 is ALWAYS SP/WSP, and rd==31 is SP/WSP when setflags==0.
            if rn == 31 or (setflags == 0 and rd == 31):
                return None
            return DecodedOp("addsub_ext", {
                "sf": sf, "sub": sub, "setflags": setflags, "option": option, "amount": imm3,
                "rd": rd, "rn": rn, "rm": rm,
            })

        # Add/Sub with carry: op1==1, op2==0b0000, bits[15:10]==0
        if op1 == 1 and op2 == 0x0 and ((w >> 10) & 0x3F) == 0:
            sub = (w >> 30) & 1
            setflags = (w >> 29) & 1
            return DecodedOp("adc_sbc", {"sf": sf, "sub": sub, "setflags": setflags, "rd": rd, "rn": rn, "rm": rm})

        # Conditional compare (register & immediate): op1==1, op2==0b0010, bit29==1, bit10==0, bit4==0
        if op1 == 1 and op2 == 0x2 and ((w >> 29) & 1) == 1 and ((w >> 10) & 1) == 0 and ((w >> 4) & 1) == 0:
            op_sub = (w >> 30) & 1  # 1=CCMP, 0=CCMN
            is_imm = (w >> 11) & 1
            cond = (w >> 12) & 0xF
            nzcv = w & 0xF
            return DecodedOp("ccmp", {
                "sf": sf, "sub": op_sub, "is_imm": is_imm, "cond": cond, "nzcv": nzcv,
                "rn": rn, "rm_or_imm5": rm,
            })

        # Conditional select (CSEL/CSINC/CSINV/CSNEG): op1==1, op2==0b0100, bit29==0, bit11==0
        if op1 == 1 and op2 == 0x4 and ((w >> 29) & 1) == 0 and ((w >> 11) & 1) == 0:
            inv = (w >> 30) & 1
            inc = (w >> 10) & 1
            cond = (w >> 12) & 0xF
            return DecodedOp("csel", {"sf": sf, "inv": inv, "inc": inc, "cond": cond, "rd": rd, "rn": rn, "rm": rm})

        # Data-processing (2 source): op1==1, op2==0b0110, bit29==0, bit30==0 (UDIV/SDIV/LSLV/LSRV/ASRV/RORV)
        if op1 == 1 and op2 == 0x6 and ((w >> 29) & 0x3) == 0:
            opcode = (w >> 10) & 0x3F
            if opcode in (2, 3, 8, 9, 10, 11):
                return DecodedOp("dp2", {"sf": sf, "opcode": opcode, "rd": rd, "rn": rn, "rm": rm})
            return None

        # Data-processing (1 source): op1==1, op2==0b0110, bit30==1, bit29==0, bits[20:16]==0 (RBIT/REV/CLZ/CLS)
        if op1 == 1 and op2 == 0x6 and ((w >> 29) & 0x3) == 2 and rm == 0:
            opcode = (w >> 10) & 0x3F
            if opcode in (0, 1, 2, 4, 5) or (opcode == 3 and sf == 1):
                return DecodedOp("dp1", {"sf": sf, "opcode": opcode, "rd": rd, "rn": rn})
            return None

        # Data-processing (3 source): op1==1, bit24==1 (MADD/MSUB/UMADDL/SMADDL/UMULH/SMULH)
        if op1 == 1 and ((w >> 24) & 1) == 1 and ((w >> 29) & 0x3) == 0:
            op31 = (w >> 21) & 0x7
            o0 = (w >> 15) & 1
            ra = (w >> 10) & 0x1F
            if op31 == 0:  # MADD / MSUB
                return DecodedOp("madd", {"sf": sf, "sub": o0, "rd": rd, "rn": rn, "rm": rm, "ra": ra})
            if sf == 1 and op31 in (1, 5) and o0 in (0, 1):  # SMADDL / SMSUBL / UMADDL / UMSUBL
                return DecodedOp("maddl", {"unsigned": int(op31 == 5), "sub": o0, "rd": rd, "rn": rn, "rm": rm, "ra": ra})
            if sf == 1 and op31 in (2, 6) and o0 == 0 and ra == 31:  # SMULH / UMULH
                return DecodedOp("mulh", {"unsigned": int(op31 == 6), "rd": rd, "rn": rn, "rm": rm})
            return None

    return None


def decode_arm64_sequence(raw: bytes, allow_callee_saved_writes: bool = False) -> list[DecodedOp] | None:
    """Decode a complete straight-line ARM64 leaf function ending in `ret`. Returns None if any insn is unsupported.

    Unless `allow_callee_saved_writes=True`, rejects writes to Darwin platform / callee-saved / FP / LR
    registers (`x18..x30`) so stackless pure-register proofs cannot falsely certify ABI-clobbering code.
    """
    if not raw or (len(raw) % 4) != 0:
        return None
    ops: list[DecodedOp] = []
    for i in range(0, len(raw), 4):
        w = int.from_bytes(raw[i : i + 4], "little")
        op = decode_arm64_insn(w)
        if op is None:
            return None
        if not allow_callee_saved_writes:
            rd = op.args.get("rd")
            if isinstance(rd, int) and 18 <= rd <= 30:
                return None
        ops.append(op)
        if op.kind == "ret":
            return ops
    return None


# =====================================================================
# Backend 1: Deterministic C Lifter (Zero Dependencies)
# =====================================================================

def _c_cond(cond: int) -> str:
    # Standard ARM64 condition codes using flags N, Z, C, V (booleans)
    base = {
        0: "(Z)",
        1: "(!Z)",
        2: "(C)",
        3: "(!C)",
        4: "(N)",
        5: "(!N)",
        6: "(V)",
        7: "(!V)",
        8: "(C && !Z)",
        9: "(!C || Z)",
        10: "(N == V)",
        11: "(N != V)",
        12: "(!Z && (N == V))",
        13: "(Z || (N != V))",
        14: "(1)",
        15: "(1)",
    }
    return base[cond & 0xF]


def lift_arm64_to_c(raw: bytes) -> str | None:
    """Lift a straight-line pure-register ARM64 leaf function into an exact C function body.

    Returns the C body statements (for `uint64_t fn(uint64_t x0..x5) { ... }`), or None if unsupported.
    """
    ops = decode_arm64_sequence(raw)
    if ops is None:
        return None

    lines = [
        "uint64_t r[32] = {x0, x1, x2, x3, x4, x5};",
        "int N = 0, Z = 0, C = 0, V = 0;",
        "uint64_t t1 = 0, t2 = 0, res = 0;",
        "(void)t1; (void)t2; (void)res; (void)N; (void)Z; (void)C; (void)V;",
    ]

    def get_r(reg: int, sf: int, sp_ok: bool = False) -> str:
        if reg == 31 and not sp_ok:
            return "0ULL"
        return f"r[{reg}]" if sf else f"((uint64_t)(uint32_t)r[{reg}])"

    def set_r(reg: int, expr: str, sf: int) -> None:
        if reg == 31:
            return
        if sf:
            lines.append(f"r[{reg}] = (uint64_t)({expr});")
        else:
            lines.append(f"r[{reg}] = (uint64_t)(uint32_t)({expr});")

    def emit_addsub_flags(sf: int, sub: int, a_var: str, b_var: str, r_var: str, carry_in: str = "0ULL") -> None:
        if sf:
            lines.append(f"N = (({r_var} >> 63) & 1ULL) != 0;")
            lines.append(f"Z = ({r_var} == 0ULL);")
            if sub:
                lines.append(f"C = ((unsigned __int128){a_var} + (unsigned __int128)(~{b_var}) + (unsigned __int128)(1ULL - {carry_in})) >> 64;")
                lines.append(f"V = (((({a_var} ^ {b_var}) & ({a_var} ^ {r_var})) >> 63) & 1ULL) != 0;")
            else:
                lines.append(f"C = ((unsigned __int128){a_var} + (unsigned __int128){b_var} + (unsigned __int128){carry_in}) >> 64;")
                lines.append(f"V = ((((~({a_var} ^ {b_var})) & ({a_var} ^ {r_var})) >> 63) & 1ULL) != 0;")
        else:
            lines.append(f"N = (({r_var} >> 31) & 1ULL) != 0;")
            lines.append(f"Z = (((uint32_t){r_var}) == 0U);")
            if sub:
                lines.append(f"C = (((uint64_t)(uint32_t){a_var} + (uint64_t)(uint32_t)(~{b_var}) + (uint64_t)(1ULL - {carry_in})) >> 32) & 1ULL;")
                lines.append(f"V = (((({a_var} ^ {b_var}) & ({a_var} ^ {r_var})) >> 31) & 1ULL) != 0;")
            else:
                lines.append(f"C = (((uint64_t)(uint32_t){a_var} + (uint64_t)(uint32_t){b_var} + (uint64_t){carry_in}) >> 32) & 1ULL;")
                lines.append(f"V = ((((~({a_var} ^ {b_var})) & ({a_var} ^ {r_var})) >> 31) & 1ULL) != 0;")

    def shift_expr(val: str, sf: int, shift_t: int, amt: int) -> str:
        if amt == 0:
            return val
        w = 64 if sf else 32
        if shift_t == 0:  # LSL
            return f"((uint64_t)({val}) << {amt})" if sf else f"((uint64_t)((uint32_t)({val}) << {amt}))"
        if shift_t == 1:  # LSR
            return f"((uint64_t)({val}) >> {amt})" if sf else f"((uint64_t)((uint32_t)({val}) >> {amt}))"
        if shift_t == 2:  # ASR
            return f"((uint64_t)((int64_t)({val}) >> {amt}))" if sf else f"((uint64_t)(uint32_t)((int32_t)(uint32_t)({val}) >> {amt}))"
        # ROR
        if sf:
            return f"(((uint64_t)({val}) >> {amt}) | ((uint64_t)({val}) << {64 - amt}))"
        return f"((uint64_t)(((uint32_t)({val}) >> {amt}) | ((uint32_t)({val}) << {32 - amt})))"

    for op in ops:
        k, a = op.kind, op.args
        if k == "nop":
            continue
        if k == "ret":
            lines.append("return r[0];")
            break
        if k == "addsub_imm":
            sf, sub, setf = a["sf"], a["sub"], a["setflags"]
            lines.append(f"t1 = {get_r(a['rn'], sf)}; t2 = {a['imm']}ULL;")
            expr = "(t1 - t2)" if sub else "(t1 + t2)"
            lines.append(f"res = {expr if sf else f'(uint64_t)(uint32_t){expr}'};")
            if setf:
                emit_addsub_flags(sf, sub, "t1", "t2", "res")
            set_r(a["rd"], "res", sf)
        elif k == "addsub_reg":
            sf, sub, setf = a["sf"], a["sub"], a["setflags"]
            lines.append(f"t1 = {get_r(a['rn'], sf)}; t2 = {shift_expr(get_r(a['rm'], sf), sf, a['shift_t'], a['amount'])};")
            expr = "(t1 - t2)" if sub else "(t1 + t2)"
            lines.append(f"res = {expr if sf else f'(uint64_t)(uint32_t){expr}'};")
            if setf:
                emit_addsub_flags(sf, sub, "t1", "t2", "res")
            set_r(a["rd"], "res", sf)
        elif k == "addsub_ext":
            sf, sub, setf, opt, amt = a["sf"], a["sub"], a["setflags"], a["option"], a["amount"]
            raw_m = get_r(a["rm"], 1)
            ext_map = {
                0: f"(uint64_t)(uint8_t)({raw_m})",
                1: f"(uint64_t)(uint16_t)({raw_m})",
                2: f"(uint64_t)(uint32_t)({raw_m})",
                3: f"(uint64_t)({raw_m})",
                4: f"(uint64_t)(int64_t)(int8_t)({raw_m})",
                5: f"(uint64_t)(int64_t)(int16_t)({raw_m})",
                6: f"(uint64_t)(int64_t)(int32_t)({raw_m})",
                7: f"(uint64_t)(int64_t)({raw_m})",
            }
            shifted = f"({ext_map[opt]} << {amt})" if amt else ext_map[opt]
            lines.append(f"t1 = {get_r(a['rn'], sf)}; t2 = {shifted if sf else f'(uint64_t)(uint32_t)({shifted})'};")
            expr = "(t1 - t2)" if sub else "(t1 + t2)"
            lines.append(f"res = {expr if sf else f'(uint64_t)(uint32_t){expr}'};")
            if setf:
                emit_addsub_flags(sf, sub, "t1", "t2", "res")
            set_r(a["rd"], "res", sf)
        elif k == "adc_sbc":
            sf, sub, setf = a["sf"], a["sub"], a["setflags"]
            lines.append(f"t1 = {get_r(a['rn'], sf)}; t2 = {get_r(a['rm'], sf)};")
            if sub:
                expr = "(t1 - t2 - (uint64_t)(1 - C))"
                lines.append(f"res = {expr if sf else f'(uint64_t)(uint32_t){expr}'};")
                if setf:
                    emit_addsub_flags(sf, 1, "t1", "t2", "res", carry_in="(uint64_t)(1 - C)")
            else:
                expr = "(t1 + t2 + (uint64_t)C)"
                lines.append(f"res = {expr if sf else f'(uint64_t)(uint32_t){expr}'};")
                if setf:
                    emit_addsub_flags(sf, 0, "t1", "t2", "res", carry_in="(uint64_t)C")
            set_r(a["rd"], "res", sf)
        elif k == "logic_imm":
            sf, opc = a["sf"], a["opc"]
            op_sym = {0: "&", 1: "|", 2: "^", 3: "&"}[opc]
            lines.append(f"res = ({get_r(a['rn'], sf)} {op_sym} {a['imm']}ULL);")
            if not sf:
                lines.append("res = (uint64_t)(uint32_t)res;")
            if opc == 3:
                lines.append(f"N = ((res >> {63 if sf else 31}) & 1ULL) != 0; Z = (res == 0ULL); C = 0; V = 0;")
            set_r(a["rd"], "res", sf)
        elif k == "logic_reg":
            sf, opc, inv = a["sf"], a["opc"], a["invert"]
            op_sym = {0: "&", 1: "|", 2: "^", 3: "&"}[opc]
            m_expr = shift_expr(get_r(a["rm"], sf), sf, a["shift_t"], a["amount"])
            if inv:
                m_expr = f"(~({m_expr}))"
            lines.append(f"res = ({get_r(a['rn'], sf)} {op_sym} {m_expr});")
            if not sf:
                lines.append("res = (uint64_t)(uint32_t)res;")
            if opc == 3:
                lines.append(f"N = ((res >> {63 if sf else 31}) & 1ULL) != 0; Z = (res == 0ULL); C = 0; V = 0;")
            set_r(a["rd"], "res", sf)
        elif k == "mov_wide":
            sf, opc, sh, imm16 = a["sf"], a["opc"], a["hw"] * 16, a["imm16"]
            val = imm16 << sh
            if opc == 2:  # MOVZ
                set_r(a["rd"], f"{val}ULL", sf)
            elif opc == 0:  # MOVN
                inv_v = (~val) & (MASK64 if sf else MASK32)
                set_r(a["rd"], f"{inv_v}ULL", sf)
            else:  # MOVK
                clr = (~(0xFFFF << sh)) & (MASK64 if sf else MASK32)
                set_r(a["rd"], f"(({get_r(a['rd'], sf)} & {clr}ULL) | {val}ULL)", sf)
        elif k == "bitfield":
            sf, opc, immr, imms = a["sf"], a["opc"], a["immr"], a["imms"]
            w = 64 if sf else 32
            src = get_r(a["rn"], sf)
            if imms >= immr:
                # Extract bits [imms:immr] to [imms-immr:0] (UBFX / SBFX / BFXIL)
                width = imms - immr + 1
                mask = (1 << width) - 1
                extr = f"(({src} >> {immr}) & {mask}ULL)"
                if opc == 2:  # UBFM
                    set_r(a["rd"], extr, sf)
                elif opc == 0:  # SBFM
                    sh_top = w - width
                    if sf:
                        set_r(a["rd"], f"((uint64_t)(((int64_t)({extr} << {sh_top})) >> {sh_top}))", 1)
                    else:
                        set_r(a["rd"], f"((uint64_t)(uint32_t)(((int32_t)(((uint32_t){extr}) << {sh_top})) >> {sh_top}))", 0)
                else:  # BFM (BFXIL)
                    dst = get_r(a["rd"], sf)
                    set_r(a["rd"], f"(({dst} & {(~mask) & (MASK64 if sf else MASK32)}ULL) | {extr})", sf)
            else:
                # Insert low (imms+1) bits at lsb = (w - immr) (LSL / UBFIZ / SBFIZ / BFI)
                lsb = w - immr
                width = imms + 1
                mask = (1 << width) - 1
                ins = f"(({src} & {mask}ULL) << {lsb})"
                if opc == 2:  # UBFM (UBFIZ / LSL)
                    set_r(a["rd"], ins, sf)
                elif opc == 0:  # SBFM (SBFIZ)
                    sh_top = w - (lsb + width)
                    if sf:
                        set_r(a["rd"], f"((uint64_t)(((int64_t)({ins} << {sh_top})) >> {sh_top}))", 1)
                    else:
                        set_r(a["rd"], f"((uint64_t)(uint32_t)(((int32_t)(((uint32_t){ins}) << {sh_top})) >> {sh_top}))", 0)
                else:  # BFM (BFI)
                    dst = get_r(a["rd"], sf)
                    clr = (~(mask << lsb)) & (MASK64 if sf else MASK32)
                    set_r(a["rd"], f"(({dst} & {clr}ULL) | {ins})", sf)
        elif k == "extr":
            sf, lsb = a["sf"], a["lsb"]
            w = 64 if sf else 32
            if lsb == 0:
                set_r(a["rd"], get_r(a["rm"], sf), sf)
            else:
                hi = get_r(a["rn"], sf)
                lo = get_r(a["rm"], sf)
                set_r(a["rd"], f"(({lo} >> {lsb}) | ({hi} << {w - lsb}))", sf)
        elif k == "ccmp":
            sf, sub, is_imm, cond, nzcv = a["sf"], a["sub"], a["is_imm"], a["cond"], a["nzcv"]
            rhs = f"{a['rm_or_imm5']}ULL" if is_imm else get_r(a["rm_or_imm5"], sf)
            lines.append(f"if {_c_cond(cond)} {{")
            lines.append(f"  t1 = {get_r(a['rn'], sf)}; t2 = {rhs};")
            expr = "(t1 - t2)" if sub else "(t1 + t2)"
            lines.append(f"  res = {expr if sf else f'(uint64_t)(uint32_t){expr}'};")
            emit_addsub_flags(sf, sub, "t1", "t2", "res")
            lines.append(f"}} else {{ N = {(nzcv >> 3) & 1}; Z = {(nzcv >> 2) & 1}; C = {(nzcv >> 1) & 1}; V = {nzcv & 1}; }}")
        elif k == "csel":
            sf, inv, inc, cond = a["sf"], a["inv"], a["inc"], a["cond"]
            t_val = get_r(a["rn"], sf)
            f_val = get_r(a["rm"], sf)
            if inv:
                f_val = f"(~({f_val}))"
            if inc:
                f_val = f"(({f_val}) + 1ULL)"
            set_r(a["rd"], f"({_c_cond(cond)} ? ({t_val}) : ({f_val}))", sf)
        elif k == "dp2":
            sf, opc = a["sf"], a["opcode"]
            n_v = get_r(a["rn"], sf)
            m_v = get_r(a["rm"], sf)
            sh_mask = 63 if sf else 31
            if opc == 2:  # UDIV
                set_r(a["rd"], f"({m_v} == 0ULL ? 0ULL : ({n_v} / {m_v}))", sf)
            elif opc == 3:  # SDIV
                if sf:
                    set_r(a["rd"], f"((int64_t){m_v} == 0 ? 0ULL : (((int64_t){n_v} == INT64_MIN && (int64_t){m_v} == -1) ? (uint64_t)INT64_MIN : (uint64_t)((int64_t){n_v} / (int64_t){m_v})))", 1)
                else:
                    set_r(a["rd"], f"((int32_t){m_v} == 0 ? 0ULL : (((int32_t){n_v} == INT32_MIN && (int32_t){m_v} == -1) ? (uint64_t)(uint32_t)INT32_MIN : (uint64_t)(uint32_t)((int32_t){n_v} / (int32_t){m_v})))", 0)
            elif opc == 8:  # LSLV
                set_r(a["rd"], f"({n_v} << ({m_v} & {sh_mask}ULL))", sf)
            elif opc == 9:  # LSRV
                set_r(a["rd"], f"({n_v} >> ({m_v} & {sh_mask}ULL))", sf)
            elif opc == 10:  # ASRV
                if sf:
                    set_r(a["rd"], f"((uint64_t)((int64_t){n_v} >> ({m_v} & 63ULL)))", 1)
                else:
                    set_r(a["rd"], f"((uint64_t)(uint32_t)((int32_t)(uint32_t){n_v} >> ({m_v} & 31ULL)))", 0)
            elif opc == 11:  # RORV
                w = 64 if sf else 32
                lines.append(f"t1 = {n_v}; t2 = ({m_v} & {sh_mask}ULL);")
                set_r(a["rd"], f"(t2 == 0ULL ? t1 : ((t1 >> t2) | (t1 << ({w}ULL - t2))))", sf)
        elif k == "dp1":
            sf, opc = a["sf"], a["opcode"]
            v = get_r(a["rn"], sf)
            if opc == 0:  # RBIT
                if sf:
                    set_r(a["rd"], f"__builtin_bitreverse64({v})", 1)
                else:
                    set_r(a["rd"], f"__builtin_bitreverse32((uint32_t){v})", 0)
            elif opc == 1:  # REV16
                if sf:
                    lines.append(f"t1 = {v};")
                    set_r(a["rd"], "(((t1 & 0x00FF00FF00FF00FFULL) << 8) | ((t1 & 0xFF00FF00FF00FF00ULL) >> 8))", 1)
                else:
                    lines.append(f"t1 = {v};")
                    set_r(a["rd"], "(((t1 & 0x00FF00FFULL) << 8) | ((t1 & 0xFF00FF00ULL) >> 8))", 0)
            elif opc == 2:  # REV (32-bit) / REV32 (64-bit)
                if sf:
                    lines.append(f"t1 = {v};")
                    set_r(a["rd"], "(((uint64_t)__builtin_bswap32((uint32_t)(t1 >> 32)) << 32) | (uint64_t)__builtin_bswap32((uint32_t)t1))", 1)
                else:
                    set_r(a["rd"], f"__builtin_bswap32((uint32_t){v})", 0)
            elif opc == 3:  # REV (64-bit)
                if not sf:
                    return None
                set_r(a["rd"], f"__builtin_bswap64({v})", 1)
            elif opc == 4:  # CLZ
                if sf:
                    set_r(a["rd"], f"({v} == 0ULL ? 64ULL : (uint64_t)__builtin_clzll({v}))", 1)
                else:
                    set_r(a["rd"], f"(((uint32_t){v}) == 0U ? 32ULL : (uint64_t)__builtin_clz((uint32_t){v}))", 0)
            elif opc == 5:  # CLS
                if sf:
                    lines.append(f"t1 = {v} ^ ((uint64_t)((int64_t){v} >> 63));")
                    set_r(a["rd"], "(t1 == 0ULL ? 63ULL : (uint64_t)(__builtin_clzll(t1) - 1))", 1)
                else:
                    lines.append(f"t1 = (uint64_t)(uint32_t)(((uint32_t){v}) ^ (uint32_t)((int32_t)(uint32_t){v} >> 31));")
                    set_r(a["rd"], "(t1 == 0ULL ? 31ULL : (uint64_t)(__builtin_clz((uint32_t)t1) - 1))", 0)
        elif k == "madd":
            sf, sub = a["sf"], a["sub"]
            prod = f"({get_r(a['rn'], sf)} * {get_r(a['rm'], sf)})"
            acc = get_r(a["ra"], sf)
            set_r(a["rd"], f"({acc} - {prod})" if sub else f"({acc} + {prod})", sf)
        elif k == "maddl":
            uns, sub = a["unsigned"], a["sub"]
            if uns:
                prod = f"((uint64_t)(uint32_t){get_r(a['rn'], 0)} * (uint64_t)(uint32_t){get_r(a['rm'], 0)})"
            else:
                prod = f"((uint64_t)((int64_t)(int32_t){get_r(a['rn'], 0)} * (int64_t)(int32_t){get_r(a['rm'], 0)}))"
            acc = get_r(a["ra"], 1)
            set_r(a["rd"], f"({acc} - {prod})" if sub else f"({acc} + {prod})", 1)
        elif k == "mulh":
            uns = a["unsigned"]
            if uns:
                set_r(a["rd"], f"((uint64_t)(((unsigned __int128){get_r(a['rn'], 1)} * (unsigned __int128){get_r(a['rm'], 1)}) >> 64))", 1)
            else:
                set_r(a["rd"], f"((uint64_t)(((__int128)(int64_t){get_r(a['rn'], 1)} * (__int128)(int64_t){get_r(a['rm'], 1)}) >> 64))", 1)
        else:
            return None

    return "\n  ".join(lines)


# =====================================================================
# Backend 2: Formal 2^384 Z3 BitVector Prover (if `z3-solver` installed)
# =====================================================================

def _eval_z3_sequence(
    ops: list[DecodedOp],
    xs: list[Any],
    uninit_tag: str = "u",
    ret_regs: tuple[int, ...] = (0,),
    init_nzcv: tuple[Any, Any, Any, Any] | None = None,
    return_flags: bool = False,
):
    import z3  # type: ignore

    n_in = min(len(xs), 31)
    regs: list[Any] = [
        xs[i] if i < n_in else (z3.BitVecVal(0, 64) if i == 31 else z3.BitVec(f"{uninit_tag}_x{i}", 64))
        for i in range(32)
    ]
    if init_nzcv is not None:
        N, Z, C, V = init_nzcv
    else:
        N = z3.Bool(f"{uninit_tag}_N")
        Z = z3.Bool(f"{uninit_tag}_Z")
        C = z3.Bool(f"{uninit_tag}_C")
        V = z3.Bool(f"{uninit_tag}_V")

    def get_r(reg: int, sf: int):
        v = z3.BitVecVal(0, 64) if reg == 31 else regs[reg]
        return v if sf else z3.Extract(31, 0, v)

    def set_r(reg: int, val, sf: int) -> None:
        if reg == 31:
            return
        regs[reg] = val if sf else z3.ZeroExt(32, val)

    def cond_z3(cond: int):
        tbl = {
            0: Z, 1: z3.Not(Z), 2: C, 3: z3.Not(C), 4: N, 5: z3.Not(N), 6: V, 7: z3.Not(V),
            8: z3.And(C, z3.Not(Z)), 9: z3.Or(z3.Not(C), Z),
            10: N == V, 11: N != V,
            12: z3.And(z3.Not(Z), N == V), 13: z3.Or(Z, N != V),
            14: z3.BoolVal(True), 15: z3.BoolVal(True),
        }
        return tbl[cond & 0xF]

    def addsub_flags(sf: int, sub: int, a, b, carry_in=None):
        w = 64 if sf else 32
        if carry_in is None:
            res = (a - b) if sub else (a + b)
            n_f = z3.Extract(w - 1, w - 1, res) == 1
            z_f = (a == b) if sub else (res == z3.BitVecVal(0, w))
            c_f = z3.UGE(a, b) if sub else z3.ULT(res, a)
            sa = z3.Extract(w - 1, w - 1, a)
            sb = z3.Extract(w - 1, w - 1, b)
            sr = z3.Extract(w - 1, w - 1, res)
            v_f = z3.And(sa != sb, sr != sa) if sub else z3.And(sa == sb, sr != sa)
            return res, n_f, z_f, c_f, v_f
        b_eff = ~b if sub else b
        wide = z3.ZeroExt(1, a) + z3.ZeroExt(1, b_eff) + carry_in
        res = z3.Extract(w - 1, 0, wide)
        n_f = z3.Extract(w - 1, w - 1, res) == 1
        z_f = res == z3.BitVecVal(0, w)
        c_f = z3.Extract(w, w, wide) == 1
        sa = z3.Extract(w - 1, w - 1, a)
        sb = z3.Extract(w - 1, w - 1, b_eff)
        sr = z3.Extract(w - 1, w - 1, res)
        v_f = z3.And(sa == sb, sa != sr)
        return res, n_f, z_f, c_f, v_f

    def shift_z3(val, sf: int, shift_t: int, amt: int):
        if amt == 0:
            return val
        w = 64 if sf else 32
        if shift_t == 0:
            return val << amt
        if shift_t == 1:
            return z3.LShR(val, amt)
        if shift_t == 2:
            return val >> amt
        s = amt % w
        return z3.Concat(z3.Extract(s - 1, 0, val), z3.Extract(w - 1, s, val)) if s else val

    for op in ops:
        k, a = op.kind, op.args
        if k == "nop":
            continue
        if k == "ret":
            val = regs[ret_regs[0]] if len(ret_regs) == 1 else tuple(regs[r] for r in ret_regs)
            return (val, (N, Z, C, V)) if return_flags else val
        sf = a.get("sf", 1)
        w = 64 if sf else 32
        if k == "addsub_imm":
            res, nf, zf, cf, vf = addsub_flags(sf, a["sub"], get_r(a["rn"], sf), z3.BitVecVal(a["imm"], w))
            if a["setflags"]:
                N, Z, C, V = nf, zf, cf, vf
            set_r(a["rd"], res, sf)
        elif k == "addsub_reg":
            rhs = shift_z3(get_r(a["rm"], sf), sf, a["shift_t"], a["amount"])
            res, nf, zf, cf, vf = addsub_flags(sf, a["sub"], get_r(a["rn"], sf), rhs)
            if a["setflags"]:
                N, Z, C, V = nf, zf, cf, vf
            set_r(a["rd"], res, sf)
        elif k == "addsub_ext":
            rm64 = get_r(a["rm"], 1)
            opt, amt = a["option"], a["amount"]
            bits = {0: 8, 1: 16, 2: 32, 3: 64, 4: 8, 5: 16, 6: 32, 7: 64}[opt]
            subv = z3.Extract(bits - 1, 0, rm64) if bits < 64 else rm64
            ext64 = z3.ZeroExt(64 - bits, subv) if opt < 4 else z3.SignExt(64 - bits, subv)
            if amt:
                ext64 = ext64 << amt
            rhs = ext64 if sf else z3.Extract(31, 0, ext64)
            res, nf, zf, cf, vf = addsub_flags(sf, a["sub"], get_r(a["rn"], sf), rhs)
            if a["setflags"]:
                N, Z, C, V = nf, zf, cf, vf
            set_r(a["rd"], res, sf)
        elif k == "adc_sbc":
            cin = z3.If(C, z3.BitVecVal(1, w + 1), z3.BitVecVal(0, w + 1))
            res, nf, zf, cf, vf = addsub_flags(sf, a["sub"], get_r(a["rn"], sf), get_r(a["rm"], sf), carry_in=cin)
            if a["setflags"]:
                N, Z, C, V = nf, zf, cf, vf
            set_r(a["rd"], res, sf)
        elif k == "logic_imm":
            lhs, rhs = get_r(a["rn"], sf), z3.BitVecVal(a["imm"], w)
            opc = a["opc"]
            res = (lhs & rhs) if opc in (0, 3) else ((lhs | rhs) if opc == 1 else (lhs ^ rhs))
            if opc == 3:
                N, Z, C, V = z3.Extract(w - 1, w - 1, res) == 1, res == z3.BitVecVal(0, w), z3.BoolVal(False), z3.BoolVal(False)
            set_r(a["rd"], res, sf)
        elif k == "logic_reg":
            lhs = get_r(a["rn"], sf)
            rhs = shift_z3(get_r(a["rm"], sf), sf, a["shift_t"], a["amount"])
            if a["invert"]:
                rhs = ~rhs
            opc = a["opc"]
            res = (lhs & rhs) if opc in (0, 3) else ((lhs | rhs) if opc == 1 else (lhs ^ rhs))
            if opc == 3:
                N, Z, C, V = z3.Extract(w - 1, w - 1, res) == 1, res == z3.BitVecVal(0, w), z3.BoolVal(False), z3.BoolVal(False)
            set_r(a["rd"], res, sf)
        elif k == "mov_wide":
            sh = a["hw"] * 16
            val = a["imm16"] << sh
            if a["opc"] == 2:
                set_r(a["rd"], z3.BitVecVal(val, w), sf)
            elif a["opc"] == 0:
                set_r(a["rd"], z3.BitVecVal((~val) & (MASK64 if sf else MASK32), w), sf)
            else:
                clr = (~(0xFFFF << sh)) & (MASK64 if sf else MASK32)
                set_r(a["rd"], (get_r(a["rd"], sf) & z3.BitVecVal(clr, w)) | z3.BitVecVal(val, w), sf)
        elif k == "bitfield":
            opc, immr, imms = a["opc"], a["immr"], a["imms"]
            if immr < 0 or imms < 0 or immr >= w or imms >= w:
                return None
            src = get_r(a["rn"], sf)
            if imms >= immr:
                width = imms - immr + 1
                sub_bits = z3.Extract(imms, immr, src)
                if opc == 2:
                    set_r(a["rd"], z3.ZeroExt(w - width, sub_bits) if width < w else sub_bits, sf)
                elif opc == 0:
                    set_r(a["rd"], z3.SignExt(w - width, sub_bits) if width < w else sub_bits, sf)
                else:
                    mask = (1 << width) - 1
                    extr = z3.ZeroExt(w - width, sub_bits) if width < w else sub_bits
                    set_r(a["rd"], (get_r(a["rd"], sf) & z3.BitVecVal((~mask) & (MASK64 if sf else MASK32), w)) | extr, sf)
            else:
                lsb = w - immr
                width = imms + 1
                if width > w or (lsb + width) > w:
                    return None
                low_bits = z3.Extract(width - 1, 0, src)
                ins = (z3.ZeroExt(w - width, low_bits) if width < w else low_bits) << lsb
                if opc == 2:
                    set_r(a["rd"], ins, sf)
                elif opc == 0:
                    top_end = lsb + width - 1
                    sub_b = z3.Extract(top_end, 0, ins)
                    set_r(a["rd"], z3.SignExt(w - (top_end + 1), sub_b) if (top_end + 1) < w else sub_b, sf)
                else:
                    mask = ((1 << width) - 1) << lsb
                    set_r(a["rd"], (get_r(a["rd"], sf) & z3.BitVecVal((~mask) & (MASK64 if sf else MASK32), w)) | ins, sf)
        elif k == "extr":
            lsb = a["lsb"]
            if lsb < 0 or lsb >= w:
                return None
            hi, lo = get_r(a["rn"], sf), get_r(a["rm"], sf)
            res = lo if lsb == 0 else z3.Extract(lsb + w - 1, lsb, z3.Concat(hi, lo))
            set_r(a["rd"], res, sf)
        elif k == "ccmp":
            rhs = z3.BitVecVal(a["rm_or_imm5"], w) if a["is_imm"] else get_r(a["rm_or_imm5"], sf)
            _, nf, zf, cf, vf = addsub_flags(sf, a["sub"], get_r(a["rn"], sf), rhs)
            cnd = cond_z3(a["cond"])
            nzcv = a["nzcv"]
            N = z3.If(cnd, nf, z3.BoolVal(bool((nzcv >> 3) & 1)))
            Z = z3.If(cnd, zf, z3.BoolVal(bool((nzcv >> 2) & 1)))
            C = z3.If(cnd, cf, z3.BoolVal(bool((nzcv >> 1) & 1)))
            V = z3.If(cnd, vf, z3.BoolVal(bool(nzcv & 1)))
        elif k == "csel":
            tv, fv = get_r(a["rn"], sf), get_r(a["rm"], sf)
            if a["inv"]:
                fv = ~fv
            if a["inc"]:
                fv = fv + z3.BitVecVal(1, w)
            set_r(a["rd"], z3.If(cond_z3(a["cond"]), tv, fv), sf)
        elif k == "dp2":
            nv, mv = get_r(a["rn"], sf), get_r(a["rm"], sf)
            opc = a["opcode"]
            sh = mv & z3.BitVecVal(w - 1, w)
            if opc == 2:
                set_r(a["rd"], z3.If(mv == 0, z3.BitVecVal(0, w), z3.UDiv(nv, mv)), sf)
            elif opc == 3:
                min_s = z3.BitVecVal(1 << (w - 1), w)
                set_r(a["rd"], z3.If(mv == 0, z3.BitVecVal(0, w), z3.If(z3.And(nv == min_s, mv == z3.BitVecVal(-1, w)), min_s, nv / mv)), sf)
            elif opc == 8:
                set_r(a["rd"], nv << sh, sf)
            elif opc == 9:
                set_r(a["rd"], z3.LShR(nv, sh), sf)
            elif opc == 10:
                set_r(a["rd"], nv >> sh, sf)
            elif opc == 11:
                set_r(a["rd"], z3.If(sh == 0, nv, z3.LShR(nv, sh) | (nv << (z3.BitVecVal(w, w) - sh))), sf)
        elif k == "dp1":
            v = get_r(a["rn"], sf)
            opc = a["opcode"]
            if opc == 0:  # RBIT
                bits = [z3.Extract(i, i, v) for i in range(w)]
                set_r(a["rd"], z3.Concat(*bits), sf)
            elif opc == 1:  # REV16
                chunks = []
                for pos in range(w - 16, -1, -16):
                    chunks.extend([z3.Extract(pos + 7, pos, v), z3.Extract(pos + 15, pos + 8, v)])
                set_r(a["rd"], z3.Concat(*chunks), sf)
            elif opc == 2:  # REV32
                chunks = []
                for pos in range(w - 32, -1, -32):
                    chunks.extend([z3.Extract(pos + b * 8 + 7, pos + b * 8, v) for b in range(4)])
                set_r(a["rd"], z3.Concat(*chunks), sf)
            elif opc == 3:  # REV64 (unallocated if sf == 0)
                if sf == 0:
                    return None
                chunks = [z3.Extract(b * 8 + 7, b * 8, v) for b in range(8)]
                set_r(a["rd"], z3.Concat(*chunks), 1)
            elif opc in (4, 5):  # CLZ / CLS
                target = v if opc == 4 else (v ^ (v >> (w - 1)))
                res = z3.BitVecVal(w, w)
                for bit_i in range(w):
                    res = z3.If(z3.Extract(bit_i, bit_i, target) == 1, z3.BitVecVal(w - 1 - bit_i, w), res)
                if opc == 5:
                    res = z3.If(target == 0, z3.BitVecVal(w - 1, w), res - z3.BitVecVal(1, w))
                set_r(a["rd"], res, sf)
        elif k == "madd":
            prod = get_r(a["rn"], sf) * get_r(a["rm"], sf)
            acc = get_r(a["ra"], sf)
            set_r(a["rd"], (acc - prod) if a["sub"] else (acc + prod), sf)
        elif k == "maddl":
            n32, m32 = get_r(a["rn"], 0), get_r(a["rm"], 0)
            prod = (z3.ZeroExt(32, n32) * z3.ZeroExt(32, m32)) if a["unsigned"] else (z3.SignExt(32, n32) * z3.SignExt(32, m32))
            acc = get_r(a["ra"], 1)
            set_r(a["rd"], (acc - prod) if a["sub"] else (acc + prod), 1)
        elif k == "mulh":
            n64, m64 = get_r(a["rn"], 1), get_r(a["rm"], 1)
            wide = (z3.ZeroExt(64, n64) * z3.ZeroExt(64, m64)) if a["unsigned"] else (z3.SignExt(64, n64) * z3.SignExt(64, m64))
            set_r(a["rd"], z3.Extract(127, 64, wide), 1)
        else:
            return None
    return None


DEFAULT_Z3_RLIMIT = 20_000_000


def prove_arm64_equiv_z3(
    base_raw: bytes,
    cand_raw: bytes,
    timeout_ms: int = 1000,
    ret_regs: tuple[int, ...] = (0,),
    rlimit: int = DEFAULT_Z3_RLIMIT,
    return_smt2: bool = False,
) -> dict[str, Any]:
    """Formally prove equivalence across ALL `2^384` (x0..x5) inputs via Z3, supporting single (`x0`) or multi-register (`x0..x1`) returns."""
    try:
        import z3  # type: ignore
    except ImportError:
        return {"available": False, "status": "z3_not_installed", "proved_equiv": False}

    ops_base = decode_arm64_sequence(base_raw)
    ops_cand = decode_arm64_sequence(cand_raw)
    if ops_base is None or ops_cand is None:
        return {"available": True, "status": "unsupported_insn", "proved_equiv": False}

    with _Z3_LOCK:
        try:
            xs = [z3.BitVec(f"x{i}", 64) for i in range(6)]
            eb = _eval_z3_sequence(ops_base, xs, uninit_tag="base", ret_regs=ret_regs)
            ec = _eval_z3_sequence(ops_cand, xs, uninit_tag="cand", ret_regs=ret_regs)
            if eb is None or ec is None:
                return {"available": True, "status": "unsupported_ir", "proved_equiv": False}

            eb_tuple = eb if isinstance(eb, tuple) else (eb,)
            ec_tuple = ec if isinstance(ec, tuple) else (ec,)

            solver = z3.Solver()
            solver.set("timeout", int(timeout_ms))
            if rlimit and rlimit > 0:
                solver.set("rlimit", int(rlimit))
            diffs = [b != c for b, c in zip(eb_tuple, ec_tuple)]
            solver.add(diffs[0] if len(diffs) == 1 else z3.Or(*diffs))
            smt2_cert: str | None = None
            if return_smt2:
                smt2_cert = "(set-logic QF_BV)\n" + solver.to_smt2()
            chk = solver.check()
        except Exception as exc:
            return {"available": True, "status": f"z3_eval_error:{type(exc).__name__}", "proved_equiv": False}
        if chk == z3.unsat:
            tag = "proved_equiv_all_2_384" if ret_regs == (0,) else f"proved_equiv_all_2_384_regs_{'_'.join(str(r) for r in ret_regs)}"
            res: dict[str, Any] = {
                "available": True,
                "status": tag,
                "proved_equiv": True,
                "ret_regs": list(ret_regs),
                "rlimit": int(rlimit),
            }
            if smt2_cert is not None:
                res["smt2"] = smt2_cert
            return res
        if chk == z3.sat:
            m = solver.model()
            ce = [int(m.evaluate(x, model_completion=True).as_long()) for x in xs]
            out_b = [int(m.evaluate(e, model_completion=True).as_long()) for e in eb_tuple]
            out_c = [int(m.evaluate(e, model_completion=True).as_long()) for e in ec_tuple]
            res = {
                "available": True,
                "status": "counterexample_found",
                "proved_equiv": False,
                "ret_regs": list(ret_regs),
                "rlimit": int(rlimit),
                "counterexample": {
                    "inputs": ce,
                    "expected": out_b[0] if len(out_b) == 1 else out_b,
                    "actual": out_c[0] if len(out_c) == 1 else out_c,
                },
            }
            if smt2_cert is not None:
                res["smt2"] = smt2_cert
            return res
        return {"available": True, "status": "timeout", "proved_equiv": False, "rlimit": int(rlimit)}


# =====================================================================
# Hardware-Oracle `selfcheck` (Compare Lifter vs Real Apple M1 Silicon!)
# =====================================================================

def selfcheck_lifter_on_corpus(jsonl_path: Path, limit: int = 0) -> dict[str, Any]:
    """Compare `lift_arm64_to_c(raw)` compiled via Clang against real Apple M1 `MAP_JIT` outputs."""
    from pipeline.extract_universal_leaves import parse_macho_functions, trim_arm64_trailing_nops
    from verifier.client import ARM64VerifierPool

    rows = [json.loads(ln) for ln in jsonl_path.read_text().splitlines() if ln.strip()]
    if limit > 0:
        rows = rows[:limit]

    lifted: list[tuple[dict[str, Any], str]] = []
    skipped = 0
    for r in rows:
        raw = bytes.fromhex(r["arm64_hex"])
        body = lift_arm64_to_c(raw)
        if body is None:
            skipped += 1
        else:
            lifted.append((r, body))

    if not lifted:
        return {"total": len(rows), "lifted": 0, "skipped": skipped, "verified_exact": 0, "mismatches": []}

    # Batch-compile lifted C functions in chunks of 64 for ultra-fast M1 selfcheck
    pool = ARM64VerifierPool(num_workers=2)
    verified_exact = 0
    compile_err = 0
    mismatches: list[dict[str, Any]] = []
    try:
        for start in range(0, len(lifted), 64):
            chunk = lifted[start : start + 64]
            with tempfile.TemporaryDirectory(prefix="anc_lift_chk_") as td:
                c_src = ["#include <stdint.h>", "#include <limits.h>"]
                for j, (_r, body) in enumerate(chunk):
                    c_src.append(
                        f"__attribute__((noinline)) uint64_t lift_fn_{j}("
                        "uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {\n"
                        "  (void)x0; (void)x1; (void)x2; (void)x3; (void)x4; (void)x5;\n"
                        f"  {body}\n"
                        "}"
                    )
                c_path = Path(td) / "batch.c"
                o_path = Path(td) / "batch.o"
                c_path.write_text("\n".join(c_src) + "\n")
                from verifier.toolchain import find_clang, toolchain_env

                p = subprocess.run(
                    [find_clang(), "-arch", "arm64", "-O2", "-fno-vectorize", "-mgeneral-regs-only", "-c", str(c_path), "-o", str(o_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=toolchain_env(),
                )
                if p.returncode != 0 or not o_path.exists():
                    compile_err += len(chunk)
                    continue
                buf = o_path.read_bytes()
                fns = parse_macho_functions(memoryview(buf), 0, len(buf))
                by_idx = {}
                for name, fn in fns.items():
                    if "lift_fn_" in name:
                        idx = int(name.split("lift_fn_")[-1])
                        by_idx[idx] = trim_arm64_trailing_nops(fn.raw)

                batch_items = []
                row_refs = []
                for j, (r, _body) in enumerate(chunk):
                    raw_lifted = by_idx.get(j)
                    if not raw_lifted:
                        compile_err += 1
                        continue
                    inputs = json.loads(r["test_inputs_json"])
                    expected = [int(x) for x in json.loads(r["test_outputs_json"])]
                    batch_items.append({
                        "code_hex": raw_lifted.hex(),
                        "inputs": inputs,
                        "expected": expected,
                        "bench_iters": 0,
                        "require_pure_leaf": False,
                    })
                    row_refs.append(r)

                results = pool.verify_batch(batch_items)
                for r, res in zip(row_refs, results):
                    if res["ok"] and res["passed"] == res["total"]:
                        verified_exact += 1
                    else:
                        mismatches.append({"id": r["id"], "symbol": r.get("symbol", ""), "passed": res["passed"], "total": res["total"], "arm64_asm": r.get("arm64_asm", "")})
    finally:
        pool.close()

    return {
        "total": len(rows),
        "lifted": len(lifted),
        "skipped_unsupported": skipped,
        "compile_err": compile_err,
        "verified_exact": verified_exact,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
    }


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "colab_bundle" / "test.jsonl"
    res = selfcheck_lifter_on_corpus(p)
    print(json.dumps(res, indent=2))
