"""MILP / Z3 Slot-Reuse Zero-Spill ARM64 Register Allocator (`anc_opt/spill_elim.py`).

Inspired by Percepta's MILP residual-stream slot-reuse compiler (`constructing-llm-computer`):
eliminates temporary `sp` stack-spill round-trips (`str`/`ldr`/`stp`/`ldp [sp, #off]`) by
solving an exact non-interference slot-coloring problem in `z3.Optimize` over free AAPCS64
caller-saved scratch registers (`x8..x15`), removing the entire stack frame (`sub sp`/`add sp`)
when all spills vanish.

Lives outside the TCB (`anc_opt/`): EVERY rewritten candidate is deterministically encoded via
`mlx_compiler/arm64_asm_encoder.py` and formally proved bit-exact via `verifier/mem_lifter.py`
(`alias_mode="same_or_disjoint"`) + optional `Bitwuzla --strict-cert` replay.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from typing import Any

import z3  # type: ignore

from mlx_compiler.arm64_asm_encoder import encode_arm64_asm
from verifier.mem_lifter import disassemble_with_addrs, prove_mem64_equiv_z3
from verifier.smt_cert import replay_smt2_certificate


# AAPCS64 caller-saved scratch registers safe to use in leaf functions without saving
SCRATCH_GPRS: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15)

_REG_RE = re.compile(r"\b([xw])(\d+)\b", re.I)
_SP_STR_RE = re.compile(r"^(str|stur)\s+([xw]\d+),\s*\[sp(?:,\s*#(-?(?:0x[0-9a-f]+|\d+)))?\]$", re.I)
_SP_LDR_RE = re.compile(r"^(ldr|ldur)\s+([xw]\d+),\s*\[sp(?:,\s*#(-?(?:0x[0-9a-f]+|\d+)))?\]$", re.I)
_SP_SUB_RE = re.compile(r"^sub\s+sp,\s*sp,\s*#(0x[0-9a-f]+|\d+)$", re.I)
_SP_ADD_RE = re.compile(r"^add\s+sp,\s*sp,\s*#(0x[0-9a-f]+|\d+)$", re.I)


@dataclass
class SpillSlot:
    offset: int
    width: int  # 32 or 64
    def_indices: list[int]
    use_indices: list[int]

    @property
    def live_start(self) -> int:
        return min(self.def_indices)

    @property
    def live_end(self) -> int:
        return max(self.use_indices) if self.use_indices else max(self.def_indices)


def _reg_num(tok: str) -> tuple[int, int]:
    t = tok.strip().lower()
    return (int(t[1:]), 64 if t[0] == "x" else 32)


def _regs_touched(insn: str) -> set[int]:
    out: set[int] = set()
    for _w, num in _REG_RE.findall(insn):
        n = int(num)
        if 0 <= n <= 30:
            out.add(n)
    return out


def analyze_spills_and_liveness(dis: list[tuple[int, str]]) -> tuple[dict[int, SpillSlot], dict[int, set[int]], bool]:
    """Analyze straight-line/leaf ARM64 disassembly for non-escaping `sp` spills.

    Returns `(slots_by_off, reg_busy_at_pc, sp_safe)`.
    """
    insns = [re.sub(r"\s+", " ", txt.strip()) for _, txt in dis]
    # Reject control-flow branches inside the spill analysis window (conservative soundness)
    for ln in insns:
        mnem = ln.split(None, 1)[0].lower()
        if mnem.startswith("b.") or mnem in ("b", "bl", "blr", "br", "cbz", "cbnz", "tbz", "tbnz"):
            return {}, {}, False

    slots: dict[int, SpillSlot] = {}
    reg_busy: dict[int, set[int]] = {r: set() for r in range(31)}

    for idx, ln in enumerate(insns):
        for r in _regs_touched(ln):
            reg_busy[r].add(idx)

        if "sp" not in ln.lower() and "wsp" not in ln.lower():
            continue
        if _SP_SUB_RE.match(ln) or _SP_ADD_RE.match(ln):
            continue
        ms = _SP_STR_RE.match(ln)
        if ms:
            rnum, width = _reg_num(ms.group(2))
            off = int(ms.group(3), 0) if ms.group(3) else 0
            if off in slots and slots[off].width != width:
                return {}, {}, False
            if off not in slots:
                slots[off] = SpillSlot(off, width, [idx], [])
            else:
                slots[off].def_indices.append(idx)
            continue
        ml = _SP_LDR_RE.match(ln)
        if ml:
            rnum, width = _reg_num(ml.group(2))
            off = int(ml.group(3), 0) if ml.group(3) else 0
            if off not in slots or slots[off].width != width:
                # Read before write from stack (caller arg or uninitialized) -> do not promote
                return {}, {}, False
            slots[off].use_indices.append(idx)
            continue
        # Any other instruction touching `sp` (e.g. `add x0, sp, #8`, `stp`, pre/post-idx) -> escape/bail safely
        return {}, {}, False

    # Check overlapping byte ranges across different offsets (e.g. 64-bit at +0 and 32-bit at +4)
    offs = sorted(slots.keys())
    for i in range(len(offs)):
        for j in range(i + 1, len(offs)):
            s1, s2 = slots[offs[i]], slots[offs[j]]
            if s1.offset + (s1.width // 8) > s2.offset:
                return {}, {}, False

    return slots, reg_busy, True


def solve_spill_register_allocation(
    slots: dict[int, SpillSlot],
    reg_busy: dict[int, set[int]],
    candidate_regs: tuple[int, ...] = SCRATCH_GPRS,
) -> dict[int, int]:
    """Exact MILP / Z3 Optimize slot-reuse register assignment for spill slots.

    Returns `{spill_offset: assigned_gpr_num}` for every promoted spill slot.
    """
    if not slots:
        return {}
    opt = z3.Optimize()
    offs = sorted(slots.keys())
    assign: dict[int, Any] = {off: z3.Int(f"slot_{off}") for off in offs}

    for off in offs:
        sl = slots[off]
        lo, hi = sl.live_start, sl.live_end
        allowed = [-1]
        for r in candidate_regs:
            # Scratch reg `r` is legal iff no instruction strictly inside `(lo, hi)` touches `r`
            # AND neither `lo` nor `hi` uses `r` as a conflicting operand (conservatively check `[lo, hi]`)
            if not any(lo <= pc <= hi for pc in reg_busy.get(r, set())):
                allowed.append(r)
        opt.add(z3.Or(*[assign[off] == v for v in allowed]))

    # Non-interference between overlapping spill slots
    for i in range(len(offs)):
        for j in range(i + 1, len(offs)):
            s1, s2 = slots[offs[i]], slots[offs[j]]
            if s1.live_start <= s2.live_end and s2.live_start <= s1.live_end:
                opt.add(z3.Implies(assign[s1.offset] != -1, assign[s1.offset] != assign[s2.offset]))

    # Primary objective: maximize eliminated spill slots; secondary: pack into fewest distinct registers
    promoted_cnt = z3.Sum([z3.If(assign[off] != -1, 1, 0) for off in offs])
    used_regs = z3.Sum([
        z3.If(z3.Or(*[assign[off] == r for off in offs]), 1, 0) for r in candidate_regs
    ])
    opt.maximize(promoted_cnt * 100 - used_regs)

    if opt.check() != z3.sat:
        return {}
    m = opt.model()
    result: dict[int, int] = {}
    for off in offs:
        val = int(m.evaluate(assign[off], model_completion=True).as_long())
        if val >= 0:
            result[off] = val
    return result


def eliminate_spills_verified(
    raw: bytes,
    *,
    in_rw: bool = True,
    x2_is_buf: bool = False,
    alias_mode: str = "same_or_disjoint",
    strict_cert: bool = False,
    timeout_ms: int = 6000,
) -> dict[str, Any]:
    """Eliminate temporary stack spills via MILP slot-reuse and prove equivalence via `Z3 + Bitwuzla`."""
    dis = disassemble_with_addrs(raw)
    slots, reg_busy, sp_safe = analyze_spills_and_liveness(dis)
    if not sp_safe or not slots:
        return {
            "optimized": False,
            "reason": "no_safe_spills_found" if sp_safe else "unsupported_sp_or_cfg",
            "orig_bytes": len(raw),
            "opt_bytes": len(raw),
            "raw": raw,
        }

    alloc = solve_spill_register_allocation(slots, reg_busy)
    if not alloc:
        return {
            "optimized": False,
            "reason": "no_free_scratch_registers",
            "orig_bytes": len(raw),
            "opt_bytes": len(raw),
            "raw": raw,
        }

    all_spills_promoted = len(alloc) == len(slots)
    new_lines: list[str] = []
    for _, txt in dis:
        ln = re.sub(r"\s+", " ", txt.strip())
        if all_spills_promoted and (_SP_SUB_RE.match(ln) or _SP_ADD_RE.match(ln)):
            continue
        ms = _SP_STR_RE.match(ln)
        if ms:
            off = int(ms.group(3), 0) if ms.group(3) else 0
            if off in alloc:
                r_src, width = _reg_num(ms.group(2))
                r_dst = alloc[off]
                if r_src != r_dst:
                    pfx = "x" if width == 64 else "w"
                    new_lines.append(f"mov {pfx}{r_dst}, {pfx}{r_src}")
                continue
        ml = _SP_LDR_RE.match(ln)
        if ml:
            off = int(ml.group(3), 0) if ml.group(3) else 0
            if off in alloc:
                r_dst, width = _reg_num(ml.group(2))
                r_src = alloc[off]
                if r_dst != r_src:
                    pfx = "x" if width == 64 else "w"
                    new_lines.append(f"mov {pfx}{r_dst}, {pfx}{r_src}")
                continue
        new_lines.append(ln)

    enc = encode_arm64_asm("\n".join(new_lines), require_ret=True)
    if not enc.ok:
        return {
            "optimized": False,
            "reason": f"encode_failed:{enc.error}",
            "orig_bytes": len(raw),
            "opt_bytes": len(raw),
            "raw": raw,
        }

    zres = prove_mem64_equiv_z3(
        raw,
        enc.raw,
        in_rw=in_rw,
        x2_is_buf=x2_is_buf,
        alias_mode=alias_mode,
        timeout_ms=timeout_ms,
        return_smt2=True,
    )
    if not zres.get("proved_equiv"):
        return {
            "optimized": False,
            "reason": f"z3_rejected:{zres.get('status')}",
            "orig_bytes": len(raw),
            "opt_bytes": len(raw),
            "raw": raw,
        }

    bw_ok = None
    if strict_cert and shutil.which("bitwuzla") and zres.get("smt2"):
        rep = replay_smt2_certificate(zres["smt2"], secondary_solver="bitwuzla", strict_cert=True)
        bw_ok = bool(rep.get("ok"))
        if not bw_ok:
            return {
                "optimized": False,
                "reason": "bitwuzla_strict_cert_failed",
                "orig_bytes": len(raw),
                "opt_bytes": len(raw),
                "raw": raw,
            }

    return {
        "optimized": True,
        "orig_bytes": len(raw),
        "opt_bytes": len(enc.raw),
        "bytes_saved": len(raw) - len(enc.raw),
        "spills_promoted": len(alloc),
        "frame_elided": all_spills_promoted,
        "slot_allocation": {f"[sp+#0x{k:x}]": f"x{v}" for k, v in sorted(alloc.items())},
        "alias_mode": alias_mode,
        "z3_status": zres.get("status"),
        "bitwuzla_ok": bw_ok,
        "opt_asm": new_lines,
        "raw": enc.raw,
        "smt2": zres.get("smt2"),
    }
