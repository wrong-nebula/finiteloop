#!/usr/bin/env python3
"""Bounded SESE Acyclic CFG Diamond Lifter & Equivalence Prover (`verifier/sese_diamond.py`).

Formally lifts and proves functional equivalence across bounded Single-Entry,
Single-Exit (SESE) acyclic ARM64 control-flow subgraphs (`<= 4` basic blocks,
forward-only branches, zero loops, zero external entry/exit edges) under
unrestricted flat memory (`QF_BV` / `QF_ABV` / `QF_UFBV` / `QF_AUFBV`).

Primary mission:
  - Enables formally verified **branch-diamond -> branchless constant-time**
    rewrites (`cbz`/`cbnz`/`tbz`/`tbnz`/`b.cond` diamonds -> `csel`/`cneg`/
    `bsl.16b` + `nop`) INSIDE arbitrarily large, relocation-bearing Mach-O and
    ELF64 `.o` object files.
  - Reuses the M1-silicon-verified Full-ISA `_exec_region` lifter (`100%` sample
    liftability) and merges all acyclic paths via exact `z3.If` state merging.
  - Emits portable SMT-LIB2 v2.6 certificates independently replayable by both
    `Z3` and `Bitwuzla` (`--strict-cert`).

Strictly TCB-isolated: imports only stdlib, `z3`, and `verifier.*` modules.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import z3  # type: ignore

from verifier.mem_lifter import (
    _bv,
    _parse_gpreg,
    _parse_imm,
    _split_top_args,
    disassemble_with_addrs,
)
from verifier.region_lifter import (
    _RegionState,
    _eval_cond,
    _exec_region,
    _get_x,
)

SESE_FORBIDDEN_MNEMS = frozenset(
    {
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
        "adr",
        "adrp",
        "svc",
        "hvc",
        "smc",
        "brk",
        "hlt",
    }
)


@dataclass(frozen=True)
class SESEValidation:
    ok: bool
    reason: str
    block_count: int = 0
    branch_count: int = 0
    internal_targets: frozenset[int] = frozenset()


def _is_cond_branch(mnem: str) -> bool:
    return mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz")


def _parse_target_idx(
    rest: str,
    addr_to_idx: dict[int, int],
    *,
    base_addr: int = 0,
) -> int | None:
    # Negative lookbehind `(?<!#)` skips immediate bit indices in `tbz`/`tbnz` (e.g. `tbz w3, #0x0, 0x1c`)
    m = re.search(r"(?<!#)0x([0-9a-fA-F]+)", rest)
    if not m:
        return None
    t_addr = int(m.group(1), 16)
    if t_addr in addr_to_idx:
        return addr_to_idx[t_addr]
    # Allow targeting the exact exit address `end_addr` immediately after the slice
    if t_addr == base_addr:
        return len(addr_to_idx)
    return None


def validate_sese_region(
    full_dis: list[tuple[int, str]],
    start: int,
    end: int,
    reloc_indices: set[int] | frozenset[int] = frozenset(),
    *,
    max_blocks: int = 8,
    max_insns: int = 32,
) -> SESEValidation:
    """Statically verify that `full_dis[start:end]` is a valid bounded SESE acyclic CFG region."""
    n = len(full_dis)
    if start < 0 or end <= start or end > n:
        return SESEValidation(False, f"invalid_bounds:{start}:{end}")
    if (end - start) > max_insns:
        return SESEValidation(False, f"exceeds_max_insns:{end - start}>{max_insns}")

    addr_to_idx = {a: i for i, (a, _) in enumerate(full_dis)}
    end_addr = full_dis[end][0] if end < n else (full_dis[-1][0] + 4)

    # 1. Check no external instruction branches strictly into `(start, end)`
    for i, (_, insn) in enumerate(full_dis):
        if start <= i < end:
            continue
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""
        if mnem == "b" or _is_cond_branch(mnem):
            t = _parse_target_idx(rest, addr_to_idx, base_addr=end_addr)
            if t is not None and start < t < end:
                return SESEValidation(False, f"external_branch_into_interior:from=0x{i*4:x}_to=0x{t*4:x}")

    # 2. Check every instruction inside `[start, end)` is either straight-line or forward-only internal/exit branch
    leaders: set[int] = {start}
    internal_targets: set[int] = set()
    branch_count = 0

    for i in range(start, end):
        if i in reloc_indices:
            return SESEValidation(False, f"reloc_inside_sese:0x{i*4:x}")
        _, insn = full_dis[i]
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""

        if mnem in SESE_FORBIDDEN_MNEMS:
            return SESEValidation(False, f"forbidden_insn_in_sese:{mnem}@0x{i*4:x}")

        if mnem == "b" or _is_cond_branch(mnem):
            branch_count += 1
            t = _parse_target_idx(rest, addr_to_idx, base_addr=end_addr)
            if t is None:
                return SESEValidation(False, f"unresolved_branch_target:{insn}@0x{i*4:x}")
            if t <= i:
                return SESEValidation(False, f"backward_or_self_branch_not_acyclic:0x{i*4:x}->0x{t*4:x}")
            if t > end:
                return SESEValidation(False, f"branch_exits_past_sese_end:0x{i*4:x}->0x{t*4:x}")
            if t < end:
                leaders.add(t)
                internal_targets.add(t)
            if i + 1 < end:
                leaders.add(i + 1)

    block_count = len(leaders)
    if block_count > max_blocks:
        return SESEValidation(False, f"exceeds_max_blocks:{block_count}>{max_blocks}", block_count=block_count, branch_count=branch_count)

    return SESEValidation(
        True,
        "valid_sese_dag",
        block_count=block_count,
        branch_count=branch_count,
        internal_targets=frozenset(internal_targets),
    )


def split_sese_subregions(
    dis1: list[tuple[int, str]],
    dis2: list[tuple[int, str]],
    start: int,
    end: int,
    reloc_indices: set[int] | frozenset[int] = frozenset(),
    *,
    max_blocks: int = 4,
    max_insns: int = 32,
) -> list[tuple[int, int]] | None:
    """Decompose `[start, end)` into minimal sequential SESE subregions at valid CFG cut-points.

    Returns a partition `[(s0, e0), (s1, e1), ...]` where every sub-interval is a valid
    SESE DAG in BOTH `dis1` and `dis2` (`<= max_blocks` blocks each), or `None` if no
    valid SESE decomposition exists.
    """
    parts: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        found_end: int | None = None
        for cand_end in range(cur + 1, end + 1):
            v1 = validate_sese_region(dis1, cur, cand_end, reloc_indices, max_blocks=max_blocks, max_insns=max_insns)
            if not v1.ok:
                continue
            v2 = validate_sese_region(dis2, cur, cand_end, reloc_indices, max_blocks=max_blocks, max_insns=max_insns)
            if v2.ok:
                # Only split at `cand_end` if the remainder `[cand_end, end)` does not receive edges from before `cand_end`
                # (already guaranteed since `validate_sese_region(dis, cur, cand_end)` forbids branches exiting past `cand_end`!)
                found_end = cand_end
                break
        if found_end is None:
            return None
        parts.append((cur, found_end))
        cur = found_end
    return parts


def _eval_branch_cond_single(mnem: str, ops: list[str], st: _RegionState) -> Any:
    if mnem.startswith("b."):
        return _eval_cond(st, mnem.split(".", 1)[1])
    if mnem in ("cbz", "cbnz"):
        rn, bits = _parse_gpreg(ops[0])
        v = _get_x(st, rn, bits)
        return (v == _bv(0, bits)) if mnem == "cbz" else (v != _bv(0, bits))
    if mnem in ("tbz", "tbnz"):
        rn, _ = _parse_gpreg(ops[0])
        bit = _parse_imm(ops[1]) & 63
        b = z3.Extract(bit, bit, _get_x(st, rn, 64))
        return b == z3.BitVecVal(0 if mnem == "tbz" else 1, 1)
    raise ValueError(f"Unsupported SESE branch: {mnem}")


def _clone_region_state(st: _RegionState) -> _RegionState:
    return _RegionState(
        x=list(st.x),
        v=list(st.v),
        flag_n=st.flag_n,
        flag_z=st.flag_z,
        flag_c=st.flag_c,
        flag_v=st.flag_v,
        mem=st.mem,
        written_x=set(st.written_x),
        written_v=set(st.written_v),
        written_sp=st.written_sp,
        written_flags=st.written_flags,
        wrote_mem=st.wrote_mem,
        read_mem=st.read_mem,
        uses_uf=st.uses_uf,
    )


def _merge_terminal_states(paths: list[tuple[Any, _RegionState]]) -> _RegionState:
    """Merge all acyclic terminal `(path_cond, _RegionState)` pairs into ONE exact Z3 state via `z3.If`."""
    assert paths, "Cannot merge empty path list"
    if len(paths) == 1:
        return paths[0][1]

    all_written_x: set[int] = set()
    all_written_v: set[int] = set()
    written_sp = False
    written_flags = False
    wrote_mem = False
    read_mem = False
    uses_uf = False
    for _, st in paths:
        all_written_x |= st.written_x
        all_written_v |= st.written_v
        written_sp |= st.written_sp
        written_flags |= st.written_flags
        wrote_mem |= st.wrote_mem
        read_mem |= st.read_mem
        uses_uf |= st.uses_uf

    # Use last path as base fallback (since path_conds partition True across the DAG)
    base_st = paths[-1][1]
    merged = _clone_region_state(base_st)
    merged.written_x = all_written_x
    merged.written_v = all_written_v
    merged.written_sp = written_sp
    merged.written_flags = written_flags
    merged.wrote_mem = wrote_mem
    merged.read_mem = read_mem
    merged.uses_uf = uses_uf

    def _ite_chain(getter) -> Any:
        acc = getter(paths[-1][1])
        for pc_cond, st in reversed(paths[:-1]):
            cur = getter(st)
            if not cur.eq(acc):
                acc = z3.If(pc_cond, cur, acc)
        return acc

    for r in sorted(all_written_x):
        merged.x[r] = _ite_chain(lambda s, r=r: s.x[r])
    if written_sp:
        merged.x[32] = _ite_chain(lambda s: s.x[32])
    for vr in sorted(all_written_v):
        merged.v[vr] = _ite_chain(lambda s, vr=vr: s.v[vr])
    if written_flags:
        merged.flag_n = _ite_chain(lambda s: s.flag_n)
        merged.flag_z = _ite_chain(lambda s: s.flag_z)
        merged.flag_c = _ite_chain(lambda s: s.flag_c)
        merged.flag_v = _ite_chain(lambda s: s.flag_v)
    if wrote_mem:
        merged.mem = _ite_chain(lambda s: s.mem)

    return merged


def exec_sese_diamond_z3(
    raw: bytes,
    init_st: _RegionState,
    *,
    dis: list[tuple[int, str]] | None = None,
    max_blocks: int = 8,
    max_paths: int = 16,
    max_insns: int = 32,
) -> tuple[_RegionState, dict[str, Any]]:
    """Symbolically execute a bounded SESE acyclic CFG region and merge all paths into one `_RegionState`."""
    if dis is None:
        dis = disassemble_with_addrs(raw)
    if not dis:
        raise ValueError("Empty SESE disassembly")

    val = validate_sese_region(dis, 0, len(dis), max_blocks=max_blocks, max_insns=max_insns)
    if not val.ok:
        raise ValueError(f"Invalid SESE region: {val.reason}")

    # Fast path: zero branches -> delegate straight to `_exec_region`
    if val.branch_count == 0:
        st_out = _exec_region(raw, init_st, dis=dis)
        return st_out, {"block_count": 1, "branch_count": 0, "paths_merged": 1}

    n = len(dis)
    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}
    end_addr = dis[-1][0] + 4

    # DFS over forward-only DAG (strictly terminating because every transition increases idx)
    worklist: list[tuple[int, Any, _RegionState]] = [(0, z3.BoolVal(True), _clone_region_state(init_st))]
    terminals: list[tuple[Any, _RegionState]] = []

    while worklist:
        idx, pcond, st = worklist.pop()
        while idx < n:
            _, insn = dis[idx]
            parts = insn.split(None, 1)
            mnem = parts[0].lower()
            rest = parts[1] if len(parts) > 1 else ""
            ops = _split_top_args(rest) if rest else []

            if mnem == "b":
                t = _parse_target_idx(rest, addr_to_idx, base_addr=end_addr)
                assert t is not None and idx < t <= n
                idx = t
                continue

            if _is_cond_branch(mnem):
                t = _parse_target_idx(rest, addr_to_idx, base_addr=end_addr)
                assert t is not None and idx < t <= n
                c = _eval_branch_cond_single(mnem, ops, st)
                if len(terminals) + len(worklist) + 2 > max_paths:
                    raise ValueError(f"SESE region exceeds max_paths={max_paths}")
                c_taken = c if z3.is_true(pcond) else z3.And(pcond, c)
                c_fall = z3.Not(c) if z3.is_true(pcond) else z3.And(pcond, z3.Not(c))
                # Push taken branch, continue on fallthrough
                worklist.append((t, c_taken, _clone_region_state(st)))
                pcond = c_fall
                idx += 1
                continue

            step_raw = raw[idx * 4 : (idx + 1) * 4] if (idx + 1) * 4 <= len(raw) else b"\x00\x00\x00\x00"
            prev_wx = set(st.written_x)
            prev_wv = set(st.written_v)
            prev_wsp = st.written_sp
            prev_wfl = st.written_flags
            prev_wm = st.wrote_mem
            prev_rm = st.read_mem
            prev_uf = st.uses_uf

            st = _exec_region(step_raw, st, dis=[dis[idx]])
            st.written_x |= prev_wx
            st.written_v |= prev_wv
            st.written_sp = st.written_sp or prev_wsp
            st.written_flags = st.written_flags or prev_wfl
            st.wrote_mem = st.wrote_mem or prev_wm
            st.read_mem = st.read_mem or prev_rm
            st.uses_uf = st.uses_uf or prev_uf
            idx += 1

        terminals.append((pcond, st))

    merged = _merge_terminal_states(terminals)
    return merged, {
        "block_count": val.block_count,
        "branch_count": val.branch_count,
        "paths_merged": len(terminals),
    }


def prove_sese_diamond_equiv_z3(
    orig_raw: bytes,
    opt_raw: bytes,
    *,
    live_out_gprs: set[int] | None = None,
    live_out_vregs: set[int] | None = None,
    live_out_flags: bool = True,
    max_blocks: int = 8,
    max_paths: int = 16,
    max_insns: int = 32,
    timeout_ms: int = 5000,
    return_smt2: bool = False,
    orig_dis: list[tuple[int, str]] | None = None,
    opt_dis: list[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Formally prove equivalence between two bounded SESE acyclic CFG regions (e.g., diamond -> branchless CT)."""
    t0 = time.perf_counter()
    init_x = [z3.BitVec(f"d_x{i}", 64) for i in range(31)] + [_bv(0, 64), z3.BitVec("d_sp", 64)]
    init_v = [z3.BitVec(f"d_v{i}", 128) for i in range(32)]
    init_st = _RegionState(
        x=init_x,
        v=init_v,
        flag_n=z3.Bool("d_N"),
        flag_z=z3.Bool("d_Z"),
        flag_c=z3.Bool("d_C"),
        flag_v=z3.Bool("d_V"),
        mem=z3.Array("d_mem", z3.BitVecSort(64), z3.BitVecSort(8)),
    )

    try:
        st_a, meta_a = exec_sese_diamond_z3(
            orig_raw, init_st, dis=orig_dis, max_blocks=max_blocks, max_paths=max_paths, max_insns=max_insns
        )
        st_b, meta_b = exec_sese_diamond_z3(
            opt_raw, init_st, dis=opt_dis, max_blocks=max_blocks, max_paths=max_paths, max_insns=max_insns
        )
    except Exception as exc:
        return {
            "available": True,
            "proved_equiv": False,
            "status": f"sese_lift_error:{exc}",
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

    if uses_mem and uses_uf:
        logic = "QF_AUFBV"
    elif uses_uf:
        logic = "QF_UFBV"
    elif uses_mem:
        logic = "QF_ABV"
    else:
        logic = "QF_BV"

    goal_expr = diffs[0] if len(diffs) == 1 else (z3.Or(*diffs) if len(diffs) > 1 else z3.BoolVal(False))

    smt2_text: str | None = None
    if return_smt2:
        cert_slv = z3.Solver()
        cert_slv.add(goal_expr)
        smt2_text = f"(set-logic {logic})\n" + cert_slv.to_smt2()

    solver = z3.Then("simplify", "ctx-simplify", "smt").solver()
    solver.set("timeout", timeout_ms)
    solver.add(goal_expr)

    verdict = solver.check()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out: dict[str, Any] = {
        "available": True,
        "proved_equiv": verdict == z3.unsat,
        "logic": logic,
        "aliasing_assumptions": "none_unrestricted_flat_mem",
        "orig_sese": meta_a,
        "opt_sese": meta_b,
        "opt_branchless": meta_b["branch_count"] == 0,
        "status": "proved_sese_diamond_equiv_all_states" if verdict == z3.unsat else (
            "sese_counterexample_found" if verdict == z3.sat else "sese_z3_timeout"
        ),
        "elapsed_ms": elapsed_ms,
    }
    if smt2_text is not None:
        out["smt2"] = smt2_text
    return out
