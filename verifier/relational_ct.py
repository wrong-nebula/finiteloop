#!/usr/bin/env python3
"""Relational Constant-Time 2-Safety Self-Composition Prover (`verifier/relational_ct.py`).

Formally proves or refutes architectural constant-time non-interference for ARM64
regions and bounded-CFG functions using Z3 2-safety self-composition over
unrestricted flat memory (`QF_BV` / `QF_ABV` / `QF_UFBV` / `QF_AUFBV`).

Given two executions `(L, R)` that agree on all PUBLIC inputs and may differ
arbitrarily on all SECRET inputs, checks whether ANY side-channel observation
can diverge:
  1. **Memory address leakage (`mem_addr`):** For every load/store (`ldr*`, `str*`,
     `ldp`, `stp`, `ld1`, `st1`, `st4`), proves `EA_L == EA_R`.
     Catches computed-address S-box / cache-timing leaks (`ldrb w16, [sbox, secret]`,
     e.g., TinyAES `_KeyExpansion` / `_Cipher`).
  2. **Control-flow leakage (`branch_cond`):** For every conditional branch
     (`b.cond`, `cbz`, `cbnz`, `tbz`, `tbnz`), proves `cond_L == cond_R`.
     Catches secret-dependent branches while formally CLEARING public-counter loops
     and public-input branches.
  3. **Variable-latency division leakage (`div_op`):** For every `udiv`/`sdiv`,
     proves `(num_L == num_R) && (den_L == den_R)`.

Outputs portable SMT-LIB2 v2.6 certificates independently replayable by both
`Z3` and `Bitwuzla` (`--strict-cert`), or exact concrete `(L, R)` leak witnesses
pinpointing the leaking instruction address and diverging observable.

Strictly TCB-isolated: imports only stdlib, `z3`, and `verifier.*` modules.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    _set_x,
)
from verifier.smt_cert import replay_smt2_certificate


@dataclass(frozen=True)
class CTPolicy:
    """Explicit public vs secret input classification for 2-safety CT verification."""

    name: str = "abi_secret_mem"
    secret_gprs: frozenset[int] = field(default_factory=frozenset)
    secret_vregs: frozenset[int] = field(default_factory=lambda: frozenset(range(32)))
    secret_mem: bool = True
    secret_sp: bool = False
    secret_flags: bool = False

    @classmethod
    def from_preset(
        cls,
        preset: str = "abi_secret_mem",
        *,
        secret_gprs: Sequence[int] | None = None,
        public_gprs: Sequence[int] | None = None,
    ) -> "CTPolicy":
        p = preset.strip().lower()
        if p == "abi_secret_mem":
            # Pointer & ABI scalar registers start public; ALL memory bytes & NEON regs are secret.
            sec_g: set[int] = set()
            sec_v = set(range(32))
            sec_m = True
        elif p == "abi_secret_all_args":
            # Pointer regs x0, x1 public; scalar args x2..x7, all memory bytes & NEON regs are secret.
            sec_g = set(range(2, 8))
            sec_v = set(range(32))
            sec_m = True
        elif p == "pure_reg_secret":
            # Pure-register leaf ABI: x0..x5 & v0..v7 secret, sp public, memory secret.
            sec_g = set(range(6))
            sec_v = set(range(32))
            sec_m = True
        else:
            raise ValueError(
                f"Unknown CT policy preset: {preset!r} "
                "(expected 'abi_secret_mem', 'abi_secret_all_args', or 'pure_reg_secret')"
            )
        if secret_gprs is not None:
            sec_g |= {int(r) for r in secret_gprs if 0 <= int(r) < 31}
        if public_gprs is not None:
            sec_g -= {int(r) for r in public_gprs}
        return cls(
            name=p,
            secret_gprs=frozenset(sec_g),
            secret_vregs=frozenset(sec_v),
            secret_mem=sec_m,
            secret_sp=False,
            secret_flags=False,
        )


def _make_2safety_initial_states(policy: CTPolicy) -> tuple[_RegionState, _RegionState]:
    """Construct coupled `(st_L, st_R)` sharing exact Z3 symbols on PUBLIC inputs and independent symbols on SECRET inputs."""
    x_l: list[Any] = []
    x_r: list[Any] = []
    for i in range(31):
        if i in policy.secret_gprs:
            x_l.append(z3.BitVec(f"secL_x{i}", 64))
            x_r.append(z3.BitVec(f"secR_x{i}", 64))
        else:
            pub = z3.BitVec(f"pub_x{i}", 64)
            x_l.append(pub)
            x_r.append(pub)
    # x31 = xzr (constant 0)
    x_l.append(_bv(0, 64))
    x_r.append(_bv(0, 64))
    # x32 = sp
    if policy.secret_sp:
        x_l.append(z3.BitVec("secL_sp", 64))
        x_r.append(z3.BitVec("secR_sp", 64))
    else:
        pub_sp = z3.BitVec("pub_sp", 64)
        x_l.append(pub_sp)
        x_r.append(pub_sp)

    v_l: list[Any] = []
    v_r: list[Any] = []
    for i in range(32):
        if i in policy.secret_vregs:
            v_l.append(z3.BitVec(f"secL_v{i}", 128))
            v_r.append(z3.BitVec(f"secR_v{i}", 128))
        else:
            pub_v = z3.BitVec(f"pub_v{i}", 128)
            v_l.append(pub_v)
            v_r.append(pub_v)

    if policy.secret_flags:
        fl_l = (z3.Bool("secL_N"), z3.Bool("secL_Z"), z3.Bool("secL_C"), z3.Bool("secL_V"))
        fl_r = (z3.Bool("secR_N"), z3.Bool("secR_Z"), z3.Bool("secR_C"), z3.Bool("secR_V"))
    else:
        pub_f = (z3.Bool("pub_N"), z3.Bool("pub_Z"), z3.Bool("pub_C"), z3.Bool("pub_V"))
        fl_l = pub_f
        fl_r = pub_f

    if policy.secret_mem:
        mem_l = z3.Array("secL_mem", z3.BitVecSort(64), z3.BitVecSort(8))
        mem_r = z3.Array("secR_mem", z3.BitVecSort(64), z3.BitVecSort(8))
    else:
        pub_mem = z3.Array("pub_mem", z3.BitVecSort(64), z3.BitVecSort(8))
        mem_l = pub_mem
        mem_r = pub_mem

    st_l = _RegionState(x=x_l, v=v_l, flag_n=fl_l[0], flag_z=fl_l[1], flag_c=fl_l[2], flag_v=fl_l[3], mem=mem_l)
    st_r = _RegionState(x=x_r, v=v_r, flag_n=fl_r[0], flag_z=fl_r[1], flag_c=fl_r[2], flag_v=fl_r[3], mem=mem_r)
    return st_l, st_r


def _obs_mismatch_expr(ob_l: dict[str, Any], ob_r: dict[str, Any]) -> tuple[Any, bool]:
    """Return `(mismatch_bool_expr, syntactically_identical)` for a matched `(L, R)` observation pair."""
    kind = ob_l["kind"]
    if kind == "mem_addr":
        el, er = ob_l["expr"], ob_r["expr"]
        if el.eq(er):
            return (el != er), True
        return (el != er), False
    if kind == "div_op":
        nl, nr = ob_l["num"], ob_r["num"]
        dl, dr = ob_l["den"], ob_r["den"]
        if nl.eq(nr) and dl.eq(dr):
            return z3.Or(nl != nr, dl != dr), True
        return z3.Or(nl != nr, dl != dr), False
    if kind == "branch_cond":
        cl, cr = ob_l["cond"], ob_r["cond"]
        if cl.eq(cr):
            return (cl != cr), True
        return (cl != cr), False
    raise ValueError(f"Unknown CT observation kind: {kind!r}")


def _extract_witness(model: z3.ModelRef, ob_l: dict[str, Any], ob_r: dict[str, Any]) -> dict[str, Any]:
    """Extract a concrete human-readable `(L, R)` diverging witness from a SAT Z3 model."""
    kind = ob_l["kind"]
    w: dict[str, Any] = {
        "kind": kind,
        "pc": f"0x{int(ob_l['pc']):x}",
        "insn": ob_l["insn"],
    }
    if kind == "mem_addr":
        vl = model.eval(ob_l["expr"], model_completion=True)
        vr = model.eval(ob_r["expr"], model_completion=True)
        w["ea_L"] = hex(int(vl.as_long())) if z3.is_bv_value(vl) else str(vl)
        w["ea_R"] = hex(int(vr.as_long())) if z3.is_bv_value(vr) else str(vr)
    elif kind == "div_op":
        for tag, key in (("num", "num"), ("den", "den")):
            vl = model.eval(ob_l[key], model_completion=True)
            vr = model.eval(ob_r[key], model_completion=True)
            w[f"{tag}_L"] = hex(int(vl.as_long())) if z3.is_bv_value(vl) else str(vl)
            w[f"{tag}_R"] = hex(int(vr.as_long())) if z3.is_bv_value(vr) else str(vr)
    elif kind == "branch_cond":
        cl = model.eval(ob_l["cond"], model_completion=True)
        cr = model.eval(ob_r["cond"], model_completion=True)
        w["cond_L"] = z3.is_true(cl)
        w["cond_R"] = z3.is_true(cr)
    return w


def _select_smt_logic(uses_mem: bool, uses_uf: bool) -> str:
    if uses_mem and uses_uf:
        return "QF_AUFBV"
    if uses_uf:
        return "QF_UFBV"
    if uses_mem:
        return "QF_ABV"
    return "QF_BV"


def prove_region_relational_ct_z3(
    raw: bytes,
    *,
    policy: CTPolicy | None = None,
    dis: list[tuple[int, str]] | None = None,
    timeout_ms: int = 5000,
    return_smt2: bool = False,
) -> dict[str, Any]:
    """Prove 2-safety constant-time non-interference for a straight-line ARM64 region."""
    t0 = time.perf_counter()
    pol = policy or CTPolicy.from_preset("abi_secret_mem")
    st_l0, st_r0 = _make_2safety_initial_states(pol)

    obs_l: list[dict[str, Any]] = []
    obs_r: list[dict[str, Any]] = []
    try:
        st_l = _exec_region(raw, st_l0, dis=dis, obs=obs_l)
        st_r = _exec_region(raw, st_r0, dis=dis, obs=obs_r)
    except Exception as exc:
        return {
            "available": True,
            "ct_proved": False,
            "status": f"region_ct_lift_error:{exc}",
            "policy": pol.name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    assert len(obs_l) == len(obs_r)
    uses_mem = st_l.wrote_mem or st_l.read_mem or st_r.wrote_mem or st_r.read_mem
    uses_uf = st_l.uses_uf or st_r.uses_uf
    logic = _select_smt_logic(uses_mem, uses_uf)

    # Check each non-trivial observation individually to pinpoint the exact first leaking instruction
    mismatch_exprs: list[Any] = []
    nontrivial_pairs: list[tuple[dict[str, Any], dict[str, Any], Any]] = []
    for ol, or_ in zip(obs_l, obs_r):
        me, same = _obs_mismatch_expr(ol, or_)
        mismatch_exprs.append(me)
        if not same:
            nontrivial_pairs.append((ol, or_, me))

    leaks: list[dict[str, Any]] = []
    for ol, or_, me in nontrivial_pairs:
        slv_i = z3.Solver()
        slv_i.set("timeout", timeout_ms)
        slv_i.add(me)
        v_i = slv_i.check()
        if v_i == z3.sat:
            leaks.append(_extract_witness(slv_i.model(), ol, or_))
            break
        if v_i != z3.unsat:
            return {
                "available": True,
                "ct_proved": False,
                "status": "region_ct_z3_timeout",
                "logic": logic,
                "policy": pol.name,
                "observations": len(obs_l),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    if leaks:
        return {
            "available": True,
            "ct_proved": False,
            "status": f"ct_leak_found:{leaks[0]['kind']}",
            "logic": logic,
            "policy": pol.name,
            "observations": len(obs_l),
            "leaks": leaks,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Build unified SMT-LIB2 certificate asserting `OR(obs_L != obs_R)` is UNSAT
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    if len(mismatch_exprs) == 1:
        solver.add(mismatch_exprs[0])
    elif len(mismatch_exprs) > 1:
        solver.add(z3.Or(*mismatch_exprs))
    else:
        solver.add(z3.BoolVal(False))

    smt2_text = f"(set-logic {logic})\n" + solver.to_smt2() if return_smt2 else None
    verdict = solver.check()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out: dict[str, Any] = {
        "available": True,
        "ct_proved": verdict == z3.unsat,
        "status": "proved_relational_ct_2safety" if verdict == z3.unsat else (
            "ct_leak_found" if verdict == z3.sat else "region_ct_z3_timeout"
        ),
        "logic": logic,
        "policy": pol.name,
        "observations": len(obs_l),
        "leaks": [],
        "elapsed_ms": elapsed_ms,
    }
    if smt2_text is not None:
        out["smt2"] = smt2_text
    return out


# =====================================================================
# Bounded-CFG 2-Safety Relational CT Prover (Branches, Loops & S-Boxes)
# =====================================================================

def _parse_branch_target(rest: str, addr_to_idx: dict[int, int]) -> int | None:
    m = re.search(r"(?<!#)0x([0-9a-fA-F]+)", rest)
    if not m:
        return None
    t_addr = int(m.group(1), 16)
    return addr_to_idx.get(t_addr)


def _eval_branch_cond_pair(
    raw_mnem: str,
    ops: list[str],
    st_l: _RegionState,
    st_r: _RegionState,
) -> tuple[Any, Any]:
    if raw_mnem.startswith("b."):
        cc = raw_mnem.split(".", 1)[1]
        return _eval_cond(st_l, cc), _eval_cond(st_r, cc)
    if raw_mnem in ("cbz", "cbnz"):
        rn, bits = _parse_gpreg(ops[0])
        vl, vr = _get_x(st_l, rn, bits), _get_x(st_r, rn, bits)
        z0 = _bv(0, bits)
        if raw_mnem == "cbz":
            return (vl == z0), (vr == z0)
        return (vl != z0), (vr != z0)
    if raw_mnem in ("tbz", "tbnz"):
        rn, _ = _parse_gpreg(ops[0])
        bit = _parse_imm(ops[1]) & 63
        bl = z3.Extract(bit, bit, _get_x(st_l, rn, 64))
        br = z3.Extract(bit, bit, _get_x(st_r, rn, 64))
        bit_val = z3.BitVecVal(0 if raw_mnem == "tbz" else 1, 1)
        return (bl == bit_val), (br == bit_val)
    raise ValueError(f"Unsupported conditional branch: {raw_mnem}")


def prove_cfg_relational_ct_z3(
    raw: bytes,
    *,
    policy: CTPolicy | None = None,
    dis: list[tuple[int, str]] | None = None,
    reloc_offsets: Sequence[int] | set[int] = (),
    max_steps: int = 1024,
    max_paths: int = 32,
    timeout_ms: int = 5000,
    return_smt2: bool = False,
) -> dict[str, Any]:
    """Lock-step 2-safety relational CT prover for ARM64 functions with branches & bounded loops.

    - Proves secret-independence of every conditional branch (`cond_L == cond_R`), every
      memory address (`EA_L == EA_R`), and every hardware division operand (`udiv`/`sdiv`).
    - Models PC-relative `adr`/`adrp` as shared public symbolic base pointers (`pub_pcrel_*`).
    - Immediately reports concrete `(L, R)` leak witnesses on any `SAT` divergence (even if
      a later block exceeds `max_steps` or hits an external call).
    - Fails closed (`ct_proved=False`) on truncation, external calls (`bl`/`blr`), indirect
      jumps (`br`), or unsupported instructions.
    """
    t0 = time.perf_counter()
    pol = policy or CTPolicy.from_preset("abi_secret_mem")
    if dis is None:
        dis = disassemble_with_addrs(raw)
    if not dis:
        return {
            "available": True,
            "ct_proved": False,
            "status": "empty_disassembly",
            "policy": pol.name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}
    reloc_idx_set = {int(r) // 4 for r in reloc_offsets}
    st_l0, st_r0 = _make_2safety_initial_states(pol)

    # Worklist entries: (idx, st_l, st_r, path_conds, steps)
    worklist: list[tuple[int, _RegionState, _RegionState, list[Any], int]] = [
        (0, st_l0, st_r0, [], 0)
    ]

    completed_paths = 0
    total_steps = 0
    branches_cleared = 0
    mem_obs_checked = 0
    div_obs_checked = 0
    uses_mem = False
    uses_uf = False
    truncated_reason: str | None = None
    all_obligations: list[Any] = []
    pcrel_cache: dict[int, Any] = {}

    def _clone_state(st: _RegionState) -> _RegionState:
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

    def _check_leak_now(path_conds: list[Any], ol: dict[str, Any], or_: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        me, same = _obs_mismatch_expr(ol, or_)
        guarded = z3.And(*path_conds, me) if path_conds else me
        all_obligations.append(guarded)
        if same:
            return None, None
        slv = z3.Solver()
        slv.set("timeout", timeout_ms)
        for c in path_conds:
            slv.add(c)
        slv.add(me)
        v = slv.check()
        if v == z3.sat:
            return _extract_witness(slv.model(), ol, or_), None
        if v != z3.unsat:
            return None, "cfg_ct_z3_timeout"
        return None, None

    while worklist:
        idx, st_l, st_r, pconds, steps = worklist.pop()
        while True:
            if idx < 0 or idx >= len(dis):
                truncated_reason = f"pc_out_of_bounds:{idx}"
                break
            if steps >= max_steps:
                truncated_reason = f"max_steps_exceeded:{max_steps}"
                break

            pc_addr, insn = dis[idx]
            parts = insn.split(None, 1)
            raw_mnem = parts[0].lower()
            rest = parts[1] if len(parts) > 1 else ""
            ops = _split_top_args(rest) if rest else []
            steps += 1
            total_steps += 1

            # Function return
            if raw_mnem in ("ret", "retaa", "retab"):
                completed_paths += 1
                break

            # PC-relative address formation (`adr`, `adrp`): symbol/page address is PUBLIC!
            if raw_mnem in ("adr", "adrp"):
                rd, _ = _parse_gpreg(ops[0])
                sym_addr = pcrel_cache.setdefault(pc_addr, z3.BitVec(f"pub_pcrel_{pc_addr:x}", 64))
                _set_x(st_l, rd, sym_addr, 64)
                _set_x(st_r, rd, sym_addr, 64)
                idx += 1
                continue

            # Unconditional branch (guard relocated tail-calls whose unlinked target appears as 0x0!)
            if raw_mnem == "b":
                if idx in reloc_idx_set:
                    truncated_reason = f"external_reloc_tail_call:{insn}"
                    break
                t_idx = _parse_branch_target(rest, addr_to_idx)
                if t_idx is None:
                    truncated_reason = f"external_or_unparsed_branch:{insn}"
                    break
                idx = t_idx
                continue

            # Conditional branch (`b.cond`, `cbz`, `cbnz`, `tbz`, `tbnz`)
            if raw_mnem.startswith("b.") or raw_mnem in ("cbz", "cbnz", "tbz", "tbnz"):
                t_idx = _parse_branch_target(rest, addr_to_idx)
                if t_idx is None:
                    truncated_reason = f"external_or_unparsed_cond_branch:{insn}"
                    break
                cond_l, cond_r = _eval_branch_cond_pair(raw_mnem, ops, st_l, st_r)
                ob_l = {"kind": "branch_cond", "pc": pc_addr, "insn": insn, "cond": cond_l}
                ob_r = {"kind": "branch_cond", "pc": pc_addr, "insn": insn, "cond": cond_r}
                leak, err = _check_leak_now(pconds, ob_l, ob_r)
                if leak is not None:
                    return {
                        "available": True,
                        "ct_proved": False,
                        "status": f"ct_leak_found:{leak['kind']}",
                        "logic": _select_smt_logic(uses_mem, uses_uf),
                        "policy": pol.name,
                        "steps_executed": total_steps,
                        "completed_paths": completed_paths,
                        "branches_cleared": branches_cleared,
                        "mem_obs_checked": mem_obs_checked,
                        "div_obs_checked": div_obs_checked,
                        "leaks": [leak],
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                if err is not None:
                    truncated_reason = err
                    break

                # Branch condition is PROVED secret-independent (`cond_L == cond_R`)!
                branches_cleared += 1
                c_simp = z3.simplify(cond_l)
                if z3.is_true(c_simp):
                    idx = t_idx
                    continue
                if z3.is_false(c_simp):
                    idx += 1
                    continue

                # Check feasibility of taken vs fallthrough under current path condition
                slv_t = z3.Solver()
                slv_t.set("timeout", timeout_ms)
                for c in pconds:
                    slv_t.add(c)
                slv_t.add(cond_l)
                taken_ok = slv_t.check() == z3.sat

                slv_f = z3.Solver()
                slv_f.set("timeout", timeout_ms)
                for c in pconds:
                    slv_f.add(c)
                slv_f.add(z3.Not(cond_l))
                fall_ok = slv_f.check() == z3.sat

                if taken_ok and fall_ok:
                    if len(worklist) + completed_paths + 2 > max_paths:
                        truncated_reason = f"max_paths_exceeded:{max_paths}"
                        break
                    worklist.append((t_idx, _clone_state(st_l), _clone_state(st_r), pconds + [cond_l], steps))
                    pconds = pconds + [z3.Not(cond_l)]
                    idx += 1
                    continue
                if taken_ok:
                    pconds = pconds + [cond_l]
                    idx = t_idx
                    continue
                if fall_ok:
                    pconds = pconds + [z3.Not(cond_l)]
                    idx += 1
                    continue
                # Both infeasible -> dead path
                break

            # Calls / indirect jumps / traps cannot be verified within single-symbol CFG
            if raw_mnem in ("bl", "blr", "blraa", "blrab", "blraaz", "blrabz", "br", "braa", "brab", "braaz", "brabz", "svc", "hvc", "smc", "brk", "hlt"):
                truncated_reason = f"unsupported_ctrl_insn:{insn}"
                break

            # Straight-line instruction via shared Full-ISA region lifter
            step_obs_l: list[dict[str, Any]] = []
            step_obs_r: list[dict[str, Any]] = []
            step_bytes = raw[idx * 4 : (idx + 1) * 4] if (idx + 1) * 4 <= len(raw) else b"\x00\x00\x00\x00"
            try:
                st_l = _exec_region(step_bytes, st_l, dis=[dis[idx]], obs=step_obs_l)
                st_r = _exec_region(step_bytes, st_r, dis=[dis[idx]], obs=step_obs_r)
            except Exception as exc:
                truncated_reason = f"lift_error:{exc}"
                break

            if st_l.wrote_mem or st_l.read_mem or st_r.wrote_mem or st_r.read_mem:
                uses_mem = True
            if st_l.uses_uf or st_r.uses_uf:
                uses_uf = True

            leak_found = False
            for ol, or_ in zip(step_obs_l, step_obs_r):
                if ol["kind"] == "mem_addr":
                    mem_obs_checked += 1
                elif ol["kind"] == "div_op":
                    div_obs_checked += 1
                leak, err = _check_leak_now(pconds, ol, or_)
                if leak is not None:
                    return {
                        "available": True,
                        "ct_proved": False,
                        "status": f"ct_leak_found:{leak['kind']}",
                        "logic": _select_smt_logic(uses_mem, uses_uf),
                        "policy": pol.name,
                        "steps_executed": total_steps,
                        "completed_paths": completed_paths,
                        "branches_cleared": branches_cleared,
                        "mem_obs_checked": mem_obs_checked,
                        "div_obs_checked": div_obs_checked,
                        "leaks": [leak],
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                if err is not None:
                    truncated_reason = err
                    leak_found = True
                    break
            if leak_found:
                break
            idx += 1

        if truncated_reason is not None:
            break

    logic = _select_smt_logic(uses_mem, uses_uf)
    if truncated_reason is not None:
        return {
            "available": True,
            "ct_proved": False,
            "status": f"cfg_ct_incomplete:{truncated_reason}",
            "logic": logic,
            "policy": pol.name,
            "steps_executed": total_steps,
            "completed_paths": completed_paths,
            "branches_cleared": branches_cleared,
            "mem_obs_checked": mem_obs_checked,
            "div_obs_checked": div_obs_checked,
            "leaks": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Build unified replayable SMT-LIB2 v2.6 certificate across all obligations
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    if len(all_obligations) == 1:
        solver.add(all_obligations[0])
    elif len(all_obligations) > 1:
        solver.add(z3.Or(*all_obligations))
    else:
        solver.add(z3.BoolVal(False))

    smt2_text = f"(set-logic {logic})\n" + solver.to_smt2() if return_smt2 else None
    verdict = solver.check()
    out: dict[str, Any] = {
        "available": True,
        "ct_proved": verdict == z3.unsat,
        "status": "proved_relational_ct_2safety" if verdict == z3.unsat else (
            "ct_leak_found" if verdict == z3.sat else "cfg_ct_z3_timeout"
        ),
        "logic": logic,
        "policy": pol.name,
        "steps_executed": total_steps,
        "completed_paths": completed_paths,
        "branches_cleared": branches_cleared,
        "mem_obs_checked": mem_obs_checked,
        "div_obs_checked": div_obs_checked,
        "leaks": [],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if smt2_text is not None:
        out["smt2"] = smt2_text
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Relational 2-Safety Constant-Time Prover for ARM64 `.o` symbols.")
    ap.add_argument("obj_path", type=Path, help="Mach-O or ELF64 ARM64 `.o` file.")
    ap.add_argument("--symbol", type=str, default="", help="Optional symbol name filter (substring).")
    ap.add_argument("--policy", choices=["abi_secret_mem", "abi_secret_all_args", "pure_reg_secret"], default="abi_secret_mem")
    ap.add_argument("--secret-gpr", type=int, action="append", default=[], help="Mark GPR index (0..30) as secret.")
    ap.add_argument("--public-gpr", type=int, action="append", default=[], help="Mark GPR index (0..30) as public.")
    ap.add_argument("--max-steps", type=int, default=1024)
    ap.add_argument("--max-paths", type=int, default=32)
    ap.add_argument("--strict-cert", action="store_true", help="Replay proved CT certificates on independent secondary solver (Bitwuzla/cvc5).")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    from verifier.recheck_obj import parse_obj_cleanroom

    _, _, syms = parse_obj_cleanroom(args.obj_path)
    pol = CTPolicy.from_preset(
        args.policy,
        secret_gprs=args.secret_gpr or None,
        public_gprs=args.public_gpr or None,
    )

    results: list[dict[str, Any]] = []
    for sym in syms:
        if args.symbol and args.symbol not in sym.name:
            continue
        reloc_rel = tuple(r - sym.text_off for r in sym.reloc_offsets if 0 <= (r - sym.text_off) < len(sym.active_raw))
        res = prove_cfg_relational_ct_z3(
            sym.active_raw,
            policy=pol,
            reloc_offsets=reloc_rel,
            max_steps=args.max_steps,
            max_paths=args.max_paths,
            return_smt2=args.strict_cert,
        )
        if args.strict_cert and res.get("ct_proved") and res.get("smt2"):
            rep = replay_smt2_certificate(res["smt2"], secondary_solver="auto", strict_cert=True)
            res["strict_cert"] = {
                "ok": rep["ok"],
                "independent_solver_confirmed": rep.get("independent_solver_confirmed", False),
                "smt2_sha256": rep.get("smt2_sha256", ""),
            }
            if not rep["ok"]:
                res["ct_proved"] = False
                res["status"] = f"strict_cert_failed:{rep.get('status')}"
        res.pop("smt2", None)
        results.append({"symbol": sym.name, "bytes": len(sym.active_raw), **res})

    summary = {
        "schema": "finiteloop-relational-ct-v1",
        "object": str(args.obj_path),
        "policy": pol.name,
        "total": len(results),
        "proved_ct": sum(1 for r in results if r["ct_proved"]),
        "leaks_found": sum(1 for r in results if r["leaks"]),
        "incomplete": sum(1 for r in results if not r["ct_proved"] and not r["leaks"]),
        "symbols": results,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(
        f"[relational-ct] {args.obj_path.name} policy={pol.name} | "
        f"proved={summary['proved_ct']} leaks={summary['leaks_found']} incomplete={summary['incomplete']} / {summary['total']}"
    )
    for r in results:
        tag = "PROVED_CT" if r["ct_proved"] else ("LEAK!" if r["leaks"] else "INCOMPLETE")
        extra = f" leak={r['leaks'][0]['kind']}@{r['leaks'][0]['pc']} `{r['leaks'][0]['insn']}`" if r["leaks"] else ""
        cert = f" strict_cert={r['strict_cert']['ok']}" if "strict_cert" in r else ""
        print(
            f"  {tag:<10} {r['symbol']:<36} {r['status']:<32} "
            f"steps={r['steps_executed']} br_ok={r['branches_cleared']} mem={r['mem_obs_checked']}{cert}{extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
