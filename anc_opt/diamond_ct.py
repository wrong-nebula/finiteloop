#!/usr/bin/env python3
"""In-Place SESE Branch-Diamond -> Branchless Constant-Time Rewriter (`anc_opt/diamond_ct.py`).

Scans Mach-O / ELF64 ARM64 `.o` symbols (including relocation-bearing functions with
external `bl` calls and `adrp` references outside the diamond) for secret-dependent
Single-Entry Single-Exit (SESE) branch triangles & diamonds (`<= 4` basic blocks),
synthesizes branchless `csel`/`cneg`/`cinc`/`cinv` replacements in-place (`nop`-padded
to preserve all surrounding branch & relocation offsets), and gates every single rewrite
on:
  1. `verifier.sese_diamond.prove_sese_diamond_equiv_z3` (`QF_BV`/`QF_ABV` equivalence)
  2. `verifier.relational_ct.prove_region_relational_ct_z3` (2-safety CT proof)
  3. Independent secondary solver replay (`Bitwuzla` / `cvc5` when `--strict-cert`)

Lives outside the clean-room TCB (`anc_opt/`); output `.o` files are independently
certifiable by `verifier/recheck_obj.py --require-ct --strict-cert`.
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from verifier.mem_lifter import _parse_gpreg, _split_top_args, disassemble_with_addrs
from verifier.region_lifter import compute_conservative_live_out
from verifier.relational_ct import CTPolicy, prove_region_relational_ct_z3
from verifier.sese_diamond import (
    _is_cond_branch,
    _parse_target_idx,
    prove_sese_diamond_equiv_z3,
    validate_sese_region,
)
from verifier.smt_cert import replay_smt2_certificate

ARM64_NOP_BYTES = struct.pack("<I", 0xD503201F)

_INV_COND = {
    "eq": "ne", "ne": "eq",
    "cs": "cc", "hs": "lo", "cc": "cs", "lo": "hs",
    "mi": "pl", "pl": "mi",
    "vs": "vc", "vc": "vs",
    "hi": "ls", "ls": "hi",
    "ge": "lt", "lt": "ge",
    "gt": "le", "le": "gt",
}


def _assemble_arm64_insns(insns: list[str]) -> bytes | None:
    env = dict(os.environ)
    if "DEVELOPER_DIR" not in env and Path("/Library/Developer/CommandLineTools").exists():
        env["DEVELOPER_DIR"] = "/Library/Developer/CommandLineTools"
    with tempfile.TemporaryDirectory(prefix="anc_diamond_asm_") as td:
        s_p = Path(td) / "d.s"
        o_p = Path(td) / "d.o"
        body = ".text\n.p2align 2\n  nop\n.globl _patch\n_patch:\n" + "".join(f"  {i}\n" for i in insns)
        s_p.write_text(body)
        rc = subprocess.run(
            ["/usr/bin/clang", "-arch", "arm64", "-march=armv8.2-a+crypto+sha3", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        if rc.returncode != 0:
            return None
        out = subprocess.check_output(["/usr/bin/objdump", "-d", str(o_p)], text=True, env=env)
        in_patch = False
        words: list[int] = []
        for ln in out.splitlines():
            if "<_patch>:" in ln:
                in_patch = True
                continue
            if in_patch and ":" in ln:
                parts = ln.split(":", 1)[1].strip().split()
                if parts and len(parts[0]) == 8:
                    try:
                        words.append(int(parts[0], 16))
                    except ValueError:
                        pass
        if len(words) != len(insns):
            return None
        return b"".join(struct.pack("<I", w) for w in words)


def _branch_to_cmp_and_fallthrough_cond(br_insn: str) -> tuple[list[str], str] | None:
    """Convert `cbz`/`cbnz`/`b.cc` into `(optional_cmp_insns, fallthrough_cond)`.

    `fallthrough_cond` holds precisely when the branch is NOT taken (i.e. entering the `then` body).
    """
    parts = br_insn.split(None, 1)
    mnem = parts[0].lower()
    ops = _split_top_args(parts[1]) if len(parts) > 1 else []
    if mnem.startswith("b."):
        cc = mnem.split(".", 1)[1]
        inv = _INV_COND.get(cc)
        return ([], inv) if inv else None
    if mnem in ("cbz", "cbnz") and ops:
        reg = ops[0].strip().lower()
        return ([f"cmp {reg}, #0"], "ne" if mnem == "cbz" else "eq")
    if mnem in ("tbz", "tbnz") and len(ops) >= 2:
        reg = ops[0].strip().lower()
        bit = int(ops[1].strip().lstrip("#"), 0)
        if 0 <= bit < 64:
            mask = 1 << bit
            # ARM64 `tst xN, #(1<<bit)` is always a valid 1-bit logical immediate!
            xreg = f"x{reg[1:]}" if reg.startswith("w") else reg
            return ([f"tst {xreg}, #{hex(mask)}"], "ne" if mnem == "tbz" else "eq")
    return None


def _pick_scratch_reg(used_regs: set[int], live_out: set[int], width: int) -> str | None:
    # Prefer caller-saved scratch registers not read inside diamond and not live-out
    for r in (16, 17, 15, 14, 13, 12, 11, 10, 9, 8):
        if r not in used_regs and r not in live_out:
            return f"x{r}" if width == 64 else f"w{r}"
    return None


def _regs_in_insn(insn: str) -> set[int]:
    out: set[int] = set()
    for tok in re.findall(r"\b[xw](\d+)\b", insn.lower()):
        out.add(int(tok))
    return out


def _rewrite_dst_reg(insn: str, new_dst: str) -> str | None:
    parts = insn.split(None, 1)
    if len(parts) < 2:
        return None
    mnem = parts[0].lower()
    ops = _split_top_args(parts[1])
    if len(ops) < 2:
        return None
    # Do not rewrite instructions that read their own destination or set flags / touch memory
    if mnem in ("movk", "bfi", "bfxil", "adds", "subs", "ands", "bics", "negs", "adcs", "sbcs") or "[" in parts[1]:
        return None
    return f"{mnem} {new_dst}, " + ", ".join(ops[1:])


def _synthesize_diamond_candidate(
    dis: list[tuple[int, str]],
    start: int,
    end: int,
    live_g: set[int],
    live_f: bool,
) -> list[str] | None:
    """Attempt to synthesize a branchless ARM64 replacement fitting inside `end - start` instructions."""
    slot_insns = end - start
    if slot_insns < 2 or slot_insns > 12:
        return None

    addr_to_idx = {a: i for i, (a, _) in enumerate(dis)}
    end_addr = dis[end][0] if end < len(dis) else (dis[-1][0] + 4)

    br_insn = dis[start][1]
    br_parts = br_insn.split(None, 1)
    br_mnem = br_parts[0].lower()
    br_rest = br_parts[1] if len(br_parts) > 1 else ""
    if not _is_cond_branch(br_mnem):
        return None

    br_target = _parse_target_idx(br_rest, addr_to_idx, base_addr=end_addr)
    if br_target is None or not (start < br_target <= end):
        return None

    cmp_and_cond = _branch_to_cmp_and_fallthrough_cond(br_insn)
    if cmp_and_cond is None:
        return None
    cmp_insns, fall_cond = cmp_and_cond
    # Cannot clobber live-out flags if we need to emit `cmp`/`tst`
    if cmp_insns and live_f:
        return None

    # ---- Case 1: 2-block if-then triangle (`br L_end; <1 body insn>; L_end`) ----
    if br_target == end and (end - start) == 2:
        body = dis[start + 1][1]
        b_parts = body.split(None, 1)
        if len(b_parts) < 2 or "[" in b_parts[1]:
            return None
        b_mnem = b_parts[0].lower()
        b_ops = _split_top_args(b_parts[1])
        dst_tok = b_ops[0].strip().lower()
        if not re.match(r"^[xw]\d+$", dst_tok):
            return None
        rd_idx, bits = _parse_gpreg(dst_tok)
        cand: list[str] | None = None
        if b_mnem == "mov" and len(b_ops) == 2 and re.match(r"^[xw](?:\d+|zr)$", b_ops[1].strip().lower()):
            cand = cmp_insns + [f"csel {dst_tok}, {b_ops[1].strip().lower()}, {dst_tok}, {fall_cond}"]
        elif b_mnem == "neg" and len(b_ops) == 2 and b_ops[1].strip().lower() == dst_tok:
            cand = cmp_insns + [f"cneg {dst_tok}, {dst_tok}, {fall_cond}"]
        elif b_mnem == "mvn" and len(b_ops) == 2 and b_ops[1].strip().lower() == dst_tok:
            cand = cmp_insns + [f"cinv {dst_tok}, {dst_tok}, {fall_cond}"]
        elif b_mnem == "add" and len(b_ops) == 3 and b_ops[1].strip().lower() == dst_tok and b_ops[2].strip() in ("#1", "#0x1"):
            cand = cmp_insns + [f"cinc {dst_tok}, {dst_tok}, {fall_cond}"]
        if cand is not None and len(cand) <= slot_insns:
            return cand + ["nop"] * (slot_insns - len(cand))
        return None

    # ---- Case 2: 4-block if-then-else diamond (`br L_else; <then_insn>; b L_end; <else_insn>`) ----
    if start + 2 < br_target < end:
        jump_idx = br_target - 1
        j_parts = dis[jump_idx][1].split(None, 1)
        if j_parts[0].lower() != "b":
            return None
        j_target = _parse_target_idx(j_parts[1] if len(j_parts) > 1 else "", addr_to_idx, base_addr=end_addr)
        if j_target != end:
            return None
        then_insns = [dis[k][1] for k in range(start + 1, jump_idx)]
        else_insns = [dis[k][1] for k in range(br_target, end)]
        if len(then_insns) == 1 and len(else_insns) == 1:
            t_in, e_in = then_insns[0], else_insns[0]
            if "[" in t_in or "[" in e_in:
                return None
            t_ops = _split_top_args(t_in.split(None, 1)[1]) if " " in t_in or "\t" in t_in else []
            e_ops = _split_top_args(e_in.split(None, 1)[1]) if " " in e_in or "\t" in e_in else []
            if not t_ops or not e_ops:
                return None
            rd_t, rd_e = t_ops[0].strip().lower(), e_ops[0].strip().lower()
            if rd_t != rd_e or not re.match(r"^[xw]\d+$", rd_t):
                return None
            rd_idx, bits = _parse_gpreg(rd_t)
            used = _regs_in_insn(br_insn) | _regs_in_insn(t_in) | _regs_in_insn(e_in)
            tmp_t = _pick_scratch_reg(used, live_g, bits)
            if tmp_t is None:
                return None
            used_with_t = used | {int(tmp_t[1:])}
            # Direct `mov rd, reg` shortcut saves an instruction & scratch reg!
            t_mnem = t_in.split(None, 1)[0].lower()
            e_mnem = e_in.split(None, 1)[0].lower()
            if (
                t_mnem == "mov"
                and e_mnem == "mov"
                and len(t_ops) == 2
                and len(e_ops) == 2
                and re.match(r"^[xw](?:\d+|zr)$", t_ops[1].strip().lower())
                and re.match(r"^[xw](?:\d+|zr)$", e_ops[1].strip().lower())
            ):
                cand = cmp_insns + [f"csel {rd_t}, {t_ops[1].strip().lower()}, {e_ops[1].strip().lower()}, {fall_cond}"]
                if len(cand) <= slot_insns:
                    return cand + ["nop"] * (slot_insns - len(cand))

            t_rew = _rewrite_dst_reg(t_in, tmp_t)
            tmp_e = _pick_scratch_reg(used_with_t, live_g, bits)
            e_rew = _rewrite_dst_reg(e_in, tmp_e) if tmp_e else None
            if t_rew and e_rew and tmp_e:
                # Preserve original flags if `b.cc` (evaluate ALU ops that do not touch flags BEFORE `csel`)
                cand = [t_rew, e_rew] + cmp_insns + [f"csel {rd_t}, {tmp_t}, {tmp_e}, {fall_cond}"]
                if len(cand) <= slot_insns:
                    return cand + ["nop"] * (slot_insns - len(cand))
    return None


def rewrite_symbol_sese_diamonds_ct(
    raw: bytes,
    *,
    reloc_offsets: set[int] | list[int] | tuple[int, ...] = (),
    strict_cert: bool = False,
    timeout_ms: int = 4000,
    max_passes: int = 4,
) -> dict[str, Any]:
    """Scan a symbol's code for SESE branch diamonds and apply Z3+CT-verified branchless rewrites in-place."""
    reloc_indices = {int(r) // 4 for r in reloc_offsets}
    buf = bytearray(raw)
    patches: list[dict[str, Any]] = []

    for _pass in range(max_passes):
        dis = disassemble_with_addrs(bytes(buf))
        n = len(dis)
        made_progress = False
        i = 0
        while i < n:
            _, insn = dis[i]
            mnem = insn.split(None, 1)[0].lower()
            if not _is_cond_branch(mnem) or i in reloc_indices:
                i += 1
                continue

            patched_here = False
            for end in range(i + 2, min(n, i + 10) + 1):
                val = validate_sese_region(dis, i, end, reloc_indices, max_blocks=4, max_insns=12)
                if not val.ok:
                    continue
                live_g, live_v, live_f = compute_conservative_live_out(dis, end)
                cand_insns = _synthesize_diamond_candidate(dis, i, end, live_g, live_f)
                if not cand_insns:
                    continue
                cand_bytes = _assemble_arm64_insns(cand_insns)
                if cand_bytes is None or len(cand_bytes) != (end - i) * 4:
                    continue

                orig_slice = bytes(buf[i * 4 : end * 4])
                cand_dis = disassemble_with_addrs(cand_bytes)
                base_a = dis[i][0]
                cand_dis_rebased = [(base_a + a, t) for a, t in cand_dis]

                zres = prove_sese_diamond_equiv_z3(
                    orig_slice,
                    cand_bytes,
                    live_out_gprs=live_g,
                    live_out_vregs=live_v,
                    live_out_flags=live_f,
                    timeout_ms=timeout_ms,
                    return_smt2=True,
                    orig_dis=dis[i:end],
                    opt_dis=cand_dis_rebased,
                )
                if not zres.get("proved_equiv"):
                    continue

                rct = prove_region_relational_ct_z3(
                    cand_bytes,
                    policy=CTPolicy.from_preset("abi_secret_all_args"),
                    dis=cand_dis_rebased,
                    timeout_ms=timeout_ms,
                )
                if not rct.get("ct_proved"):
                    continue

                smt2_text = zres.get("smt2", "")
                cert_ok = True
                if strict_cert:
                    crep = replay_smt2_certificate(smt2_text, secondary_solver="auto", strict_cert=True)
                    cert_ok = bool(crep["ok"] and crep.get("independent_solver_confirmed"))
                    if not cert_ok:
                        continue

                buf[i * 4 : end * 4] = cand_bytes
                patches.append(
                    {
                        "start_idx": i,
                        "end_idx": end,
                        "orig_insns": [t for _, t in dis[i:end]],
                        "opt_insns": [t for _, t in cand_dis_rebased],
                        "z3_status": zres["status"],
                        "ct_status": rct["status"],
                        "strict_cert_confirmed": cert_ok if strict_cert else None,
                    }
                )
                i = end
                patched_here = True
                made_progress = True
                break

            if not patched_here:
                i += 1
        if not made_progress:
            break

    patches.sort(key=lambda p: p["start_idx"])
    return {
        "patched": len(patches) > 0,
        "patch_count": len(patches),
        "raw": bytes(buf),
        "patches": patches,
    }
