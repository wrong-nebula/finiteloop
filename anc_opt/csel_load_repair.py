"""Verified constant-time auto-repair for LLVM/rustc `csel -> ldr` and `tbz` CT regressions.

Background (Reports 05 & 06):
  - At `-O2` and `-Os`, LLVM AArch64 SelectionDAG (`DAGCombiner::SimplifySelectOps`) lowers
    textbook constant-time `a ^ (m & (a ^ b))` / `(a & ~m) | (b & m)` conditional moves into
    branchless secret-address loads (`csel xD, xA, xB, cc; ldr q0/w/x, [xD]`) in BOTH
    `rustc 1.93.1` and Apple Clang.
  - At `-O3`, `SimpleLoopUnswitchPass` inserts an early-exit secret branch (`tbz w2, #0x0, ...`)
    into both `cmov` and `cswap` loops.

This pass provides two complementary formally verified repair strategies, working identically
on macOS Mach-O and Linux AArch64 ELF64 objects:
  1. **General multi-block CFG `csel -> ldr` rewriter (`_synthesize_cfg_csel_load_rewrite`)**:
     Rewrites `csel xD, xA, xB, cc; ldr* rT, [xD]` (both GP and 128-bit NEON `q` loads) inside
     straight-line functions OR multi-block/loop CFGs by relocating all internal PC-relative
     branches via assembly labels and replacing each secret-pointer load with unconditional dual
     loads + value select (`csel` for GP, `csetm + dup + bsl.16b` for NEON). Works for arbitrary
     buffer sizes (including runtime-dynamic lengths) and arbitrary register conventions.
  2. **Parameterized arbitrary-length `N`-byte NEON/scalar CT synthesizer (`_synthesize_nbyte_candidates`)**:
     Infers candidate buffer lengths `N` from the baseline disassembly (8B..128B — including 16B,
     24B, 32B, 40B Curve25519 limbs, 48B P-384, 64B SHA-512, etc.) and synthesizes compact
     branchless NEON/scalar `cmov` and `cswap` kernels (plus a 48B arbitrary-`N` scalar loop
     valid under arbitrary partial overlap `alias_mode="any"`).

Every candidate is fast-prefiltered (0.4ms M1 `ExtendedVerifierPool` when available + structural
write-signature check + cached 2-safety CT proofs), then strictly gated by:
  - Slot size fit (`len(cand) <= slot_bytes`),
  - Relational 2-safety CT proof (`verifier.relational_ct.prove_cfg_relational_ct_z3`),
  - Bit-exact functional equivalence under caller's exact `alias_mode` (`prove_mem64_equiv_z3`),
  - Optional independent Bitwuzla SMT2 certificate replay (`strict_cert=True`).
"""

from __future__ import annotations

import functools
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from anc_opt.elf_rewriter import parse_elf_obj
from anc_opt.macho_rewriter import ARM64_NOP as ARM64_NOP_BYTES, parse_macho_obj
from verifier.mem_lifter import (
    analyze_mem64_z3,
    disassemble_with_addrs,
    prove_mem64_equiv_z3,
)
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3
from verifier.smt_cert import replay_smt2_certificate
from verifier.toolchain import find_clang

_LOAD_MNEMS = {"ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw"}
_BRANCH_MNEMS = {"b", "cbz", "cbnz", "tbz", "tbnz"}
_SUPPORTED_N_BYTES = (8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 128)

# Process-local cache for assembled ARM64 instruction sequences & 2-safety CT verdicts.
_ASM_CACHE: dict[tuple[str, ...], bytes | None] = {}
_CT_PROOF_CACHE: dict[tuple[bytes, str], dict[str, Any]] = {}


def _split_top_args(op_str: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in op_str:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _assemble_arm64(asm_lines: list[str]) -> bytes | None:
    """Assemble ARM64 leaf instructions to raw machine bytes (works on macOS Mach-O & Linux ELF64)."""
    key = tuple(asm_lines)
    if key in _ASM_CACHE:
        return _ASM_CACHE[key]

    clang = find_clang()
    use_macho = sys.platform == "darwin"
    res: bytes | None = None
    with tempfile.TemporaryDirectory(prefix="anc_csel_asm_") as td:
        s_path = Path(td) / "cand.s"
        o_path = Path(td) / "cand.o"
        sym_name = "_anc_ct_cand" if use_macho else "anc_ct_cand"
        body_lines = [ln if ln.rstrip().endswith(":") else f"  {ln}" for ln in asm_lines]
        body = "\n".join(body_lines)
        if use_macho:
            src = f".text\n.globl {sym_name}\n.p2align 2\n{sym_name}:\n{body}\n"
            cmd = [clang, "-arch", "arm64", "-c", str(s_path), "-o", str(o_path)]
        else:
            src = (
                f".text\n.globl {sym_name}\n.type {sym_name}, @function\n"
                f".p2align 2\n{sym_name}:\n{body}\n"
                f".size {sym_name}, .-{sym_name}\n"
            )
            cmd = [clang, "--target=aarch64-unknown-linux-gnu", "-c", str(s_path), "-o", str(o_path)]
        s_path.write_text(src)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode == 0 and o_path.exists():
            try:
                syms = parse_macho_obj(o_path) if use_macho else parse_elf_obj(o_path)
                if syms:
                    res = syms[0].raw
            except Exception:
                res = None

    _ASM_CACHE[key] = res
    return res


def _prove_ct_cached(raw: bytes, policy_preset: str, timeout_ms: int) -> dict[str, Any]:
    key = (raw, policy_preset)
    cached = _CT_PROOF_CACHE.get(key)
    if cached is not None:
        return cached
    pol = CTPolicy.from_preset(policy_preset)
    res = prove_cfg_relational_ct_z3(
        raw,
        policy=pol,
        timeout_ms=min(timeout_ms, 5000),
        max_steps=512,
        max_paths=32,
    )
    if res.get("ct_proved") is not None:
        _CT_PROOF_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# 1. Pattern Detection & Structural Classification
# ---------------------------------------------------------------------------

def detect_csel_load_sites(dis: list[tuple[int, str]], *, max_gap: int = 10) -> list[dict[str, Any]]:
    """Find `csel xD, xA, xB, cc` feeding `ldr* rT, [xD]` (directly or via `add`/`mov` offset).

    Handles:
      - Strictly adjacent pairs (Apple Silicon scheduler: `csel x10, x0, x1, eq; ldr q0, [x10]`),
      - Instruction-scheduled interleaved pairs (Linux AArch64: `csel x10; csel x8; ldr q0, [x10]`),
      - Hoisted loop-invariant pointer selects (Clang 18 `-Os`: `csel x9, x0, x1, eq; mov x8, #0; add x10, x9, x8; ldrb w10, [x10]`).
    """
    sites: list[dict[str, Any]] = []
    for i in range(len(dis) - 1):
        addr0, insn0 = dis[i]
        p0 = insn0.split(None, 1)
        if len(p0) < 2 or p0[0].lower() != "csel":
            continue
        ops0 = _split_top_args(p0[1])
        if len(ops0) != 4:
            continue
        rd_sel = ops0[0].strip().lower()
        rn_sel = ops0[1].strip().lower()
        rm_sel = ops0[2].strip().lower()
        cc = ops0[3].strip().lower()
        if not re.match(r"^x\d+$", rd_sel):
            continue
        tainted: set[str] = {rd_sel}

        for j in range(i + 1, min(len(dis), i + 1 + max_gap)):
            addr1, insn1 = dis[j]
            p1 = insn1.split(None, 1)
            mnem1 = p1[0].lower()
            if mnem1 in ("ret", "bl", "blr", "br") or mnem1 in _BRANCH_MNEMS or mnem1.startswith("b."):
                break
            if len(p1) < 2:
                continue
            ops1 = _split_top_args(p1[1])
            if mnem1 in _LOAD_MNEMS and len(ops1) == 2:
                rt_ld = ops1[0].strip().lower()
                mem_op = ops1[1].strip().lower()
                hit_reg = next((r for r in tainted if mem_op == f"[{r}]" or mem_op.startswith(f"[{r},")), None)
                if hit_reg is not None:
                    exact_direct = (j == i + 1 and hit_reg == rd_sel and mem_op == f"[{rd_sel}]")
                    sites.append(
                        {
                            "idx": i,
                            "load_idx": j,
                            "adjacent": exact_direct,
                            "csel_addr": addr0,
                            "load_addr": addr1,
                            "rd_ptr": rd_sel,
                            "ptr_true": rn_sel,
                            "ptr_false": rm_sel,
                            "cond": cc,
                            "load_mnem": mnem1,
                            "load_rt": rt_ld,
                            "insns": [insn0, insn1],
                        }
                    )
                    break
            # Propagate or kill tainted pointer registers through add/sub/mov
            if not mnem1.startswith("st") and ops1:
                dst = ops1[0].strip().lower()
                dst_x = f"x{dst[1:]}" if re.match(r"^[xw]\d+$", dst) else None
                if dst_x is not None:
                    src_ops = [o.strip().lower() for o in ops1[1:]]
                    if mnem1 in ("add", "sub", "mov") and any(
                        re.search(rf"\b{r}\b", s) for r in tainted for s in src_ops
                    ):
                        tainted.add(dst_x)
                    else:
                        tainted.discard(dst_x)
                        if not tainted:
                            break
    return sites


def should_attempt_ct_repair(dis: list[tuple[int, str]], raw_len: int) -> bool:
    """Fast syntactic pre-trigger for `repair_csel_load_symbol`.

    Returns True if the function has a `csel -> ldr` pattern, a branch on `w2`/`x2`,
    any conditional-select on a 64-bit register, or (for compact <=96B loops) loads
    through a computed scratch pointer register while using `w2`/`x2` (catching
    Clang 18 `-Os` hoisted selects or bitwise pointer selection).
    """
    if detect_csel_load_sites(dis):
        return True
    uses_x2 = False
    has_computed_ptr_load = False
    for _, insn in dis:
        low = insn.lower()
        parts = low.split(None, 1)
        mnem = parts[0]
        if mnem in ("tbz", "tbnz", "cbz", "cbnz") and ("w2" in low or "x2" in low):
            return True
        if mnem in ("csel", "csinv", "csinc", "csneg") and len(parts) > 1 and parts[1].lstrip().startswith("x"):
            return True
        if re.search(r"\b[xw]2\b", low):
            uses_x2 = True
        if mnem in _LOAD_MNEMS and len(parts) > 1 and re.search(r"\[x(?:[89]|1[0-7])", parts[1]):
            has_computed_ptr_load = True
    return bool(raw_len <= 96 and uses_x2 and has_computed_ptr_load)


def _looks_like_cswap(dis: list[tuple[int, str]]) -> bool:
    """Fast structural heuristic: returns True if baseline stores through x1 (or a reg currently derived from x1)."""
    x1_regs = {"x1"}
    for _, insn in dis:
        parts = insn.split(None, 1)
        if len(parts) < 2:
            continue
        mnem = parts[0].lower()
        ops = [o.strip().lower() for o in _split_top_args(parts[1])]
        if not ops:
            continue
        if mnem.startswith("st"):
            mem_op = ops[-1]
            if any(f"[{r}]" in mem_op or f"[{r}," in mem_op for r in x1_regs):
                return True
            continue
        # Track dataflow kill/gen for destination GPR
        dst = ops[0]
        dst_x = f"x{dst[1:]}" if re.match(r"^[xw]\d+$", dst) else None
        if dst_x is not None and dst_x != "x1":
            src_ops = ops[1:]
            if mnem in ("add", "sub", "mov") and any(
                re.search(rf"\b{r}\b", s) for r in x1_regs for s in src_ops
            ):
                x1_regs.add(dst_x)
            else:
                x1_regs.discard(dst_x)
    return False


def _infer_candidate_lengths(dis: list[tuple[int, str]]) -> list[int]:
    """Infer plausible buffer byte lengths `N` from disassembly immediates & offsets."""
    found: list[int] = []

    def _add(n: int) -> None:
        if n in _SUPPORTED_N_BYTES and n not in found:
            found.append(n)

    max_end = 0
    for _, insn in dis:
        parts = insn.split(None, 1)
        if len(parts) < 2:
            continue
        mnem = parts[0].lower()
        op_s = parts[1].lower()
        # Look for `cmp x8, #0x20`, `add x8, x0, #0x20`, `mov w8, #0x28`, `subs x8, x8, #0x20`
        if mnem in ("cmp", "subs", "sub", "add", "mov"):
            for m in re.finditer(r"#(0x[0-9a-f]+|\d+)", op_s):
                val = int(m.group(1), 0)
                _add(val)
                # 4-limb / 5-limb / 6-limb u64 or u32 loop trip counts
                _add(val * 8)
                _add(val * 4)
        # Track max immediate offset in loads/stores (e.g. `[x0, #0x20]` with `ldr x`/`ldr q`)
        m_off = re.search(r"\[x[01],\s*#(0x[0-9a-f]+|\d+)\]", op_s)
        if m_off:
            off = int(m_off.group(1), 0)
            ops = _split_top_args(op_s)
            rt = ops[0].strip() if ops else ""
            width = 16 if rt.startswith("q") else (8 if rt.startswith(("x", "d")) else (4 if rt.startswith(("w", "s")) else 1))
            if mnem in ("ldp", "stp"):
                width *= 2
            max_end = max(max_end, off + width)
        elif re.search(r"\[x[01]\]", op_s):
            ops = _split_top_args(op_s)
            rt = ops[0].strip() if ops else ""
            width = 16 if rt.startswith("q") else (8 if rt.startswith(("x", "d")) else (4 if rt.startswith(("w", "s")) else 1))
            if mnem in ("ldp", "stp"):
                width *= 2
            max_end = max(max_end, width)

    _add(max_end)
    # Always prioritize 32B, 16B, 64B as standard cryptographic defaults if not already first
    for default_n in (32, 16, 64, 40, 48, 24):
        if default_n not in found:
            found.append(default_n)
    return found


# ---------------------------------------------------------------------------
# 2. General Multi-Block CFG `csel -> ldr` Rewriter
# ---------------------------------------------------------------------------

def _parse_branch_target(insn: str) -> tuple[str, int] | None:
    """If `insn` is a PC-relative branch, return `(prefix_without_target, target_addr)`."""
    parts = insn.split(None, 1)
    if len(parts) < 2:
        return None
    mnem = parts[0].lower()
    if mnem == "bl" or mnem == "blr" or mnem == "br" or mnem == "ret":
        return None
    if not (mnem in _BRANCH_MNEMS or mnem.startswith("b.")):
        return None
    ops = _split_top_args(parts[1])
    if not ops:
        return None
    last = ops[-1].strip()
    m = re.match(r"^#?(0x[0-9a-fA-F]+|\d+)", last)
    if not m:
        return None
    target = int(m.group(1), 0)
    prefix = f"{mnem} " + (", ".join(ops[:-1]) + ", " if len(ops) > 1 else "")
    return prefix, target


def _strip_objdump_annotations(insn: str) -> str:
    """Remove trailing `<symbol+0x...>` annotations emitted by objdump."""
    return re.sub(r"\s*<[^>]+>\s*$", "", insn).strip()


def _is_reg_dead_after(dis: list[tuple[int, str]], start_idx: int, reg_idx: int) -> bool:
    """Conservative forward scan: returns True if GPR `reg_idx` is not read before being
    overwritten (or reaching `ret`) in the straight-line fallthrough after `start_idx`."""
    pat = re.compile(rf"\b[xw]{reg_idx}\b")
    for j in range(start_idx, len(dis)):
        _, insn = dis[j]
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        if mnem == "ret":
            # Caller-saved scratch x8..x17 are dead at ret; x0 is live (return value).
            return reg_idx >= 8
        if mnem in _BRANCH_MNEMS or mnem.startswith("b."):
            # Conservative: assume live across back-edges unless clearly overwritten before branch
            return reg_idx >= 8 and j > start_idx
        if len(parts) < 2:
            continue
        ops = [o.strip().lower() for o in _split_top_args(parts[1])]
        if not ops:
            continue
        # Check if read in source operands first
        is_store = mnem.startswith("st")
        src_ops = ops if is_store else ops[1:]
        if any(pat.search(o) for o in src_ops):
            return False
        # Overwritten as destination?
        if not is_store and pat.fullmatch(ops[0]):
            return True
    return reg_idx >= 8


def _synthesize_cfg_csel_load_rewrite(
    dis: list[tuple[int, str]],
    slot_bytes: int,
) -> list[tuple[str, bytes]]:
    """General multi-block CFG rewriter for `csel xD, xA, xB, cc; ldr* rT, [xD]`.

    Handles BOTH straight-line functions and multi-block/loop CFGs (e.g., `-O2` vectorized
    alias-check + scalar fallback, `-Os` loops, arbitrary dynamic-`N` functions):
      - Relocates all internal PC-relative branches via assembly labels (`L_<addr>:`).
      - Rewrites GP loads (`ldr/ldrb/ldrh/ldrsb/ldrsh/ldrsw`) into unconditional dual loads + `csel`.
      - Rewrites 128-bit NEON loads (`ldr qT, [xD]`) into `csetm + dup.16b + ldr + ldr + bsl.16b`.
    """
    sites = detect_csel_load_sites(dis)
    if not sites:
        return []

    valid_addrs = {addr for addr, _ in dis}
    branch_targets: dict[int, tuple[str, int]] = {}
    label_addrs: set[int] = set()

    for idx, (addr, insn) in enumerate(dis):
        mnem = insn.split(None, 1)[0].lower()
        if mnem in ("bl", "blr", "br", "adr", "adrp"):
            return []  # Refuse PC-relative data/call instructions safely
        br = _parse_branch_target(insn)
        if br is not None:
            prefix, target = br
            if target not in valid_addrs:
                return []  # External branch target — refuse safely
            branch_targets[idx] = (prefix, target)
            label_addrs.add(target)

    # Collect used GPRs and SIMD regs to pick clean scratch registers
    used_gprs: set[int] = set()
    used_simds: set[int] = set()
    for _, insn in dis:
        low = insn.lower()
        for tok in re.findall(r"\b[xw](\d+)\b", low):
            used_gprs.add(int(tok))
        for tok in re.findall(r"\b[vqdsb](\d+)\b", low):
            used_simds.add(int(tok))

    free_gprs = [r for r in (16, 17, 15, 14, 13, 12, 11, 10, 9, 8) if r not in used_gprs]
    free_simds = [r for r in range(31, 7, -1) if r not in used_simds]
    if not free_gprs:
        return []
    tmp_gpr = free_gprs[0]

    new_lines: list[str] = []
    site_by_idx = {s["idx"]: s for s in sites if s.get("adjacent", True)}
    if not site_by_idx:
        return []
    replaced = 0
    skip_next = False

    for i, (addr, insn) in enumerate(dis):
        if skip_next:
            skip_next = False
            continue
        if addr in label_addrs:
            new_lines.append(f"L_{addr:x}:")

        site = site_by_idx.get(i)
        if site is None:
            if i in branch_targets:
                prefix, target = branch_targets[i]
                new_lines.append(f"{prefix}L_{target:x}")
            else:
                new_lines.append(_strip_objdump_annotations(insn))
            continue

        # Ensure the second instruction of the pair is not itself a branch target
        load_addr = dis[i + 1][0]
        if load_addr in label_addrs:
            new_lines.append(_strip_objdump_annotations(insn))
            continue

        mnem = site["load_mnem"]
        rt = site["load_rt"]
        ptr_t = site["ptr_true"]
        ptr_f = site["ptr_false"]
        cc = site["cond"]
        rd_ptr = site["rd_ptr"]
        rd_idx = int(rd_ptr[1:])
        need_keep_ptr = (rd_ptr != rt) and not _is_reg_dead_after(dis, i + 2, rd_idx)

        if rt.startswith(("q", "d")) and mnem == "ldr":
            if len(free_simds) < 2:
                new_lines.append(_strip_objdump_annotations(insn))
                continue
            vt_idx = int(rt[1:])
            va_idx, vb_idx = free_simds[0], free_simds[1]
            is_128 = rt.startswith("q")
            reg_pfx = "q" if is_128 else "d"
            arr = "16b" if is_128 else "8b"
            # Unconditional dual SIMD load + branchless NEON bsl (universal ARM64 syntax)
            new_lines.append(f"csetm w{tmp_gpr}, {cc}")
            new_lines.append(f"dup v{vt_idx}.{arr}, w{tmp_gpr}")
            new_lines.append(f"ldr {reg_pfx}{va_idx}, [{ptr_t}]")
            new_lines.append(f"ldr {reg_pfx}{vb_idx}, [{ptr_f}]")
            new_lines.append(f"bsl v{vt_idx}.{arr}, v{va_idx}.{arr}, v{vb_idx}.{arr}")
            if need_keep_ptr:
                new_lines.append(f"csel {rd_ptr}, {ptr_t}, {ptr_f}, {cc}")
            replaced += 1
            skip_next = True
            continue

        if rt.startswith(("w", "x")):
            rt_idx = int(rt[1:])
            is_64 = rt.startswith("x")
            tmp_reg = f"x{tmp_gpr}" if is_64 else f"w{tmp_gpr}"
            if re.search(rf"\b[xw]{rt_idx}\b", ptr_f):
                new_lines.append(f"{mnem} {tmp_reg}, [{ptr_f}]")
                new_lines.append(f"{mnem} {rt}, [{ptr_t}]")
                new_lines.append(f"csel {rt}, {rt}, {tmp_reg}, {cc}")
            else:
                new_lines.append(f"{mnem} {tmp_reg}, [{ptr_t}]")
                new_lines.append(f"{mnem} {rt}, [{ptr_f}]")
                new_lines.append(f"csel {rt}, {tmp_reg}, {rt}, {cc}")
            if need_keep_ptr:
                new_lines.append(f"csel {rd_ptr}, {ptr_t}, {ptr_f}, {cc}")
            replaced += 1
            skip_next = True
            continue

        new_lines.append(_strip_objdump_annotations(insn))

    if replaced == 0:
        return []
    raw = _assemble_arm64(new_lines)
    if raw is None or len(raw) > slot_bytes:
        return []
    tag = "cfg_dual_load_csel" if label_addrs else "local_dual_load_csel"
    return [(f"{tag}_x{replaced}", raw)]


# ---------------------------------------------------------------------------
# 3. Parameterized Arbitrary-Length N-Byte CT `cmov` / `cswap` Synthesizer
# ---------------------------------------------------------------------------

def _mask_setup_lines(pred: str) -> list[str]:
    """Generate 2-instruction `w8` all-1s/all-0s mask setup for a predicate on `x2`/`w2`."""
    if pred == "bit0":
        return ["and w8, w2, #0x1", "neg w8, w8"]
    if pred == "bit0_inv":
        return ["and w8, w2, #0x1", "sub w8, w8, #0x1"]
    if pred == "nz":
        return ["cmp x2, #0x0", "csetm w8, ne"]
    if pred == "wnz":
        return ["cmp w2, #0x0", "csetm w8, ne"]
    raise ValueError(f"unknown predicate: {pred}")


def _synthesize_nbyte_cmov_neon(n_bytes: int, pred: str) -> list[str]:
    """Synthesize branchless NEON+scalar CT `cmov(dst=x0, src=x1, cond=x2)` for any `n_bytes` (multiple of 4)."""
    lines = _mask_setup_lines(pred)
    off = 0
    rem = n_bytes

    # 32-byte NEON ldp/bsl/stp chunks (universal standard ARM64 NEON syntax)
    while rem >= 32:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                "dup v4.16b, w8",
                f"ldp q0, q1, {addr0}",
                f"ldp q2, q3, {addr1}",
                "bsl v4.16b, v2.16b, v0.16b",
                "dup v5.16b, w8",
                "bsl v5.16b, v3.16b, v1.16b",
                f"stp q4, q5, {addr0}",
            ]
        )
        off += 32
        rem -= 32

    # 16-byte NEON ldr/bsl/str chunk
    if rem >= 16:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                "dup v2.16b, w8",
                f"ldr q0, {addr0}",
                f"ldr q1, {addr1}",
                "bsl v2.16b, v1.16b, v0.16b",
                f"str q2, {addr0}",
            ]
        )
        off += 16
        rem -= 16

    # 8-byte scalar chunk (handles 24B, 40B Curve25519, 56B, etc.!)
    if rem >= 8:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                f"ldr x9, {addr0}",
                f"ldr x10, {addr1}",
                "cmp w8, #0x0",
                "csel x9, x10, x9, ne",
                f"str x9, {addr0}",
            ]
        )
        off += 8
        rem -= 8

    # 4-byte scalar tail (handles 12B, 20B, etc.)
    if rem >= 4:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                f"ldr w9, {addr0}",
                f"ldr w10, {addr1}",
                "cmp w8, #0x0",
                "csel w9, w10, w9, ne",
                f"str w9, {addr0}",
            ]
        )
        off += 4
        rem -= 4

    lines.append("ret")
    return lines


def _synthesize_nbyte_cmov_scalar_loop(n_bytes: int, pred: str) -> list[str]:
    """Compact 48-byte arbitrary-`N` byte-wise CT `cmov` loop (safe under ANY partial pointer overlap!)."""
    if pred == "bit0":
        test_ln, cc = "tst x2, #0x1", "eq"
    elif pred == "bit0_inv":
        test_ln, cc = "tst x2, #0x1", "ne"
    elif pred == "nz":
        test_ln, cc = "cmp x2, #0x0", "eq"
    else:
        test_ln, cc = "cmp w2, #0x0", "eq"
    return [
        "mov x8, #0x0",
        "1:",
        "add x9, x0, x8",
        "add x10, x1, x8",
        "ldrb w11, [x9]",
        "ldrb w12, [x10]",
        test_ln,
        f"csel w11, w11, w12, {cc}",
        "strb w11, [x9]",
        "add x8, x8, #0x1",
        f"cmp x8, #{n_bytes}",
        "b.ne 1b",
        "ret",
    ]


def _synthesize_nbyte_cswap_neon(n_bytes: int, pred: str) -> list[str]:
    """Synthesize branchless NEON+scalar CT in-place `cswap(a=x0, b=x1, cond=x2)` for `n_bytes` (multiple of 8)."""
    lines = _mask_setup_lines(pred)
    lines.append("dup v4.16b, w8")
    off = 0
    rem = n_bytes

    while rem >= 32:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                f"ldp q0, q1, {addr0}",
                f"ldp q2, q3, {addr1}",
                "eor v5.16b, v0.16b, v2.16b",
                "and v5.16b, v5.16b, v4.16b",
                "eor v0.16b, v0.16b, v5.16b",
                "eor v2.16b, v2.16b, v5.16b",
                "eor v6.16b, v1.16b, v3.16b",
                "and v6.16b, v6.16b, v4.16b",
                "eor v1.16b, v1.16b, v6.16b",
                "eor v3.16b, v3.16b, v6.16b",
                f"stp q0, q1, {addr0}",
                f"stp q2, q3, {addr1}",
            ]
        )
        off += 32
        rem -= 32

    if rem >= 16:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                f"ldr q0, {addr0}",
                f"ldr q2, {addr1}",
                "eor v5.16b, v0.16b, v2.16b",
                "and v5.16b, v5.16b, v4.16b",
                "eor v0.16b, v0.16b, v5.16b",
                "eor v2.16b, v2.16b, v5.16b",
                f"str q0, {addr0}",
                f"str q2, {addr1}",
            ]
        )
        off += 16
        rem -= 16

    if rem >= 8:
        addr0 = "[x0]" if off == 0 else f"[x0, #{off}]"
        addr1 = "[x1]" if off == 0 else f"[x1, #{off}]"
        lines.extend(
            [
                "sxtw x11, w8",
                f"ldr x9, {addr0}",
                f"ldr x10, {addr1}",
                "eor x12, x9, x10",
                "and x12, x12, x11",
                "eor x9, x9, x12",
                "eor x10, x10, x12",
                f"str x9, {addr0}",
                f"str x10, {addr1}",
            ]
        )
        off += 8
        rem -= 8

    lines.append("ret")
    return lines


def _synthesize_nbyte_cmov_compact_flag_loop(n_bytes: int, pred: str, *, word_u64: bool) -> list[str]:
    """Exact 36-byte (9-instruction!) arbitrary-`N` branchless CT `cmov` loop.

    Hoists the predicate test (`tst`/`cmp`) OUTSIDE the loop — `sub`, `ldr*`, `csel`,
    `str*`, and `cbnz` all preserve NZCV flags! Fits comfortably inside Clang/rustc `-Os`
    (44B -> 36B, -18.2%) for ANY `N` (40B Curve25519, 48B P-384, 64B, 128B, ...).
    """
    if pred == "bit0":
        test_ln, cc = "tst w2, #0x1", "eq"
    elif pred == "bit0_inv":
        test_ln, cc = "tst w2, #0x1", "ne"
    elif pred == "nz":
        test_ln, cc = "cmp x2, #0x0", "eq"
    else:
        test_ln, cc = "cmp w2, #0x0", "eq"
    step = 8 if word_u64 else 1
    ld = "ldr" if word_u64 else "ldrb"
    st = "str" if word_u64 else "strb"
    r9, r10 = ("x9", "x10") if word_u64 else ("w9", "w10")
    return [
        test_ln,
        f"mov x8, #{n_bytes}",
        "1:",
        f"sub x8, x8, #{step}",
        f"{ld} {r9}, [x0, x8]",
        f"{ld} {r10}, [x1, x8]",
        f"csel {r9}, {r9}, {r10}, {cc}",
        f"{st} {r9}, [x0, x8]",
        "cbnz x8, 1b",
        "ret",
    ]


def _synthesize_nbyte_cswap_compact_u64_loop(n_bytes: int, pred: str) -> list[str]:
    """Compact 56-byte (14-instruction) arbitrary-`N` (multiple of 8) branchless CT `cswap` loop.

    Fits inside tight `-O3` / `-Os` `cswap` slots (e.g., `rustc -C opt-level=3` 88B Curve25519
    5-limb `fe_cswap40` -> 56B, `-36.4%`) where unrolled NEON `cswap` (100B) exceeds slot size.
    """
    if pred == "bit0":
        mask_lines = ["and x8, x2, #0x1", "neg x8, x8"]
    elif pred == "nz":
        mask_lines = ["cmp x2, #0x0", "csetm x8, ne"]
    else:
        mask_lines = ["cmp w2, #0x0", "csetm x8, ne"]
    return [
        *mask_lines,
        f"mov x9, #{n_bytes}",
        "1:",
        "sub x9, x9, #8",
        "ldr x10, [x0, x9]",
        "ldr x11, [x1, x9]",
        "eor x12, x10, x11",
        "and x12, x12, x8",
        "eor x10, x10, x12",
        "eor x11, x11, x12",
        "str x10, [x0, x9]",
        "str x11, [x1, x9]",
        "cbnz x9, 1b",
        "ret",
    ]


@functools.lru_cache(maxsize=64)
def _get_ct_candidates_for_length(n_bytes: int, is_cswap: bool) -> tuple[tuple[str, bytes, bool], ...]:
    """Lazily assemble and cache CT candidates for `(n_bytes, is_cswap)`."""
    out: list[tuple[str, bytes, bool]] = []
    if is_cswap:
        for pred in ("bit0", "nz", "wnz"):
            raw = _assemble_arm64(_synthesize_nbyte_cswap_neon(n_bytes, pred))
            if raw is not None:
                out.append((f"ct_cswap{n_bytes}_neon_{pred}", raw, True))
        if n_bytes % 8 == 0:
            for pred in ("bit0", "nz", "wnz"):
                raw_l = _assemble_arm64(_synthesize_nbyte_cswap_compact_u64_loop(n_bytes, pred))
                if raw_l is not None:
                    out.append((f"ct_cswap{n_bytes}_u64_loop_{pred}", raw_l, True))
    else:
        for pred in ("bit0", "nz", "wnz", "bit0_inv"):
            raw = _assemble_arm64(_synthesize_nbyte_cmov_neon(n_bytes, pred))
            if raw is not None:
                out.append((f"ct_cmov{n_bytes}_neon_bsl_{pred}", raw, True))
        # Ultra-compact 40-byte (10-insn) hoisted-flag arbitrary-N CT loops (fits inside 44B -Os!)
        if n_bytes % 8 == 0:
            for pred in ("bit0", "nz", "wnz"):
                raw = _assemble_arm64(_synthesize_nbyte_cmov_compact_flag_loop(n_bytes, pred, word_u64=True))
                if raw is not None:
                    out.append((f"ct_cmov{n_bytes}_u64_loop_{pred}", raw, True))
        for pred in ("bit0", "nz"):
            raw_b = _assemble_arm64(_synthesize_nbyte_cmov_compact_flag_loop(n_bytes, pred, word_u64=False))
            if raw_b is not None:
                out.append((f"ct_cmov{n_bytes}_byte_loop_{pred}", raw_b, True))
        # Scalar upward byte-loop fallback (handles arbitrary partial overlap `alias_mode="any"`)
        for pred in ("bit0", "nz"):
            raw = _assemble_arm64(_synthesize_nbyte_cmov_scalar_loop(n_bytes, pred))
            if raw is not None:
                out.append((f"ct_cmov{n_bytes}_scalar_any_alias_{pred}", raw, True))
    return tuple(out)


def _get_ct_cmov_candidate_bank() -> tuple[tuple[str, bytes, bool], ...]:
    """Backward-compatible helper returning default 32B/16B/64B cmov + 32B cswap candidates."""
    out: list[tuple[str, bytes, bool]] = []
    for n in (32, 16, 64):
        out.extend(_get_ct_candidates_for_length(n, is_cswap=False))
    out.extend(_get_ct_candidates_for_length(32, is_cswap=True))
    return tuple(out)


# ---------------------------------------------------------------------------
# 4. Main Formally Verified Repair Entry Point
# ---------------------------------------------------------------------------

def repair_csel_load_symbol(
    orig_raw: bytes,
    *,
    slot_bytes: int | None = None,
    alias_mode: str = "partitions",
    timeout_ms: int = 8000,
    strict_cert: bool = False,
    policy_preset: str = "abi_secret_all_args",
    ext_pool: Any = None,
    vecs: list[dict[str, Any]] | None = None,
    expected_outputs: list[dict[str, Any]] | None = None,
    in_rw_hint: bool | None = None,
) -> dict[str, Any]:
    """Attempt formally verified in-place CT repair for `csel -> ldr` or `tbz` CT leaks.

    Returns dict with `repaired: bool`, `strategy`, `raw`, `before_ct`, `after_ct`, `z3_equiv`,
    and optional `smt2_replay`.
    """
    eff_slot = len(orig_raw) if slot_bytes is None else int(slot_bytes)
    pol = CTPolicy.from_preset(policy_preset)

    before_ct = prove_cfg_relational_ct_z3(
        orig_raw,
        policy=pol,
        timeout_ms=min(timeout_ms, 5000),
        max_steps=512,
        max_paths=32,
    )
    if before_ct.get("ct_proved"):
        return {
            "repaired": False,
            "status": "already_ct_proved",
            "before_ct": before_ct,
        }

    dis = disassemble_with_addrs(orig_raw)
    csel_sites = detect_csel_load_sites(dis)
    leaks = before_ct.get("leaks") or []
    leak_kinds = {str(lk.get("kind", "")) for lk in leaks}
    if not csel_sites and not (leak_kinds & {"mem_addr", "branch_cond"}):
        return {
            "repaired": False,
            "status": f"no_csel_load_or_branch_leak:{before_ct.get('status')}",
            "before_ct": before_ct,
        }

    # Determine whether baseline writes x0 (`in_rw`)
    if in_rw_hint is not None:
        in_rw = bool(in_rw_hint)
    else:
        an_ro = analyze_mem64_z3(orig_raw, timeout_ms=min(timeout_ms, 3000), in_rw=False)
        in_rw = not bool(an_ro.get("bounds_proved"))

    is_cswap = _looks_like_cswap(dis)
    candidate_lengths = _infer_candidate_lengths(dis)

    # Build ordered candidate list:
    #   1. General multi-block CFG `csel -> ldr` dual-load rewrite (zero templates!)
    #   2. Synthesized `N`-byte branchless NEON/scalar candidates matching inferred lengths & cmov/cswap shape
    candidates: list[tuple[str, bytes, bool]] = []
    seen_raw: set[bytes] = set()

    for name, raw in _synthesize_cfg_csel_load_rewrite(dis, eff_slot):
        if raw not in seen_raw:
            seen_raw.add(raw)
            candidates.append((name, raw, in_rw))

    # Prioritize matching structural shape (`is_cswap` first), then fall back to `not is_cswap`
    # so a conservative `_looks_like_cswap` heuristic hit (e.g., pointer-difference `sub x9, x1, x0`
    # in Clang 18 `-Os`) can never suppress a valid compact `cmov` repair.
    for shape_cswap in (is_cswap, not is_cswap):
        for n in candidate_lengths:
            for name, raw, c_in_rw in _get_ct_candidates_for_length(n, is_cswap=shape_cswap):
                if len(raw) <= eff_slot and raw not in seen_raw:
                    seen_raw.add(raw)
                    candidates.append((name, raw, c_in_rw))

    # Fast 0.4ms M1 concrete JIT pre-filter when caller supplies `ext_pool` + `expected_outputs`
    use_jit_prefilter = (
        ext_pool is not None
        and vecs is not None
        and expected_outputs is not None
    )

    for cand_name, cand_raw, c_in_rw in candidates:
        if len(cand_raw) > eff_slot:
            continue

        eff_in_rw = bool(in_rw or c_in_rw)

        # Gate 0 (fast ~0.4ms): concrete M1 JIT pre-filter rejects non-matching shapes immediately
        # without spending Z3 time on mismatched buffer sizes / predicates / cmov-vs-cswap.
        if use_jit_prefilter:
            # Guard against baseline probed under in_rw=False (no `in_hex` in expected_outputs)
            # while candidate requires in_rw=True: a candidate that writes x0 cannot match a RO baseline.
            has_in_hex = bool(expected_outputs) and all("in_hex" in e for e in expected_outputs)
            if eff_in_rw and not has_in_hex:
                continue
            jit_chk = ext_pool.verify_mem64(
                cand_raw.hex(),
                vecs,
                expected=expected_outputs,
                bench_iters=1,
                in_rw=eff_in_rw,
                x2_is_buf=False,
            )
            if not jit_chk.ok or jit_chk.crashed or jit_chk.passed != jit_chk.total:
                continue

        # Gate 1: Relational 2-safety CT proof on candidate (cached for static/synthesized bytes)
        after_ct = _prove_ct_cached(cand_raw, policy_preset, timeout_ms)
        if not after_ct.get("ct_proved"):
            continue

        # Gate 2: Bit-exact functional equivalence under caller's exact `alias_mode`
        eq = prove_mem64_equiv_z3(
            orig_raw,
            cand_raw,
            timeout_ms=timeout_ms,
            in_rw=eff_in_rw,
            return_smt2=strict_cert,
            alias_mode=alias_mode,
        )
        if not eq.get("proved_equiv"):
            continue

        # Gate 3: Optional independent Bitwuzla secondary solver replay
        cert_replay = None
        if strict_cert:
            smt2 = eq.get("smt2")
            if not smt2:
                continue
            cert_replay = replay_smt2_certificate(
                smt2,
                secondary_solver="auto",
                strict_cert=True,
            )
            if not cert_replay.get("ok"):
                continue

        return {
            "repaired": True,
            "status": "repaired_csel_load_ct",
            "strategy": cand_name,
            "raw": cand_raw,
            "orig_bytes": len(orig_raw),
            "new_bytes": len(cand_raw),
            "in_rw": eff_in_rw,
            "alias_mode": alias_mode,
            "csel_load_sites_found": len(csel_sites),
            "before_status": before_ct.get("status"),
            "before_leaks": leaks[:4],
            "after_status": after_ct.get("status"),
            "after_ct_proved": True,
            "z3_equiv_status": eq.get("status"),
            "smt2_replay": cert_replay,
        }

    return {
        "repaired": False,
        "status": "no_proved_csel_load_repair",
        "csel_load_sites_found": len(csel_sites),
        "before_ct": before_ct,
    }
