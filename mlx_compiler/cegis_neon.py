"""Neural & Deterministic NEON / `mem64` CEGIS Synthesizer (`mlx_compiler/cegis_neon.py`).

Counterexample-Guided Inductive Synthesis (CEGIS) closed-loop repair engine for:
  - `arm64-neon128-leaf` (128-bit SIMD `v0..v3 -> v0`, formally proved over `2^512`)
  - `arm64-mem64-leaf` (64B RO/RW/AUX memory crypto kernels, formally proved over `2^512`..`2^1536`
    with static constant-time enforcement and optional Bitwuzla `--strict-cert` dual-solver replay)

Two complementary stages operate in the same Z3 counterexample loop:
  1. Stage 1 (Zero-GPU Deterministic NEON/`mem64` Micro-CEGIS):
     Mutates raw ARM64 machine-code words directly (no external assembler) across NEON `Q`/element-size/
     `U`-bit/bitwise/shift/`ext`/`rev` encodings and scalar/memory `ldr`/`str`/`ldp`/`stp`/`ldur`/`stur`/
     `adds`/`adcs`/`subs`/`sbcs`/`ror`/`csel` encodings, guided by Z3 `sat` counterexamples.
  2. Stage 2 (Neural Surgical `PATCH` Proposer):
     Accepts any pluggable neural proposer `(prompt, round_idx, n_samples) -> list[str]` (local MLX
     LoRA adapter, Colab GPU PyTorch model, or scripted policy) using the append-only indexed
     `PATCH <i0> <i1> ... END` grammar with exact Z3 counterexample `OBSERVATION:` feedback.
"""

from __future__ import annotations

import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.surgical_patch import (  # noqa: E402
    SurgicalPatch,
    apply_surgical_patch,
    compute_minimal_patch,
    format_numbered_arm64,
    normalize_u32_words,
    parse_surgical_patch,
)
from verifier.mem_lifter import prove_mem64_equiv_z3  # noqa: E402
from verifier.neon_lifter import disassemble_arm64, prove_neon_equiv_z3  # noqa: E402

ARM64_RET = 0xD65F03C0
ARM64_NOP = 0xD503201F
ALL_CONDS = (0x0, 0x1, 0x2, 0x3, 0x8, 0x9, 0xA, 0xB, 0xC, 0xD)

SYSTEM_MSG_NEON_CEGIS = (
    "You are FiniteLoop NEON/mem64 CEGIS, a formal ARM64 machine-code repair synthesizer. "
    "Given a numbered ARM64 draft and exact Z3 counterexample feedback, emit ONLY a minimal "
    "surgical edit in the format:\n"
    "PATCH <start_idx> <end_idx>\n"
    "<replacement 8-hex-char little-endian ARM64 u32_words>\n"
    "END"
)

NeuralProposer = Callable[[str, int, int], list[str]]


def words_to_raw(words: list[int] | list[str] | str) -> bytes:
    if isinstance(words, str):
        norm = normalize_u32_words(words)
        return b"".join(struct.pack("<I", int(w, 16)) for w in norm)
    if not words:
        return b""
    if isinstance(words[0], str):
        norm = normalize_u32_words([str(w) for w in words])
        return b"".join(struct.pack("<I", int(w, 16)) for w in norm)
    return b"".join(struct.pack("<I", int(w) & 0xFFFFFFFF) for w in words)


def raw_to_words_int(raw: bytes) -> list[int]:
    if len(raw) % 4 != 0:
        raise ValueError(f"ARM64 code length must be a multiple of 4, got {len(raw)}")
    return [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 4)]


def raw_to_words_hex(raw: bytes) -> list[str]:
    return [f"{w:08x}" for w in raw_to_words_int(raw)]


def _safe_disasm(raw: bytes) -> list[str]:
    try:
        return disassemble_arm64(raw)
    except Exception:
        return [f".inst 0x{w:08x}" for w in raw_to_words_int(raw)]


def _is_valid_neon_or_mem_word(w: int) -> bool:
    """Reject illegal zero/all-ones encodings and disallow unrequested `ret` mid-body."""
    if w in (0, 0xFFFFFFFF, ARM64_RET):
        return False
    # Reject branch/exception/system instructions that could violate leaf/CT invariants
    op0 = (w >> 25) & 0xF
    if op0 in (0xA, 0xB):
        # Allow `nop` only; reject branches, svc, brk, ret
        return w == ARM64_NOP
    return True


def _disasm_is_decodable(raw: bytes) -> bool:
    """Fast Capstone check ensuring every 32-bit word decodes cleanly (no unknown `.byte`/`.inst`)."""
    try:
        lines = disassemble_arm64(raw)
    except Exception:
        return False
    if len(lines) != len(raw) // 4:
        return False
    for ln in lines:
        s = ln.strip().lower()
        if not s or s.startswith((".byte", ".inst", "udf")):
            return False
    return True


# ---------------------------------------------------------------------------
# Stage 1: Deterministic NEON 128-bit & `mem64` Semantic Mutation Generators
# ---------------------------------------------------------------------------


def generate_neon_repairs(
    raw: bytes,
    *,
    max_cands: int = 240,
    allow_delete: bool = True,
) -> list[tuple[bytes, str]]:
    """Generate targeted 1-instruction semantic repairs for a 128-bit ARM64 NEON leaf."""
    if len(raw) < 8 or len(raw) % 4 != 0:
        return []
    words = raw_to_words_int(raw)
    if words[-1] != ARM64_RET:
        return []
    body = words[:-1]
    seen: set[bytes] = {raw}
    out: list[tuple[bytes, str]] = []

    def add(ws: list[int], tag: str) -> None:
        if len(out) >= max_cands:
            return
        if not ws or ws[-1] != ARM64_RET:
            return
        if any(not _is_valid_neon_or_mem_word(x) for x in ws[:-1]):
            return
        b = words_to_raw(ws)
        if b in seen:
            return
        if not _disasm_is_decodable(b):
            return
        seen.add(b)
        out.append((b, tag))

    for i, w in enumerate(body):
        # A. `xar Vd.2d, Vn.2d, Vm.2d, #imm6` (FEAT_SHA3: 0xce800000 mask 0xffe00000)
        if (w & 0xFFE00000) == 0xCE800000:
            imm6 = (w >> 10) & 0x3F
            for cand_imm in _neighbor_imms(imm6, 63, include_common=(8, 16, 24, 32, 48, 64 - imm6)):
                nw = (w & ~(0x3F << 10)) | ((cand_imm & 0x3F) << 10)
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_xar_imm_{cand_imm}")
            # Swap Vn <-> Vm
            vn, vm = (w >> 5) & 0x1F, (w >> 16) & 0x1F
            if vn != vm:
                nw = (w & ~((0x1F << 5) | (0x1F << 16))) | (vm << 5) | (vn << 16)
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], "neon_xar_swap")

        # B. `ext Vd.{8b,16b}, Vn, Vm, #imm4` (0x2e000000 mask 0xbfe08400)
        if (w & 0xBFE08400) == 0x2E000000:
            imm4 = (w >> 11) & 0xF
            for n_imm in range(16):
                if n_imm != imm4:
                    nw = (w & ~(0xF << 11)) | (n_imm << 11)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_ext_imm_{n_imm}")
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "neon_ext_q_flip")
            vn, vm = (w >> 5) & 0x1F, (w >> 16) & 0x1F
            if vn != vm:
                nw = (w & ~((0x1F << 5) | (0x1F << 16))) | (vm << 5) | (vn << 16)
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], "neon_ext_swap")

        # C. Advanced SIMD three-same (`0x0e200400` mask `0x9f200400`)
        if (w & 0x9F200400) == 0x0E200400:
            # Flip Q (64b <-> 128b) and U (signed/unsigned or add/sub)
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "neon_3same_q_flip")
            add(body[:i] + [w ^ (1 << 29)] + body[i + 1 :] + [ARM64_RET], "neon_3same_u_flip")
            # Cycle element size (bits 23:22)
            cur_sz = (w >> 22) & 0x3
            opcode = (w >> 11) & 0x1F
            if opcode == 0x03:
                # Bitwise 3-same: U=0 -> and(0), bic(1), orr(2), orn(3); U=1 -> eor(0), bsl(1), bit(2), bif(3)
                for nu in (0, 1):
                    for nsz in range(4):
                        nw = (w & ~((1 << 29) | (3 << 22))) | (nu << 29) | (nsz << 22)
                        add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_bitwise_u{nu}_s{nsz}")
            else:
                for nsz in range(4):
                    if nsz != cur_sz:
                        nw = (w & ~(3 << 22)) | (nsz << 22)
                        add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_3same_sz_{nsz}")
            # Swap Vn <-> Vm
            vn, vm = (w >> 5) & 0x1F, (w >> 16) & 0x1F
            if vn != vm:
                nw = (w & ~((0x1F << 5) | (0x1F << 16))) | (vm << 5) | (vn << 16)
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], "neon_3same_swap")

        # D. Advanced SIMD shift by immediate (`0x0f000400` mask `0x9f800400`, immh != 0)
        if (w & 0x9F800400) == 0x0F000400 and ((w >> 19) & 0xF) != 0:
            immh = (w >> 19) & 0xF
            immb = (w >> 16) & 0x7
            imm7 = (immh << 3) | immb
            # Keep same highest set bit of immh (same lane width), perturb shift amount
            if immh >= 8:
                lo, hi = 64, 127
            elif immh >= 4:
                lo, hi = 32, 63
            elif immh >= 2:
                lo, hi = 16, 31
            else:
                lo, hi = 8, 15
            for d in (-1, 1, -2, 2, -4, 4, -8, 8):
                n7 = imm7 + d
                if lo <= n7 <= hi:
                    nw = (w & ~(0x7F << 16)) | (n7 << 16)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_shift_imm_{n7}")
            add(body[:i] + [w ^ (1 << 29)] + body[i + 1 :] + [ARM64_RET], "neon_shift_u_flip")
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "neon_shift_q_flip")

        # E. Advanced SIMD two-reg misc (`rev64`/`rev32`/`rev16`/`not`/`cnt`/`rbit`/`neg`/`abs`)
        if (w & 0x9F3E0C00) == 0x0E200800:
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "neon_2misc_q_flip")
            add(body[:i] + [w ^ (1 << 29)] + body[i + 1 :] + [ARM64_RET], "neon_2misc_u_flip")
            cur_sz = (w >> 22) & 0x3
            for nsz in range(4):
                if nsz != cur_sz:
                    nw = (w & ~(3 << 22)) | (nsz << 22)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_2misc_sz_{nsz}")
            # `rev64` (U=0, op=0) <-> `rev32` (U=1, op=0) <-> `rev16` (U=0, op=1)
            op = (w >> 12) & 0x1F
            if op in (0x00, 0x01):
                for nu, nop in ((0, 0), (1, 0), (0, 1)):
                    nw = (w & ~((1 << 29) | (0x1F << 12))) | (nu << 29) | (nop << 12)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_rev_u{nu}_op{nop}")

        # F. Advanced SIMD across-lanes (`umaxv`, `uminv`, `smaxv`, `sminv`, `addv`)
        if (w & 0x9F3E0C00) == 0x0E300800:
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "neon_across_q_flip")
            add(body[:i] + [w ^ (1 << 29)] + body[i + 1 :] + [ARM64_RET], "neon_across_u_flip")
            cur_sz = (w >> 22) & 0x3
            for nsz in range(3):
                if nsz != cur_sz:
                    nw = (w & ~(3 << 22)) | (nsz << 22)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"neon_across_sz_{nsz}")

    if allow_delete and len(body) >= 2:
        for i in range(len(body)):
            add(body[:i] + body[i + 1 :] + [ARM64_RET], f"neon_drop_{i}")

    return out


def _neighbor_imms(cur: int, max_val: int, include_common: tuple[int, ...] = ()) -> list[int]:
    cands: list[int] = []
    for d in (-1, 1, -2, 2, -4, 4, -8, 8):
        v = cur + d
        if 0 <= v <= max_val and v != cur and v not in cands:
            cands.append(v)
    for v in include_common:
        if 0 <= v <= max_val and v != cur and v not in cands:
            cands.append(v)
    return cands


def generate_mem64_repairs(
    raw: bytes,
    *,
    max_cands: int = 320,
    allow_delete: bool = True,
) -> list[tuple[bytes, str]]:
    """Generate targeted 1-instruction semantic repairs for an ARM64 `mem64` crypto kernel.

    Covers scalar ALU + carry/borrow (`adds`/`adcs`/`subs`/`sbcs`), `ror`/`extr`, `csel`/`cset`,
    load/store offsets (`ldr`/`str`/`ldp`/`stp`/`ldur`/`stur`), AND all NEON vector encodings.
    """
    if len(raw) < 8 or len(raw) % 4 != 0:
        return []
    words = raw_to_words_int(raw)
    if words[-1] != ARM64_RET:
        return []
    body = words[:-1]
    seen: set[bytes] = {raw}
    out: list[tuple[bytes, str]] = []

    def add(ws: list[int], tag: str) -> None:
        if len(out) >= max_cands:
            return
        if not ws or ws[-1] != ARM64_RET:
            return
        if any(not _is_valid_neon_or_mem_word(x) for x in ws[:-1]):
            return
        b = words_to_raw(ws)
        if b in seen:
            return
        if not _disasm_is_decodable(b):
            return
        seen.add(b)
        out.append((b, tag))

    for i, w in enumerate(body):
        # 1. `extr` / `ror` (0x13800000 mask 0x1f800000): fix rotation immediate (e.g. ChaCha20 QR!)
        if (w & 0x1F800000) == 0x13800000:
            sf = (w >> 31) & 1
            lim = 63 if sf else 31
            imms = (w >> 10) & 0x3F
            for n_imm in _neighbor_imms(imms, lim, include_common=(7, 8, 12, 16, 20, 24, 25)):
                nw = (w & ~(0x3F << 10)) | (n_imm << 10)
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_ror_imm_{n_imm}")

        # 2. Add/Sub with carry (`adc`/`adcs`/`sbc`/`sbcs`: 0x1a000000 mask 0x1fe0fc00)
        #    and Add/Sub shifted reg (`add`/`adds`/`sub`/`subs`: 0x0b000000 mask 0x1f200000)
        if (w & 0x1FE0FC00) == 0x1A000000:
            # Flip S-bit (adc<->adcs, sbc<->sbcs), op-bit (adc<->sbc), and convert to non-carry add/sub
            add(body[:i] + [w ^ (1 << 29)] + body[i + 1 :] + [ARM64_RET], "mem_carry_s_flip")
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "mem_carry_op_flip")
            # Convert adc/sbc -> add/adds/sub/subs (same sf, op, S, Rm, Rn, Rd)
            sf = (w >> 31) & 1
            op = (w >> 30) & 1
            s_bit = (w >> 29) & 1
            rm = (w >> 16) & 0x1F
            rn = (w >> 5) & 0x1F
            rd = w & 0x1F
            for ns in (0, 1):
                nw = (sf << 31) | (op << 30) | (ns << 29) | 0x0B000000 | (rm << 16) | (rn << 5) | rd
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_carry_to_addsub_s{ns}")

        if (w & 0x1F200000) == 0x0B000000:
            # Flip S-bit (`add` <-> `adds`, `sub` <-> `subs`), flip op (`add` <-> `sub`), and convert to `adcs`/`sbcs`
            add(body[:i] + [w ^ (1 << 29)] + body[i + 1 :] + [ARM64_RET], "mem_addsub_s_flip")
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "mem_addsub_op_flip")
            add(body[:i] + [w ^ (1 << 31)] + body[i + 1 :] + [ARM64_RET], "mem_addsub_sf_flip")
            if ((w >> 10) & 0x3F) == 0:
                sf = (w >> 31) & 1
                op = (w >> 30) & 1
                rm = (w >> 16) & 0x1F
                rn = (w >> 5) & 0x1F
                rd = w & 0x1F
                for ns in (1, 0):
                    nw = (sf << 31) | (op << 30) | (ns << 29) | 0x1A000000 | (rm << 16) | (rn << 5) | rd
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_addsub_to_carry_s{ns}")

        # 3. Conditional select (`csel`/`csinc`/`csinv`/`csneg` & `cset`/`csetm`): condition & op fixes
        if ((w >> 21) & 0xFF) == 0xD4 and ((w >> 11) & 1) == 0:
            cur_c = (w >> 12) & 0xF
            for mc in ALL_CONDS:
                if mc != cur_c:
                    nw = (w & ~(0xF << 12)) | (mc << 12)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_cond_{mc:x}")
            for op1 in (0, 1):
                for op2 in (0, 1):
                    nw = (w & ~((1 << 30) | (1 << 10))) | (op1 << 30) | (op2 << 10)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], "mem_csel_op_flip")

        # 4. Logical shifted register (`and`/`orr`/`eor`/`bic`/`orn`/`eon`)
        if (w & 0x1F000000) == 0x0A000000:
            for opc in (0, 1, 2):
                nw = (w & ~(3 << 29)) | (opc << 29)
                add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_logic_opc_{opc}")
            add(body[:i] + [w ^ (1 << 21)] + body[i + 1 :] + [ARM64_RET], "mem_logic_inv")

        # 5. Unsigned immediate `ldr`/`str` (GP + SIMD: 0x39000000 mask 0x3b000000)
        if (w & 0x3B000000) == 0x39000000:
            imm12 = (w >> 10) & 0xFFF
            for d in (-1, 1, -2, 2):
                ni = imm12 + d
                if 0 <= ni <= 64:
                    nw = (w & ~(0xFFF << 10)) | (ni << 10)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_ldst_imm12_{ni}")
            rn = (w >> 5) & 0x1F
            if rn in (0, 1, 2):
                for nrn in (0, 1, 2):
                    if nrn != rn:
                        nw = (w & ~(0x1F << 5)) | (nrn << 5)
                        add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_ldst_rn_x{nrn}")

        # 6. Unscaled immediate `ldur`/`stur` (GP + SIMD: 0x38000000 mask 0x3b200c00)
        if (w & 0x3B200C00) == 0x38000000:
            imm9 = (w >> 12) & 0x1FF
            if imm9 >= 256:
                imm9 -= 512
            for d in (-8, 8, -16, 16, -4, 4):
                ni = imm9 + d
                if 0 <= ni <= 64:
                    nw = (w & ~(0x1FF << 12)) | ((ni & 0x1FF) << 12)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_ldur_imm9_{ni}")

        # 7. Load/Store pair `ldp`/`stp` (GP + SIMD: 0x29000000 mask 0x3b800000)
        if (w & 0x3B800000) == 0x29000000:
            imm7 = (w >> 15) & 0x7F
            if imm7 >= 64:
                imm7 -= 128
            for d in (-1, 1, -2, 2):
                ni = imm7 + d
                if 0 <= ni <= 16:
                    nw = (w & ~(0x7F << 15)) | ((ni & 0x7F) << 15)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_ldp_imm7_{ni}")
            rn = (w >> 5) & 0x1F
            if rn in (0, 1, 2):
                for nrn in (0, 1, 2):
                    if nrn != rn:
                        nw = (w & ~(0x1F << 5)) | (nrn << 5)
                        add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], f"mem_ldp_rn_x{nrn}")

    # Also include NEON mutations for any SIMD instructions inside the `mem64` kernel
    for cand_raw, tag in generate_neon_repairs(raw, max_cands=max(64, max_cands - len(out)), allow_delete=False):
        if len(out) >= max_cands:
            break
        if cand_raw not in seen:
            seen.add(cand_raw)
            out.append((cand_raw, tag))

    if allow_delete and len(body) >= 2:
        for i in range(len(body)):
            add(body[:i] + body[i + 1 :] + [ARM64_RET], f"mem_drop_{i}")

    return out


# ---------------------------------------------------------------------------
# Counterexample Formatting for Neural Surgical PATCH Proposers
# ---------------------------------------------------------------------------


def format_neon_cegis_prompt(
    *,
    baseline_raw: bytes,
    draft_raw: bytes,
    counterexamples: list[dict[str, Any]],
    task_label: str = "arm64-neon128-leaf",
) -> str:
    """Render an append-only indexed `PATCH` prompt with exact Z3 128-bit NEON counterexamples."""
    base_words = raw_to_words_hex(baseline_raw)
    draft_words = raw_to_words_hex(draft_raw)
    base_disasm = _safe_disasm(baseline_raw)
    draft_disasm = _safe_disasm(draft_raw)

    parts = [
        f"TASK: Repair ARM64 128-bit NEON draft to prove bit-exact Z3 equivalence over 2^512 ({task_label}).",
        "REFERENCE_ARM64:",
        format_numbered_arm64(base_words, base_disasm),
        "DRAFT_ARM64:",
        format_numbered_arm64(draft_words, draft_disasm),
    ]
    for idx, ce in enumerate(counterexamples[-4:], 1):
        in_flat = ce.get("inputs_u64x8", [])
        exp = ce.get("expected_u64x2", [])
        act = ce.get("actual_u64x2", [])
        v_strs = []
        for vi in range(0, min(8, len(in_flat)), 2):
            v_strs.append(f"v{vi // 2}=(0x{in_flat[vi]:016x},0x{in_flat[vi + 1]:016x})")
        parts.append(
            f"OBSERVATION {idx} (Z3 SAT counterexample): "
            f"{' '.join(v_strs)} | expected_v0={exp} | actual_v0={act}"
        )
    parts.append("Emit minimal PATCH <start_idx> <end_idx> ... END:")
    return "\n".join(parts)


def format_mem64_cegis_prompt(
    *,
    baseline_raw: bytes,
    draft_raw: bytes,
    counterexamples: list[dict[str, Any]],
    in_rw: bool = False,
    x2_is_buf: bool = False,
    require_ct: bool = True,
    task_label: str = "arm64-mem64-leaf",
) -> str:
    """Render an append-only indexed `PATCH` prompt with exact Z3 `mem64` counterexamples."""
    base_words = raw_to_words_hex(baseline_raw)
    draft_words = raw_to_words_hex(draft_raw)
    base_disasm = _safe_disasm(baseline_raw)
    draft_disasm = _safe_disasm(draft_raw)

    abi_flags = f"in_rw={in_rw}, x2_is_buf={x2_is_buf}, require_ct={require_ct}"
    parts = [
        f"TASK: Repair ARM64 mem64 kernel to prove bit-exact Z3 equivalence + constant-time safety ({task_label}; {abi_flags}).",
        "REFERENCE_ARM64:",
        format_numbered_arm64(base_words, base_disasm),
        "DRAFT_ARM64:",
        format_numbered_arm64(draft_words, draft_disasm),
    ]
    for idx, ce in enumerate(counterexamples[-4:], 1):
        in_hex = str(ce.get("in_hex", ""))[:32]
        out_hex = str(ce.get("init_out_hex", ""))[:32]
        x2 = ce.get("x2", 0)
        x3 = ce.get("x3", 0)
        reason = ce.get("reason", "output_mismatch")
        parts.append(
            f"OBSERVATION {idx} (Z3 SAT {reason}): "
            f"in[0:16]={in_hex} out_init[0:16]={out_hex} x2=0x{int(x2):x} x3=0x{int(x3):x}"
        )
    parts.append("Emit minimal PATCH <start_idx> <end_idx> ... END:")
    return "\n".join(parts)


def _decode_proposal_to_raw(draft_words: list[str], proposal_text: str) -> tuple[bytes | None, SurgicalPatch | None]:
    """Accept either a `PATCH <i0> <i1> ... END` edit or a full raw hex ARM64 program."""
    patch = parse_surgical_patch(proposal_text)
    if patch is not None:
        try:
            new_words = apply_surgical_patch(draft_words, patch)
            return words_to_raw(new_words), patch
        except ValueError:
            return None, None
    try:
        full_words = normalize_u32_words(proposal_text)
        if full_words and int(full_words[-1], 16) == ARM64_RET:
            return words_to_raw(full_words), compute_minimal_patch(draft_words, full_words)
    except ValueError:
        pass
    return None, None


# ---------------------------------------------------------------------------
# Closed-Loop NEON & `mem64` CEGIS Engines
# ---------------------------------------------------------------------------


@dataclass
class CegisResult:
    proved: bool
    abi: str
    status: str
    repaired_raw: bytes | None = None
    repaired_words_hex: str = ""
    repair_source: str = ""
    patch: SurgicalPatch | None = None
    rounds_used: int = 0
    z3_queries: int = 0
    counterexamples: list[dict[str, Any]] = field(default_factory=list)
    ct_static_ok: bool | None = None
    smt2: str | None = None
    strict_cert: dict[str, Any] | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "proved": self.proved,
            "abi": self.abi,
            "status": self.status,
            "repaired_words_hex": self.repaired_words_hex,
            "repair_source": self.repair_source,
            "patch": self.patch.format_compact() if self.patch is not None else None,
            "rounds_used": self.rounds_used,
            "z3_queries": self.z3_queries,
            "counterexamples_seen": len(self.counterexamples),
            "ct_static_ok": self.ct_static_ok,
            "strict_cert": self.strict_cert,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _replay_strict_cert(smt2: str | None) -> dict[str, Any] | None:
    if not smt2:
        return None
    from verifier.recheck_obj import replay_smt2_certificate

    return replay_smt2_certificate(smt2, strict_cert=True, secondary_solver="auto")


def make_mlx_cegis_proposer(
    *,
    adapter_key: str = "auto",
    max_tokens: int = 160,
    temperature: float = 0.80,
    system_msg: str = SYSTEM_MSG_NEON_CEGIS,
    quiet: bool = True,
) -> tuple[NeuralProposer, Any]:
    """Build a KV-prefix-cached `NeuralProposer` for multi-round NEON/`mem64` CEGIS.

    When `adapter_key == "auto"`, uses the Round 9 `neon_cegis` (`exp80_r9_neon_cegis`)
    adapter if installed locally, otherwise falls back cleanly to `surgical_patch` (`exp70`).
    Returns `(proposer_fn, kv_cache)` where `kv_cache.summary()` reports per-round
    prefix hit rates and prefill/decode latency across append-only Z3 CEGIS turns.
    """
    from mlx_compiler.anc_cli import ADAPTERS, load_fused_mlx_compiler
    from mlx_compiler.kv_prefix_cache import MLXPrefixKVCache

    resolved_key = adapter_key
    if resolved_key == "auto":
        resolved_key = "neon_cegis" if ADAPTERS["neon_cegis"].exists() else "surgical_patch"

    model, tok = load_fused_mlx_compiler(resolved_key, quiet=quiet)
    kv = MLXPrefixKVCache(model, tok)

    def _propose(prompt: str, _round_idx: int, n_samples: int) -> list[str]:
        msgs = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ]
        cands, _stats = kv.generate_best_of_n(
            msgs,
            n_samples=max(1, int(n_samples)),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
        )
        return cands

    return _propose, kv


def cegis_synthesize_neon(
    baseline_raw: bytes,
    draft_raw: bytes,
    *,
    max_rounds: int = 3,
    max_deterministic_cands: int = 160,
    z3_timeout_ms: int = 2000,
    neural_proposer: NeuralProposer | None = None,
    neural_samples: int = 4,
    strict_cert: bool = False,
    task_label: str = "arm64-neon128-leaf",
) -> CegisResult:
    """Closed-loop Z3 `2^512` CEGIS repair for 128-bit ARM64 NEON kernels."""
    t0 = time.perf_counter()
    draft_words_init = raw_to_words_hex(draft_raw)
    ce_bank: list[dict[str, Any]] = []
    z3_queries = 0

    def check_cand(cand: bytes) -> dict[str, Any]:
        nonlocal z3_queries
        z3_queries += 1
        return prove_neon_equiv_z3(
            baseline_raw,
            cand,
            timeout_ms=z3_timeout_ms,
            return_smt2=strict_cert,
        )

    # Round 0: check if draft is already Z3-equivalent
    res0 = check_cand(draft_raw)
    if res0.get("proved_equiv"):
        cert = _replay_strict_cert(res0.get("smt2")) if strict_cert else None
        if not strict_cert or (cert and cert.get("ok")):
            return CegisResult(
                proved=True,
                abi="neon128",
                status="already_proved",
                repaired_raw=draft_raw,
                repaired_words_hex=" ".join(draft_words_init),
                repair_source="draft_already_equiv",
                patch=compute_minimal_patch(draft_words_init, draft_words_init),
                rounds_used=0,
                z3_queries=z3_queries,
                smt2=res0.get("smt2"),
                strict_cert=cert,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
    if res0.get("counterexample"):
        ce_bank.append(res0["counterexample"])

    frontier: list[bytes] = [draft_raw]
    tried: set[bytes] = {draft_raw}

    for r_idx in range(1, max_rounds + 1):
        # Stage 2 (Neural proposer) first when explicitly provided
        if neural_proposer is not None:
            cur_draft = frontier[0]
            cur_words = raw_to_words_hex(cur_draft)
            prompt = format_neon_cegis_prompt(
                baseline_raw=baseline_raw,
                draft_raw=cur_draft,
                counterexamples=ce_bank,
                task_label=task_label,
            )
            proposals = neural_proposer(prompt, r_idx, neural_samples) or []
            for p_idx, txt in enumerate(proposals):
                cand_raw, _ = _decode_proposal_to_raw(cur_words, txt)
                if cand_raw is None or cand_raw in tried:
                    continue
                tried.add(cand_raw)
                res = check_cand(cand_raw)
                if res.get("proved_equiv"):
                    cert = _replay_strict_cert(res.get("smt2")) if strict_cert else None
                    if strict_cert and not (cert and cert.get("ok")):
                        continue
                    rep_words = raw_to_words_hex(cand_raw)
                    return CegisResult(
                        proved=True,
                        abi="neon128",
                        status="proved_neon_cegis_neural",
                        repaired_raw=cand_raw,
                        repaired_words_hex=" ".join(rep_words),
                        repair_source=f"neural_round{r_idx}_sample{p_idx}",
                        patch=compute_minimal_patch(draft_words_init, rep_words),
                        rounds_used=r_idx,
                        z3_queries=z3_queries,
                        counterexamples=ce_bank,
                        smt2=res.get("smt2"),
                        strict_cert=cert,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                if res.get("counterexample"):
                    ce_bank.append(res["counterexample"])
                    frontier.append(cand_raw)

        # Stage 1 (Deterministic NEON micro-CEGIS) on current round frontier
        next_frontier: list[bytes] = []
        if max_deterministic_cands > 0:
            per_node = max(16, max_deterministic_cands // max(1, len(frontier)))
            for base_draft in frontier[:4]:
                cands = generate_neon_repairs(base_draft, max_cands=per_node)
                for cand_raw, tag in cands:
                    if cand_raw in tried:
                        continue
                    tried.add(cand_raw)
                    res = check_cand(cand_raw)
                    if res.get("proved_equiv"):
                        cert = _replay_strict_cert(res.get("smt2")) if strict_cert else None
                        if strict_cert and not (cert and cert.get("ok")):
                            continue
                        rep_words = raw_to_words_hex(cand_raw)
                        return CegisResult(
                            proved=True,
                            abi="neon128",
                            status="proved_neon_cegis_deterministic",
                            repaired_raw=cand_raw,
                            repaired_words_hex=" ".join(rep_words),
                            repair_source=f"{tag}_round{r_idx}",
                            patch=compute_minimal_patch(draft_words_init, rep_words),
                            rounds_used=r_idx,
                            z3_queries=z3_queries,
                            counterexamples=ce_bank,
                            smt2=res.get("smt2"),
                            strict_cert=cert,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    if res.get("counterexample") and len(ce_bank) < 12:
                        ce_bank.append(res["counterexample"])
                    if len(next_frontier) < 4:
                        next_frontier.append(cand_raw)
        if next_frontier:
            frontier = next_frontier
        elif neural_proposer is None:
            break

    return CegisResult(
        proved=False,
        abi="neon128",
        status="cegis_exhausted",
        rounds_used=max_rounds,
        z3_queries=z3_queries,
        counterexamples=ce_bank,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def cegis_synthesize_mem64(
    baseline_raw: bytes,
    draft_raw: bytes,
    *,
    in_rw: bool = False,
    x2_is_buf: bool = False,
    require_ct: bool = True,
    max_rounds: int = 3,
    max_deterministic_cands: int = 180,
    z3_timeout_ms: int = 3000,
    neural_proposer: NeuralProposer | None = None,
    neural_samples: int = 4,
    strict_cert: bool = False,
    task_label: str = "arm64-mem64-leaf",
) -> CegisResult:
    """Closed-loop Z3 `mem64` CEGIS repair with constant-time + guard-page bounds enforcement."""
    t0 = time.perf_counter()
    draft_words_init = raw_to_words_hex(draft_raw)
    ce_bank: list[dict[str, Any]] = []
    z3_queries = 0

    def check_cand(cand: bytes) -> dict[str, Any]:
        nonlocal z3_queries
        z3_queries += 1
        return prove_mem64_equiv_z3(
            baseline_raw,
            cand,
            timeout_ms=z3_timeout_ms,
            in_rw=in_rw,
            x2_is_buf=x2_is_buf,
            return_smt2=strict_cert,
        )

    def accepts(res: dict[str, Any]) -> bool:
        if not res.get("proved_equiv"):
            return False
        if not res.get("bounds_proved", True):
            return False
        if require_ct and not res.get("cand_ct_static", False):
            return False
        return True

    def record_failure(res: dict[str, Any]) -> None:
        ce = dict(res.get("counterexample") or {})
        if res.get("proved_equiv") and require_ct and not res.get("cand_ct_static", False):
            ce["reason"] = "ct_violation_secret_branch_or_addr"
            ce_bank.append(ce)
        elif ce:
            ce.setdefault("reason", str(res.get("status", "output_mismatch")))
            ce_bank.append(ce)

    res0 = check_cand(draft_raw)
    if accepts(res0):
        cert = _replay_strict_cert(res0.get("smt2")) if strict_cert else None
        if not strict_cert or (cert and cert.get("ok")):
            return CegisResult(
                proved=True,
                abi="mem64",
                status="already_proved",
                repaired_raw=draft_raw,
                repaired_words_hex=" ".join(draft_words_init),
                repair_source="draft_already_equiv",
                patch=compute_minimal_patch(draft_words_init, draft_words_init),
                rounds_used=0,
                z3_queries=z3_queries,
                ct_static_ok=bool(res0.get("cand_ct_static", False)),
                smt2=res0.get("smt2"),
                strict_cert=cert,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
    record_failure(res0)

    frontier: list[bytes] = [draft_raw]
    tried: set[bytes] = {draft_raw}

    for r_idx in range(1, max_rounds + 1):
        if neural_proposer is not None:
            cur_draft = frontier[0]
            cur_words = raw_to_words_hex(cur_draft)
            prompt = format_mem64_cegis_prompt(
                baseline_raw=baseline_raw,
                draft_raw=cur_draft,
                counterexamples=ce_bank,
                in_rw=in_rw,
                x2_is_buf=x2_is_buf,
                require_ct=require_ct,
                task_label=task_label,
            )
            proposals = neural_proposer(prompt, r_idx, neural_samples) or []
            for p_idx, txt in enumerate(proposals):
                cand_raw, _ = _decode_proposal_to_raw(cur_words, txt)
                if cand_raw is None or cand_raw in tried:
                    continue
                tried.add(cand_raw)
                res = check_cand(cand_raw)
                if accepts(res):
                    cert = _replay_strict_cert(res.get("smt2")) if strict_cert else None
                    if strict_cert and not (cert and cert.get("ok")):
                        continue
                    rep_words = raw_to_words_hex(cand_raw)
                    return CegisResult(
                        proved=True,
                        abi="mem64",
                        status="proved_mem64_cegis_neural",
                        repaired_raw=cand_raw,
                        repaired_words_hex=" ".join(rep_words),
                        repair_source=f"neural_round{r_idx}_sample{p_idx}",
                        patch=compute_minimal_patch(draft_words_init, rep_words),
                        rounds_used=r_idx,
                        z3_queries=z3_queries,
                        counterexamples=ce_bank,
                        ct_static_ok=bool(res.get("cand_ct_static", False)),
                        smt2=res.get("smt2"),
                        strict_cert=cert,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                record_failure(res)
                frontier.append(cand_raw)

        next_frontier: list[bytes] = []
        if max_deterministic_cands > 0:
            per_node = max(24, max_deterministic_cands // max(1, len(frontier)))
            for base_draft in frontier[:4]:
                cands = generate_mem64_repairs(base_draft, max_cands=per_node)
                for cand_raw, tag in cands:
                    if cand_raw in tried:
                        continue
                    tried.add(cand_raw)
                    res = check_cand(cand_raw)
                    if accepts(res):
                        cert = _replay_strict_cert(res.get("smt2")) if strict_cert else None
                        if strict_cert and not (cert and cert.get("ok")):
                            continue
                        rep_words = raw_to_words_hex(cand_raw)
                        return CegisResult(
                            proved=True,
                            abi="mem64",
                            status="proved_mem64_cegis_deterministic",
                            repaired_raw=cand_raw,
                            repaired_words_hex=" ".join(rep_words),
                            repair_source=f"{tag}_round{r_idx}",
                            patch=compute_minimal_patch(draft_words_init, rep_words),
                            rounds_used=r_idx,
                            z3_queries=z3_queries,
                            counterexamples=ce_bank,
                            ct_static_ok=bool(res.get("cand_ct_static", False)),
                            smt2=res.get("smt2"),
                            strict_cert=cert,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    if len(ce_bank) < 12:
                        record_failure(res)
                    if len(next_frontier) < 4:
                        next_frontier.append(cand_raw)
        if next_frontier:
            frontier = next_frontier
        elif neural_proposer is None:
            break

    return CegisResult(
        proved=False,
        abi="mem64",
        status="cegis_exhausted",
        rounds_used=max_rounds,
        z3_queries=z3_queries,
        counterexamples=ce_bank,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Z3-Grounded NEON / `mem64` CEGIS Training Row Builder (for Colab `exp80`)
# ---------------------------------------------------------------------------


def build_cegis_training_rows(
    kernels: list[dict[str, Any]],
    *,
    mutations_per_kernel: int = 6,
    z3_timeout_ms: int = 1500,
) -> list[dict[str, Any]]:
    """Synthesize Z3-grounded `(buggy_draft, Z3 SAT counterexample) -> minimal PATCH` training rows.

    Each input kernel dict specifies:
      - `name`: str
      - `abi`: `"neon128"` | `"mem64"`
      - `baseline_words`: str (reference ARM64 u32_words)
      - `target_words`: str (verified optimal/CT ARM64 u32_words)
      - `in_rw`: bool (optional, `mem64` only)
      - `x2_is_buf`: bool (optional, `mem64` only)
    """
    rows: list[dict[str, Any]] = []
    for k in kernels:
        abi = str(k.get("abi", "mem64"))
        name = str(k.get("name", "kernel"))
        base_raw = words_to_raw(k["baseline_words"])
        tgt_raw = words_to_raw(k["target_words"])
        tgt_words = raw_to_words_hex(tgt_raw)
        in_rw = bool(k.get("in_rw", False))
        x2_is_buf = bool(k.get("x2_is_buf", False))

        if abi == "neon128":
            muts = generate_neon_repairs(tgt_raw, max_cands=mutations_per_kernel * 4, allow_delete=False)
        else:
            muts = generate_mem64_repairs(tgt_raw, max_cands=mutations_per_kernel * 4, allow_delete=False)

        emitted = 0
        for buggy_raw, tag in muts:
            if emitted >= mutations_per_kernel:
                break
            if abi == "neon128":
                chk = prove_neon_equiv_z3(base_raw, buggy_raw, timeout_ms=z3_timeout_ms)
            else:
                chk = prove_mem64_equiv_z3(
                    base_raw, buggy_raw, timeout_ms=z3_timeout_ms, in_rw=in_rw, x2_is_buf=x2_is_buf
                )
            if chk.get("proved_equiv") or not chk.get("counterexample"):
                continue

            buggy_words = raw_to_words_hex(buggy_raw)
            patch = compute_minimal_patch(buggy_words, tgt_words)
            if abi == "neon128":
                user_prompt = format_neon_cegis_prompt(
                    baseline_raw=base_raw,
                    draft_raw=buggy_raw,
                    counterexamples=[chk["counterexample"]],
                    task_label=f"{name}:{tag}",
                )
            else:
                user_prompt = format_mem64_cegis_prompt(
                    baseline_raw=base_raw,
                    draft_raw=buggy_raw,
                    counterexamples=[chk["counterexample"]],
                    in_rw=in_rw,
                    x2_is_buf=x2_is_buf,
                    task_label=f"{name}:{tag}",
                )
            rows.append(
                {
                    "id": f"{name}__{tag}",
                    "abi": abi,
                    "in_rw": in_rw,
                    "x2_is_buf": x2_is_buf,
                    "baseline_words": " ".join(raw_to_words_hex(base_raw)),
                    "draft_words": " ".join(buggy_words),
                    "target_words": " ".join(tgt_words),
                    "target_patch": patch.format(),
                    "messages": [
                        {"role": "system", "content": SYSTEM_MSG_NEON_CEGIS},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": patch.format()},
                    ],
                }
            )
            emitted += 1
    return rows
