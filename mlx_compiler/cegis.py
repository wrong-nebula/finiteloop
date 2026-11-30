"""Counterexample-Guided Inductive Synthesis (CEGIS) Repair Engine (`mlx_compiler/cegis.py`).

Combines two complementary repair stages for near-miss ARM64 candidates:
  Stage 1 (Zero-GPU Deterministic Micro-CEGIS):
    Inspects the best failing ARM64 draft(s) and systematically searches targeted single-instruction
    semantic repairs (condition-code flips, 32<->64-bit `sf` width fixes, `add<->sub`, bitwise op
    swaps, `imm12 ± 1..2`, bitfield `immr`/`imms`/`sbfm<->ubfm`, `x0..x3` register swaps, single
    redundant-instruction deletions), filtering on native Apple M1 `MAP_JIT` and certifying via Z3 `2^384`.
  Stage 2 (Neural CEGIS Adapter):
    When a dedicated CEGIS LoRA adapter is present, formats `(x86_64_asm, buggy_draft, disasm,
    exact M1/Z3 counterexample)` and samples repaired candidates in closed-loop rounds.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import prove_arm64_equiv_z3  # noqa: E402
from verifier.client import (  # noqa: E402
    ARM64VerifierPool,
    bytes_hex_to_u32_words,
    is_pure_register_leaf_arm64,
)

ARM64_RET = 0xD65F03C0

ALL_CONDS = [0x0, 0x1, 0x2, 0x3, 0x8, 0x9, 0xA, 0xB, 0xC, 0xD]


def generate_targeted_repairs(raw: bytes, max_cands: int = 160) -> list[tuple[bytes, str]]:
    """Generate targeted 1-instruction semantic repairs for a buggy ARM64 leaf."""
    if len(raw) < 8 or len(raw) % 4 != 0:
        return []
    words = [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 4)]
    if words[-1] != ARM64_RET:
        return []
    body = words[:-1]
    seen: set[bytes] = {raw}
    out: list[tuple[bytes, str]] = []

    def add(ws: list[int], tag: str) -> None:
        if len(out) >= max_cands:
            return
        b = b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in ws)
        if b in seen:
            return
        ok, _ = is_pure_register_leaf_arm64(b, max_bytes=len(raw) + 4)
        if not ok:
            return
        seen.add(b)
        out.append((b, tag))

    # 1. Condition code repair on `csel`/`csinc`/`csinv`/`csneg` (all 10 standard integer conditions)
    for i, w in enumerate(body):
        if ((w >> 21) & 0xFF) == 0xD4 and ((w >> 11) & 1) == 0:
            cur_c = (w >> 12) & 0xF
            for mc in ALL_CONDS:
                if mc != cur_c:
                    add(body[:i] + [(w & ~(0xF << 12)) | (mc << 12)] + body[i + 1 :] + [ARM64_RET], "cegis_cond_fix")
            # Also try `csel` <-> `csinc` <-> `csinv` <-> `csneg` (bits 30 and 10)
            for op2 in (0, 1):
                for op1 in (0, 1):
                    nw = (w & ~((1 << 30) | (1 << 10))) | (op1 << 30) | (op2 << 10)
                    add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], "cegis_csel_op_fix")
            # Swap Rn <-> Rm
            rn, rm = (w >> 5) & 0x1F, (w >> 16) & 0x1F
            nw = (w & ~((0x1F << 5) | (0x1F << 16))) | (rm << 5) | (rn << 16)
            add(body[:i] + [nw] + body[i + 1 :] + [ARM64_RET], "cegis_csel_swap")

    # 2. Width (32-bit <-> 64-bit `sf`) + `add <-> sub` + `imm12 ± 1..2`
    for i, w in enumerate(body):
        op0 = (w >> 25) & 0xF
        if ((w >> 24) & 0x1F) == 0x11:  # add/sub imm
            add(body[:i] + [w ^ (1 << 31)] + body[i + 1 :] + [ARM64_RET], "cegis_width_fix")
            add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "cegis_addsub_fix")
            imm12 = (w >> 10) & 0xFFF
            for d in (-1, 1, -2, 2):
                nimm = (imm12 + d) & 0xFFF
                add(body[:i] + [(w & ~(0xFFF << 10)) | (nimm << 10)] + body[i + 1 :] + [ARM64_RET], "cegis_imm12_fix")
        elif (op0 & 0x7) == 0x5:  # logical / add-sub shifted reg
            add(body[:i] + [w ^ (1 << 31)] + body[i + 1 :] + [ARM64_RET], "cegis_width_fix")
            if ((w >> 24) & 1) == 1 and ((w >> 21) & 1) == 0:
                add(body[:i] + [w ^ (1 << 30)] + body[i + 1 :] + [ARM64_RET], "cegis_addsub_fix")
            elif ((w >> 24) & 1) == 0:
                for opc in (0, 1, 2):
                    add(body[:i] + [(w & ~(0x3 << 29)) | (opc << 29)] + body[i + 1 :] + [ARM64_RET], "cegis_bitwise_fix")
                add(body[:i] + [w ^ (1 << 21)] + body[i + 1 :] + [ARM64_RET], "cegis_invert_fix")  # and<->bic, orr<->orn, eor<->eon
        elif ((w >> 23) & 0x3F) == 0x26:  # bitfield (ubfm/sbfm/bfm)
            for opc in (0, 2):
                add(body[:i] + [(w & ~(0x3 << 29)) | (opc << 29)] + body[i + 1 :] + [ARM64_RET], "cegis_bfm_sign_fix")
            sf = (w >> 31) & 1
            lim = 63 if sf else 31
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            for d in (-1, 1):
                if 0 <= immr + d <= lim:
                    add(body[:i] + [(w & ~(0x3F << 16)) | ((immr + d) << 16)] + body[i + 1 :] + [ARM64_RET], "cegis_bfm_immr_fix")
                if 0 <= imms + d <= lim:
                    add(body[:i] + [(w & ~(0x3F << 10)) | ((imms + d) << 10)] + body[i + 1 :] + [ARM64_RET], "cegis_bfm_imms_fix")

    # 3. Single-instruction deletion (catches stray extra instruction)
    if len(body) >= 2:
        for i in range(len(body)):
            add(body[:i] + body[i + 1 :] + [ARM64_RET], "cegis_drop_extra")

    return out


def cegis_deterministic_rescue(
    draft_raws: list[bytes],
    inputs: list[list[int]],
    expected: list[int],
    pool: ARM64VerifierPool,
    baseline_raw: bytes | None = None,
    max_drafts: int = 4,
    z3_timeout_ms: int = 1500,
) -> dict[str, Any]:
    """Attempt zero-GPU CEGIS repair from top near-miss drafts, gated by M1 + optional Z3 `2^384`."""
    # Rank drafts by how many test vectors they already pass
    scored: list[tuple[int, bytes]] = []
    seen_d: set[bytes] = set()
    for dr in draft_raws:
        if dr in seen_d:
            continue
        ok, _ = is_pure_register_leaf_arm64(dr)
        if not ok:
            continue
        seen_d.add(dr)
        vr = pool.verify_one(dr.hex(), inputs, expected, bench_iters=0)
        if not vr.crashed:
            scored.append((vr.passed, dr))
    scored.sort(key=lambda t: (-t[0], len(t[1])))

    tested = 0
    for base_passed, draft_raw in scored[:max_drafts]:
        repairs = generate_targeted_repairs(draft_raw, max_cands=140)
        if not repairs:
            continue
        # Batch evaluate on M1!
        batch = [
            {"code_hex": rb.hex(), "inputs": inputs, "expected": expected, "bench_iters": 0, "require_pure_leaf": True}
            for rb, _tag in repairs
        ]
        results = pool.verify_batch(batch)
        tested += len(repairs)
        for (rb, tag), res in zip(repairs, results):
            if res.get("ok") and not res.get("crashed") and res.get("passed") == res.get("total"):
                z3_res: dict[str, Any] = {"proved_equiv": False, "status": "skipped"}
                if baseline_raw is not None:
                    z3_res = prove_arm64_equiv_z3(baseline_raw, rb, timeout_ms=z3_timeout_ms)
                    if z3_res.get("status") == "counterexample_found":
                        # Reject vector-only fluke caught by Z3!
                        continue
                return {
                    "rescued": True,
                    "repair_kind": tag,
                    "draft_passed": base_passed,
                    "total": len(inputs),
                    "tested": tested,
                    "repaired_hex": rb.hex(),
                    "repaired_u32_words": bytes_hex_to_u32_words(rb.hex()),
                    "repaired_bytes": len(rb),
                    "z3_proved_equiv": bool(z3_res.get("proved_equiv")),
                    "z3_status": z3_res.get("status"),
                }
    return {"rescued": False, "tested": tested}


def shared_prefix_ratio(prev_text: str, next_text: str) -> float:
    """Exact byte/char shared-prefix overlap (`shared_prefix / len(next_text)`).

    Borrowed from `nanocode`'s prompt KV-cache prefix regression gate so append-only
    CEGIS / surgical PATCH rounds preserve MLX `KVCache` hits deterministically.
    """
    if not next_text:
        return 1.0 if not prev_text else 0.0
    limit = min(len(prev_text), len(next_text))
    i = 0
    while i < limit and prev_text[i] == next_text[i]:
        i += 1
    return i / len(next_text)


def build_append_only_patch_prompt(
    task_header: str,
    target_source: str,
    rounds: list[dict[str, Any]],
) -> str:
    """Build a strictly append-only multi-turn surgical PATCH prompt for MLX `KVCache` reuse.

    Earlier turns are never rewritten or reordered; every new failure appends a canonical
    `[ROUND k]` block containing the failing ARM64 draft and exact M1/Z3 counterexample.
    """
    parts = [
        f"### TASK\n{task_header.strip()}\n",
        f"### TARGET\n{target_source.strip()}\n",
    ]
    for idx, rnd in enumerate(rounds, start=1):
        draft = str(rnd.get("draft_u32_words", "")).strip()
        ce = rnd.get("counterexample") or {}
        inputs = ce.get("inputs", [])
        expected = ce.get("expected")
        actual = ce.get("actual")
        patch_cmd = rnd.get("patch")
        block = (
            f"### ROUND {idx}\n"
            f"DRAFT: {draft}\n"
            f"COUNTEREXAMPLE: inputs={inputs} expected={expected} actual={actual}\n"
        )
        if patch_cmd is not None:
            block += f"PATCH: {str(patch_cmd).strip()}\n"
        parts.append(block)
    parts.append("### NEXT_PATCH\n")
    return "\n".join(parts)

