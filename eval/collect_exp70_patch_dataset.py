#!/usr/bin/env python3
"""Collect Round 8 `exp70` Surgical Indexed `PATCH` Dataset (`data/round8_exp70/`).

Combines:
  1. Round 7 CEGIS repair corpus (`data/cegis_repair/train_cegis.jsonl` & `val_cegis.jsonl`)
     converted to exact minimal `PATCH <i0> <i1> ... END` targets.
  2. Real on-policy `exp52` failures (`data/round7_bundle/cegis_eval_exp52_test.jsonl` &
     `cegis_eval_exp52_dsc.jsonl`) as the held-out on-policy surgical repair benchmark.
  3. Real upstream open-source crypto constant-time & superopt kernels from Wave 1 + Wave 2
     (`runs/upstream_crypto_audit_v2.json` and `studio/src/data/presets.json`: `libsodium`,
     `secp256k1`, `mbedtls`, `Monocypher`, `TweetNaCl`, `tiny-AES-c`).

Every single row is verified round-trip: `apply_surgical_patch(draft, patch) == target`.
CPU-only, zero GPU load (~1-2 seconds).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlx_compiler.surgical_patch import (
    apply_surgical_patch,
    compute_minimal_patch,
    format_surgical_patch_prompt,
    normalize_u32_words,
    parse_surgical_patch,
)

OUT_DIR = ROOT / "data" / "round8_exp70"


def _extract_section(prompt: str, start_marker: str, end_markers: list[str]) -> str:
    idx = prompt.find(start_marker)
    if idx < 0:
        return ""
    body = prompt[idx + len(start_marker) :]
    cut = len(body)
    for em in end_markers:
        j = body.find(em)
        if 0 <= j < cut:
            cut = j
    return body[:cut].strip()


def _convert_cegis_row(row: dict[str, Any], split: str) -> dict[str, Any] | None:
    prompt_raw = str(row.get("prompt") or "")
    target_str = str(row.get("target_arm64_u32_words") or "").strip()
    draft_str = str(row.get("draft_arm64_u32_words") or "").strip()
    if not draft_str:
        m = re.search(r"Buggy ARM64 u32_words:\s*([0-9a-fA-F ]+)", prompt_raw)
        if m:
            draft_str = m.group(1).strip()
    if not draft_str or not target_str:
        return None

    try:
        draft_words = normalize_u32_words(draft_str)
        target_words = normalize_u32_words(target_str)
    except ValueError:
        return None

    if draft_words == target_words:
        return None

    patch = compute_minimal_patch(draft_words, target_words)
    # Round-trip invariant verification
    applied = apply_surgical_patch(draft_words, patch)
    assert applied == target_words, f"Patch round-trip mismatch on {row.get('id')}"
    parsed = parse_surgical_patch(patch.format())
    assert parsed == patch

    x86_asm = str(row.get("x86_64_asm") or "").strip()
    if not x86_asm:
        x86_asm = _extract_section(prompt_raw, "x86_64 assembly:\n", ["\n\nBuggy ARM64"])

    dis_block = _extract_section(prompt_raw, "Buggy ARM64 disassembly:\n", ["\n\nVerifier result:"])
    dis_lines = [ln.strip() for ln in dis_block.splitlines() if ln.strip()] if dis_block else None

    obs = _extract_section(prompt_raw, "Verifier result:", ["\nOutput ONLY"])
    if obs:
        obs = "Verifier result: " + obs
    else:
        obs = f"Buggy draft failed verification ({row.get('passed', '?')}/{row.get('total', '?')} passed)."

    patch_prompt = format_surgical_patch_prompt(
        abi="arm64-u64-reg (x0..x5 -> x0)",
        reference_spec=f"x86_64 assembly:\n{x86_asm}",
        draft_words=draft_words,
        draft_disasm=dis_lines,
        observation=obs,
    )

    patch_text = patch.format()
    full_target_words = len(target_words)
    patch_words = len(patch.replacement_words)

    return {
        "id": str(row.get("id") or ""),
        "parent_id": str(row.get("parent_id") or ""),
        "split": split,
        "abi": "scalar",
        "bug_kind": str(row.get("bug_kind") or "on_policy_exp52"),
        "source": str(row.get("source") or row.get("cex_source") or "cegis"),
        "draft_u32_words": " ".join(draft_words),
        "target_u32_words": " ".join(target_words),
        "patch_start": patch.start_idx,
        "patch_end": patch.end_idx,
        "patch_replacement_len": patch_words,
        "target_len": full_target_words,
        "word_savings_pct": round((1.0 - (patch_words / max(1, full_target_words))) * 100.0, 1),
        "prompt": patch_prompt,
        "completion": patch_text,
    }


def _collect_upstream_crypto_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    presets_path = ROOT / "studio" / "src" / "data" / "presets.json"
    if not presets_path.exists():
        return rows
    presets = json.loads(presets_path.read_text())
    for p in presets:
        if p.get("abi") == "audit_only":
            continue
        b_str = str(p.get("baselineWords") or "").strip()
        c_str = str(p.get("candidateWords") or "").strip()
        if not b_str or not c_str:
            continue
        try:
            draft_words = normalize_u32_words(b_str)
            target_words = normalize_u32_words(c_str)
        except ValueError:
            continue
        if draft_words == target_words:
            continue
        patch = compute_minimal_patch(draft_words, target_words)
        assert apply_surgical_patch(draft_words, patch) == target_words
        dis_lines = p.get("baselineDisasm")
        abi_label = {
            "mem64": "arm64-mem64-leaf (x0/x1 64B buffers + x2/x3)",
            "scalar": "arm64-u64-reg (x0..x5 -> x0)",
            "neon": "arm64-v128-reg (v0..v3 -> v0)",
        }.get(p.get("abi", "mem64"), "arm64-mem64-leaf")

        obs = (
            f"CryptoGate audit on `{p['title']}` ({p.get('category', 'crypto')}): "
            f"{p.get('subtitle', '')} Repair/superoptimize to Z3-equivalent constant-time ARM64."
        )
        prompt = format_surgical_patch_prompt(
            abi=abi_label,
            reference_spec=f"Target kernel: {p['title']}\nNotes: {p.get('notes') or p.get('subtitle', '')}",
            draft_words=draft_words,
            draft_disasm=dis_lines if isinstance(dis_lines, list) else None,
            observation=obs,
        )
        rows.append(
            {
                "id": f"upstream_crypto_{p['id']}",
                "parent_id": p["id"],
                "split": "eval_upstream_crypto_ct",
                "abi": str(p.get("abi", "mem64")),
                "in_rw": bool(p.get("inRw", False)),
                "secret_x2": bool(p.get("secretX2", False)),
                "bug_kind": str(p.get("category", "crypto_ct_superopt")),
                "source": "upstream_crypto_audit_v2",
                "draft_u32_words": " ".join(draft_words),
                "target_u32_words": " ".join(target_words),
                "patch_start": patch.start_idx,
                "patch_end": patch.end_idx,
                "patch_replacement_len": len(patch.replacement_words),
                "target_len": len(target_words),
                "word_savings_pct": round((1.0 - (len(patch.replacement_words) / max(1, len(target_words)))) * 100.0, 1),
                "prompt": prompt,
                "completion": patch.format(),
            }
        )
    return rows


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))


def _synthesize_multiword_splices(
    scalar_train_path: Path,
    *,
    forbidden_ids: set[str],
    limit: int = 800,
) -> list[dict[str, Any]]:
    """Synthesize multi-word splice repairs (insert/delete/swap/2-word block) from `scalar_train_r7.jsonl`.

    Prevents SFT overfitting to 1-word-only patches so `exp70` generalizes to real on-policy
    multi-instruction `exp52` failures (`eval_onpolicy_exp52.jsonl`), with strict ID exclusion.
    """
    import random

    rows = _load_jsonl(scalar_train_path)
    rng = random.Random(70_2026)
    rng.shuffle(rows)
    out: list[dict[str, Any]] = []

    for r in rows:
        if len(out) >= limit:
            break
        rid = str(r.get("id") or "")
        if not rid or rid in forbidden_ids:
            continue
        x86_asm = str(r.get("x86_64_asm") or "").strip()
        u32_str = str(r.get("arm64_u32_words") or "").strip()
        if not x86_asm or not u32_str:
            continue
        try:
            target_words = normalize_u32_words(u32_str)
        except ValueError:
            continue
        n = len(target_words)
        if n < 4 or n > 28 or target_words[-1] != "d65f03c0":
            continue

        kind_idx = len(out) % 4
        if kind_idx == 0:
            # Missing 1-2 middle instructions (requires INSERT patch)
            pos = rng.randint(0, n - 3)
            span = 2 if (n >= 6 and pos + 2 < n - 1) else 1
            draft_words = target_words[:pos] + target_words[pos + span :]
            bug_kind = "missing_block_insert"
            obs = f"Verifier result: draft omits {span} instruction(s) near index [{pos:02d}]; output mismatches x86_64 reference."
        elif kind_idx == 1:
            # Spurious extra `nop` / wrong instruction inserted (requires DELETE patch)
            pos = rng.randint(0, n - 2)
            junk = rng.choice(["d503201f", "aa1f03e8", "2a1f03e0"])
            draft_words = target_words[:pos] + [junk] + target_words[pos:]
            bug_kind = "spurious_insn_delete"
            obs = f"Verifier result: spurious instruction at index [{pos:02d}] breaks x86_64 equivalence."
        elif kind_idx == 2:
            # Adjacent 2-word swap (requires 2-word REPLACE patch)
            pos = rng.randint(0, n - 3)
            if target_words[pos] == target_words[pos + 1]:
                continue
            draft_words = list(target_words)
            draft_words[pos], draft_words[pos + 1] = draft_words[pos + 1], draft_words[pos]
            bug_kind = "swapped_pair_replace"
            obs = f"Verifier result: instruction ordering/dependency mismatch around indices [{pos:02d}..{pos+1:02d}]."
        else:
            # 2-3 word corrupted span (requires multi-word REPLACE patch)
            span = min(3, n - 2)
            pos = rng.randint(0, n - 1 - span)
            draft_words = list(target_words)
            for j in range(pos, pos + span):
                # Flip bit 31 (32-bit vs 64-bit) or condition/op bit deterministically
                w_int = int(draft_words[j], 16)
                draft_words[j] = f"{(w_int ^ 0x80000000) & 0xFFFFFFFF:08x}"
            bug_kind = "multiword_width_replace"
            obs = f"Verifier result: 32/64-bit width mismatch across indices [{pos:02d}..{pos+span-1:02d}]."

        if draft_words == target_words:
            continue
        patch = compute_minimal_patch(draft_words, target_words)
        assert apply_surgical_patch(draft_words, patch) == target_words
        prompt = format_surgical_patch_prompt(
            abi="arm64-u64-reg (x0..x5 -> x0)",
            reference_spec=f"x86_64 assembly:\n{x86_asm}",
            draft_words=draft_words,
            draft_disasm=None,
            observation=obs,
        )
        out.append(
            {
                "id": f"r8_splice_{rid}",
                "parent_id": rid,
                "split": "train_multiword_splice",
                "abi": "scalar",
                "bug_kind": bug_kind,
                "source": str(r.get("source") or "scalar_train_r7"),
                "draft_u32_words": " ".join(draft_words),
                "target_u32_words": " ".join(target_words),
                "patch_start": patch.start_idx,
                "patch_end": patch.end_idx,
                "patch_replacement_len": len(patch.replacement_words),
                "target_len": len(target_words),
                "word_savings_pct": round((1.0 - (len(patch.replacement_words) / max(1, len(target_words)))) * 100.0, 1),
                "prompt": prompt,
                "completion": patch.format(),
            }
        )
    return out


def collect_exp70_bundle(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    train_raw = _load_jsonl(ROOT / "data" / "cegis_repair" / "train_cegis.jsonl")
    val_raw = _load_jsonl(ROOT / "data" / "cegis_repair" / "val_cegis.jsonl")
    onp_test_raw = _load_jsonl(ROOT / "data" / "round7_bundle" / "cegis_eval_exp52_test.jsonl")
    onp_dsc_raw = _load_jsonl(ROOT / "data" / "round7_bundle" / "cegis_eval_exp52_dsc.jsonl")

    train_rows = [r for r in (_convert_cegis_row(x, "train") for x in train_raw) if r is not None]
    val_rows = [r for r in (_convert_cegis_row(x, "val") for x in val_raw) if r is not None]
    onp_rows = [
        r
        for r in (
            [_convert_cegis_row(x, "eval_onpolicy_test") for x in onp_test_raw]
            + [_convert_cegis_row(x, "eval_onpolicy_dsc") for x in onp_dsc_raw]
        )
        if r is not None
    ]
    crypto_rows = _collect_upstream_crypto_rows()

    forbidden = {r["parent_id"] for r in (val_rows + onp_rows)} | {r["id"] for r in (val_rows + onp_rows)}
    splice_rows = _synthesize_multiword_splices(
        ROOT / "data" / "round7_bundle" / "scalar_train_r7.jsonl",
        forbidden_ids=forbidden,
        limit=800,
    )
    train_all = train_rows + splice_rows

    _write_jsonl(out_dir / "train_patch_sft.jsonl", train_all)
    _write_jsonl(out_dir / "val_patch_sft.jsonl", val_rows)
    _write_jsonl(out_dir / "eval_onpolicy_exp52.jsonl", onp_rows)
    _write_jsonl(out_dir / "eval_upstream_crypto_ct.jsonl", crypto_rows)

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        avg_target = sum(r["target_len"] for r in rows) / len(rows)
        avg_patch = sum(r["patch_replacement_len"] for r in rows) / len(rows)
        exact_1word = sum(1 for r in rows if r["patch_end"] - r["patch_start"] <= 1 and r["patch_replacement_len"] <= 1)
        return {
            "count": len(rows),
            "avg_full_target_words": round(avg_target, 2),
            "avg_patch_replacement_words": round(avg_patch, 2),
            "mean_word_reduction_pct": round((1.0 - avg_patch / max(1e-6, avg_target)) * 100.0, 1),
            "single_word_surgical_edits": exact_1word,
        }

    manifest = {
        "schema": "anc-round8-exp70-bundle-v1",
        "format": "PATCH <start_idx> <end_idx>\\n<u32_words>\\nEND",
        "splits": {
            "train_patch_sft": _stats(train_all),
            "train_cegis_1word": _stats(train_rows),
            "train_multiword_splice": _stats(splice_rows),
            "val_patch_sft": _stats(val_rows),
            "eval_onpolicy_exp52": _stats(onp_rows),
            "eval_upstream_crypto_ct": _stats(crypto_rows),
        },
        "all_roundtrip_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    summary = collect_exp70_bundle()
    print(json.dumps(summary, indent=2))
