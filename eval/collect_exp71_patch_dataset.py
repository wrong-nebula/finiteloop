#!/usr/bin/env python3
"""Collect Round 8.5 `exp71` Multi-Scale Surgical + Full-Rewrite PATCH Dataset (`data/round8_5_exp71/`).

Upgrades over Round 8 `exp70` (directly motivated by empirical `exp70` A/B findings):
  1. Preserves all 1-word CEGIS surgical repairs (`train_cegis_1word`) for surgical precision.
  2. Replaces index-hinted splices with realistic no-hint multi-word splices (`1..4` words).
  3. Adds `train_midblock_rewrite` (`4..10` word middle-block spans) and `train_full_rewrite_patch`
     (`PATCH 0 N` full-function rewrites from structurally plausible wrong-algorithm drafts) so
     the model can rescue multi-instruction `eval_onpolicy_exp52.jsonl` failures instead of
     emitting no-op 1-word tweaks.
  4. Exports `anchors_exp52_z3.jsonl` (384 `x86 -> arm64` prompts in `exp52` chat format) for
     `NullSpaceSFTTrainer` (`--nullspace-lambda`) + `eval_anchor_compile_100.jsonl` (100 held-out
     `scalar_test.jsonl` prompts) to measure direct-compilation retention.
  5. Strict zero-leakage exclusion of all `val_patch_sft`, `eval_onpolicy_exp52`, `scalar_test`,
     and `scalar_test_dsc` IDs from training & anchor splits.

CPU-only, ~2 seconds, zero GPU load.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoresearch.prepare_eval import format_prompt
from eval.collect_exp70_patch_dataset import (
    _collect_upstream_crypto_rows,
    _convert_cegis_row,
    _load_jsonl,
    _write_jsonl,
)
from mlx_compiler.surgical_patch import (
    apply_surgical_patch,
    compute_minimal_patch,
    format_surgical_patch_prompt,
    normalize_u32_words,
    parse_surgical_patch,
)

OUT_DIR = ROOT / "data" / "round8_5_exp71"


def _valid_scalar_train_pool(scalar_train_path: Path, forbidden_ids: set[str]) -> list[dict[str, Any]]:
    rows = _load_jsonl(scalar_train_path)
    out: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r.get("id") or "")
        if not rid or rid in forbidden_ids:
            continue
        x86_asm = str(r.get("x86_64_asm") or "").strip()
        u32_str = str(r.get("arm64_u32_words") or "").strip()
        if not x86_asm or not u32_str:
            continue
        try:
            words = normalize_u32_words(u32_str)
        except ValueError:
            continue
        if len(words) < 3 or len(words) > 28 or words[-1] != "d65f03c0":
            continue
        out.append({**r, "_words": words})
    return out


def _make_patch_row(
    *,
    rid: str,
    parent_id: str,
    split: str,
    bug_kind: str,
    source: str,
    x86_asm: str,
    draft_words: list[str],
    target_words: list[str],
    observation: str,
) -> dict[str, Any] | None:
    if not draft_words or draft_words == target_words or len(target_words) > 32:
        return None
    patch = compute_minimal_patch(draft_words, target_words)
    assert apply_surgical_patch(draft_words, patch) == target_words
    assert parse_surgical_patch(patch.format()) == patch
    prompt = format_surgical_patch_prompt(
        abi="arm64-u64-reg (x0..x5 -> x0)",
        reference_spec=f"x86_64 assembly:\n{x86_asm}",
        draft_words=draft_words,
        draft_disasm=None,
        observation=observation,
    )
    return {
        "id": rid,
        "parent_id": parent_id,
        "split": split,
        "abi": "scalar",
        "bug_kind": bug_kind,
        "source": source,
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


def _synthesize_nohint_multiword(pool: list[dict[str, Any]], *, limit: int = 900, seed: int = 7101) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cands = [r for r in pool if len(r["_words"]) >= 4]
    rng.shuffle(cands)
    out: list[dict[str, Any]] = []

    for r in cands:
        if len(out) >= limit:
            break
        target_words: list[str] = r["_words"]
        n = len(target_words)
        kind = len(out) % 4
        if kind == 0:
            # Missing 1-3 instructions (INSERT)
            span = min(rng.choice([1, 2, 2, 3]), n - 2)
            pos = rng.randint(0, n - 1 - span)
            draft_words = target_words[:pos] + target_words[pos + span :]
            bug_kind = "nohint_missing_block"
        elif kind == 1:
            # Spurious 1-2 extra instructions (DELETE)
            pos = rng.randint(0, n - 2)
            k = rng.choice([1, 1, 2])
            junk = [rng.choice(["d503201f", "aa1f03e8", "2a1f03e0", "52800008", "91000408"]) for _ in range(k)]
            draft_words = target_words[:pos] + junk + target_words[pos:]
            bug_kind = "nohint_spurious_delete"
        elif kind == 2:
            # Adjacent or 3-word ordering swap
            pos = rng.randint(0, n - 3)
            draft_words = list(target_words)
            draft_words[pos], draft_words[pos + 1] = draft_words[pos + 1], draft_words[pos]
            bug_kind = "nohint_swap_replace"
        else:
            # 2-4 word corrupted span (bit-flip / register/width corruption)
            span = min(rng.choice([2, 3, 4]), n - 1)
            pos = rng.randint(0, n - 1 - span)
            draft_words = list(target_words)
            for j in range(pos, pos + span):
                w_int = int(draft_words[j], 16)
                mask = rng.choice([0x80000000, 0x40000000, 0x0000001F, 0x00010000])
                draft_words[j] = f"{(w_int ^ mask) & 0xFFFFFFFF:08x}"
            bug_kind = "nohint_span_corrupt"

        passed = rng.choice([0, 1, 2, 4, 8])
        obs = (
            f"Verifier result: draft passed {passed}/32 functional tests against x86_64 reference. "
            "Emit minimal surgical PATCH (or full rewrite PATCH 0 N if structural)."
        )
        row = _make_patch_row(
            rid=f"r85_mw_{r['id']}",
            parent_id=str(r["id"]),
            split="train_multiword_splice_nohint",
            bug_kind=bug_kind,
            source=str(r.get("source") or "scalar_train_r7"),
            x86_asm=str(r["x86_64_asm"]).strip(),
            draft_words=draft_words,
            target_words=target_words,
            observation=obs,
        )
        if row is not None:
            out.append(row)
    return out


def _synthesize_midblock_rewrites(pool: list[dict[str, Any]], *, limit: int = 600, seed: int = 7102) -> list[dict[str, Any]]:
    """4..10-word middle-span corruptions/replacements preserving prefix or suffix."""
    rng = random.Random(seed)
    cands = [r for r in pool if len(r["_words"]) >= 6]
    rng.shuffle(cands)
    out: list[dict[str, Any]] = []

    for idx, r in enumerate(cands):
        if len(out) >= limit:
            break
        target_words: list[str] = r["_words"]
        n = len(target_words)
        donor = cands[(idx + rng.randint(1, min(64, len(cands) - 1))) % len(cands)]
        donor_body = donor["_words"][:-1]  # strip ret
        if not donor_body:
            continue

        span = min(rng.randint(4, 10), n - 2)
        pos = rng.randint(0, n - 1 - span)
        # Replace [pos : pos+span] with a mismatched slice of length 2..min(8, len(donor_body))
        d_len = min(rng.randint(2, 8), len(donor_body))
        d_start = rng.randint(0, len(donor_body) - d_len)
        draft_words = target_words[:pos] + donor_body[d_start : d_start + d_len] + target_words[pos + span :]

        obs = (
            "Verifier result: draft failed 0/32 tests (multi-instruction logic mismatch vs x86_64 reference). "
            "Replace the faulty instruction span via PATCH."
        )
        row = _make_patch_row(
            rid=f"r85_mid_{r['id']}",
            parent_id=str(r["id"]),
            split="train_midblock_rewrite",
            bug_kind="midblock_4to10_rewrite",
            source=str(r.get("source") or "scalar_train_r7"),
            x86_asm=str(r["x86_64_asm"]).strip(),
            draft_words=draft_words,
            target_words=target_words,
            observation=obs,
        )
        if row is not None and row["patch_replacement_len"] >= 3:
            out.append(row)
    return out


def _synthesize_full_rewrites(pool: list[dict[str, Any]], *, limit: int = 800, seed: int = 7103) -> list[dict[str, Any]]:
    """Structurally wrong drafts paired with full-function `PATCH 0 N` rewrites.

    Directly mirrors `eval_onpolicy_exp52.jsonl` where an upstream draft has the wrong
    algorithm / register allocation / control flow and must be re-compiled inside `PATCH 0 N`.
    """
    rng = random.Random(seed)
    cands = [r for r in pool if 3 <= len(r["_words"]) <= 22]
    rng.shuffle(cands)
    by_len: dict[int, list[dict[str, Any]]] = {}
    for r in cands:
        by_len.setdefault(len(r["_words"]), []).append(r)

    out: list[dict[str, Any]] = []
    for r in cands:
        if len(out) >= limit:
            break
        target_words: list[str] = r["_words"]
        n = len(target_words)
        # Pick a plausible wrong-algorithm draft of nearby length (like a real failed exp52 draft)
        nearby: list[dict[str, Any]] = []
        for dl in (0, -1, 1, -2, 2, -3, 3):
            nearby.extend(by_len.get(n + dl, []))
        nearby = [x for x in nearby if x["id"] != r["id"] and x["_words"] != target_words]
        if not nearby:
            continue
        donor = rng.choice(nearby)
        draft_words = list(donor["_words"])

        # Occasionally keep the shared trailing `ret` or replace all words including `ret`
        obs = (
            "Verifier result: draft failed 0/32 tests (structural / algorithmic mismatch vs x86_64 reference). "
            "If local patching cannot fix it, emit a full-span PATCH replacing the broken draft with correct ARM64."
        )
        row = _make_patch_row(
            rid=f"r85_full_{r['id']}",
            parent_id=str(r["id"]),
            split="train_full_rewrite_patch",
            bug_kind="full_rewrite_wrong_algo",
            source=str(r.get("source") or "scalar_train_r7"),
            x86_asm=str(r["x86_64_asm"]).strip(),
            draft_words=draft_words,
            target_words=target_words,
            observation=obs,
        )
        if row is not None:
            out.append(row)
    return out


def _build_compile_rows(raw_rows: list[dict[str, Any]], *, limit: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cands = [
        r
        for r in raw_rows
        if r.get("x86_64_spaced") and r.get("x86_64_asm") and r.get("arm64_u32_words")
    ]
    rng.shuffle(cands)
    out: list[dict[str, Any]] = []
    for r in cands:
        if len(out) >= limit:
            break
        try:
            words = normalize_u32_words(r["arm64_u32_words"])
        except ValueError:
            continue
        if len(words) < 2 or len(words) > 28 or words[-1] != "d65f03c0":
            continue
        msgs = format_prompt(r, task="x86_to_arm64", target_format="u32_words")
        out.append(
            {
                "id": str(r.get("id") or f"anc_{len(out)}"),
                "messages": msgs,
                "target_u32_words": " ".join(words),
                "source": str(r.get("source") or "scalar"),
            }
        )
    return out


def collect_exp71_bundle(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    train_raw = _load_jsonl(ROOT / "data" / "cegis_repair" / "train_cegis.jsonl")
    val_raw = _load_jsonl(ROOT / "data" / "cegis_repair" / "val_cegis.jsonl")
    onp_test_raw = _load_jsonl(ROOT / "data" / "round7_bundle" / "cegis_eval_exp52_test.jsonl")
    onp_dsc_raw = _load_jsonl(ROOT / "data" / "round7_bundle" / "cegis_eval_exp52_dsc.jsonl")
    scalar_test_raw = _load_jsonl(ROOT / "data" / "round7_bundle" / "scalar_test.jsonl")
    scalar_dsc_raw = _load_jsonl(ROOT / "data" / "round7_bundle" / "scalar_test_dsc.jsonl")

    train_1word = [r for r in (_convert_cegis_row(x, "train_cegis_1word") for x in train_raw) if r is not None]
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

    forbidden = (
        {r["parent_id"] for r in (val_rows + onp_rows)}
        | {r["id"] for r in (val_rows + onp_rows)}
        | {str(x.get("id") or "") for x in (scalar_test_raw + scalar_dsc_raw)}
    )
    forbidden.discard("")

    pool = _valid_scalar_train_pool(ROOT / "data" / "round7_bundle" / "scalar_train_r7.jsonl", forbidden)
    nohint_mw = _synthesize_nohint_multiword(pool, limit=900)
    midblock = _synthesize_midblock_rewrites(pool, limit=600)
    full_rw = _synthesize_full_rewrites(pool, limit=800)

    train_all = train_1word + nohint_mw + midblock + full_rw
    anchors_z3 = _build_compile_rows(pool, limit=384, seed=7104)
    eval_anchor_100 = _build_compile_rows(scalar_test_raw, limit=100, seed=7105)

    # Leakage assertion
    train_parents = {r["parent_id"] for r in train_all if r.get("parent_id")}
    eval_ids = {r["id"] for r in (val_rows + onp_rows)} | {r["parent_id"] for r in (val_rows + onp_rows) if r.get("parent_id")}
    overlap = train_parents & eval_ids
    assert not overlap, f"Data leakage detected between train and eval: {list(overlap)[:5]}"

    _write_jsonl(out_dir / "train_patch_sft.jsonl", train_all)
    _write_jsonl(out_dir / "val_patch_sft.jsonl", val_rows)
    _write_jsonl(out_dir / "eval_onpolicy_exp52.jsonl", onp_rows)
    _write_jsonl(out_dir / "eval_upstream_crypto_ct.jsonl", crypto_rows)
    _write_jsonl(out_dir / "anchors_exp52_z3.jsonl", anchors_z3)
    _write_jsonl(out_dir / "eval_anchor_compile_100.jsonl", eval_anchor_100)

    len_hist = Counter(
        "0" if r["patch_replacement_len"] == 0
        else "1" if r["patch_replacement_len"] == 1
        else "2-3" if r["patch_replacement_len"] <= 3
        else "4-8" if r["patch_replacement_len"] <= 8
        else "9+"
        for r in train_all
    )

    manifest = {
        "schema": "anc-round8-5-exp71-bundle-v1",
        "splits": {
            "train_patch_sft": len(train_all),
            "train_cegis_1word": len(train_1word),
            "train_multiword_splice_nohint": len(nohint_mw),
            "train_midblock_rewrite": len(midblock),
            "train_full_rewrite_patch": len(full_rw),
            "val_patch_sft": len(val_rows),
            "eval_onpolicy_exp52": len(onp_rows),
            "eval_upstream_crypto_ct": len(crypto_rows),
            "anchors_exp52_z3": len(anchors_z3),
            "eval_anchor_compile_100": len(eval_anchor_100),
        },
        "train_patch_len_buckets": dict(sorted(len_hist.items())),
        "zero_leakage_verified": True,
        "all_roundtrip_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    m = collect_exp71_bundle()
    print(json.dumps(m, indent=2))
