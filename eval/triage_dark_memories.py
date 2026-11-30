#!/usr/bin/env python3
"""Dark-Memory vs. Strictly-Absent Triage for Z3-Guided GRPO (`eval/triage_dark_memories.py`).

Inspired by Stanford Hazy Research's *Plato's Key* and Divergent Labs' *Plato's Imprint*:
  - GRPO group-relative advantage `A_i = (r_i - mean(r)) / std(r)` collapses to `0` whenever
    all `G` rollouts on a prompt fail uniformly (`std(r) == 0`), burning GPU steps on zero-gradient
    examples.
  - Separating Best-of-N eval outputs into:
      1. `SOLVED_PASS1`          -> Export to **Anchor Bank `B_bg`** (for null-space regression guard)
      2. `DARK_MEMORY_VERIFIED`  -> `pass@1=False`, `pass@N=True` (guaranteed non-zero GRPO variance!)
      3. `DARK_MEMORY_NEAR_MISS` -> `pass@N=False`, valid syntax & partial progress (`best_reward >= 0.15`)
      4. `STRICTLY_ABSENT`       -> `0%` progress / syntax collapse -> route ONLY to surgical SFT!

Supports BOTH:
  - Round 8 (`exp70`) surgical `PATCH` eval JSONLs (`p1_z3`, `pn_z3`, `best_reward`, `valid_syntax_cands`), AND
  - Round 6/7 full-kernel `bon16_*.jsonl` outputs (via Z3 equivalence check against a reference dataset JSONL).

Usage:
  python3 eval/triage_dark_memories.py --eval-jsonl runs/round8_exp70/eval_sft_onpolicy_exp52.jsonl --out-dir data/round8_5_triage
  python3 eval/triage_dark_memories.py --bon-jsonl runs/round6_t4/bon16_r6_x86_warm_test.jsonl --ref-jsonl data/colab_bundle/test.jsonl --out-dir data/triage_r6_test
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import prove_arm64_equiv_z3


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))


def _words_to_raw(words_str: str) -> bytes | None:
    toks = [t.strip().lower() for t in words_str.strip().split() if t.strip()]
    if not toks or len(toks) > 64:
        return None
    out = bytearray()
    for t in toks:
        if len(t) != 8:
            return None
        try:
            out.extend(struct.pack("<I", int(t, 16)))
        except ValueError:
            return None
    return bytes(out)


def classify_round8_record(rec: dict[str, Any]) -> str:
    """Classify a Round 8 `exp70` eval JSONL row into one of 4 dark-memory buckets."""
    p1 = bool(rec.get("p1_z3", False))
    pn = bool(rec.get("pn_z3", False))
    valid_syn = int(rec.get("valid_syntax_cands", 0))
    best_r = float(rec.get("best_reward", 0.0))

    if p1:
        return "SOLVED_PASS1"
    if pn:
        return "DARK_MEMORY_VERIFIED"
    if valid_syn > 0 and best_r >= 0.15:
        return "DARK_MEMORY_NEAR_MISS"
    return "STRICTLY_ABSENT"


def triage_round8_eval(
    eval_rows: list[dict[str, Any]],
    *,
    source_rows_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "SOLVED_PASS1": [],
        "DARK_MEMORY_VERIFIED": [],
        "DARK_MEMORY_NEAR_MISS": [],
        "STRICTLY_ABSENT": [],
    }
    for rec in eval_rows:
        cat = classify_round8_record(rec)
        merged = dict(rec)
        if source_rows_by_id and rec.get("id") in source_rows_by_id:
            src = source_rows_by_id[rec["id"]]
            for k in ("prompt", "completion", "reference_spec", "abi", "in_rw", "secret_x2"):
                if k in src and k not in merged:
                    merged[k] = src[k]
        merged["triage_bucket"] = cat
        buckets[cat].append(merged)

    return _summarize_buckets(buckets)


def triage_bon_eval(
    bon_rows: list[dict[str, Any]],
    ref_rows_by_id: dict[str, dict[str, Any]],
    *,
    z3_timeout_ms: int = 800,
    max_rows: int = 0,
) -> dict[str, Any]:
    """Triage a Round 6/7 `bon16_*.jsonl` output directly via Z3 equivalence against reference targets."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "SOLVED_PASS1": [],
        "DARK_MEMORY_VERIFIED": [],
        "DARK_MEMORY_NEAR_MISS": [],
        "STRICTLY_ABSENT": [],
    }
    rows_to_run = bon_rows[:max_rows] if max_rows > 0 else bon_rows
    for rec in rows_to_run:
        rid = str(rec.get("id", ""))
        ref = ref_rows_by_id.get(rid)
        if not ref:
            continue
        ref_words = str(ref.get("arm64_u32_words") or ref.get("target_u32_words") or "").strip()
        ref_raw = _words_to_raw(ref_words)
        if ref_raw is None:
            continue
        ref_len = len(ref_raw) // 4
        cands = list(rec.get("candidates", []))

        p1_ok = False
        pn_ok = False
        valid_ret_cands = 0
        min_len_delta = 999
        seen: set[bytes] = set()

        for ci, c_str in enumerate(cands):
            c_raw = _words_to_raw(c_str)
            if c_raw is None or len(c_raw) < 4 or c_raw[-4:] != b"\xc0\x03\x5f\xd6":
                continue
            valid_ret_cands += 1
            min_len_delta = min(min_len_delta, abs((len(c_raw) // 4) - ref_len))
            if c_raw == ref_raw:
                ok = True
            elif c_raw in seen:
                ok = False
            else:
                seen.add(c_raw)
                zr = prove_arm64_equiv_z3(ref_raw, c_raw, timeout_ms=z3_timeout_ms)
                ok = bool(zr.get("proved_equiv"))
            if ok:
                if ci == 0:
                    p1_ok = True
                pn_ok = True
                break

        if p1_ok:
            cat = "SOLVED_PASS1"
        elif pn_ok:
            cat = "DARK_MEMORY_VERIFIED"
        elif valid_ret_cands >= max(2, len(cands) // 4) and min_len_delta <= 2:
            cat = "DARK_MEMORY_NEAR_MISS"
        else:
            cat = "STRICTLY_ABSENT"

        buckets[cat].append(
            {
                "id": rid,
                "symbol": rec.get("symbol", ""),
                "source_kind": rec.get("source_kind", ""),
                "triage_bucket": cat,
                "p1_z3": p1_ok,
                "pn_z3": pn_ok,
                "valid_ret_cands": valid_ret_cands,
                "total_cands": len(cands),
                "min_len_delta": min_len_delta if min_len_delta < 999 else None,
                "ref_u32_words": ref_words,
                "top_candidate_u32_words": cands[0] if cands else "",
            }
        )

    return _summarize_buckets(buckets)


def _summarize_buckets(buckets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    n_tot = sum(len(v) for v in buckets.values())
    n_solved = len(buckets["SOLVED_PASS1"])
    n_dm_v = len(buckets["DARK_MEMORY_VERIFIED"])
    n_dm_nm = len(buckets["DARK_MEMORY_NEAR_MISS"])
    n_abs = len(buckets["STRICTLY_ABSENT"])
    n_failures = n_dm_v + n_dm_nm + n_abs
    # GRPO only gets strong signal on dark memories; filtering out SOLVED_PASS1 + STRICTLY_ABSENT saves compute
    wasted_if_unfiltered = n_solved + n_abs
    compute_saved_pct = round(100.0 * wasted_if_unfiltered / max(1, n_tot), 1)
    return {
        "schema": "finiteloop-dark-memory-triage-v1",
        "counts": {
            "total": n_tot,
            "SOLVED_PASS1": n_solved,
            "DARK_MEMORY_VERIFIED": n_dm_v,
            "DARK_MEMORY_NEAR_MISS": n_dm_nm,
            "STRICTLY_ABSENT": n_abs,
        },
        "rates_pct": {
            "pass1_anchor_bank": round(100.0 * n_solved / max(1, n_tot), 2),
            "dark_memory_verified_of_total": round(100.0 * n_dm_v / max(1, n_tot), 2),
            "dark_memory_verified_of_failures": round(100.0 * n_dm_v / max(1, n_failures), 2),
            "strictly_absent_of_total": round(100.0 * n_abs / max(1, n_tot), 2),
            "grpo_zero_variance_rollouts_avoided_pct": compute_saved_pct,
        },
        "buckets": buckets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Dark-Memory vs Strictly-Absent GRPO Triage")
    ap.add_argument("--eval-jsonl", type=Path, help="Round 8 exp70 eval JSONL")
    ap.add_argument("--source-jsonl", type=Path, help="Optional Round 8 source prompt JSONL to attach prompts")
    ap.add_argument("--bon-jsonl", type=Path, help="Round 6/7 bon16 JSONL")
    ap.add_argument("--ref-jsonl", type=Path, help="Reference corpus JSONL for --bon-jsonl mode")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    if args.eval_jsonl:
        src_map = (
            {str(r["id"]): r for r in _load_jsonl(args.source_jsonl)}
            if args.source_jsonl and args.source_jsonl.exists()
            else None
        )
        res = triage_round8_eval(_load_jsonl(args.eval_jsonl), source_rows_by_id=src_map)
    elif args.bon_jsonl and args.ref_jsonl:
        ref_map = {str(r["id"]): r for r in _load_jsonl(args.ref_jsonl)}
        res = triage_bon_eval(_load_jsonl(args.bon_jsonl), ref_map, max_rows=args.max_rows)
    else:
        ap.error("Provide either --eval-jsonl or (--bon-jsonl and --ref-jsonl)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    buckets = res.pop("buckets")
    _write_jsonl(args.out_dir / "anchor_bank_b_bg.jsonl", buckets["SOLVED_PASS1"])
    _write_jsonl(
        args.out_dir / "grpo_dark_memory_pool.jsonl",
        buckets["DARK_MEMORY_VERIFIED"] + buckets["DARK_MEMORY_NEAR_MISS"],
    )
    _write_jsonl(args.out_dir / "grpo_dark_memory_verified_only.jsonl", buckets["DARK_MEMORY_VERIFIED"])
    _write_jsonl(args.out_dir / "sft_strictly_absent_pool.jsonl", buckets["STRICTLY_ABSENT"])
    (args.out_dir / "triage_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
