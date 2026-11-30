"""Evaluate Stage-1 Zero-GPU CEGIS Rescue on Real Round 6 (`exp52` & `exp51`) Held-Out Failures."""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlx_compiler.cegis import cegis_deterministic_rescue  # noqa: E402
from verifier.client import ARM64VerifierPool  # noqa: E402


def _parse_u32_text(text: str) -> bytes | None:
    toks = str(text).strip().split()
    if not toks:
        return None
    try:
        return b"".join(struct.pack("<I", int(t, 16) & 0xFFFFFFFF) for t in toks)
    except Exception:
        return None


def eval_file(bon_path: Path, ref_path: Path, pool: ARM64VerifierPool, label: str) -> dict[str, Any]:
    ref_map: dict[str, dict[str, Any]] = {}
    for ln in ref_path.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            ref_map[r["id"]] = r

    t0 = time.perf_counter()
    total = already_passed = rescued = rescued_z3 = 0
    by_kind: dict[str, int] = {}
    examples: list[dict[str, Any]] = []

    for ln in bon_path.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        rid = row["id"]
        ref = ref_map.get(rid)
        if not ref:
            continue
        total += 1
        base_raw = bytes.fromhex(ref["arm64_hex"])
        inputs = json.loads(ref["test_inputs_json"]) if isinstance(ref.get("test_inputs_json"), str) else ref["test_inputs"]
        expected = [int(x) for x in (json.loads(ref["test_outputs_json"]) if isinstance(ref.get("test_outputs_json"), str) else ref["test_outputs"])]

        drafts = [b for b in (_parse_u32_text(c) for c in row.get("candidates", [])) if b is not None]
        # Check if any candidate already passed
        passed_any = False
        for d in drafts:
            vr = pool.verify_one(d.hex(), inputs, expected, bench_iters=0)
            if vr.ok and not vr.crashed and vr.passed == vr.total:
                passed_any = True
                break
        if passed_any:
            already_passed += 1
            continue

        # Run Stage-1 deterministic CEGIS rescue on top near-miss drafts!
        res = cegis_deterministic_rescue(drafts, inputs, expected, pool, baseline_raw=base_raw, max_drafts=4)
        if res.get("rescued"):
            rescued += 1
            if res.get("z3_proved_equiv"):
                rescued_z3 += 1
            k = str(res["repair_kind"])
            by_kind[k] = by_kind.get(k, 0) + 1
            if len(examples) < 8:
                examples.append({
                    "id": rid,
                    "symbol": ref.get("symbol", rid),
                    "repair_kind": k,
                    "draft_passed": res["draft_passed"],
                    "total": res["total"],
                    "z3_proved_equiv": res["z3_proved_equiv"],
                })

    after = already_passed + rescued
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "label": label,
        "total": total,
        "before_pass16": already_passed,
        "before_pct": round(100.0 * already_passed / max(1, total), 2),
        "cegis_rescued": rescued,
        "cegis_rescued_z3_proved": rescued_z3,
        "after_pass16": after,
        "after_pct": round(100.0 * after / max(1, total), 2),
        "lift_pp": round(100.0 * rescued / max(1, total), 2),
        "by_repair_kind": by_kind,
        "elapsed_s": elapsed,
        "examples": examples,
    }
    print(
        f"[cegis-eval] {label:28s}: {already_passed}/{total} ({summary['before_pct']:.1f}%) "
        f"-> {after}/{total} ({summary['after_pct']:.1f}%) [+{rescued} rescued (+{summary['lift_pp']:.1f}pp), "
        f"{rescued_z3}/{rescued} Z3-proved, {elapsed}s] | kinds={by_kind}",
        flush=True,
    )
    return summary


def main() -> None:
    pool = ARM64VerifierPool(num_workers=2)
    results = []
    try:
        results.append(eval_file(
            ROOT / "runs/round6_t4/bon16_r6_x86_warm_test.jsonl",
            ROOT / "data/colab_bundle/test.jsonl",
            pool,
            "exp52 x86 test.jsonl (307)",
        ))
        results.append(eval_file(
            ROOT / "runs/round6_t4/bon16_r6_x86_warm_test_dsc.jsonl",
            ROOT / "data/colab_bundle/test_dsc.jsonl",
            pool,
            "exp52 x86 test_dsc (392)",
        ))
        results.append(eval_file(
            ROOT / "runs/round6_t4/bon16_r6_spec_para.jsonl",
            ROOT / "data/colab_bundle/test.jsonl",
            pool,
            "exp51 spec unseen-para (297)",
        ))
    finally:
        pool.close()
    out_p = ROOT / "runs/round6_t4/cegis_stage1_rescue_report.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"[done] Saved -> {out_p}")


if __name__ == "__main__":
    main()
