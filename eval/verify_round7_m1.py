"""Native Apple Silicon M1 + Z3 Verification Suite for Round 7 (`exp60` NEON, `exp61` Neural CEGIS, `exp62` 1.5B).

Verifies EVERY Round 7 experiment natively on Apple Silicon M1 (`MAP_JIT`) and formally proves equivalence via Z3:
  - `exp60_r7_sse_to_neon_05b`: M1 `NeonVerifierPool` (`v0..v3 -> v0`) + Z3 `2^512` (`prove_neon_equiv_z3`), split by Clang SSE4.2 vs Real Apple `dyld_shared_cache` NEON!
  - `exp61_r7_cegis_repair_05b`: Native M1 + Z3 `2^384` end-to-end rescue lift over Round 6 `exp52` on `test.jsonl` (307) & `test_dsc.jsonl` (392) (both standalone Neural CEGIS and Combined Stage-1 + Neural CEGIS!).
  - `exp62_r7_x86_15b_dsc`: Native M1 + Z3 `2^384` pass@1 and pass@16 on frozen `test.jsonl` (307, incl. R1-R5 255 & Mach-O subsets) AND `test_dsc.jsonl` (392) + Stage-1 CEGIS boost + superopt wins!
"""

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
from verifier.arm64_lifter import prove_arm64_equiv_z3  # noqa: E402
from verifier.client import ARM64VerifierPool, is_pure_register_leaf_arm64  # noqa: E402
from verifier.neon_client import NeonVerifierPool, is_pure_neon_leaf_arm64  # noqa: E402
from verifier.neon_lifter import prove_neon_equiv_z3  # noqa: E402

R7_DIR = ROOT / "runs" / "round7_colab"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _parse_u32(text: str) -> bytes | None:
    toks = str(text).strip().split()
    if not toks:
        return None
    try:
        return b"".join(struct.pack("<I", int(t, 16) & 0xFFFFFFFF) for t in toks)
    except Exception:
        return None


def verify_exp60_neon(bon_path: Path, ref_path: Path) -> dict[str, Any]:
    ref_map = {r["id"]: r for r in _load_jsonl(ref_path)}
    pool = NeonVerifierPool(num_workers=2)
    t0 = time.perf_counter()
    stats = {
        "all": {"n": 0, "p1": 0, "p16": 0, "z3": 0, "smaller": 0},
        "clang_sse42_neon": {"n": 0, "p1": 0, "p16": 0, "z3": 0, "smaller": 0},
        "apple_dyld_shared_cache_simd": {"n": 0, "p1": 0, "p16": 0, "z3": 0, "smaller": 0},
    }
    wins: list[dict[str, Any]] = []
    try:
        for row in _load_jsonl(bon_path):
            ref = ref_map.get(row["id"])
            if not ref:
                continue
            src = ref.get("source", "apple_dyld_shared_cache_simd")
            bk = "clang_sse42_neon" if src == "clang_sse42_neon" else "apple_dyld_shared_cache_simd"
            base_raw = bytes.fromhex(ref["arm64_hex"])
            vecs = ref["test_inputs"]
            expected = ref["test_outputs"]

            best_raw: bytes | None = None
            p1_ok = False
            for idx, c in enumerate(row.get("candidates", [])):
                raw = _parse_u32(c)
                if not raw:
                    continue
                ok_leaf, _ = is_pure_neon_leaf_arm64(raw)
                if not ok_leaf:
                    continue
                vr = pool.verify_one(raw.hex(), vecs, expected=expected, bench_iters=0)
                if vr.ok and not vr.crashed and vr.passed == vr.total:
                    if idx == 0:
                        p1_ok = True
                    if best_raw is None or len(raw) < len(best_raw):
                        best_raw = raw

            z3_ok = False
            if best_raw is not None:
                if best_raw == base_raw:
                    z3_ok = True
                else:
                    pr = prove_neon_equiv_z3(base_raw, best_raw, timeout_ms=2500)
                    z3_ok = bool(pr.get("proved_equiv"))
                    if z3_ok and len(best_raw) < len(base_raw):
                        wins.append({
                            "id": ref["id"],
                            "symbol": ref.get("symbol") or ref.get("name"),
                            "source_binary": ref.get("source_binary", src),
                            "base_bytes": len(base_raw),
                            "cand_bytes": len(best_raw),
                            "cand_hex": best_raw.hex(),
                        })

            for k in ("all", bk):
                stats[k]["n"] += 1
                if p1_ok:
                    stats[k]["p1"] += 1
                if best_raw is not None:
                    stats[k]["p16"] += 1
                if z3_ok:
                    stats[k]["z3"] += 1
                    if best_raw is not None and len(best_raw) < len(base_raw):
                        stats[k]["smaller"] += 1
    finally:
        pool.close()

    for k, d in stats.items():
        n = max(1, d["n"])
        d["p1_pct"] = round(100.0 * d["p1"] / n, 2)
        d["p16_pct"] = round(100.0 * d["p16"] / n, 2)
        d["z3_pct"] = round(100.0 * d["z3"] / n, 2)
    out = {"elapsed_s": round(time.perf_counter() - t0, 1), "buckets": stats, "smaller_z3_wins": wins[:12]}
    print(f"[M1+Z3 exp60 NEON] {json.dumps(stats)}", flush=True)
    return out


def verify_scalar_bon(
    bon_path: Path,
    ref_path: Path,
    pool: ARM64VerifierPool,
    label: str,
    run_stage1_cegis: bool = True,
) -> dict[str, Any]:
    ref_map = {r["id"]: r for r in _load_jsonl(ref_path)}
    t0 = time.perf_counter()
    buckets = {
        "all": {"n": 0, "p1": 0, "p16": 0, "z3": 0, "cegis": 0, "smaller_z3": 0},
        "orig255": {"n": 0, "p1": 0, "p16": 0, "z3": 0, "cegis": 0, "smaller_z3": 0},
        "macho": {"n": 0, "p1": 0, "p16": 0, "z3": 0, "cegis": 0, "smaller_z3": 0},
    }
    passed_ids: set[str] = set()

    for row in _load_jsonl(bon_path):
        rid = row["id"]
        ref = ref_map.get(rid)
        if not ref:
            continue
        base_raw = bytes.fromhex(ref["arm64_hex"])
        inputs = json.loads(ref["test_inputs_json"]) if isinstance(ref.get("test_inputs_json"), str) else ref["test_inputs"]
        expected = [int(x) for x in (json.loads(ref["test_outputs_json"]) if isinstance(ref.get("test_outputs_json"), str) else ref["test_outputs"])]

        drafts: list[bytes] = []
        best_raw: bytes | None = None
        p1_ok = False
        for idx, c in enumerate(row.get("candidates", [])):
            raw = _parse_u32(c)
            if not raw:
                continue
            ok_leaf, _ = is_pure_register_leaf_arm64(raw)
            if not ok_leaf:
                continue
            drafts.append(raw)
            vr = pool.verify_one(raw.hex(), inputs, expected, bench_iters=0)
            if vr.ok and not vr.crashed and vr.passed == vr.total:
                if idx == 0:
                    p1_ok = True
                if best_raw is None or len(raw) < len(best_raw):
                    best_raw = raw

        z3_ok = False
        cegis_ok = False
        if best_raw is not None:
            passed_ids.add(rid)
            z3_ok = (best_raw == base_raw) or bool(prove_arm64_equiv_z3(base_raw, best_raw, timeout_ms=1500).get("proved_equiv"))
        elif run_stage1_cegis and drafts:
            cres = cegis_deterministic_rescue(drafts, inputs, expected, pool, baseline_raw=base_raw, max_drafts=4)
            if cres.get("rescued"):
                cegis_ok = True
                passed_ids.add(rid)

        is_macho = ref.get("source_kind") == "apple_universal_macho"
        is_orig255 = not str(rid).startswith("ext_")
        keys = ["all"]
        if is_orig255:
            keys.append("orig255")
        if is_macho:
            keys.append("macho")
        for k in keys:
            buckets[k]["n"] += 1
            if p1_ok:
                buckets[k]["p1"] += 1
            if best_raw is not None:
                buckets[k]["p16"] += 1
            if z3_ok:
                buckets[k]["z3"] += 1
                if best_raw is not None and len(best_raw) < len(base_raw):
                    buckets[k]["smaller_z3"] += 1
            if best_raw is not None or cegis_ok:
                buckets[k]["cegis"] += 1

    for d in buckets.values():
        n = max(1, d["n"])
        d["p1_pct"] = round(100.0 * d["p1"] / n, 2)
        d["p16_pct"] = round(100.0 * d["p16"] / n, 2)
        d["z3_pct"] = round(100.0 * d["z3"] / n, 2)
        d["cegis_pct"] = round(100.0 * d["cegis"] / n, 2)
    print(f"[M1+Z3 {label}] all={buckets['all']} | macho={buckets['macho']}", flush=True)
    return {"label": label, "elapsed_s": round(time.perf_counter() - t0, 1), "buckets": buckets, "passed_ids": sorted(passed_ids)}


def verify_cegis_neural_rescue(
    bon_cegis_path: Path,
    exp52_bon_path: Path,
    ref_path: Path,
    pool: ARM64VerifierPool,
    label: str,
) -> dict[str, Any]:
    """Measure exact end-to-end rescue of Round 6 `exp52` failures by Neural CEGIS (`exp61`) + Stage-1 CEGIS."""
    ref_map = {r["id"]: r for r in _load_jsonl(ref_path)}
    exp52_rows = _load_jsonl(exp52_bon_path)
    cegis_map = {r["id"]: r for r in _load_jsonl(bon_cegis_path)}

    total = base_pass = stage1_rescued = neural_rescued = neural_z3 = combined_pass = 0
    for row in exp52_rows:
        rid = row["id"]
        ref = ref_map.get(rid)
        if not ref:
            continue
        total += 1
        base_raw = bytes.fromhex(ref["arm64_hex"])
        inputs = json.loads(ref["test_inputs_json"]) if isinstance(ref.get("test_inputs_json"), str) else ref["test_inputs"]
        expected = [int(x) for x in (json.loads(ref["test_outputs_json"]) if isinstance(ref.get("test_outputs_json"), str) else ref["test_outputs"])]

        drafts = [b for b in (_parse_u32(c) for c in row.get("candidates", [])) if b is not None]
        ok_base = False
        for d in drafts:
            vr = pool.verify_one(d.hex(), inputs, expected, bench_iters=0)
            if vr.ok and not vr.crashed and vr.passed == vr.total:
                ok_base = True
                break
        if ok_base:
            base_pass += 1
            combined_pass += 1
            continue

        # Check Neural CEGIS (`exp61`) candidates!
        ok_neural = False
        best_n: bytes | None = None
        crow = cegis_map.get(rid)
        if crow:
            for c in crow.get("candidates", []):
                raw = _parse_u32(c)
                if not raw:
                    continue
                ok_leaf, _ = is_pure_register_leaf_arm64(raw)
                if not ok_leaf:
                    continue
                vr = pool.verify_one(raw.hex(), inputs, expected, bench_iters=0)
                if vr.ok and not vr.crashed and vr.passed == vr.total:
                    ok_neural = True
                    best_n = raw
                    break
        if ok_neural and best_n is not None:
            neural_rescued += 1
            if best_n == base_raw or bool(prove_arm64_equiv_z3(base_raw, best_n, timeout_ms=1500).get("proved_equiv")):
                neural_z3 += 1

        # Also check Stage-1 deterministic CEGIS if Neural missed (or union)
        ok_s1 = False
        if not ok_neural:
            cres = cegis_deterministic_rescue(drafts, inputs, expected, pool, baseline_raw=base_raw, max_drafts=4)
            ok_s1 = bool(cres.get("rescued"))
            if ok_s1:
                stage1_rescued += 1

        if ok_neural or ok_s1:
            combined_pass += 1

    res = {
        "label": label,
        "total": total,
        "exp52_base_pass16": base_pass,
        "exp52_base_pct": round(100.0 * base_pass / max(1, total), 2),
        "neural_cegis_rescued": neural_rescued,
        "neural_cegis_z3_proved": neural_z3,
        "after_neural_only_pass16": base_pass + neural_rescued,
        "after_neural_only_pct": round(100.0 * (base_pass + neural_rescued) / max(1, total), 2),
        "stage1_extra_rescued": stage1_rescued,
        "combined_pass16": combined_pass,
        "combined_pct": round(100.0 * combined_pass / max(1, total), 2),
        "total_lift_pp": round(100.0 * (combined_pass - base_pass) / max(1, total), 2),
    }
    print(f"[M1+Z3 CEGIS {label}] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    report: dict[str, Any] = {}
    neon_bon = R7_DIR / "exp60_r7_sse_to_neon_05b" / "bon16_neon_test.jsonl"
    if neon_bon.exists():
        report["exp60_neon"] = verify_exp60_neon(neon_bon, ROOT / "data/neon_simd/r7_neon_test_full.jsonl")

    pool = ARM64VerifierPool(num_workers=2)
    try:
        c_test = R7_DIR / "exp61_r7_cegis_repair_05b" / "bon16_cegis_eval_exp52_test.jsonl"
        if c_test.exists():
            report["exp61_cegis_test"] = verify_cegis_neural_rescue(
                c_test,
                ROOT / "runs/round6_t4/bon16_r6_x86_warm_test.jsonl",
                ROOT / "data/colab_bundle/test.jsonl",
                pool,
                "exp52+exp61 test.jsonl (307)",
            )
        c_dsc = R7_DIR / "exp61_r7_cegis_repair_05b" / "bon16_cegis_eval_exp52_dsc.jsonl"
        if c_dsc.exists():
            report["exp61_cegis_dsc"] = verify_cegis_neural_rescue(
                c_dsc,
                ROOT / "runs/round6_t4/bon16_r6_x86_warm_test_dsc.jsonl",
                ROOT / "data/colab_bundle/test_dsc.jsonl",
                pool,
                "exp52+exp61 test_dsc.jsonl (392)",
            )
        s_test = R7_DIR / "exp62_r7_x86_15b_dsc" / "bon16_scalar_test.jsonl"
        if s_test.exists():
            report["exp62_15b_test"] = verify_scalar_bon(
                s_test, ROOT / "data/colab_bundle/test.jsonl", pool, "exp62 1.5B test.jsonl (307)"
            )
        s_dsc = R7_DIR / "exp62_r7_x86_15b_dsc" / "bon16_scalar_test_dsc.jsonl"
        if s_dsc.exists():
            report["exp62_15b_dsc"] = verify_scalar_bon(
                s_dsc, ROOT / "data/colab_bundle/test_dsc.jsonl", pool, "exp62 1.5B test_dsc.jsonl (392)"
            )
    finally:
        pool.close()

    out_p = R7_DIR / "m1_z3_verified_round7_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[done] Saved Round 7 M1+Z3 report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
