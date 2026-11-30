"""Verify Round 6 Colab Best-of-16 candidates natively on Apple M1 (`MAP_JIT`) + Z3 `2^384` formal prover!

Runs gently in CPU-only mode (`os.nice(10)`, `workers=2`, zero local Metal GPU load):
  1. Verifies every candidate in `runs/round6_t4/bon16_*.jsonl` natively on Apple Silicon (`MAP_JIT`)
     against our constant-hardened test vectors (`data/colab_bundle/{test,test_dsc}.jsonl`).
  2. Reports exact Pass@1 / Pass@4 / Pass@8 / Pass@16 broken down by:
       - Exact original Round 1–5 held-out `test` subset (`255` x86 / `251` spec / `56` Mach-O) for strict apples-to-apples comparison!
       - Full Round 6 `test.jsonl` (`307` funcs, `108` real Mach-O, `297` specs)
       - Brand-new held-out `test_dsc.jsonl` (`392` real Apple `dyld_shared_cache` framework functions!)
  3. Runs Z3 `2^384` formal equivalence proofs on every non-identical passing winner, counting:
       - `proved_equiv_all_2_384` (true mathematical equivalence!)
       - `proved_smaller_than_clang` & `proved_ct_upgrades_over_clang` (branchless constant-time upgrades!)
       - `z3_counterexamples` (single-point edge cases caught beyond 128 fuzz vectors!)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoresearch.prepare_eval import decode_candidate_bytes
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.client import ARM64VerifierPool, is_constant_time_arm64


def load_rows_map(split_path: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in (json.loads(ln) for ln in split_path.read_text().splitlines() if ln.strip())}


def is_orig_r1_r5_id(fid: str) -> bool:
    if fid.startswith(("seed_", "proc_")):
        return True
    if fid.startswith("univ_"):
        try:
            return int(fid.split("_")[1]) <= 487
        except ValueError:
            return False
    return False


def eval_bon_file(
    pool: ARM64VerifierPool,
    cand_jsonl: Path,
    rows_by_id: dict[str, dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    entries = [json.loads(ln) for ln in cand_jsonl.read_text().splitlines() if ln.strip()]
    ks = (1, 4, 8, 16)

    def init_bucket() -> dict[str, Any]:
        return {"n": 0, "pass_at": {k: 0 for k in ks}, "z3_proved_exact": 0, "z3_ce_rejected": 0}

    buckets = {
        "all": init_bucket(),
        "macho": init_bucket(),
        "orig_r1_r5_all": init_bucket(),
        "orig_r1_r5_macho": init_bucket(),
    }
    proved_wins: list[dict[str, Any]] = []
    ct_upgrades: list[dict[str, Any]] = []

    for entry in entries:
        fid = entry["id"]
        row = rows_by_id.get(fid)
        if not row:
            continue
        cands = entry["candidates"]
        inputs = json.loads(row["test_inputs_json"])
        expected = [int(x) for x in json.loads(row["test_outputs_json"])]
        base_raw = bytes.fromhex(row["arm64_hex"])
        base_ct, _ = is_constant_time_arm64(base_raw)

        # Deduplicate raw bytes to minimize JIT verification calls
        unique_hex: list[str] = []
        hex_by_idx: list[str | None] = []
        seen_h: set[str] = set()
        for c in cands:
            raw = decode_candidate_bytes(c, "u32_words")
            if raw is None:
                hex_by_idx.append(None)
            else:
                h = raw.hex()
                hex_by_idx.append(h)
                if h not in seen_h:
                    seen_h.add(h)
                    unique_hex.append(h)

        pass_hex: set[str] = set()
        if unique_hex:
            batch = [
                {
                    "code_hex": h,
                    "inputs": inputs,
                    "expected": expected,
                    "bench_iters": 0,
                    "require_pure_leaf": True,
                }
                for h in unique_hex
            ]
            res_list = pool.verify_batch(batch)
            for h, res in zip(unique_hex, res_list):
                if res["ok"] and res["passed"] == res["total"] and res["total"] > 0:
                    pass_hex.add(h)

        # Find first passing index & best (smallest) passing candidate
        first_pass_idx = None
        best_pass_raw: bytes | None = None
        for i, h in enumerate(hex_by_idx):
            if h is not None and h in pass_hex:
                if first_pass_idx is None:
                    first_pass_idx = i
                raw = bytes.fromhex(h)
                if best_pass_raw is None or len(raw) < len(best_pass_raw):
                    best_pass_raw = raw

        # Optional Z3 formal proof on the winning candidate
        z3_status = None
        if best_pass_raw is not None:
            if best_pass_raw == base_raw:
                z3_status = "identical_bytes"
            else:
                pr = prove_arm64_equiv_z3(base_raw, best_pass_raw, timeout_ms=1500)
                z3_status = pr.get("status")
                if z3_status == "proved_equiv_all_2_384":
                    cand_ct, _ = is_constant_time_arm64(best_pass_raw)
                    if len(best_pass_raw) < len(base_raw):
                        proved_wins.append({
                            "id": fid,
                            "symbol": row.get("symbol", ""),
                            "source_binary": row.get("source_binary", ""),
                            "base_bytes": len(base_raw),
                            "cand_bytes": len(best_pass_raw),
                            "cand_hex": best_pass_raw.hex(),
                            "ct_static": cand_ct,
                        })
                    if cand_ct and not base_ct:
                        ct_upgrades.append({
                            "id": fid,
                            "symbol": row.get("symbol", ""),
                            "base_bytes": len(base_raw),
                            "cand_bytes": len(best_pass_raw),
                            "cand_hex": best_pass_raw.hex(),
                        })

        target_buckets = ["all"]
        is_macho = row.get("source_kind") == "apple_universal_macho"
        if is_macho:
            target_buckets.append("macho")
        if is_orig_r1_r5_id(fid):
            target_buckets.append("orig_r1_r5_all")
            if is_macho:
                target_buckets.append("orig_r1_r5_macho")

        for bname in target_buckets:
            b = buckets[bname]
            b["n"] += 1
            if first_pass_idx is not None:
                for k in ks:
                    if first_pass_idx < k:
                        b["pass_at"][k] += 1
                if z3_status in ("identical_bytes", "proved_equiv_all_2_384"):
                    b["z3_proved_exact"] += 1
                elif z3_status == "counterexample_found":
                    b["z3_ce_rejected"] += 1

    # Compute rates
    formatted = {}
    for bname, b in buckets.items():
        n = b["n"]
        if n == 0:
            continue
        formatted[bname] = {
            "n": n,
            "pass_at_1": round(100.0 * b["pass_at"][1] / n, 1),
            "pass_at_4": round(100.0 * b["pass_at"][4] / n, 1),
            "pass_at_8": round(100.0 * b["pass_at"][8] / n, 1),
            "pass_at_16": round(100.0 * b["pass_at"][16] / n, 1),
            "counts": b["pass_at"],
            "z3_proved_exact": b["z3_proved_exact"],
            "z3_ce_rejected": b["z3_ce_rejected"],
        }

    print(f"\n=== {label} ({cand_jsonl.name}) ===")
    for bname, stats in formatted.items():
        c = stats["counts"]
        print(
            f"  {bname:18s} (n={stats['n']:3d}): "
            f"pass@1={stats['pass_at_1']:5.1f}% ({c[1]:3d}) | "
            f"pass@4={stats['pass_at_4']:5.1f}% ({c[4]:3d}) | "
            f"pass@8={stats['pass_at_8']:5.1f}% ({c[8]:3d}) | "
            f"pass@16={stats['pass_at_16']:5.1f}% ({c[16]:3d}) | "
            f"z3_proved={stats['z3_proved_exact']} z3_ce={stats['z3_ce_rejected']}"
        )
    if proved_wins:
        print(f"  [Z3-PROVED SMALLER THAN CLANG]: {len(proved_wins)}")
        for w in proved_wins[:10]:
            print(f"    {w['id']} ({w['symbol'][:42]}): {w['cand_bytes']}B vs {w['base_bytes']}B (ct={w['ct_static']})")
    if ct_upgrades:
        print(f"  [Z3-PROVED CONSTANT-TIME UPGRADES OVER CLANG]: {len(ct_upgrades)}")
        for w in ct_upgrades[:10]:
            print(f"    {w['id']} ({w['symbol'][:42]}): {w['cand_bytes']}B vs {w['base_bytes']}B")

    return {
        "label": label,
        "buckets": formatted,
        "proved_smaller_than_clang": proved_wins,
        "proved_ct_upgrades_over_clang": ct_upgrades,
    }


def main() -> None:
    try:
        os.nice(10)
    except OSError:
        pass

    t0 = time.perf_counter()
    r6_dir = ROOT / "runs" / "round6_t4"
    test_map = load_rows_map(ROOT / "data" / "colab_bundle" / "test.jsonl")
    dsc_map = load_rows_map(ROOT / "data" / "colab_bundle" / "test_dsc.jsonl")

    specs = [
        ("R6 exp50 cold x86->arm64 (test.jsonl)", r6_dir / "bon16_r6_x86_test.jsonl", test_map),
        ("R6 exp50 cold x86->arm64 (test_dsc.jsonl - dyld_shared_cache)", r6_dir / "bon16_r6_x86_test_dsc.jsonl", dsc_map),
        ("R6 exp52 warm x86->arm64 (test.jsonl)", r6_dir / "bon16_r6_x86_warm_test.jsonl", test_map),
        ("R6 exp52 warm x86->arm64 (test_dsc.jsonl - dyld_shared_cache)", r6_dir / "bon16_r6_x86_warm_test_dsc.jsonl", dsc_map),
        ("R6 exp51 warm spec->arm64 seen (test.jsonl)", r6_dir / "bon16_r6_spec_seen.jsonl", test_map),
        ("R6 exp51 warm spec->arm64 UNSEEN paraphrase (test.jsonl)", r6_dir / "bon16_r6_spec_para.jsonl", test_map),
    ]

    pool = ARM64VerifierPool(num_workers=2)
    report: dict[str, Any] = {"results": {}}
    try:
        for label, path, rmap in specs:
            if not path.exists():
                print(f"[skip] Missing {path}")
                continue
            report["results"][path.stem] = eval_bon_file(pool, path, rmap, label)
    finally:
        pool.close()

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out = r6_dir / "m1_z3_verified_round6_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\n[done] Round 6 native M1 + Z3 formal verification finished in {report['elapsed_s']}s -> {out}")


if __name__ == "__main__":
    main()
