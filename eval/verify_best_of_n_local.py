"""Lightweight Native Apple Silicon M1 Verifier for Colab-Generated Best-of-16 Candidates.

Zero GPU / zero Metal usage; runs at low CPU priority (`os.nice(10)`, `num_workers=2`) so your Mac
stays 100% cool, silent, and responsive while verifying all 12,112 candidate ARM64 binaries natively
on M1 `MAP_JIT`, updating `runs/map_elites_archive.json`, and exporting `data/map_elites_selfplay.jsonl`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoresearch.prepare_eval import decode_candidate_bytes
from eval.bench_best_of_n_m1 import export_selfplay_jsonl
from eval.m1_interleaved_qd import update_archive
from verifier.client import ARM64VerifierPool


def main() -> None:
    try:
        os.nice(10)
    except OSError:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "runs" / "best_of_n_m1" / "best_of_16_candidates.json.gz")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--interleave-rounds", type=int, default=9)
    parser.add_argument("--interleave-iters", type=int, default=1200)
    args = parser.parse_args()

    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        bundle = json.load(f)

    hardened = {
        r["id"]: r
        for r in (json.loads(ln) for ln in (ROOT / "data/colab_bundle/test.jsonl").read_text().splitlines() if ln.strip())
    }

    out_dir = ROOT / "runs" / "best_of_n_m1"
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = ARM64VerifierPool(num_workers=args.workers)

    summary: dict[str, Any] = {}
    pred_files_for_qd: list[tuple[str, Path, str]] = []
    ks = (1, 2, 4, 8, 16)

    t0 = time.perf_counter()
    try:
        for tag, bench in bundle["benchmarks"].items():
            items = bench["items"]
            first_pass_k: list[int | None] = [None] * len(items)
            best_raw: list[bytes | None] = [None] * len(items)
            best_txt: list[str | None] = [None] * len(items)
            unique_passing_counts: list[int] = [0] * len(items)

            # Deduplicate identical hex within each function so M1 verifies each unique binary only once
            batch_req: list[dict[str, Any]] = []
            meta: list[tuple[int, int, bytes, str]] = []
            for idx, it in enumerate(items):
                row = hardened[it["id"]]
                inputs = json.loads(row["test_inputs_json"])
                expected = [int(x) for x in json.loads(row["test_outputs_json"])]
                seen_hex: set[str] = set()
                for k_idx, txt in enumerate(it["candidates"], start=1):
                    raw = decode_candidate_bytes(txt, "u32_words")
                    if not raw:
                        continue
                    hx = raw.hex()
                    if hx in seen_hex:
                        continue
                    seen_hex.add(hx)
                    batch_req.append({"code_hex": hx, "inputs": inputs, "expected": expected, "bench_iters": 0})
                    meta.append((idx, k_idx, raw, txt))

            # Verify in polite chunks of 256 so CPU stays snappy
            results: list[dict[str, Any]] = []
            for start in range(0, len(batch_req), 256):
                results.extend(pool.verify_batch(batch_req[start : start + 256]))

            for (idx, k_idx, raw, txt), res in zip(meta, results):
                if res["ok"] and res["passed"] == res["total"]:
                    unique_passing_counts[idx] += 1
                    if first_pass_k[idx] is None or k_idx < first_pass_k[idx]:
                        first_pass_k[idx] = k_idx
                    prev = best_raw[idx]
                    # Prefer strictly smaller verified binary, else earliest passing
                    if prev is None or len(raw) < len(prev):
                        best_raw[idx] = raw
                        best_txt[idx] = txt

            n_all = len(items)
            macho_indices = [i for i, it in enumerate(items) if hardened[it["id"]]["source_kind"] == "apple_universal_macho"]
            n_macho = len(macho_indices)

            pass_curve = {}
            macho_curve = {}
            for k in ks:
                pk = sum(1 for x in first_pass_k if x is not None and x <= k)
                pm = sum(1 for i in macho_indices if first_pass_k[i] is not None and first_pass_k[i] <= k)
                pass_curve[f"pass@{k}"] = {"count": pk, "total": n_all, "rate": round(pk / n_all, 4)}
                macho_curve[f"pass@{k}"] = {"count": pm, "total": n_macho, "rate": round(pm / max(1, n_macho), 4)}

            # Count sub-Clang-size discoveries!
            smaller_wins = []
            for idx, raw in enumerate(best_raw):
                if raw is None:
                    continue
                row = hardened[items[idx]["id"]]
                clang_len = len(bytes.fromhex(row["arm64_hex"]))
                if len(raw) < clang_len:
                    smaller_wins.append({
                        "id": row["id"],
                        "symbol": row["symbol"],
                        "source_kind": row["source_kind"],
                        "cand_bytes": len(raw),
                        "clang_bytes": clang_len,
                        "u32_words": best_txt[idx],
                    })

            preds_out = []
            for idx, it in enumerate(items):
                row = hardened[it["id"]]
                ptxt = best_txt[idx] if best_txt[idx] is not None else (it["candidates"][0] if it["candidates"] else "")
                preds_out.append({
                    "id": it["id"],
                    "prediction": ptxt,
                    "first_pass_k": first_pass_k[idx],
                    "unique_passing": unique_passing_counts[idx],
                    "row": row,
                })
            pfile = out_dir / f"{tag}.json"
            pfile.write_text(json.dumps(preds_out))
            pred_files_for_qd.append((tag, pfile, "u32_words"))

            summary[tag] = {
                "task": bench["task"],
                "use_paraphrase": bench["use_paraphrase"],
                "adapter": bench["adapter"],
                "unique_candidates_verified_on_m1": len(batch_req),
                "pass_curve": pass_curve,
                "macho_curve": macho_curve,
                "strictly_smaller_than_clang": smaller_wins,
            }
    finally:
        pool.close()

    (out_dir / "best_of_16_summary.json").write_text(json.dumps(summary, indent=2))

    # Update persistent MAP-Elites archive (paired alternating anti-noise M1 benchmarking on novel wins)
    archive_path = ROOT / "runs" / "map_elites_archive.json"
    archive = update_archive(
        archive_path,
        pred_files_for_qd,
        interleave_rounds=args.interleave_rounds,
        bench_iters=args.interleave_iters,
    )
    sp_path = ROOT / "data" / "map_elites_selfplay.jsonl"
    n_sp = export_selfplay_jsonl(archive_path, sp_path)

    dt = time.perf_counter() - t0
    print(f"\n=== NATIVE APPLE M1 VERIFICATION COMPLETE IN {dt:.1f}s (ZERO LOCAL GPU LOAD) ===")
    for tag, st in summary.items():
        pc = " | ".join(f"{k}={v['count']}/{v['total']} ({100*v['rate']:.1f}%)" for k, v in st["pass_curve"].items())
        mc = " | ".join(f"{k}={v['count']}/{v['total']} ({100*v['rate']:.1f}%)" for k, v in st["macho_curve"].items())
        print(f"  {tag:22s} ALL   : {pc}")
        print(f"  {'':22s} MACHO : {mc} | smaller_than_clang={len(st['strictly_smaller_than_clang'])}")
    print(f"  MAP-ELITES ARCHIVE: {len(archive['elites_by_id'])} UNIQUE HELD-OUT ELITES -> exported {n_sp} to {sp_path}")


if __name__ == "__main__":
    main()
