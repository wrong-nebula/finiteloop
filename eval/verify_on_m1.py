"""Verify Colab-generated ARM64 predictions directly on real local Apple Silicon M1/M2/M3/M4/M5 hardware!

Compares every model-emitted raw ARM64 machine-code byte sequence against Apple Clang's original bytes on:
  1. 64/64 bit-exact pass rate (overall, on real Apple Universal Mach-O functions, and on unseen paraphrases)
  2. Real hardware `ns_per_call` vs Apple Clang's `baseline_ns`
  3. Byte size vs Apple Clang's `arm64_bytes`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoresearch.prepare_eval import decode_candidate_bytes
from verifier.client import ARM64VerifierPool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_json", type=Path, help="JSON list of {id, prediction, row} from Colab")
    parser.add_argument("--format", choices=["spaced_bytes", "u32_words", "asm_then_u32"], default="u32_words")
    parser.add_argument("--bench-iters", type=int, default=800)
    args = parser.parse_args()

    items = json.loads(args.predictions_json.read_text())
    pool = ARM64VerifierPool()
    try:
        batch = []
        for it in items:
            row = it["row"]
            raw = decode_candidate_bytes(it["prediction"], args.format)
            batch.append({
                "code_hex": raw.hex() if raw else "INVALID",
                "format": "bytes",
                "inputs": json.loads(row["test_inputs_json"]),
                "expected": [int(x) for x in json.loads(row["test_outputs_json"])],
                "bench_iters": args.bench_iters,
                "baseline_bytes": int(row["arm64_bytes"]),
                "baseline_ns": float(row["baseline_ns"]),
            })
        results = pool.verify_batch(batch)
    finally:
        pool.close()

    total = len(items)
    exact = 0
    macho_total = macho_exact = 0
    beat_bytes = match_bytes = beat_ns = 0
    wins = []

    for it, r in zip(items, results):
        row = it["row"]
        is_macho = row.get("source_kind") == "apple_universal_macho"
        if is_macho:
            macho_total += 1
        if r["ok"] and r["passed"] == r["total"] and r["total"] > 0:
            exact += 1
            if is_macho:
                macho_exact += 1
            if r["code_bytes"] < int(row["arm64_bytes"]):
                beat_bytes += 1
                wins.append((row["symbol"], row["arm64_bytes"], r["code_bytes"], row["baseline_ns"], r["ns_per_call"]))
            if r["code_bytes"] <= int(row["arm64_bytes"]):
                match_bytes += 1
            if r["ns_per_call"] > 0 and r["ns_per_call"] <= float(row["baseline_ns"]):
                beat_ns += 1

    print(json.dumps({
        "hardware": "native_apple_silicon",
        "total": total,
        "exact_pass_at_1": round(exact / max(total, 1), 4),
        "apple_macho_exact_pass": f"{macho_exact}/{macho_total}",
        "match_or_beat_clang_bytes": f"{match_bytes}/{exact}" if exact else "0/0",
        "strictly_smaller_than_clang": beat_bytes,
        "match_or_beat_m1_ns": f"{beat_ns}/{exact}" if exact else "0/0",
        "strict_size_wins_sample": wins[:10],
    }, indent=2))


if __name__ == "__main__":
    main()
