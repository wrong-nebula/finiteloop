"""Interleaved Anti-Noise Apple Silicon Benchmarker + MAP-Elites Stepping-Stone Archive.

Implements the two-stage Quality-Diversity methodology adapted for Apple Silicon ARM64 neural compilers:
  Stage 1 (Strict Admission):
    - Every candidate ARM64 machine-code sequence is verified natively on Apple Silicon (`MAP_JIT`)
      against the latest multi-register constant-hardened test vectors (`data/colab_bundle/all.jsonl`).
    - Zero-tolerance admission: must pass 100% of test vectors with zero crashes / timeouts.
  Stage 2 (Interleaved Anti-Noise Benchmarking):
    - Runs paired alternating timing rounds (`[baseline, candidate]`, `[candidate, baseline]`, ...)
      under an exclusive hardware lock (`fcntl.flock`) so thermal/frequency drift cancels out.
    - Certifies a real M1 speedup ONLY when:
        `median_gain_pct > max(1.0%, 2.0 * spread_pct)`
      where `spread_pct` is the interquartile spread (IQR / median) of paired ratios.
  Stage 3 (MAP-Elites Niche Archive):
    - Stores the best verified ARM64 elite per `(function_id)` and per `(source_kind, byte_bucket)`
      niche in `runs/map_elites_archive.json`, ready to export stepping-stone self-play data.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from autoresearch.prepare_eval import decode_candidate_bytes
except ImportError:
    def decode_candidate_bytes(text: str, target_format: str = "u32_words") -> bytes | None:
        cleaned = re.sub(r"[^0-9a-fA-F\s,]", " ", text or "")
        toks = [t for t in re.split(r"[\s,]+", cleaned) if t]
        if not toks:
            return None
        if target_format == "u32_words":
            out = bytearray()
            for t in toks:
                if len(t) != 8:
                    return None
                out.extend(int(t, 16).to_bytes(4, "little"))
            return bytes(out)
        hex_str = "".join(toks)
        if len(hex_str) % 2 != 0:
            return None
        return bytes.fromhex(hex_str)
from verifier.client import ARM64VerifierPool


def size_bucket(n_bytes: int) -> str:
    if n_bytes <= 8:
        return "04-08B"
    if n_bytes <= 16:
        return "12-16B"
    if n_bytes <= 32:
        return "20-32B"
    if n_bytes <= 64:
        return "36-64B"
    return "68B+"


def read_macos_thermal_state() -> dict[str, Any]:
    """Query macOS thermal/DVFS throttling state via `pmset -g therm` (zero sudo, zero GPU)."""
    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], stderr=subprocess.DEVNULL, text=True, timeout=2.0)
    except Exception:
        return {"cpu_speed_limit": 100, "thermal_throttled": False}
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    limit = int(m.group(1)) if m else 100
    return {"cpu_speed_limit": limit, "thermal_throttled": limit < 100}


def interleaved_benchmark(
    pool: ARM64VerifierPool,
    baseline_hex: str,
    candidate_hex: str,
    inputs: list[list[int]],
    expected: list[int],
    rounds: int = 9,
    bench_iters: int = 1200,
) -> dict[str, Any]:
    """Run K alternating paired rounds on native M1 under an exclusive lock with DVFS drift guard."""
    lock_path = ROOT / "runs" / ".m1_bench.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    base_ns: list[float] = []
    cand_ns: list[float] = []
    ratios: list[float] = []
    therm_before = read_macos_thermal_state()

    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            # Warmup both kernels once
            pool.verify_one(baseline_hex, inputs, expected, bench_iters=200)
            pool.verify_one(candidate_hex, inputs, expected, bench_iters=200)
            for k in range(rounds):
                if k % 2 == 0:
                    rb = pool.verify_one(baseline_hex, inputs, expected, bench_iters=bench_iters)
                    rc = pool.verify_one(candidate_hex, inputs, expected, bench_iters=bench_iters)
                else:
                    rc = pool.verify_one(candidate_hex, inputs, expected, bench_iters=bench_iters)
                    rb = pool.verify_one(baseline_hex, inputs, expected, bench_iters=bench_iters)
                if rb.ok and rc.ok and rb.ns_per_call > 0 and rc.ns_per_call > 0:
                    base_ns.append(rb.ns_per_call)
                    cand_ns.append(rc.ns_per_call)
                    # Positive gain means candidate is faster than baseline
                    ratios.append((rb.ns_per_call - rc.ns_per_call) / rb.ns_per_call)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    therm_after = read_macos_thermal_state()
    throttled = bool(therm_before["thermal_throttled"] or therm_after["thermal_throttled"])

    if len(ratios) < 3:
        return {
            "rounds": len(ratios),
            "baseline_median_ns": 0.0,
            "candidate_median_ns": 0.0,
            "median_gain_pct": 0.0,
            "spread_pct": 100.0,
            "dvfs_drift_pct": 100.0,
            "thermal_throttled": throttled,
            "dvfs_stable": False,
            "certified_faster": False,
        }

    med_base = statistics.median(base_ns)
    med_cand = statistics.median(cand_ns)
    med_gain_pct = 100.0 * statistics.median(ratios)
    sorted_r = sorted(ratios)
    q1 = sorted_r[len(sorted_r) // 4]
    q3 = sorted_r[(3 * len(sorted_r)) // 4]
    spread_pct = 100.0 * (q3 - q1)
    # Half-split baseline DVFS drift guard: detects P-core/E-core migration or clock droop mid-run
    mid = max(1, len(base_ns) // 2)
    drift_pct = (
        100.0 * abs(statistics.median(base_ns[:mid]) - statistics.median(base_ns[mid:])) / max(med_base, 1e-9)
    )
    dvfs_stable = (not throttled) and (drift_pct <= 3.0)
    threshold_pct = max(1.0, 2.0 * spread_pct)
    return {
        "rounds": len(ratios),
        "baseline_median_ns": round(med_base, 3),
        "candidate_median_ns": round(med_cand, 3),
        "median_gain_pct": round(med_gain_pct, 2),
        "spread_pct": round(spread_pct, 2),
        "dvfs_drift_pct": round(drift_pct, 2),
        "thermal_throttled": throttled,
        "dvfs_stable": dvfs_stable,
        "threshold_pct": round(threshold_pct, 2),
        "certified_faster": bool(dvfs_stable and (med_gain_pct > threshold_pct)),
    }


def load_hardened_lookup() -> dict[str, dict[str, Any]]:
    path = ROOT / "data" / "colab_bundle" / "all.jsonl"
    return {r["id"]: r for r in (json.loads(ln) for ln in path.read_text().splitlines() if ln.strip())}


def update_archive(
    archive_path: Path,
    prediction_files: list[tuple[str, Path, str]],
    interleave_rounds: int = 9,
    bench_iters: int = 1200,
) -> dict[str, Any]:
    hardened = load_hardened_lookup()
    if archive_path.exists():
        archive = json.loads(archive_path.read_text())
    else:
        archive = {"elites_by_id": {}, "runs_evaluated": {}, "niches": {}}

    pool = ARM64VerifierPool(num_workers=1)  # Single worker for deterministic interleaved timing
    try:
        for run_tag, pred_path, fmt in prediction_files:
            if not pred_path.exists():
                continue
            items = json.loads(pred_path.read_text())
            n_total = len(items)
            n_pass = 0
            n_macho = 0
            n_macho_pass = 0
            n_exact_bytes = 0
            n_non_identical = 0
            n_smaller = 0
            n_certified_faster = 0
            alt_discoveries: list[dict[str, Any]] = []

            for it in items:
                fid = it["id"]
                row = hardened.get(fid, it["row"])
                is_macho = row.get("source_kind") == "apple_universal_macho"
                if is_macho:
                    n_macho += 1
                raw = decode_candidate_bytes(it["prediction"], fmt)
                if not raw:
                    continue
                inputs = json.loads(row["test_inputs_json"])
                expected = [int(x) for x in json.loads(row["test_outputs_json"])]

                # Stage 1: Strict Admission Gate on latest multi-register hardened vectors
                r = pool.verify_one(raw.hex(), inputs, expected, bench_iters=0)
                if not (r.ok and r.passed == r.total):
                    continue

                n_pass += 1
                if is_macho:
                    n_macho_pass += 1
                same_bytes = raw.hex() == row["arm64_hex"]
                if same_bytes:
                    n_exact_bytes += 1

                # Stage 2: Interleaved Anti-Noise Benchmarking for every non-identical discovery
                bench: dict[str, Any] | None = None
                if not same_bytes:
                    n_non_identical += 1
                    bench = interleaved_benchmark(
                        pool,
                        row["arm64_hex"],
                        raw.hex(),
                        inputs,
                        expected,
                        rounds=interleave_rounds,
                        bench_iters=bench_iters,
                    )
                    if len(raw) < int(row["arm64_bytes"]):
                        n_smaller += 1
                    if bench["certified_faster"]:
                        n_certified_faster += 1
                    alt_discoveries.append({
                        "id": fid,
                        "symbol": row["symbol"],
                        "source_kind": row["source_kind"],
                        "clang_bytes": int(row["arm64_bytes"]),
                        "cand_bytes": len(raw),
                        "cand_hex": raw.hex(),
                        "bench": bench,
                    })

                # Stage 3: Update MAP-Elites archive (prefer smaller bytes, then certified speedup)
                cand_entry = {
                    "id": fid,
                    "symbol": row["symbol"],
                    "source_kind": row["source_kind"],
                    "niche": f"{row['source_kind']}::{size_bucket(len(raw))}",
                    "discovered_by": run_tag,
                    "clang_bytes": int(row["arm64_bytes"]),
                    "cand_bytes": len(raw),
                    "same_as_clang": same_bytes,
                    "cand_hex": raw.hex(),
                    "cand_u32_words": " ".join(
                        f"{int.from_bytes(raw[i:i+4], 'little'):08x}" for i in range(0, len(raw), 4)
                    ),
                    "interleaved_bench": bench,
                }
                prev = archive["elites_by_id"].get(fid)
                should_replace = False
                if prev is None:
                    should_replace = True
                elif cand_entry["cand_bytes"] < prev["cand_bytes"]:
                    should_replace = True
                elif (
                    cand_entry["cand_bytes"] == prev["cand_bytes"]
                    and bench is not None
                    and bench["certified_faster"]
                    and not (prev.get("interleaved_bench") or {}).get("certified_faster", False)
                ):
                    should_replace = True

                if should_replace:
                    archive["elites_by_id"][fid] = cand_entry

            archive["runs_evaluated"][run_tag] = {
                "path": str(pred_path.relative_to(ROOT)),
                "total": n_total,
                "hardened_pass_at_1": round(n_pass / max(1, n_total), 4),
                "hardened_pass_count": n_pass,
                "macho_pass": f"{n_macho_pass}/{n_macho}",
                "exact_clang_bytes": n_exact_bytes,
                "non_identical_valid": n_non_identical,
                "strictly_smaller": n_smaller,
                "certified_m1_faster": n_certified_faster,
                "alt_discoveries": alt_discoveries,
            }

        # Recompute MAP-Elites niche coverage table
        niches: dict[str, dict[str, Any]] = {}
        for elite in archive["elites_by_id"].values():
            nk = elite["niche"]
            slot = niches.setdefault(
                nk,
                {"count": 0, "non_identical": 0, "strictly_smaller": 0, "certified_faster": 0},
            )
            slot["count"] += 1
            if not elite["same_as_clang"]:
                slot["non_identical"] += 1
            if elite["cand_bytes"] < elite["clang_bytes"]:
                slot["strictly_smaller"] += 1
            if (elite.get("interleaved_bench") or {}).get("certified_faster"):
                slot["certified_faster"] += 1
        archive["niches"] = dict(sorted(niches.items()))
    finally:
        pool.close()

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_text(json.dumps(archive, indent=2))
    return archive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "runs" / "map_elites_archive.json")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iters", type=int, default=1200)
    parser.add_argument("--run", action="append", default=[], help="Format: tag=relative/path.json[:format]")
    args = parser.parse_args()

    entries: list[tuple[str, Path, str]] = []
    for spec in args.run:
        tag, rest = spec.split("=", 1)
        if ":" in rest:
            p_str, fmt = rest.rsplit(":", 1)
        else:
            p_str, fmt = rest, "u32_words"
        entries.append((tag, (ROOT / p_str) if not Path(p_str).is_absolute() else Path(p_str), fmt))

    if not entries:
        # Default: evaluate all completed runs present on disk
        candidates = [
            ("r1_05b_x86", ROOT / "runs/round1_t4/test_predictions.json", "u32_words"),
            ("r2_coder05b_x86", ROOT / "runs/round2_t4/test_predictions_round2.json", "u32_words"),
            ("r3_coder05b_spec", ROOT / "runs/round3_t4/test_predictions_r3_spec.json", "u32_words"),
            ("r3_coder05b_spec_para", ROOT / "runs/round3_t4/test_predictions_r3_spec_paraphrase.json", "u32_words"),
            ("r3_coder05b_x86_grpo", ROOT / "runs/round3_t4/test_predictions_r3_x86_after_grpo.json", "u32_words"),
            ("r4_coder15b_x86_grpo", ROOT / "runs/round4_t4/test_predictions_r4_15b_x86.json", "u32_words"),
            ("r4_coder15b_spec_grpo", ROOT / "runs/round4_t4/test_predictions_r4_15b_spec.json", "u32_words"),
            ("r4_coder15b_spec_para", ROOT / "runs/round4_t4/test_predictions_r4_15b_spec_paraphrase.json", "u32_words"),
            ("r5_coder05b_spec_aug", ROOT / "runs/round5_t4/test_predictions_r5_05b_spec_para.json", "u32_words"),
            ("r5_coder05b_spec_unseen", ROOT / "runs/round5_t4/test_predictions_r5_05b_spec_para_paraphrase.json", "u32_words"),
            ("r5_coder05b_x86_finale", ROOT / "runs/round5_t4/test_predictions_r5_05b_x86_finale.json", "u32_words"),
        ]
        entries = [(t, p, f) for t, p, f in candidates if p.exists()]

    archive = update_archive(args.archive, entries, interleave_rounds=args.rounds, bench_iters=args.iters)
    print(f"=== MAP-ELITES ARCHIVE ({len(archive['elites_by_id'])} UNIQUE HELD-OUT ELITES) ===")
    for tag, stats in archive["runs_evaluated"].items():
        print(
            f"  {tag:24s} | pass={stats['hardened_pass_count']:3d}/{stats['total']:3d} "
            f"({100*stats['hardened_pass_at_1']:5.2f}%) | Mach-O={stats['macho_pass']:5s} | "
            f"exact_clang={stats['exact_clang_bytes']:3d} | alt={stats['non_identical_valid']:2d} | "
            f"smaller={stats['strictly_smaller']:2d} | cert_faster={stats['certified_m1_faster']:2d}"
        )
    print("=== MAP-ELITES NICHE COVERAGE ===")
    for nk, slot in archive["niches"].items():
        print(
            f"  {nk:32s} | elites={slot['count']:3d} | non_identical={slot['non_identical']:2d} | "
            f"smaller={slot['strictly_smaller']:2d} | cert_faster={slot['certified_faster']:2d}"
        )


if __name__ == "__main__":
    main()
