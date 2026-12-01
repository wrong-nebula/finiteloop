#!/usr/bin/env python3
"""Alignment-Debiased Apple Silicon M1 Benchmark Auditor (`eval/audit_alignment_m1.py`).

Inspired by Mytkowicz et al. (ASPLOS '09, "Producing Wrong Data Without Doing Anything
Obviously Wrong") and Stabilizer:
  - Apple Silicon M1 fetches in 32B/64B I-cache blocks. Shifting a function's entry point
    by 4–60 bytes inside a 64-byte cache line can swing microbenchmark latency by 10–30%.
  - This script compiles every `(baseline, candidate)` pair from `runs/upstream_crypto_audit_v2.json`
    into 16 distinct entry-point alignments (`offset = 0, 4, 8, ..., 60` bytes inside a 64B
    `.p2align 6` cache line — padding precedes the label so ZERO extra NOPs execute!),
    runs paired alternating interleaved timing (`mach_absolute_time` -> ns) across all 16
    alignments, and computes the 95% bootstrap confidence interval of the speedup across alignments.

Verdict:
  - `CONFIRMED_ISA_WIN`: 95% bootstrap CI lower bound across all 16 alignments > 1.02x
  - `MARGINAL`:          median > 1.02x, but 95% CI dips <= 1.02x
  - `ARTIFACT_OR_SLOW`:  median <= 1.02x
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def parse_words(words_str: str) -> list[int]:
    return [int(tok, 16) for tok in words_str.strip().split() if tok.strip()]


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 1337) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    meds = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(n_boot))
    lo = meds[int(0.025 * n_boot)]
    hi = meds[int(0.975 * n_boot)]
    return lo, hi


def build_and_run_alignment_bench(
    wins: list[dict[str, Any]],
    iters_per_trial: int = 20000,
    trials_per_align: int = 9,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="anc_align_audit_") as td:
        s_lines = [".text"]
        for wi, win in enumerate(wins):
            b_words = parse_words(win["base_u32_words"])
            c_words = parse_words(win["cand_u32_words"])
            for side, words in (("b", b_words), ("c", c_words)):
                for k in range(16):
                    s_lines.append(".p2align 6")
                    # Emit k unexecuted 4-byte padding words BEFORE the symbol label so entry % 64 == 4*k
                    for _ in range(k):
                        s_lines.append("  .long 0xd503201f")
                    sym = f"_k_{wi}_{side}_{k}"
                    s_lines.append(f".globl {sym}")
                    s_lines.append(f"{sym}:")
                    for w in words:
                        s_lines.append(f"  .long 0x{w:08x}")

        s_path = Path(td) / "kernels.s"
        s_path.write_text("\n".join(s_lines) + "\n")

        # Generate C driver calling all 16 alignments in paired alternating order
        c_lines = [
            "#include <mach/mach_time.h>",
            "#include <stdint.h>",
            "#include <stdio.h>",
            "#include <string.h>",
            "",
            "typedef uint64_t (*scalar_fn_t)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);",
            "typedef uint64_t (*mem64_fn_t)(uint8_t *, uint8_t *, uint64_t, uint64_t);",
            "",
        ]
        for wi in range(len(wins)):
            for side in ("b", "c"):
                for k in range(16):
                    c_lines.append(f"extern void k_{wi}_{side}_{k}(void);")
        c_lines.append("")
        c_lines.append("static void *base_tbl[][16] = {")
        for wi in range(len(wins)):
            c_lines.append("  {" + ", ".join(f"(void*)k_{wi}_b_{k}" for k in range(16)) + "},")
        c_lines.append("};")
        c_lines.append("static void *cand_tbl[][16] = {")
        for wi in range(len(wins)):
            c_lines.append("  {" + ", ".join(f"(void*)k_{wi}_c_{k}" for k in range(16)) + "},")
        c_lines.append("};")
        c_lines.append("static int abi_is_mem[] = {" + ", ".join("1" if w["abi"] == "mem64" else "0" for w in wins) + "};")

        c_lines.append(f"""
static inline double ticks_to_ns(uint64_t dt, mach_timebase_info_data_t tb) {{
    return (double)dt * (double)tb.numer / (double)tb.denom;
}}

__attribute__((noinline))
static double bench_one(void *fn_ptr, int is_mem, int iters, uint8_t *inb, uint8_t *outb, mach_timebase_info_data_t tb) {{
    volatile uint64_t sink = 0;
    uint64_t t0 = mach_absolute_time();
    if (is_mem) {{
        mem64_fn_t fn = (mem64_fn_t)fn_ptr;
        uint64_t acc = 0;
        for (int i = 0; i < iters; i++) {{
            acc ^= fn(inb, outb, (uint64_t)(i & 1), (uint64_t)i);
        }}
        sink = acc;
    }} else {{
        scalar_fn_t fn = (scalar_fn_t)fn_ptr;
        uint64_t acc = 0;
        for (int i = 0; i < iters; i++) {{
            uint64_t v = (uint64_t)i * 0x9e3779b97f4a7c15ULL;
            acc ^= fn(v, v ^ 0x55aa55aaULL, (uint64_t)(i & 1), v >> 3, 7ULL, 13ULL);
        }}
        sink = acc;
    }}
    uint64_t t1 = mach_absolute_time();
    (void)sink;
    return ticks_to_ns(t1 - t0, tb) / (double)iters;
}}

int main(void) {{
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    __attribute__((aligned(64))) uint8_t inb[64];
    __attribute__((aligned(64))) uint8_t outb[64];
    for (int i = 0; i < 64; i++) {{ inb[i] = (uint8_t)(i * 37 + 11); outb[i] = (uint8_t)(i * 19 + 3); }}

    int n_wins = {len(wins)};
    int iters = {iters_per_trial};
    int trials = {trials_per_align};

    for (int wi = 0; wi < n_wins; wi++) {{
        int is_mem = abi_is_mem[wi];
        // Warmup
        bench_one(base_tbl[wi][0], is_mem, 2000, inb, outb, tb);
        bench_one(cand_tbl[wi][0], is_mem, 2000, inb, outb, tb);
        for (int k = 0; k < 16; k++) {{
            uintptr_t ba = (uintptr_t)base_tbl[wi][k] & 63U;
            uintptr_t ca = (uintptr_t)cand_tbl[wi][k] & 63U;
            double b_sum = 0.0, c_sum = 0.0;
            // Paired alternating AB / BA trials to cancel thermal & scheduler drift
            for (int t = 0; t < trials; t++) {{
                double b_ns, c_ns;
                if ((t & 1) == 0) {{
                    b_ns = bench_one(base_tbl[wi][k], is_mem, iters, inb, outb, tb);
                    c_ns = bench_one(cand_tbl[wi][k], is_mem, iters, inb, outb, tb);
                }} else {{
                    c_ns = bench_one(cand_tbl[wi][k], is_mem, iters, inb, outb, tb);
                    b_ns = bench_one(base_tbl[wi][k], is_mem, iters, inb, outb, tb);
                }}
                b_sum += b_ns;
                c_sum += c_ns;
            }}
            printf("%d %d %lu %lu %.4f %.4f\\n", wi, k, (unsigned long)ba, (unsigned long)ca, b_sum / trials, c_sum / trials);
        }}
    }}
    return 0;
}}
""")

        c_path = Path(td) / "driver.c"
        bin_path = Path(td) / "align_bench"
        c_path.write_text("\n".join(c_lines) + "\n")

        subprocess.check_call(
            ["/usr/bin/clang", "-O2", "-arch", "arm64", str(s_path), str(c_path), "-o", str(bin_path)]
        )
        out = subprocess.check_output([str(bin_path)], text=True)

    rows_by_wi: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(wins))}
    for ln in out.splitlines():
        parts = ln.strip().split()
        if len(parts) != 6:
            continue
        wi, k, ba, ca = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        b_ns, c_ns = float(parts[4]), float(parts[5])
        assert ba == 4 * k and ca == 4 * k, f"Alignment mismatch: expected {4*k}, got b={ba}, c={ca}"
        rows_by_wi[wi].append({
            "offset_bytes": 4 * k,
            "base_ns": round(b_ns, 4),
            "cand_ns": round(c_ns, 4),
            "speedup": round(b_ns / max(c_ns, 1e-6), 4),
        })

    results: list[dict[str, Any]] = []
    for wi, win in enumerate(wins):
        al = rows_by_wi[wi]
        speedups = [r["speedup"] for r in al]
        b_vals = [r["base_ns"] for r in al]
        c_vals = [r["cand_ns"] for r in al]
        ci_lo, ci_hi = bootstrap_ci(speedups)
        med_sp = statistics.median(speedups)
        verdict = (
            "CONFIRMED_ISA_WIN"
            if ci_lo > 1.02
            else ("MARGINAL" if med_sp > 1.02 else "ARTIFACT_OR_SLOW")
        )
        results.append({
            "library": win["library"],
            "symbol": win["symbol"],
            "abi": win["abi"],
            "reported_speedup": win["speedup"],
            "base_ns_median": round(statistics.median(b_vals), 3),
            "cand_ns_median": round(statistics.median(c_vals), 3),
            "speedup_min": round(min(speedups), 3),
            "speedup_median": round(med_sp, 3),
            "speedup_max": round(max(speedups), 3),
            "speedup_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
            "align_spread_pct": round(100.0 * (max(speedups) - min(speedups)) / max(med_sp, 1e-6), 1),
            "verdict": verdict,
        })
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-json", type=str, default=str(ROOT / "runs/upstream_crypto_audit_v2.json"))
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--trials", type=int, default=9)
    ap.add_argument("--out-json", type=str, default=str(ROOT / "runs/alignment_audit_m1.json"))
    args = ap.parse_args()

    data = json.loads(Path(args.audit_json).read_text())
    wins = data["wins"]
    results = build_and_run_alignment_bench(wins, iters_per_trial=args.iters, trials_per_align=args.trials)

    confirmed = sum(1 for r in results if r["verdict"] == "CONFIRMED_ISA_WIN")
    report = {
        "schema": "anc-m1-alignment-audit-v1",
        "alignments_tested_per_symbol": 16,
        "cache_line_bytes": 64,
        "iters_per_trial": args.iters,
        "trials_per_align": args.trials,
        "total_symbols": len(results),
        "confirmed_isa_wins": confirmed,
        "results": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
