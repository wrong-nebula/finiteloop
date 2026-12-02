#!/usr/bin/env python3
"""Apple Silicon M1 `FEAT_DIT` Hardware Constant-Time Truth Table (`eval/m1_dit_truth_table.py`).

Empirically measures Welch's `|t|` (dudect fixed-vs-random timing distinguishability) and
nanosecond throughput across 14 documented ARMv8-A / NEON / FP / Crypto micro-kernels under:
  - `MSR DIT, #0` (default)
  - `MSR DIT, #1` (ARMv8.4-A Data-Independent Timing hardware mode)

Separates architectural CT assumptions from measured Apple Silicon M1 reality and quantifies
the exact nanosecond tax of enabling `DIT=1`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <mach/mach_time.h>

static inline void set_dit(int on) {
    if (on) {
        __asm__ volatile("msr dit, #1\nisb" ::: "memory");
    } else {
        __asm__ volatile("msr dit, #0\nisb" ::: "memory");
    }
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

typedef uint64_t (*probe_fn_t)(uint64_t a, uint64_t b);

#define REP32(BODY) \
    for (int _r = 0; _r < 32; _r++) { BODY }

__attribute__((noinline)) static uint64_t k_add_eor(uint64_t a, uint64_t b) {
    uint64_t x = a, y = b;
    REP32( __asm__ volatile("eor %0, %0, %1\nadd %0, %0, %1" : "+r"(x) : "r"(y)); )
    return x;
}

__attribute__((noinline)) static uint64_t k_mul(uint64_t a, uint64_t b) {
    uint64_t x = a, y = b;
    REP32( __asm__ volatile("mul %0, %0, %1\nadd %0, %0, #1" : "+r"(x) : "r"(y)); )
    return x;
}

__attribute__((noinline)) static uint64_t k_umulh(uint64_t a, uint64_t b) {
    uint64_t x = a, y = b;
    REP32( __asm__ volatile("umulh %0, %0, %1\norr %0, %0, %1" : "+r"(x) : "r"(y)); )
    return x;
}

__attribute__((noinline)) static uint64_t k_udiv(uint64_t a, uint64_t b) {
    uint64_t x = a, d = b | 1ULL;
    REP32( __asm__ volatile("udiv %0, %0, %1\norr %0, %0, %2" : "+r"(x) : "r"(d), "r"(a)); )
    return x;
}

__attribute__((noinline)) static uint64_t k_sdiv(uint64_t a, uint64_t b) {
    int64_t x = (int64_t)a, d = (int64_t)(b | 1ULL);
    REP32( __asm__ volatile("sdiv %0, %0, %1\neor %0, %0, %2" : "+r"(x) : "r"(d), "r"(a)); )
    return (uint64_t)x;
}

__attribute__((noinline)) static uint64_t k_csel(uint64_t a, uint64_t b) {
    uint64_t x = a, y = b, z = a ^ 0x5555555555555555ULL;
    REP32( __asm__ volatile("tst %0, #1\ncsel %0, %1, %2, eq\nadd %0, %0, #1" : "+r"(x) : "r"(y), "r"(z) : "cc"); )
    return x;
}

__attribute__((noinline)) static uint64_t k_secret_branch(uint64_t a, uint64_t b) {
    uint64_t x = a;
    if ((a & 1ULL) == 0) {
        REP32( __asm__ volatile("mul %0, %0, %1\nadd %0, %0, #3" : "+r"(x) : "r"(b)); )
    } else {
        x ^= b;
    }
    return x;
}

__attribute__((noinline)) static uint64_t k_fadd(uint64_t a, uint64_t b) {
    double da, db;
    __builtin_memcpy(&da, &a, 8);
    __builtin_memcpy(&db, &b, 8);
    REP32( __asm__ volatile("fadd %d0, %d0, %d1" : "+w"(da) : "w"(db)); )
    uint64_t out;
    __builtin_memcpy(&out, &da, 8);
    return out;
}

__attribute__((noinline)) static uint64_t k_fmul(uint64_t a, uint64_t b) {
    double da, db;
    __builtin_memcpy(&da, &a, 8);
    __builtin_memcpy(&db, &b, 8);
    REP32( __asm__ volatile("fmul %d0, %d0, %d1" : "+w"(da) : "w"(db)); )
    uint64_t out;
    __builtin_memcpy(&out, &da, 8);
    return out;
}

__attribute__((noinline)) static uint64_t k_fdiv(uint64_t a, uint64_t b) {
    double da, db;
    __builtin_memcpy(&da, &a, 8);
    __builtin_memcpy(&db, &b, 8);
    REP32( __asm__ volatile("fdiv %d0, %d0, %d1" : "+w"(da) : "w"(db)); )
    uint64_t out;
    __builtin_memcpy(&out, &da, 8);
    return out;
}

__attribute__((noinline)) static uint64_t k_fsqrt(uint64_t a, uint64_t b) {
    (void)b;
    double da;
    __builtin_memcpy(&da, &a, 8);
    REP32( __asm__ volatile("fsqrt %d0, %d0" : "+w"(da)); )
    uint64_t out;
    __builtin_memcpy(&out, &da, 8);
    return out;
}

__attribute__((noinline)) static uint64_t k_aese_aesmc(uint64_t a, uint64_t b) {
    uint64_t out = a;
    __asm__ volatile(
        "dup v0.2d, %[a]\n"
        "dup v1.2d, %[b]\n"
        "mov w9, #32\n"
        "1:\n"
        "aese v0.16b, v1.16b\n"
        "aesmc v0.16b, v0.16b\n"
        "subs w9, w9, #1\n"
        "b.ne 1b\n"
        "umov %[o], v0.d[0]\n"
        : [o] "=r"(out)
        : [a] "r"(a), [b] "r"(b)
        : "v0", "v1", "w9", "cc"
    );
    return out;
}

__attribute__((noinline)) static uint64_t k_pmull(uint64_t a, uint64_t b) {
    uint64_t out = a;
    __asm__ volatile(
        "dup v0.2d, %[a]\n"
        "dup v1.2d, %[b]\n"
        "mov w9, #32\n"
        "1:\n"
        "pmull v0.1q, v0.1d, v1.1d\n"
        "subs w9, w9, #1\n"
        "b.ne 1b\n"
        "umov %[o], v0.d[0]\n"
        : [o] "=r"(out)
        : [a] "r"(a), [b] "r"(b)
        : "v0", "v1", "w9", "cc"
    );
    return out;
}

__attribute__((noinline)) static uint64_t k_xar_sha3(uint64_t a, uint64_t b) {
    uint64_t out = a;
    __asm__ volatile(
        "dup v0.2d, %[a]\n"
        "dup v1.2d, %[b]\n"
        "mov w9, #32\n"
        "1:\n"
        "xar v0.2d, v0.2d, v1.2d, #19\n"
        "subs w9, w9, #1\n"
        "b.ne 1b\n"
        "umov %[o], v0.d[0]\n"
        : [o] "=r"(out)
        : [a] "r"(a), [b] "r"(b)
        : "v0", "v1", "w9", "cc"
    );
    return out;
}

typedef struct {
    const char *name;
    probe_fn_t fn;
    int input_kind; // 0=int zero_vs_rand, 1=div small_vs_large, 2=branch bit0, 3=fp subnormal_vs_normal
} probe_t;

static void make_inputs(int kind, int cls, uint64_t *a, uint64_t *b) {
    if (kind == 0) {
        if (cls == 0) { *a = 0; *b = 0; }
        else { *a = next_u64() | (1ULL << 63); *b = next_u64() | (1ULL << 62); }
    } else if (kind == 1) {
        if (cls == 0) { *a = 7ULL; *b = 3ULL; }
        else { *a = next_u64() | (1ULL << 63); *b = (next_u64() & 0xFFFFULL) | 0x1001ULL; }
    } else if (kind == 2) {
        *a = (next_u64() & ~1ULL) | (uint64_t)(cls & 1);
        *b = next_u64();
    } else {
        if (cls == 0) {
            // IEEE-754 positive subnormal doubles (exponent = 0, tiny mantissa)
            *a = 0x0000000000000003ULL;
            *b = 0x0000000000000005ULL;
        } else {
            // Normal positive doubles in [1.0, 2.0)
            *a = 0x3FF0000000000000ULL | (next_u64() & 0x000FFFFFFFFFFFFFULL);
            *b = 0x3FF0000000000000ULL | (next_u64() & 0x000FFFFFFFFFFFFFULL);
        }
    }
}

typedef struct {
    double t_stat;
    double mean0_ns;
    double mean1_ns;
} res_t;

static res_t run_dudect(probe_t p, int dit_on, int samples, int inner_reps, double to_ns) {
    // Welford online mean/variance for classes 0 and 1, randomized order, 5% upper trim cap
    double m0 = 0, s0 = 0, m1 = 0, s1 = 0;
    int n0 = 0, n1 = 0;
    volatile uint64_t sink = 0;

    set_dit(dit_on);
    // Warmup
    for (int w = 0; w < 200; w++) {
        uint64_t a, b; make_inputs(p.input_kind, w & 1, &a, &b);
        sink ^= p.fn(a, b);
    }

    for (int i = 0; i < samples; i++) {
        int cls = (int)(next_u64() & 1ULL);
        uint64_t a, b;
        make_inputs(p.input_kind, cls, &a, &b);
        uint64_t t0 = mach_absolute_time();
        uint64_t acc = 0;
        for (int r = 0; r < inner_reps; r++) {
            acc ^= p.fn(a, b);
        }
        uint64_t t1 = mach_absolute_time();
        sink ^= acc;
        double ns = (double)(t1 - t0) * to_ns / (double)inner_reps;
        // Drop extreme OS-preemption outliers (> 25000 ns)
        if (ns > 25000.0) continue;
        if (cls == 0) {
            n0++;
            double d = ns - m0;
            m0 += d / n0;
            s0 += d * (ns - m0);
        } else {
            n1++;
            double d = ns - m1;
            m1 += d / n1;
            s1 += d * (ns - m1);
        }
    }
    set_dit(0);
    double v0 = (n0 > 1) ? s0 / (n0 - 1) : 0.0;
    double v1 = (n1 > 1) ? s1 / (n1 - 1) : 0.0;
    double se = sqrt(v0 / (n0 > 0 ? n0 : 1) + v1 / (n1 > 0 ? n1 : 1) + 1e-18);
    res_t out = { fabs(m0 - m1) / se, m0, m1 };
    (void)sink;
    return out;
}

int main(int argc, char **argv) {
    int samples = (argc >= 2) ? atoi(argv[1]) : 4000;
    int inner = (argc >= 3) ? atoi(argv[2]) : 16;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    double to_ns = (double)tb.numer / (double)tb.denom;

    probe_t probes[] = {
        {"add_eor_chain", k_add_eor, 0},
        {"mul_zero_vs_full", k_mul, 0},
        {"umulh_zero_vs_full", k_umulh, 0},
        {"udiv_small_vs_large", k_udiv, 1},
        {"sdiv_small_vs_large", k_sdiv, 1},
        {"csel_branchless", k_csel, 0},
        {"cbz_secret_branch", k_secret_branch, 2},
        {"fadd_subnormal_vs_norm", k_fadd, 3},
        {"fmul_subnormal_vs_norm", k_fmul, 3},
        {"fdiv_subnormal_vs_norm", k_fdiv, 3},
        {"fsqrt_subnormal_vs_norm", k_fsqrt, 3},
        {"aese_aesmc_crypto", k_aese_aesmc, 0},
        {"pmull_gf128", k_pmull, 0},
        {"xar_sha3", k_xar_sha3, 0},
    };
    int n_probes = (int)(sizeof(probes) / sizeof(probes[0]));
    printf("[\n");
    for (int i = 0; i < n_probes; i++) {
        res_t r0 = run_dudect(probes[i], 0, samples, inner, to_ns);
        res_t r1 = run_dudect(probes[i], 1, samples, inner, to_ns);
        printf("  {\"kernel\":\"%s\",\"dit0_t\":%.2f,\"dit0_m0_ns\":%.2f,\"dit0_m1_ns\":%.2f,"
               "\"dit1_t\":%.2f,\"dit1_m0_ns\":%.2f,\"dit1_m1_ns\":%.2f}%s\n",
               probes[i].name,
               r0.t_stat, r0.mean0_ns, r0.mean1_ns,
               r1.t_stat, r1.mean0_ns, r1.mean1_ns,
               (i + 1 < n_probes) ? "," : "");
    }
    printf("]\n");
    return 0;
}
"""


def _env() -> dict[str, str]:
    e = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        e.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    e.setdefault("TMPDIR", "/tmp")
    return e


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure Apple Silicon M1 FEAT_DIT hardware timing truth table")
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--inner", type=int, default=16)
    ap.add_argument("--t-thresh", type=float, default=4.5)
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/m1_dit_truth_table.json")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="anc_dit_", dir="/tmp") as td_s:
        td = Path(td_s)
        c_p = td / "dit_probe.c"
        b_p = td / "dit_probe"
        c_p.write_text(_C_SOURCE, encoding="utf-8")
        subprocess.check_call(
            ["/usr/bin/clang", "-O2", "-arch", "arm64", "-march=armv8.4-a+crypto+sha3", str(c_p), "-o", str(b_p), "-lm"],
            env=_env(),
        )
        out = subprocess.check_output([str(b_p), str(args.samples), str(args.inner)], text=True)

    rows = json.loads(out)
    enriched: list[dict[str, Any]] = []
    for r in rows:
        l0 = r["dit0_t"] > args.t_thresh
        l1 = r["dit1_t"] > args.t_thresh
        avg0 = 0.5 * (r["dit0_m0_ns"] + r["dit0_m1_ns"])
        avg1 = 0.5 * (r["dit1_m0_ns"] + r["dit1_m1_ns"])
        tax_pct = ((avg1 - avg0) / max(1e-9, avg0)) * 100.0
        if not l0 and not l1:
            verdict = "CT_BOTH"
        elif l0 and not l1:
            verdict = "FIXED_BY_DIT"
        elif not l0 and l1:
            verdict = "REGRESSED_BY_DIT"
        else:
            verdict = "LEAKS_EVEN_WITH_DIT"
        enriched.append({
            **r,
            "dit0_avg_ns": round(avg0, 2),
            "dit1_avg_ns": round(avg1, 2),
            "dit_tax_pct": round(tax_pct, 1),
            "verdict": verdict,
        })

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(enriched, indent=2) + "\n", encoding="utf-8")

    print("\n=== APPLE M1 FEAT_DIT HARDWARE CONSTANT-TIME TRUTH TABLE ===")
    print(f"{'Kernel':26s} | {'DIT=0 |t|':>9s} | {'DIT=1 |t|':>9s} | {'DIT=0 ns':>8s} | {'DIT=1 ns':>8s} | {'Tax%':>6s} | Verdict")
    print("-" * 96)
    for r in enriched:
        print(
            f"{r['kernel']:26s} | {r['dit0_t']:9.2f} | {r['dit1_t']:9.2f} | "
            f"{r['dit0_avg_ns']:8.1f} | {r['dit1_avg_ns']:8.1f} | {r['dit_tax_pct']:+5.1f}% | {r['verdict']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
