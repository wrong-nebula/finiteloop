#!/usr/bin/env python3
"""Aliased vs Disjoint Native Apple Silicon M1 JIT Timing Benchmark (`eval/bench_alias_m1_timing.py`).

Measures BOTH:
  1. Disjoint pointers: `fn(buf_a, buf_b)`
  2. Aliased in-place pointers: `fn(buf_a, buf_a)`
using interleaved `MAP_JIT` native ARM64 execution on Apple Silicon so optimizers never accept
a rewrite that looks faster on disjoint buffers while hitting an M1 Firestorm store-to-load
forwarding stall (`0.85x`) on aliased in-place calls (e.g., `secp256k1_fe_add(r, r)`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.arm64_asm_encoder import encode_arm64_asm
from verifier.mem_lifter import prove_mem64_equiv_z3
from verifier.recheck_obj import parse_obj_cleanroom, replay_smt2_certificate


_C_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <pthread.h>
#include <libkern/OSCacheControl.h>
#include <mach/mach_time.h>

typedef void (*fn2_t)(uint8_t *, uint8_t *);

static void *alloc_jit(const uint8_t *code, size_t len) {
    size_t page = 16384;
    void *p = mmap(NULL, page, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    pthread_jit_write_protect_np(0);
    memcpy(p, code, len);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(p, len);
    return p;
}

static uint64_t bench_one(fn2_t f, uint8_t *a, uint8_t *b, int iters) {
    uint64_t t0 = mach_absolute_time();
    for (int i = 0; i < iters; i++) {
        f(a, b);
    }
    uint64_t t1 = mach_absolute_time();
    return t1 - t0;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    FILE *f1 = fopen(argv[1], "rb");
    FILE *f2 = fopen(argv[2], "rb");
    int iters = atoi(argv[3]);
    int trials = (argc >= 5) ? atoi(argv[4]) : 15;
    if (!f1 || !f2) return 3;
    uint8_t c1[4096], c2[4096];
    size_t n1 = fread(c1, 1, sizeof(c1), f1);
    size_t n2 = fread(c2, 1, sizeof(c2), f2);
    fclose(f1); fclose(f2);
    fn2_t fn1 = (fn2_t)alloc_jit(c1, n1);
    fn2_t fn2 = (fn2_t)alloc_jit(c2, n2);
    if (!fn1 || !fn2) return 4;

    __attribute__((aligned(64))) uint8_t buf_a[64], buf_b[64];
    for (int i = 0; i < 64; i++) { buf_a[i] = (uint8_t)(i * 17 + 3); buf_b[i] = (uint8_t)(i * 29 + 7); }

    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    double to_ns = (double)tb.numer / (double)tb.denom;

    // Warmup
    bench_one(fn1, buf_a, buf_b, 2000);
    bench_one(fn2, buf_a, buf_b, 2000);

    printf("{\"trials\":[");
    for (int t = 0; t < trials; t++) {
        uint64_t d_base = bench_one(fn1, buf_a, buf_b, iters);
        uint64_t d_cand = bench_one(fn2, buf_a, buf_b, iters);
        uint64_t a_base = bench_one(fn1, buf_a, buf_a, iters);
        uint64_t a_cand = bench_one(fn2, buf_a, buf_a, iters);
        printf("%s{\"disjoint_base_ns\":%.3f,\"disjoint_cand_ns\":%.3f,\"aliased_base_ns\":%.3f,\"aliased_cand_ns\":%.3f}",
               t ? "," : "",
               d_base * to_ns / iters, d_cand * to_ns / iters,
               a_base * to_ns / iters, a_cand * to_ns / iters);
    }
    printf("]}\n");
    return 0;
}
"""


def _clang_env() -> dict[str, str]:
    env = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    env.setdefault("TMPDIR", "/tmp")
    return env


def benchmark_disjoint_vs_aliased_m1(
    base_raw: bytes,
    cand_raw: bytes,
    *,
    iters: int = 200_000,
    trials: int = 15,
) -> dict[str, Any]:
    """Run interleaved native M1 MAP_JIT timing for disjoint `fn(a, b)` and aliased `fn(a, a)`."""
    with tempfile.TemporaryDirectory(prefix="anc_alias_jit_", dir="/tmp") as td:
        td_p = Path(td)
        c_p = td_p / "bench.c"
        bin_p = td_p / "bench"
        b1 = td_p / "base.bin"
        b2 = td_p / "cand.bin"
        c_p.write_text(_C_HARNESS, encoding="utf-8")
        b1.write_bytes(base_raw)
        b2.write_bytes(cand_raw)
        subprocess.check_call(
            ["/usr/bin/clang", "-O2", "-arch", "arm64", str(c_p), "-o", str(bin_p)],
            env=_clang_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        out = subprocess.check_output(
            [str(bin_p), str(b1), str(b2), str(iters), str(trials)],
            text=True,
        )
    data = json.loads(out)
    ts = data["trials"]
    med = lambda k: statistics.median(r[k] for r in ts)
    d_base, d_cand = med("disjoint_base_ns"), med("disjoint_cand_ns")
    a_base, a_cand = med("aliased_base_ns"), med("aliased_cand_ns")
    d_ratio = d_base / max(1e-9, d_cand)
    a_ratio = a_base / max(1e-9, a_cand)
    return {
        "disjoint_base_ns": round(d_base, 3),
        "disjoint_cand_ns": round(d_cand, 3),
        "disjoint_speedup": round(d_ratio, 3),
        "aliased_base_ns": round(a_base, 3),
        "aliased_cand_ns": round(a_cand, 3),
        "aliased_speedup": round(a_ratio, 3),
        "aliased_regression": a_ratio < 0.97,
        "iters": iters,
        "trials": trials,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark disjoint vs aliased M1 JIT timing on secp256k1_fe_add")
    ap.add_argument("--iters", type=int, default=200_000)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    _, _, syms = parse_obj_cleanroom(ROOT / "studio/public/samples/secp256k1_O2.o")
    fe_add = next(s.active_raw for s in syms if "fe_add" in s.name)
    neon_fe_add = encode_arm64_asm(
        "ldp q0, q1, [x0]\n"
        "ldp q2, q3, [x1]\n"
        "ldr x8, [x0, #32]\n"
        "ldr x9, [x1, #32]\n"
        "add.2d v0, v0, v2\n"
        "add.2d v1, v1, v3\n"
        "add x8, x8, x9\n"
        "stp q0, q1, [x0]\n"
        "str x8, [x0, #32]\n"
        "ret\n",
        require_ret=True,
    ).raw

    proof_sd = prove_mem64_equiv_z3(fe_add, neon_fe_add, in_rw=True, alias_mode="same_or_disjoint", return_smt2=True)
    proof_any = prove_mem64_equiv_z3(fe_add, neon_fe_add, in_rw=True, alias_mode="any")
    rep = replay_smt2_certificate(proof_sd["smt2"], secondary_solver="bitwuzla", strict_cert=True) if proof_sd.get("smt2") else {}
    timing = benchmark_disjoint_vs_aliased_m1(fe_add, neon_fe_add, iters=args.iters, trials=args.trials)

    res = {
        "symbol": "_audit_secp256k1_fe_add",
        "orig_bytes": len(fe_add),
        "cand_bytes": len(neon_fe_add),
        "same_or_disjoint_proved": proof_sd["proved_equiv"],
        "same_or_disjoint_bitwuzla_ok": rep.get("ok"),
        "any_partial_overlap_status": proof_any["status"],
        "m1_timing": timing,
    }
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
