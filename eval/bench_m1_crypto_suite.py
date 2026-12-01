#!/usr/bin/env python3
"""Honest Paired Alternating AB/BA Apple Silicon M1 Cycle-Benchmark Suite.

Benchmarks real unmodified Apple Clang `-O2` crypto kernels against `anc-opt`
Z3-proved replacements (`monocypher_O2.o`, `tweetnacl_O2.o`, plus Apple Silicon
`FEAT_SHA3` `eor3.16b` / `bcax.16b` / `rax1.2d` / `xar.2d` kernels) using
`bench_mem64_interleaved_gate` (12 paired alternating AB/BA rounds with
deterministic randomized 64B buffers and bootstrap 95% confidence intervals).

Usage:
  nice -n 10 python3 eval/bench_m1_crypto_suite.py --out runs/m1_crypto_interleaved_bench.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.macho_rewriter import parse_macho_obj
from anc_opt.optimizer import optimize_object_file
from anc_opt.region_opt import bench_mem64_interleaved_gate
from verifier.loop_induction import prove_mem64_loop_inductive_equiv_z3
from verifier.mem_lifter import prove_mem64_equiv_z3


def _bootstrap_ci95(ratios: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(ratios)
    if n == 0:
        return (1.0, 1.0)
    meds: list[float] = []
    for _ in range(n_boot):
        samp = sorted(ratios[rng.randrange(n)] for _ in range(n))
        mid = n // 2
        meds.append(samp[mid] if n % 2 else 0.5 * (samp[mid - 1] + samp[mid]))
    meds.sort()
    return (round(meds[int(0.025 * n_boot)], 4), round(meds[int(0.975 * n_boot)], 4))


def _asm_leaf(tmp: Path, name: str, asm: str) -> bytes:
    s_path = tmp / f"{name}.s"
    o_path = tmp / f"{name}.o"
    s_path.write_text(asm)
    subprocess.run(["clang", "-c", str(s_path), "-o", str(o_path)], check=True)
    return parse_macho_obj(o_path)[0].raw


def _classify(ci_lo: float, ci_hi: float) -> str:
    if ci_lo > 1.02:
        return "CONFIRMED_M1_WIN"
    if ci_hi < 0.98:
        return "SLOWER_ON_M1"
    return "TIE_OR_SIZE_ONLY"


def _bench_one(
    name: str,
    category: str,
    orig_raw: bytes,
    opt_raw: bytes,
    *,
    in_rw: bool = False,
    x2_is_buf: bool = False,
    rounds: int = 12,
    bench_iters: int = 80000,
    z3_status: str = "proved",
) -> dict[str, Any]:
    g = bench_mem64_interleaved_gate(
        orig_raw,
        opt_raw,
        in_rw=in_rw,
        x2_is_buf=x2_is_buf,
        rounds=rounds,
        bench_iters=bench_iters,
        min_speedup=0.0,
    )
    assert g["outputs_match"], f"LIVE M1 OUTPUT MISMATCH on {name}: {g}"
    ratios = [float(r) for r in g["ratios"]]
    ci_lo, ci_hi = _bootstrap_ci95(ratios)
    med = round(float(g["speedup"]), 4)
    delta_pct = round(-100.0 * (len(orig_raw) - len(opt_raw)) / len(orig_raw), 1)
    return {
        "name": name,
        "category": category,
        "in_rw": in_rw,
        "orig_bytes": len(orig_raw),
        "opt_bytes": len(opt_raw),
        "size_delta_pct": delta_pct,
        "z3_status": z3_status,
        "outputs_match": True,
        "rounds": rounds,
        "bench_iters": bench_iters,
        "orig_median_ns": round(float(g["orig_median_ns"]), 3),
        "opt_median_ns": round(float(g["opt_median_ns"]), 3),
        "median_speedup": med,
        "ci95": [ci_lo, ci_hi],
        "verdict": _classify(ci_lo, ci_hi),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--iters", type=int, default=80000)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "m1_crypto_interleaved_bench.json")
    args = ap.parse_args()

    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Real upstream compiled object leaf wins (`monocypher_O2.o`, `tweetnacl_O2.o`)
        sample_objs = [
            ("Monocypher 4.0.2 (-O2)", ROOT / "studio" / "public" / "samples" / "monocypher_O2.o"),
            ("TweetNaCl (-O2)", ROOT / "studio" / "public" / "samples" / "tweetnacl_O2.o"),
        ]
        # Symbols that mutate in_buf (`x0`) in-place or take a 3rd pointer buffer in `x2`
        skip_syms = {"_fe_tobytes", "_select_lop"}
        in_rw_syms = {"_fe_cswap", "_crypto_aead_init_djb", "_crypto_aead_init_ietf"}
        x2_buf_syms = {"_crypto_aead_init_djb", "_crypto_aead_init_ietf"}

        for label, obj_path in sample_objs:
            if not obj_path.exists():
                continue
            out_o = td_p / f"{obj_path.stem}.opt.o"
            rep = optimize_object_file(obj_path, out_o, enable_regions=False)
            orig_map = {s.name: s for s in parse_macho_obj(obj_path)}
            opt_map = {s.name: s for s in parse_macho_obj(out_o)} if out_o.exists() else {}
            for sym_rep in rep.get("symbols", []):
                if not sym_rep.get("patched"):
                    continue
                sname = sym_rep["symbol"]
                if sname in skip_syms or sname not in opt_map:
                    continue
                orig_raw = orig_map[sname].raw
                opt_raw = opt_map[sname].raw
                # Trim trailing NOPs from in-place slot-padded opt_raw for true instruction timing
                while len(opt_raw) >= 4 and opt_raw[-4:] == b"\x1f\x20\x03\xd5":
                    opt_raw = opt_raw[:-4]
                if not opt_raw:
                    continue
                is_rw = sname in in_rw_syms or bool(sym_rep.get("in_rw"))
                is_x2_buf = sname in x2_buf_syms or bool(sym_rep.get("x2_is_buf"))
                iters = max(20000, args.iters // 4) if len(orig_raw) > 200 else args.iters
                rec = _bench_one(
                    f"{label} :: {sname}",
                    "upstream_clang_o2_leaf",
                    orig_raw,
                    opt_raw,
                    in_rw=is_rw,
                    x2_is_buf=is_x2_buf,
                    rounds=args.rounds,
                    bench_iters=iters,
                    z3_status=str(sym_rep.get("z3_status", "proved_mem64")),
                )
                results.append(rec)
                print(
                    f"[bench] {rec['name']:<48s} {rec['orig_bytes']:3d}B->{rec['opt_bytes']:3d}B ({rec['size_delta_pct']:+5.1f}%) "
                    f"| {rec['median_speedup']:.3f}x [{rec['ci95'][0]:.3f}, {rec['ci95'][1]:.3f}] | {rec['verdict']}",
                    flush=True,
                )

        # 2. Apple Silicon FEAT_SHA3 kernels (Z3-proved + paired interleaved M1 timing)
        sha3_kernels = [
            (
                "FEAT_SHA3 :: Keccak theta+chi (rax1.2d + bcax.16b)",
                False,
                args.iters,
                """
.text
.global _k_keccak
.p2align 2
_k_keccak:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ushr.2d v4, v1, #63
    sli.2d v4, v1, #1
    eor.16b v4, v0, v4
    bic.16b v5, v2, v4
    eor.16b v5, v3, v5
    ushr.2d v6, v2, #63
    sli.2d v6, v2, #1
    eor.16b v6, v1, v6
    bic.16b v7, v3, v6
    eor.16b v7, v0, v7
    stp q4, q5, [x1]
    stp q6, q7, [x1, #32]
    ret
""",
                """
.text
.global _k_keccak
.p2align 2
_k_keccak:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    rax1.2d v4, v0, v1
    bcax.16b v5, v3, v2, v4
    rax1.2d v6, v1, v2
    bcax.16b v7, v0, v3, v6
    stp q4, q5, [x1]
    stp q6, q7, [x1, #32]
    ret
""",
                False,
            ),
            (
                "FEAT_SHA3 :: 24-Round ARX Loop (eor3.16b, O(1) loop-ind)",
                False,
                max(10000, args.iters // 8),
                """
.text
.global _k_loop24
.p2align 2
_k_loop24:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    mov w8, #24
1:
    eor.16b v0, v0, v1
    eor.16b v0, v0, v2
    add.2d v1, v1, v0
    eor.16b v2, v2, v1
    eor.16b v2, v2, v3
    add.2d v3, v3, v2
    subs w8, w8, #1
    b.ne 1b
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]
    ret
""",
                """
.text
.global _k_loop24
.p2align 2
_k_loop24:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    mov w8, #24
1:
    eor3.16b v0, v0, v1, v2
    add.2d v1, v1, v0
    eor3.16b v2, v2, v1, v3
    add.2d v3, v3, v2
    subs w8, w8, #1
    b.ne 1b
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]
    ret
""",
                True,
            ),
            (
                "FEAT_SHA3 :: 16-Round XAR Loop (xar.2d, O(1) loop-ind)",
                False,
                max(10000, args.iters // 8),
                """
.text
.global _k_xar16
.p2align 2
_k_xar16:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    mov w8, #16
1:
    add.2d v0, v0, v1
    eor.16b v2, v2, v0
    ushr.2d v4, v2, #32
    sli.2d v4, v2, #32
    mov.16b v2, v4
    add.2d v3, v3, v2
    eor.16b v1, v1, v3
    ushr.2d v5, v1, #24
    sli.2d v5, v1, #40
    mov.16b v1, v5
    subs w8, w8, #1
    b.ne 1b
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]
    ret
""",
                """
.text
.global _k_xar16
.p2align 2
_k_xar16:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    mov w8, #16
1:
    add.2d v0, v0, v1
    xar.2d v2, v2, v0, #32
    add.2d v3, v3, v2
    xar.2d v1, v1, v3, #24
    subs w8, w8, #1
    b.ne 1b
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]
    ret
""",
                True,
            ),
        ]

        for idx, (kname, is_rw, iters, asm_orig, asm_opt, is_loop) in enumerate(sha3_kernels):
            b_raw = _asm_leaf(td_p, f"sha3_orig_{idx}", asm_orig)
            c_raw = _asm_leaf(td_p, f"sha3_opt_{idx}", asm_opt)
            if is_loop:
                zres = prove_mem64_loop_inductive_equiv_z3(b_raw, c_raw, in_rw=is_rw)
            else:
                zres = prove_mem64_equiv_z3(b_raw, c_raw, in_rw=is_rw)
            assert zres.get("proved_equiv"), f"Z3 failed on {kname}: {zres}"
            rec = _bench_one(
                kname,
                "feat_sha3_kernel",
                b_raw,
                c_raw,
                in_rw=is_rw,
                rounds=args.rounds,
                bench_iters=iters,
                z3_status=str(zres.get("status", "proved")),
            )
            results.append(rec)
            print(
                f"[bench] {rec['name']:<48s} {rec['orig_bytes']:3d}B->{rec['opt_bytes']:3d}B ({rec['size_delta_pct']:+5.1f}%) "
                f"| {rec['median_speedup']:.3f}x [{rec['ci95'][0]:.3f}, {rec['ci95'][1]:.3f}] | {rec['verdict']}",
                flush=True,
            )

    payload = {
        "schema": "finiteloop-m1-interleaved-bench-v1",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "rounds": args.rounds,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[bench] Wrote {len(results)} verified interleaved M1 benchmarks -> {args.out}")


if __name__ == "__main__":
    main()
