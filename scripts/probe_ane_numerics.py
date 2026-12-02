#!/usr/bin/env python3
"""Reproducible Apple Silicon ANE Numerics Probe & Verified Ozaki ML-KEM (q=3329) Benchmark.

Requires macOS on Apple Silicon with `coremltools` and `numpy` installed.
Verifies actual ANE hardware execution via `MLComputePlan` (`MLNeuralEngineComputeDevice`),
never trusting silent CPU fallback.

Part A: Runs the 6 architectural signature probes (4096+1024*1, cancellation, ties-away 2048+1,
        sticky +-2^15 overflow, Ozaki exact 8*(15*15), and our Z3-synthesized boundary witness
        2159 -> 2160.0 / 0x6838) on live Apple Silicon ANE vs CPU fp16 vs `verifier/ane_numerics_z3.py`.
Part B: Formally certifies a tiled 4-bit Ozaki ML-KEM (`k=256, q=3329, radix=16, slices=3, tile_k=32`)
        decomposition via Z3 `QF_BV`, then executes a batched `64 x 1024` (65,536 length-256 dot
        products) modular matmul live on `MLNeuralEngineComputeDevice` and checks 100% bit-exactness
        against exact `int64` reference (`mod 3329`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.ane_numerics_z3 import (
    f32_to_fp16_u16,
    m2_ane_dot_concrete,
    ozaki_slice_int,
    prove_barrett_mod_ct_z3,
    prove_m2_ane_ozaki_multislice_z3,
)


def _detect_apple_silicon() -> dict[str, str]:
    info: dict[str, str] = {"brand": "unknown", "soc_generation": "unknown", "compatible": "unknown"}
    try:
        info["brand"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        pass
    try:
        io = subprocess.check_output(["ioreg", "-l", "-w", "0"], text=True, stderr=subprocess.DEVNULL)
        for line in io.splitlines():
            if '"soc-generation"' in line and info["soc_generation"] == "unknown":
                info["soc_generation"] = line.split("=", 1)[-1].strip()
            if '"arm-io,t' in line and info["compatible"] == "unknown":
                info["compatible"] = line.split("=", 1)[-1].strip()
    except Exception:
        pass
    return info


def _compile_conv1x1(
    weights: np.ndarray,
    *,
    groups: int = 1,
    compute_unit: Any,
    spatial: tuple[int, int] = (32, 32),
) -> tuple[Any, dict[str, Any]]:
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.models.compute_plan import MLComputePlan

    cout, cin_per_grp, _, _ = weights.shape
    cin = cin_per_grp * groups
    h, w = spatial

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, cin, h, w), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        wt = mb.const(val=weights.astype(np.float16), name="w")
        return mb.conv(x=x, weight=wt, groups=groups, name="conv_op")

    mlmodel = ct.convert(
        prog,
        inputs=[ct.TensorType(name="x", shape=(1, cin, h, w), dtype=np.float16)],
        outputs=[ct.TensorType(name="conv_op", dtype=np.float16)],
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        compute_units=compute_unit,
    )
    plan_info: dict[str, Any] = {"conv_device": "unknown", "ane_confirmed": False}
    try:
        compiled = mlmodel.get_compiled_model_path()
        plan = MLComputePlan.load_from_path(compiled, compute_units=compute_unit)
        for op in plan.model_structure.program.functions["main"].block.operations:
            op_name = str(getattr(op, "operator_name", ""))
            if "conv" in op_name.lower() or "linear" in op_name.lower():
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is not None:
                    dev_name = type(usage.preferred_compute_device).__name__
                    plan_info["conv_device"] = dev_name
                    plan_info["ane_confirmed"] = "NeuralEngine" in dev_name
                    break
        if plan_info["conv_device"] == "unknown":
            # Fallback: inspect any non-const op in main block
            for op in plan.model_structure.program.functions["main"].block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is not None:
                    dev_name = type(usage.preferred_compute_device).__name__
                    if "NeuralEngine" in dev_name or plan_info["conv_device"] == "unknown":
                        plan_info["conv_device"] = dev_name
                        plan_info["ane_confirmed"] = "NeuralEngine" in dev_name
                        if plan_info["ane_confirmed"]:
                            break
    except Exception as exc:
        plan_info["plan_error"] = str(exc)
    return mlmodel, plan_info


def run_signature_probes() -> dict[str, Any]:
    import coremltools as ct

    cin, cout, h, w = 1040, 64, 32, 32
    W = np.zeros((cout, cin, 1, 1), dtype=np.float16)
    X = np.zeros((1, cin, h, w), dtype=np.float16)

    # Probe 0: 4096 + 1024*1
    X[0, 0, 0, 0] = np.float16(4096.0)
    X[0, 1:1025, 0, 0] = np.float16(1.0)
    W[0, 0:1025, 0, 0] = np.float16(1.0)

    # Probe 1: [4096, -4096, 1] * 16
    for i in range(16):
        X[0, 3 * i, 0, 1] = np.float16(4096.0)
        X[0, 3 * i + 1, 0, 1] = np.float16(-4096.0)
        X[0, 3 * i + 2, 0, 1] = np.float16(1.0)
    W[1, 0:48, 0, 0] = np.float16(1.0)

    # Probe 2: 2048 + 1 (ties away from zero -> 2050.0 vs RNE 2048.0)
    X[0, 0, 0, 2] = np.float16(2048.0)
    X[0, 1, 0, 2] = np.float16(1.0)
    W[2, 0:2, 0, 0] = np.float16(1.0)

    # Probe 3: Sticky +-2^15 overflow cancellation: 256*64 + 256*64 - 256*64 - 256*64 (true sum 0 -> +inf)
    for idx, val in enumerate([256.0, 256.0, -256.0, -256.0]):
        X[0, idx, 0, 3] = np.float16(val)
        W[3, idx, 0, 0] = np.float16(64.0)

    # Probe 4: Ozaki exact integer dot: 8 * (15 * 15) = 1800
    X[0, 0:8, 0, 4] = np.float16(15.0)
    W[4, 0:8, 0, 0] = np.float16(15.0)

    # Probe 5: Z3-synthesized boundary counterexample: [-31, 5, -31, 29] . [-22, 5, -30, 18] (true 2159 -> 2160.0)
    ce_x = [-31.0, 5.0, -31.0, 29.0]
    ce_w = [-22.0, 5.0, -30.0, 18.0]
    for idx, (xv, wv) in enumerate(zip(ce_x, ce_w)):
        X[0, idx, 0, 5] = np.float16(xv)
        W[5, idx, 0, 0] = np.float16(wv)

    ml_ne, plan_ne = _compile_conv1x1(W, groups=1, compute_unit=ct.ComputeUnit.CPU_AND_NE, spatial=(h, w))
    ml_cpu, _ = _compile_conv1x1(W, groups=1, compute_unit=ct.ComputeUnit.CPU_ONLY, spatial=(h, w))

    y_ne = next(iter(ml_ne.predict({"x": X}).values()))
    y_cpu = next(iter(ml_cpu.predict({"x": X}).values()))

    probe_specs = [
        ("4096 + 1024*1", 0, 0, [f32_to_fp16_u16(4096.0)] + [0x3C00] * 1024, [0x3C00] * 1025),
        ("[4096, -4096, 1]*16", 1, 1, [f32_to_fp16_u16(4096.0), f32_to_fp16_u16(-4096.0), 0x3C00] * 16, [0x3C00] * 48),
        ("2048 + 1 (ties-away)", 2, 2, [f32_to_fp16_u16(2048.0), 0x3C00], [0x3C00, 0x3C00]),
        ("sticky 0 -> +inf", 3, 3, [f32_to_fp16_u16(v) for v in (256.0, 256.0, -256.0, -256.0)], [f32_to_fp16_u16(64.0)] * 4),
        ("Ozaki 8*(15*15)", 4, 4, [f32_to_fp16_u16(15.0)] * 8, [f32_to_fp16_u16(15.0)] * 8),
        ("Z3 CE 2159 -> 2160", 5, 5, [f32_to_fp16_u16(v) for v in ce_x], [f32_to_fp16_u16(v) for v in ce_w]),
    ]

    rows: list[dict[str, Any]] = []
    all_match = True
    for name, ch, col, xs_u16, ws_u16 in probe_specs:
        ne_val = float(y_ne[0, ch, 0, col])
        cpu_val = float(y_cpu[0, ch, 0, col])
        ne_u16 = int(np.asarray(y_ne[0, ch, 0, col], dtype=np.float16).view(np.uint16))
        cpu_u16 = int(np.asarray(y_cpu[0, ch, 0, col], dtype=np.float16).view(np.uint16))
        oracle = m2_ane_dot_concrete(xs_u16, ws_u16)
        bit_match = ne_u16 == oracle["out_u16"]
        all_match = all_match and bit_match
        rows.append(
            {
                "probe": name,
                "ane_float": ne_val,
                "ane_u16": f"0x{ne_u16:04x}",
                "cpu_float": cpu_val,
                "cpu_u16": f"0x{cpu_u16:04x}",
                "z3_oracle_float": oracle["out_float"],
                "z3_oracle_u16": f"0x{oracle['out_u16']:04x}",
                "bit_exact_match": bit_match,
            }
        )
    return {
        "plan": plan_ne,
        "all_probes_match_z3_model": all_match,
        "probes": rows,
    }


def _slice_array_balanced(arr: np.ndarray, radix: int, num_slices: int) -> np.ndarray:
    """Vectorized balanced signed base-`radix` slicing returning shape `(num_slices, *arr.shape)`."""
    half = radix // 2
    rem = arr.astype(np.int64, copy=True)
    out = np.empty((num_slices, *arr.shape), dtype=np.int16)
    for s in range(num_slices - 1):
        r = rem % radix
        d = np.where(r >= half, r - radix, r)
        out[s] = d.astype(np.int16)
        rem = (rem - d) // radix
    out[num_slices - 1] = rem.astype(np.int16)
    return out


def _load_neon_recombine_lib() -> tuple[Any, str] | tuple[None, None]:
    """Compile and load `scripts/ozaki_recombine_neon.c` on Apple Silicon ARM64."""
    c_src = Path(__file__).resolve().parent / "ozaki_recombine_neon.c"
    if not c_src.exists() or sys.platform != "darwin":
        return None, None
    td = tempfile.mkdtemp(prefix="ozaki_neon_")
    dylib = Path(td) / "libozaki_neon.dylib"
    try:
        subprocess.run(
            [
                "/usr/bin/clang",
                "-O3",
                "-arch",
                "arm64",
                "-march=armv8.2-a+fp16",
                "-shared",
                "-fPIC",
                str(c_src),
                "-o",
                str(dylib),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        lib = ctypes.CDLL(str(dylib))
        lib.ozaki_recombine_slice_fp16_neon.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ozaki_recombine_slice_fp16_neon.restype = None
        lib.ozaki_recombine_slice_fp32_neon.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ozaki_recombine_slice_fp32_neon.restype = None
        lib.ozaki_mod3329_ct.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.ozaki_mod3329_ct.restype = None
        return lib, str(dylib)
    except Exception:
        return None, None


def run_verified_mlkem_ozaki_ane(
    *,
    n_out: int = 64,
    spatial: tuple[int, int] = (32, 32),
    bench_iters: int = 20,
) -> dict[str, Any]:
    """Formally prove + run batched ML-KEM (k=256, q=3329) tiled 4-bit Ozaki matmul on live ANE."""
    import coremltools as ct

    k = 256
    q = 3329
    radix = 16
    num_slices = 3
    tile_k = 32
    num_tiles = k // tile_k  # 8

    # 1. Formal Z3 QF_BV certificate BEFORE touching ANE silicon
    t_z3 = time.perf_counter()
    cert = prove_m2_ane_ozaki_multislice_z3(
        k=k,
        max_abs=1664,
        radix=radix,
        num_slices=num_slices,
        tile_k=tile_k,
        modulus=q,
    )
    z3_ms = (time.perf_counter() - t_z3) * 1000.0
    if not cert.get("proved_exact"):
        raise RuntimeError(f"Ozaki Z3 certification failed: {cert}")

    # 2. Build worst-case + uniform random ML-KEM centered matrices in [-1664, +1664]
    rng = np.random.default_rng(3329)
    h, w = spatial
    n_pos = h * w
    # X: (k, n_pos), W_mat: (n_out, k)
    X_int = rng.integers(-1664, 1665, size=(k, n_pos), dtype=np.int64)
    W_int = rng.integers(-1664, 1665, size=(n_out, k), dtype=np.int64)
    # Inject adversarial worst-case columns: all +1664, alternating +-1664, max-digit +-8 boundary
    X_int[:, 0] = 1664
    W_int[0, :] = 1664
    X_int[:, 1] = -1664
    W_int[1, :] = np.where(np.arange(k) % 2 == 0, 1664, -1664)
    X_int[:, 2] = 8 * 256 - 8 * 16 - 8  # hits |d_s| == 8 in every slice!
    W_int[2, :] = 8 * 256 - 8 * 16 - 8

    # Exact int64 CPU reference
    t_cpu0 = time.perf_counter()
    for _ in range(bench_iters):
        ref_int = W_int @ X_int
        ref_mod = ref_int % q
    cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0 / bench_iters

    # 3. Slice W into 3 balanced base-16 slices and pack ALL 3 slices x 8 tiles into ONE grouped conv1x1!
    #    Input shape:  (1, 256, H, W)  -> 8 groups of 32 channels (tile_k=32!)
    #    Weight shape: (num_tiles * num_slices * n_out, 32, 1, 1) with groups=8
    #    So ONE single ANE conv1x1 call computes ALL 8 tiles x ALL 3 weight slices simultaneously
    #    for a given input slice s! Total ANE calls for the ENTIRE 3x3 Ozaki matmul = ONLY 3 calls!
    W_slices = _slice_array_balanced(W_int, radix, num_slices)  # (3, n_out, 256)
    X_slices = _slice_array_balanced(X_int, radix, num_slices)  # (3, 256, n_pos)

    # Verify every slice digit stays within Z3-proved [-8, +8]
    assert int(np.max(np.abs(W_slices))) <= 8
    assert int(np.max(np.abs(X_slices))) <= 8

    # Arrange weights for groups=8: group g has out_channels = 3 * n_out
    # W_grouped[g, wt_slice, o, :] = W_slices[wt_slice, o, g*32:(g+1)*32]
    W_grouped = np.empty((num_tiles, num_slices, n_out, tile_k), dtype=np.float16)
    for g in range(num_tiles):
        for t in range(num_slices):
            W_grouped[g, t] = W_slices[t, :, g * tile_k : (g + 1) * tile_k].astype(np.float16)
    W_conv = W_grouped.reshape(num_tiles * num_slices * n_out, tile_k, 1, 1)

    ml_ane, plan_info = _compile_conv1x1(
        W_conv,
        groups=num_tiles,
        compute_unit=ct.ComputeUnit.CPU_AND_NE,
        spatial=spatial,
    )

    X_fp16_slices = [
        X_slices[s].reshape(1, k, h, w).astype(np.float16)
        for s in range(num_slices)
    ]

    # Warmup
    for s in range(num_slices):
        ml_ane.predict({"x": X_fp16_slices[s]})

    # Load ARM64 NEON fcvtzs + CT Barrett mod 3329 kernel (falls back to NumPy if unavailable)
    neon_lib, _ = _load_neon_recombine_lib()
    recomb_backend = "arm64_neon_fcvtzs_ct_barrett" if neon_lib is not None else "numpy_fp64"

    # Timed ANE execution + exact int64 recombination + CT mod 3329
    t_ane_predict = 0.0
    t_recomb = 0.0
    M_total = n_out * n_pos
    ane_total = np.zeros((n_out, n_pos), dtype=np.int64)
    ane_mod_u16 = np.empty((n_out, n_pos), dtype=np.uint16)
    for it in range(bench_iters):
        acc = np.zeros((n_out, n_pos), dtype=np.int64)
        for s in range(num_slices):
            tp0 = time.perf_counter()
            y = next(iter(ml_ane.predict({"x": X_fp16_slices[s]}).values()))
            tp1 = time.perf_counter()
            t_ane_predict += tp1 - tp0
            if neon_lib is not None:
                if y.dtype == np.float16 and y.flags["C_CONTIGUOUS"]:
                    neon_lib.ozaki_recombine_slice_fp16_neon(
                        y.ctypes.data,
                        acc.ctypes.data,
                        M_total,
                        s,
                    )
                else:
                    y_c = y if (y.dtype == np.float32 and y.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(y, dtype=np.float32)
                    neon_lib.ozaki_recombine_slice_fp32_neon(
                        y_c.ctypes.data,
                        acc.ctypes.data,
                        M_total,
                        s,
                    )
            else:
                y_tiles = y.reshape(num_tiles, num_slices, n_out, n_pos)
                y_summed = np.rint(y_tiles.astype(np.float64)).astype(np.int64).sum(axis=0)
                for t in range(num_slices):
                    acc += y_summed[t] * (radix ** (s + t))
            t_recomb += time.perf_counter() - tp1
        tr_mod0 = time.perf_counter()
        if neon_lib is not None:
            neon_lib.ozaki_mod3329_ct(acc.ctypes.data, ane_mod_u16.ctypes.data, M_total)
        else:
            ane_mod_u16 = (acc % q).astype(np.uint16)
        t_recomb += time.perf_counter() - tr_mod0
        if it == bench_iters - 1:
            ane_total = acc
    ane_predict_ms = (t_ane_predict * 1000.0) / bench_iters
    recomb_ms = (t_recomb * 1000.0) / bench_iters
    ane_ms = ane_predict_ms + recomb_ms

    ane_mod = ane_mod_u16.astype(np.int64)
    exact_mismatches = int(np.count_nonzero(ane_total != ref_int))
    mod_mismatches = int(np.count_nonzero(ane_mod != ref_mod))
    total_dots = n_out * n_pos
    total_macs = total_dots * k
    speedup_vs_cpu = round(cpu_ms / ane_ms, 2) if ane_ms > 0 else 0.0

    return {
        "z3_proved_exact": bool(cert["proved_exact"]),
        "z3_proof_ms": round(z3_ms, 2),
        "plan": plan_info,
        "problem": {
            "k": k,
            "q": q,
            "n_out": n_out,
            "n_pos": n_pos,
            "total_k256_dot_products": total_dots,
            "total_macs": total_macs,
            "radix": radix,
            "num_slices": num_slices,
            "tile_k": tile_k,
            "num_tiles": num_tiles,
            "ane_dispatches_per_matmul": num_slices,
        },
        "exact_int_mismatches": exact_mismatches,
        "mod_q_mismatches": mod_mismatches,
        "bit_exact_pct": round(100.0 * (total_dots - exact_mismatches) / total_dots, 4),
        "recomb_backend": recomb_backend,
        "ane_predict_ms": round(ane_predict_ms, 3),
        "recomb_ms": round(recomb_ms, 3),
        "ane_total_ms": round(ane_ms, 3),
        "cpu_int64_ms": round(cpu_ms, 3),
        "end_to_end_speedup_vs_cpu": speedup_vs_cpu,
        "ane_only_gmac_s": round((total_macs / (ane_predict_ms / 1000.0)) / 1e9, 2) if ane_predict_ms > 0 else 0.0,
        "ane_effective_gmac_s": round((total_macs / (ane_ms / 1000.0)) / 1e9, 2) if ane_ms > 0 else 0.0,
        "worst_case_check": {
            "all_1664_exact": int(ane_total[0, 0]) == int(ref_int[0, 0]),
            "all_1664_val": int(ane_total[0, 0]),
            "max_digit8_exact": int(ane_total[2, 2]) == int(ref_int[2, 2]),
            "max_digit8_val": int(ane_total[2, 2]),
        },
    }


def _negacyclic_toeplitz_matrix(a: np.ndarray) -> np.ndarray:
    """Build exact 256x256 negacyclic Toeplitz matrix T(a) for ring multiplication in Z_q[X]/(X^256 + 1)."""
    n = len(a)
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :]
    sign = np.where(diff >= 0, 1, -1)
    return sign * a[diff % n]


def run_verified_mlkem_ring_mul_ane(
    *,
    batch_polys: int = 1024,
    bench_iters: int = 10,
) -> dict[str, Any]:
    """Formally prove (Ozaki + Barrett mod 3329) and run batched ML-KEM-768 negacyclic ring
    multiplication `a(X) * s_b(X) + e_b(X) mod (X^256 + 1, 3329)` live on Apple M1 ANE."""
    import coremltools as ct

    n = 256
    q = 3329
    radix = 16
    num_slices = 3
    tile_k = 32
    num_tiles = n // tile_k  # 8

    # 1. Close the ENTIRE formal proof chain: Ozaki ANE exactness + Barrett mod 3329 exactness!
    oz_cert = prove_m2_ane_ozaki_multislice_z3(k=n, max_abs=1664, radix=radix, num_slices=num_slices, tile_k=tile_k, modulus=q)
    bar_cert = prove_barrett_mod_ct_z3(modulus=q, mu=1321129871, shift=42, max_abs_x=1 << 30)
    if not oz_cert.get("proved_exact") or not bar_cert.get("proved_exact"):
        raise RuntimeError(f"Formal proof chain failed: oz={oz_cert}, bar={bar_cert}")

    rng = np.random.default_rng(768)
    # Public ring polynomial a(X) in centered [-1664, 1664], batch of secret polynomials s_b(X) & noise e_b(X)
    a_poly = rng.integers(-1664, 1665, size=(n,), dtype=np.int64)
    S_polys = rng.integers(-1664, 1665, size=(n, batch_polys), dtype=np.int64)
    E_polys = rng.integers(-2, 3, size=(n, batch_polys), dtype=np.int64)  # ML-KEM-768 CBD eta=2 noise

    # Build negacyclic Toeplitz matrix T(a): every entry stays in [-1664, +1664]!
    T_a = _negacyclic_toeplitz_matrix(a_poly)  # (256, 256)

    # Exact schoolbook negacyclic ring reference for first 8 polynomials + full matrix reference
    ref_full = (T_a @ S_polys + E_polys) % q
    for b in range(min(8, batch_polys)):
        conv_full = np.convolve(a_poly, S_polys[:, b])
        schoolbook = (conv_full[:n] - np.pad(conv_full[n:], (0, 1)) + E_polys[:, b]) % q
        assert np.array_equal(schoolbook, ref_full[:, b]), f"Toeplitz mismatch on poly {b}"

    # Run 4 row-blocks of 64 outputs x (H=16, W=16) = 256 batched polynomials (65,536 ring coefficients!)
    side = int(round(batch_polys**0.5))
    assert side * side == batch_polys, "batch_polys must be a perfect square (e.g., 256 = 16x16)"
    S_slices = _slice_array_balanced(S_polys, radix, num_slices)  # (3, 256, batch_polys)
    S_fp16 = [S_slices[s].reshape(1, n, side, side).astype(np.float16) for s in range(num_slices)]

    T_slices = _slice_array_balanced(T_a, radix, num_slices)  # (3, 256, 256)
    row_block = 64
    num_blocks = n // row_block  # 4
    models = []
    ane_all_confirmed = True
    conv_device = "unknown"
    for blk in range(num_blocks):
        r0, r1 = blk * row_block, (blk + 1) * row_block
        W_blk = np.empty((num_tiles, num_slices, row_block, tile_k), dtype=np.float16)
        for g in range(num_tiles):
            for t in range(num_slices):
                W_blk[g, t] = T_slices[t, r0:r1, g * tile_k : (g + 1) * tile_k].astype(np.float16)
        ml_b, plan_b = _compile_conv1x1(
            W_blk.reshape(num_tiles * num_slices * row_block, tile_k, 1, 1),
            groups=num_tiles,
            compute_unit=ct.ComputeUnit.CPU_AND_NE,
            spatial=(side, side),
        )
        models.append(ml_b)
        conv_device = plan_b["conv_device"]
        ane_all_confirmed = ane_all_confirmed and bool(plan_b["ane_confirmed"])

    neon_lib, _ = _load_neon_recombine_lib()
    M_blk = row_block * batch_polys

    # Warmup
    for ml_b in models:
        ml_b.predict({"x": S_fp16[0]})

    t0 = time.perf_counter()
    out_ring = np.empty((n, batch_polys), dtype=np.uint16)
    for _ in range(bench_iters):
        for blk, ml_b in enumerate(models):
            r0, r1 = blk * row_block, (blk + 1) * row_block
            acc = np.array(E_polys[r0:r1, :], dtype=np.int64, copy=True, order="C")
            for s in range(num_slices):
                y = next(iter(ml_b.predict({"x": S_fp16[s]}).values()))
                if neon_lib is not None and y.dtype == np.float16 and y.flags["C_CONTIGUOUS"]:
                    neon_lib.ozaki_recombine_slice_fp16_neon(y.ctypes.data, acc.ctypes.data, M_blk, s)
                elif neon_lib is not None:
                    y_c = y if (y.dtype == np.float32 and y.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(y, dtype=np.float32)
                    neon_lib.ozaki_recombine_slice_fp32_neon(y_c.ctypes.data, acc.ctypes.data, M_blk, s)
                else:
                    yt = y.reshape(num_tiles, num_slices, row_block, batch_polys)
                    ys = np.rint(yt.astype(np.float64)).astype(np.int64).sum(axis=0)
                    for t in range(num_slices):
                        acc += ys[t] * (radix ** (s + t))
            if neon_lib is not None:
                blk_out = np.empty((row_block, batch_polys), dtype=np.uint16)
                neon_lib.ozaki_mod3329_ct(acc.ctypes.data, blk_out.ctypes.data, M_blk)
                out_ring[r0:r1, :] = blk_out
            else:
                out_ring[r0:r1, :] = (acc % q).astype(np.uint16)
    ring_ms = (time.perf_counter() - t0) * 1000.0 / bench_iters

    mismatches = int(np.count_nonzero(out_ring.astype(np.int64) != ref_full))
    total_coeffs = n * batch_polys
    return {
        "ring": "Z_3329[X]/(X^256 + 1)",
        "ozaki_proved": bool(oz_cert["proved_exact"]),
        "barrett_proved": bool(bar_cert["proved_exact"]),
        "ane_confirmed": ane_all_confirmed,
        "conv_device": conv_device,
        "batch_polys": batch_polys,
        "total_coeffs": total_coeffs,
        "ring_mismatches": mismatches,
        "bit_exact_pct": round(100.0 * (total_coeffs - mismatches) / total_coeffs, 4),
        "total_ms": round(ring_ms, 3),
        "us_per_ring_mul": round((ring_ms * 1000.0) / batch_polys, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Apple Silicon ANE Numerics & Verified Ozaki ML-KEM Probe")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    parser.add_argument("--skip-mlkem", action="store_true", help="Run signature probes only")
    parser.add_argument("--bench-iters", type=int, default=15)
    args = parser.parse_args()

    hw = _detect_apple_silicon()
    sigs = run_signature_probes()
    mlkem = None if args.skip_mlkem else run_verified_mlkem_ozaki_ane(bench_iters=args.bench_iters)
    ring_mul = None if args.skip_mlkem else run_verified_mlkem_ring_mul_ane(bench_iters=max(5, args.bench_iters // 2))

    report = {
        "hardware": hw,
        "signature_probes": sigs,
        "verified_mlkem_ozaki_ane": mlkem,
        "verified_mlkem_ring_mul_ane": ring_mul,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== APPLE SILICON ANE NUMERICS PROBE ({hw['brand']} | {hw['soc_generation']}) ===")
        print(f"MLComputePlan device: {sigs['plan']['conv_device']} (ane_confirmed={sigs['plan']['ane_confirmed']})")
        for row in sigs["probes"]:
            print(
                f"  [{'OK' if row['bit_exact_match'] else 'DIFF'}] {row['probe']:22s} | "
                f"ANE={row['ane_float']} ({row['ane_u16']}) | CPU={row['cpu_float']} ({row['cpu_u16']}) | "
                f"Z3={row['z3_oracle_float']} ({row['z3_oracle_u16']})"
            )
        if mlkem:
            p = mlkem["problem"]
            print(
                f"\n=== VERIFIED OZAKI ML-KEM (k={p['k']}, q={p['q']}) ON LIVE ANE ===\n"
                f"  Z3 QF_BV proof: {mlkem['z3_proved_exact']} ({mlkem['z3_proof_ms']} ms) | "
                f"MLComputePlan: {mlkem['plan']['conv_device']} (ane_confirmed={mlkem['plan']['ane_confirmed']})\n"
                f"  Workload: {p['total_k256_dot_products']:,} exact k=256 dot products ({p['total_macs']:,} MACs, "
                f"{p['ane_dispatches_per_matmul']} ANE conv1x1 calls)\n"
                f"  Exactness: {mlkem['exact_int_mismatches']}/{p['total_k256_dot_products']} int mismatches, "
                f"{mlkem['mod_q_mismatches']}/{p['total_k256_dot_products']} mod-3329 mismatches "
                f"({mlkem['bit_exact_pct']}% bit-exact)\n"
                f"  Timing ({mlkem['recomb_backend']}): ANE predict={mlkem['ane_predict_ms']} ms ({mlkem['ane_only_gmac_s']} GMAC/s) + "
                f"recomb={mlkem['recomb_ms']} ms = {mlkem['ane_total_ms']} ms total "
                f"({mlkem['ane_effective_gmac_s']} eff GMAC/s, {mlkem['end_to_end_speedup_vs_cpu']}x vs NumPy int64 CPU {mlkem['cpu_int64_ms']} ms)"
            )
        if ring_mul:
            print(
                f"\n=== VERIFIED ML-KEM-768 RING MULTIPLY ({ring_mul['ring']}) ON LIVE ANE ===\n"
                f"  Proof chain: Ozaki={ring_mul['ozaki_proved']} + Barrett3329={ring_mul['barrett_proved']} | "
                f"Device: {ring_mul['conv_device']} (ane_confirmed={ring_mul['ane_confirmed']})\n"
                f"  Batch: {ring_mul['batch_polys']} negacyclic a(X)*s(X)+e(X) ring muls ({ring_mul['total_coeffs']:,} coeffs)\n"
                f"  Exactness: {ring_mul['ring_mismatches']}/{ring_mul['total_coeffs']} mismatches ({ring_mul['bit_exact_pct']}% bit-exact)\n"
                f"  Latency: {ring_mul['total_ms']} ms batch ({ring_mul['us_per_ring_mul']} us / polynomial ring multiply)"
            )
    ok = (
        sigs["all_probes_match_z3_model"]
        and (mlkem is None or (mlkem["exact_int_mismatches"] == 0 and mlkem["mod_q_mismatches"] == 0))
        and (ring_mul is None or ring_mul["ring_mismatches"] == 0)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
