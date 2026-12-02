"""Tests for `verifier/ane_numerics_z3.py` (Apple Silicon M1/M2 ANE fixed-point MAC verifier).

Platform-independent `QF_BV` Z3 + Bitwuzla tests run on BOTH Linux (`ubuntu-latest`) and
macOS (`macos-15`):
  1. Bit-exact differential equivalence between the symbolic Z3 `QF_BV` M2/M1 fixed-point
     pipeline (`z3_m2_ane_dot`) and the concrete Python oracle (`m2_ane_dot_concrete`) across
     all corner cases (denormals, ties-away `2048+1->2050`, `4096+1024*1->5120`, sticky
     `+-2^15` overflow, `(+Inf)+(-Inf)->+0`, `-NaN->-Inf`, `0*Inf->+0`, bias-before-products).
  2. Sound 3-lemma O(1) inductive `QF_BV` Ozaki exact integer dot-product proofs for
     `k=8 (|x,w|<=15)`, `k=32 (|x,w|<=8)`, and `k=256 (|x,w|<=2, |w|<=4)` — plus independent
     `bitwuzla` SMT2 certificate replay when installed.
  3. Concrete Z3 counterexample synthesis past `2048` (`k=4, |x,w|<=32`) and sticky-cancellation
     bug synthesis (`k=4`, exact sum `0` -> ANE `+Inf`), plus proof that `k=3` sticky cancellation
     with finite per-lane products is `UNSAT`.
  4. TCB isolation check confirming `verifier/ane_numerics_z3.py` imports zero compiler/optimizer code.
"""

from __future__ import annotations

import ast
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.ane_numerics_z3 import (
    ST_FIN,
    ST_POS_INF,
    ST_ZERO,
    f32_to_fp16_u16,
    find_m2_sticky_cancellation_bug_z3,
    int_to_fp16_u16,
    m1_ane_dot_concrete,
    m2_ane_dot_concrete,
    m2_ane_ozaki_dot_concrete,
    ozaki_reconstruct_int,
    ozaki_slice_int,
    prove_barrett_mod_ct_z3,
    prove_m2_ane_exact_integer_dot_z3,
    prove_m2_ane_ozaki_multislice_z3,
    prove_m2_integer_product_lemma_z3,
    prove_m2_output_exactness_lemma_z3,
    prove_ozaki_slicer_lemma_z3,
    z3_m2_ane_dot,
)


def _eval_z3_m2_dot(xs_u16: list[int], ws_u16: list[int], bias_u16: int = 0x0000) -> tuple[int, int, bool]:
    out_bv, _, st_bv, ovf_b = z3_m2_ane_dot(
        [z3.BitVecVal(x & 0xFFFF, 16) for x in xs_u16],
        [z3.BitVecVal(w & 0xFFFF, 16) for w in ws_u16],
        bias_u16=z3.BitVecVal(bias_u16 & 0xFFFF, 16) if (bias_u16 & 0x7FFF) != 0 else None,
    )
    return (
        z3.simplify(out_bv).as_long(),
        z3.simplify(st_bv).as_long(),
        bool(z3.is_true(z3.simplify(ovf_b))),
    )


def test_concrete_oracles_match_published_m1_and_m2_signatures():
    # 1. `4096 + 1024 * 1` -> M1 12-bit-window model: 5116.0; M2 fixed-point model: 5120.0 (0x6d00)
    xs_4096 = [f32_to_fp16_u16(4096.0)] + [0x3C00] * 1024
    ws_ones = [0x3C00] * 1025
    assert m1_ane_dot_concrete(xs_4096, ws_ones)["out_float"] == 5116.0
    m2_4096 = m2_ane_dot_concrete(xs_4096, ws_ones)
    assert m2_4096["out_float"] == 5120.0
    assert m2_4096["out_u16"] == 0x6D00

    # 2. `[4096, -4096, 1] * 16` -> M1 12-bit-window model: 4.0; M2 fixed-point model: 16.0 (0x4c00)
    xs_cancel = [f32_to_fp16_u16(4096.0), f32_to_fp16_u16(-4096.0), 0x3C00] * 16
    ws_cancel = [0x3C00] * 48
    assert m1_ane_dot_concrete(xs_cancel, ws_cancel)["out_float"] == 4.0
    m2_cancel = m2_ane_dot_concrete(xs_cancel, ws_cancel)
    assert m2_cancel["out_float"] == 16.0
    assert m2_cancel["out_u16"] == 0x4C00


def test_z3_qfbv_model_matches_concrete_oracle_on_all_corner_cases():
    cases = [
        # (xs_u16, ws_u16, bias_u16, expected_u16, expected_state)
        # Ties away from zero: 2048 + 1 -> 2050 (0x6801), NOT RNE 2048 (0x6800)
        ([f32_to_fp16_u16(2048.0), 0x3C00], [0x3C00, 0x3C00], 0x0000, 0x6801, ST_FIN),
        # Negative ties away: -2048 - 1 -> -2050 (0xe801)
        ([f32_to_fp16_u16(-2048.0), 0xBC00], [0x3C00, 0x3C00], 0x0000, 0xE801, ST_FIN),
        # Sticky +Inf overflow on running sum (256*64 + 256*64 - 256*64 - 256*64 = 0 -> +Inf)
        (
            [f32_to_fp16_u16(256.0), f32_to_fp16_u16(256.0), f32_to_fp16_u16(-256.0), f32_to_fp16_u16(-256.0)],
            [f32_to_fp16_u16(64.0)] * 4,
            0x0000,
            0x7C00,
            ST_POS_INF,
        ),
        # (+Inf) + (-Inf) -> +0 (ST_ZERO)
        (
            [f32_to_fp16_u16(256.0), f32_to_fp16_u16(-256.0)],
            [f32_to_fp16_u16(128.0), f32_to_fp16_u16(128.0)],
            0x0000,
            0x0000,
            ST_ZERO,
        ),
        # 0 * Inf -> +0
        ([0x0000], [0x7C00], 0x0000, 0x0000, ST_FIN),
        # -NaN acts as -Inf
        ([0xFE01], [0x3C00], 0x0000, 0xFC00, 2),
        # Denormal preserved: 2^-15 (0x0200) * 1.0 -> 2^-15 (exact 2 units on 2^-16 grid)
        ([0x0200], [0x3C00], 0x0000, 0x0200, ST_FIN),
        # Bias enters BEFORE products: bias=32768-16=32752 + 16 - 16 -> sticky +Inf!
        ([f32_to_fp16_u16(16.0), f32_to_fp16_u16(-16.0)], [0x3C00, 0x3C00], f32_to_fp16_u16(32752.0), 0x7C00, ST_POS_INF),
        # Exact Z3 counterexample verified on live Apple M1 ANE silicon: 2159 -> 2160.0 (0x6838)
        (
            [int_to_fp16_u16(v) for v in (-31, 5, -31, 29)],
            [int_to_fp16_u16(v) for v in (-22, 5, -30, 18)],
            0x0000,
            0x6838,
            ST_FIN,
        ),
    ]
    for xs, ws, bias, exp_u16, exp_st in cases:
        conc = m2_ane_dot_concrete(xs, ws, bias_u16=bias)
        z_u16, z_st, z_ovf = _eval_z3_m2_dot(xs, ws, bias_u16=bias)
        assert conc["out_u16"] == exp_u16, f"concrete mismatch: {conc} != 0x{exp_u16:04x}"
        assert conc["state"] == exp_st
        assert z_u16 == conc["out_u16"], f"Z3 vs concrete u16 mismatch: 0x{z_u16:04x} != 0x{conc['out_u16']:04x}"
        assert z_st == conc["state"]
        assert z_ovf == conc["overflowed"]


def test_ozaki_exact_integer_dot_3lemma_inductive_proofs_and_bitwuzla_replay():
    # Prove bit-level Lemmas 1 & 3 + O(1) inductive Lemma 2 for k=8, k=32, and ML-KEM k=256!
    lem1 = prove_m2_integer_product_lemma_z3(15, 15, return_smt2=True)
    lem3 = prove_m2_output_exactness_lemma_z3(2048, return_smt2=True)
    assert lem1["proved"] is True
    assert lem3["proved"] is True

    for k, bx, bw in [(8, 15, 15), (32, 8, 8), (256, 2, 4)]:
        res = prove_m2_ane_exact_integer_dot_z3(k=k, max_abs_x=bx, max_abs_w=bw, return_smt2=True)
        assert res["proved_exact"] is True, res
        assert res["proof_method"] == "3_lemma_inductive_qfbv"
        assert res["smt2"]

        if shutil.which("bitwuzla"):
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / f"ozaki_k{k}.smt2"
                smt = res["smt2"]
                f.write_text(smt if "(check-sat)" in smt else smt + "(check-sat)\n")
                out = subprocess.run(["bitwuzla", str(f)], capture_output=True, text=True, check=True)
                assert out.stdout.strip() == "unsat"


def test_ozaki_boundary_counterexample_and_sticky_cancellation_synthesis():
    # Beyond 2048: Z3 synthesizes a real rounding counterexample and concrete oracle reproduces it!
    ce = prove_m2_ane_exact_integer_dot_z3(k=4, max_abs_x=32, max_abs_w=32)
    assert ce["proved_exact"] is False
    assert ce["status"] == "counterexample_found"
    c = ce["counterexample"]
    assert abs(c["exact_math_sum"]) > 2048
    assert c["m2_ane_float"] != float(c["exact_math_sum"])

    # Sticky cancellation: k=3 is mathematically impossible (UNSAT), k=4 synthesizes exact 0 -> +Inf!
    w3 = find_m2_sticky_cancellation_bug_z3(k=3)
    assert w3["found"] is False and w3["status"] == "unsat"

    w4 = find_m2_sticky_cancellation_bug_z3(k=4)
    assert w4["found"] is True
    assert w4["exact_math_sum"] == 0
    assert math.isinf(w4["m2_ane_out"]) and w4["m2_ane_out"] > 0
    assert w4["m2_ane_u16"] == "0x7c00"


def test_ozaki_multislice_mlkem_q3329_prover_and_concrete_parity():
    import random

    # 1. Prove ML-KEM (k=256, q=3329, centered |x|<=1664) tiled 4-bit Ozaki:
    #    radix=16, num_slices=3, tile_k=32 -> hits exact 32*8*8 = 2048 boundary (9 slice pairs x 8 tiles)
    res_tiled = prove_m2_ane_ozaki_multislice_z3(
        k=256,
        max_abs=1664,
        radix=16,
        num_slices=3,
        tile_k=32,
        modulus=3329,
        return_smt2=True,
    )
    assert res_tiled["proved_exact"] is True, res_tiled
    assert res_tiled["max_slice_tile_dot"] == 2048
    assert res_tiled["num_tiles"] == 8
    assert res_tiled["slice_pairs"] == 9
    assert res_tiled["i64_recombination_proved"] is True

    # 2. Prove ML-KEM (k=256, q=3329) untiled 2-bit Ozaki:
    #    radix=4, num_slices=6, tile_k=256 -> 256*2*2 = 1024 <= 2048 (single-pass per slice pair!)
    res_untiled = prove_m2_ane_ozaki_multislice_z3(
        k=256,
        max_abs=1664,
        radix=4,
        num_slices=6,
        tile_k=256,
        modulus=3329,
        return_smt2=True,
    )
    assert res_untiled["proved_exact"] is True, res_untiled
    assert res_untiled["max_slice_tile_dot"] == 1024
    assert res_untiled["num_tiles"] == 1

    # Independent Bitwuzla replay of all 3 SMT2 obligations if installed
    if shutil.which("bitwuzla"):
        with tempfile.TemporaryDirectory() as td:
            for tag, smt in [
                ("slicer", res_tiled["smt2_slicer"]),
                ("ane_tile", res_tiled["smt2_ane_tile"]),
                ("recomb", res_tiled["smt2_recombination"]),
            ]:
                assert smt
                f = Path(td) / f"mlkem_{tag}.smt2"
                f.write_text(smt if "(check-sat)" in smt else smt + "(check-sat)\n")
                out = subprocess.run(["bitwuzla", str(f)], capture_output=True, text=True, check=True)
                assert out.stdout.strip() == "unsat", f"Bitwuzla failed on {tag}: {out.stdout}"

    # 3. Negative checks: insufficient slices must be refuted with a concrete counterexample
    bad_slice = prove_ozaki_slicer_lemma_z3(max_abs=1664, radix=16, num_slices=2, max_digit=8)
    assert bad_slice["proved"] is False
    assert bad_slice["counterexample"] is not None

    # 4. Concrete differential test over ML-KEM worst-case + random centered vectors mod 3329
    rng = random.Random(3329)
    for xs, ws in [
        ([1664] * 256, [1664] * 256),
        ([-1664 if i % 2 else 1664 for i in range(256)], [1664] * 256),
        ([rng.randint(-1664, 1664) for _ in range(256)], [rng.randint(-1664, 1664) for _ in range(256)]),
    ]:
        for x in xs[:8]:
            assert ozaki_reconstruct_int(ozaki_slice_int(x, 16, 3), 16) == x
        r16 = m2_ane_ozaki_dot_concrete(xs, ws, radix=16, num_slices=3, tile_k=32, modulus=3329)
        assert r16["bit_exact"] is True and r16["mod_exact"] is True, r16
        r4 = m2_ane_ozaki_dot_concrete(xs, ws, radix=4, num_slices=6, tile_k=256, modulus=3329)
        assert r4["bit_exact"] is True and r4["mod_exact"] is True, r4


def test_barrett_mod3329_ct_z3_bitwuzla_and_compiled_arm64_ct():
    """Close the end-to-end ML-KEM formal proof chain: Barrett mod 3329 exactness + compiled ARM64 CT."""
    # 1. Prove exactness across all 2.15B signed integers |x| <= 2^30 (covers ML-KEM max 708,837,376)
    res = prove_barrett_mod_ct_z3(modulus=3329, mu=1321129871, shift=42, max_abs_x=1 << 30, return_smt2=True)
    assert res["proved_exact"] is True, res
    assert res["domain_cardinality"] == (2 * (1 << 30) + 1)

    if shutil.which("bitwuzla") and res.get("smt2"):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "barrett3329_bv.smt2"
            smt = res["smt2"]
            p.write_text(smt if "(check-sat)" in smt else smt + "(check-sat)\n")
            out = subprocess.run(["bitwuzla", str(p)], capture_output=True, text=True, check=True)
            assert out.stdout.strip() == "unsat"

    # 2. Negative test: corrupted Barrett multiplier (delta_mu ~ 10,000 > 2^(42-30)) must be refuted
    bad = prove_barrett_mod_ct_z3(modulus=3329, mu=1321120000, shift=42, max_abs_x=1 << 30)
    assert bad["proved_exact"] is False
    assert bad["counterexample"] is not None

    # 3. Compile `ozaki_mod3329_scalar_ct` with Clang -O3 (Mach-O on macOS, ELF64 on Linux)
    #    and verify the emitted ARM64 machine code is 2-safety constant-time (zero branches / zero div)
    from anc_opt.elf_rewriter import parse_elf_obj
    from anc_opt.macho_rewriter import parse_macho_obj
    from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3
    from verifier.toolchain import find_clang

    c_src = (
        "#include <stdint.h>\n"
        "uint16_t ozaki_mod3329_scalar_ct(int64_t x) {\n"
        "    const int64_t q = 3329;\n"
        "    const int64_t mu = 1321129871LL;\n"
        "    int64_t quot = (x * mu) >> 42;\n"
        "    int64_t r = x - quot * q;\n"
        "    int64_t neg_mask = r >> 63;\n"
        "    r += q & neg_mask;\n"
        "    int64_t ge_mask = ~((r - q) >> 63);\n"
        "    r -= q & ge_mask;\n"
        "    neg_mask = r >> 63;\n"
        "    r += q & neg_mask;\n"
        "    return (uint16_t)r;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        c_p = Path(td) / "barrett.c"
        o_p = Path(td) / "barrett.o"
        c_p.write_text(c_src)
        target = "arm64-apple-darwin" if sys.platform == "darwin" else "aarch64-unknown-linux-gnu"
        subprocess.run(
            [find_clang(), f"--target={target}", "-ffreestanding", "-O3", "-c", str(c_p), "-o", str(o_p)],
            check=True,
        )
        syms = parse_macho_obj(o_p) if sys.platform == "darwin" else parse_elf_obj(o_p)
        sym = next(s for s in syms if "ozaki_mod3329_scalar_ct" in s.name)
        ct = prove_cfg_relational_ct_z3(sym.raw, policy=CTPolicy.from_preset("abi_secret_all_args"), timeout_ms=5000)
        assert ct["ct_proved"] is True, ct


def test_ane_numerics_verifier_tcb_isolation():
    src = (ROOT / "verifier" / "ane_numerics_z3.py").read_text()
    tree = ast.parse(src)
    forbidden = {"anc_opt", "cryptogate", "mlx_compiler", "mlx", "coremltools"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
