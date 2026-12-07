"""Unit, M1 silicon soundness, and Bitwuzla dual-solver tests for `verifier/sci_fp_z3.py` (`./anc sci-audit`)."""

from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import z3

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.diff_oracle import M1DiffOracle, is_apple_silicon_oracle_supported
from verifier.sci_fp_z3 import (
    _fp_is_nan_bits,
    check_scientific_spec_z3,
    compile_c_to_macho,
    diff_symbols_z3,
    f32_to_u32,
    f64_to_u64,
    lift_arm64_fp_cfg,
    parse_macho_sci_obj,
)


def test_sci_fp_z3_tcb_isolation():
    """`verifier/sci_fp_z3.py` must import zero compiler/optimizer/eval modules."""
    src = (ROOT / "verifier" / "sci_fp_z3.py").read_text()
    tree = ast.parse(src)
    forbidden = ("anc_opt", "cryptogate", "mlx_compiler", "eval", "mlx")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden), f"Forbidden from-import: {node.module}"


def _eval_lifted_concrete(
    sym,
    fp_vals: list[int],
    gpr_vals: list[int],
    *,
    fp_width: int = 64,
    ret_type: str = "f64",
) -> int:
    v_in = [z3.ZeroExt(128 - fp_width, z3.BitVecVal(b & ((1 << fp_width) - 1), fp_width)) for b in fp_vals]
    x_in = [z3.BitVecVal(g & 0xFFFFFFFFFFFFFFFF, 64) for g in gpr_vals]
    fp_ax: dict[str, z3.ExprRef] = {}
    fp_cache: dict[tuple[int, int], z3.ExprRef] = {}
    out_e, _ = lift_arm64_fp_cfg(sym, v_in, x_in, ret_type=ret_type, fp_axioms=fp_ax, fp_bv_cache=fp_cache)
    s = z3.Solver()
    for ax in fp_ax.values():
        s.add(ax)
    ret_w = 64 if ret_type in ("f64", "i64", "u64") else 32
    rv = z3.BitVec("rv", ret_w)
    s.add(rv == out_e)
    assert s.check() == z3.sat
    return int(s.model().evaluate(rv, model_completion=True).as_long())


@pytest.mark.skipif(not is_apple_silicon_oracle_supported(), reason="Requires Apple Silicon M1/M2+ MAP_JIT oracle")
def test_scalar_fp_lifter_soundness_against_live_m1_silicon():
    """Verify Z3 lifting matches real Apple Silicon M1 bit-for-bit across IEEE-754 edge cases."""
    c_src = r"""
#include <stdint.h>
double k_fma(double a, double b, double c) { return __builtin_fma(a, b, c); }
double k_fnmul(double a, double b) { return -(a * b); }
double k_clamp(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}
int32_t k_fcvtzs_i32(double x) { return (int32_t)x; }
uint32_t k_fcvtzu_u32(double x) { return (uint32_t)x; }
int64_t k_fcvtzs_i64(double x) { return (int64_t)x; }
double k_scvtf_i64(int64_t n) { return (double)n; }
int32_t k_in_unit_fccmp(double x) { return (x >= 0.0 && x <= 1.0) ? 1 : 0; }
double k_branch_nan(double x) {
    if (x != x) return 42.0;
    if (x < 0.0) return -x;
    return x + 1.0;
}
"""
    edge_f64 = [
        0x0000000000000000,  # +0.0
        0x8000000000000000,  # -0.0
        f64_to_u64(0.5),
        f64_to_u64(-0.5),
        f64_to_u64(1.0),
        f64_to_u64(-1.0),
        f64_to_u64(2147483647.5),
        f64_to_u64(2147483648.0),
        f64_to_u64(-2147483648.0),
        f64_to_u64(-2147483649.0),
        f64_to_u64(4294967296.0),
        f64_to_u64(9223372036854775808.0),
        f64_to_u64(-9223372036854775808.0),
        0x0000000000000001,  # min subnormal
        0x7FF0000000000000,  # +Inf
        0xFFF0000000000000,  # -Inf
        0x7FF8000000000000,  # +qNaN
        0xFFF8000000000001,  # -qNaN payload
    ]

    with tempfile.TemporaryDirectory() as td:
        obj = compile_c_to_macho(c_src, ["-O2"], Path(td) / "sound.o")
        syms = {s.name: s for s in parse_macho_sci_obj(obj)}
        with M1DiffOracle() as oracle:
            # 1. FP->Int conversions (`fcvtzs` / `fcvtzu`) across NaN, Inf, saturation boundaries
            for sym_name, ret_t in [
                ("_k_fcvtzs_i32", "i32"),
                ("_k_fcvtzu_u32", "u32"),
                ("_k_fcvtzs_i64", "i64"),
                ("_k_in_unit_fccmp", "i32"),
            ]:
                sym = syms[sym_name]
                mask = 0xFFFFFFFF if ret_t in ("i32", "u32") else 0xFFFFFFFFFFFFFFFF
                for xb in edge_f64:
                    z3_out = _eval_lifted_concrete(sym, [xb], [], ret_type=ret_t) & mask
                    m1 = oracle.execute(sym.raw, v=[xb], has_ret=True)
                    assert m1.ok and not m1.crashed
                    m1_out = m1.x[0] & mask
                    assert z3_out == m1_out, f"{sym_name}({xb:#x}): z3={z3_out:#x} != m1={m1_out:#x}"

            # 2. Int->FP (`scvtf`) across 64-bit extremes (including > 2^53 rounding)
            sym_sc = syms["_k_scvtf_i64"]
            for gi in [0, 1, -1, (1 << 53) + 1, (1 << 53) + 3, (1 << 63) - 1, 1 << 63]:
                g_u64 = gi & 0xFFFFFFFFFFFFFFFF
                z3_out = _eval_lifted_concrete(sym_sc, [], [g_u64], ret_type="f64")
                m1 = oracle.execute(sym_sc.raw, x=[g_u64], has_ret=True)
                assert m1.ok and (m1.v[0] & 0xFFFFFFFFFFFFFFFF) == z3_out

            # 3. FP->FP kernels (`fmadd`, `fnmul`, `fcsel`, branched `if (isnan)` + constant)
            for sym_name, vecs in [
                ("_k_fma", [(f64_to_u64(1.5), f64_to_u64(-2.0), f64_to_u64(3.0)), (0x8000000000000000, 0x0, 0x8000000000000000), (0x7FF8000000000000, f64_to_u64(1.0), f64_to_u64(2.0))]),
                ("_k_fnmul", [(0x0, 0x0), (0x8000000000000000, 0x0), (f64_to_u64(2.5), f64_to_u64(-4.0)), (0x7FF8000000000000, f64_to_u64(1.0))]),
                ("_k_clamp", [(f64_to_u64(-5.0), f64_to_u64(0.0), f64_to_u64(1.0)), (0x7FF8000000000000, f64_to_u64(0.0), f64_to_u64(1.0))]),
                ("_k_branch_nan", [(0x7FF8000000000000,), (f64_to_u64(-3.5),), (f64_to_u64(2.5),), (0x8000000000000000,)]),
            ]:
                sym = syms[sym_name]
                for args_t in vecs:
                    z3_out = _eval_lifted_concrete(sym, list(args_t), [], ret_type="f64")
                    m1 = oracle.execute(sym.raw, v=list(args_t), has_ret=True)
                    assert m1.ok and not m1.crashed
                    m1_out = m1.v[0] & 0xFFFFFFFFFFFFFFFF
                    if _fp_is_nan_bits(z3_out, 64) and _fp_is_nan_bits(m1_out, 64):
                        continue
                    assert z3_out == m1_out, f"{sym_name}{args_t}: z3={z3_out:#x} != m1={m1_out:#x}"


def test_check_spec_synthesizes_real_scientific_bugs():
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 1. Asymmetric `a < b ? a : b` fails BOTH `nan_propagates` and `symmetric_2`
        o_min = compile_c_to_macho("double my_min(double a, double b) { return a < b ? a : b; }", ["-O2"], tdp / "min.o")
        s_min = parse_macho_sci_obj(o_min)[0]
        r_nan = check_scientific_spec_z3(s_min, "nan_propagates", n_fp_args=2, confirm_m1=True)
        assert r_nan["verdict"] == "spec_violated_sat"
        assert not r_nan["ok"]
        if is_apple_silicon_oracle_supported():
            assert r_nan["witness"]["m1_silicon"]["confirmed"] is True

        r_sym = check_scientific_spec_z3(s_min, "symmetric_2", n_fp_args=2, confirm_m1=True)
        assert r_sym["verdict"] == "spec_violated_sat"

        # 2. Naive `sqrt(x*x + y*y)` overflows for finite inputs (f64 w/ Bitwuzla; f32 fallback on Z3-only hosts)
        has_bw = shutil.which("bitwuzla") is not None
        if has_bw:
            o_hyp = compile_c_to_macho(
                "double naive_hypot(double x, double y) { return __builtin_sqrt(x*x + y*y); }", ["-O2"], tdp / "hyp.o"
            )
            s_hyp = parse_macho_sci_obj(o_hyp)[0]
            r_hyp = check_scientific_spec_z3(s_hyp, "finite_on_bounded", n_fp_args=2, bound=1e200, confirm_m1=True)
        else:
            o_hyp = compile_c_to_macho(
                "float naive_hypot_f32(float x, float y) { return __builtin_sqrtf(x*x + y*y); }", ["-O2"], tdp / "hyp32.o"
            )
            s_hyp = parse_macho_sci_obj(o_hyp)[0]
            r_hyp = check_scientific_spec_z3(
                s_hyp, "finite_on_bounded", n_fp_args=2, fp_width=32, ret_type="f32", bound=1e25, confirm_m1=True
            )
        assert r_hyp["verdict"] == "spec_violated_sat"
        assert r_hyp["witness"]["output_smt"]["kind"] == "+inf"
        if is_apple_silicon_oracle_supported():
            assert r_hyp["witness"]["m1_silicon"]["confirmed"] is True
            assert r_hyp["witness"]["m1_silicon"]["output"]["kind"] == "+inf"

        # 3. Direct `(int)x` bin cast silently maps NaN -> bin 0 on ARM64 (`fcvtzs`)
        o_bin = compile_c_to_macho("int bin_idx(double x) { return (int)x; }", ["-O2"], tdp / "bin.o")
        s_bin = parse_macho_sci_obj(o_bin)[0]
        r_bin = check_scientific_spec_z3(s_bin, "no_nan_to_zero_int", n_fp_args=1, ret_type="i32", confirm_m1=True)
        assert r_bin["verdict"] == "spec_violated_sat"
        assert r_bin["witness"]["fp_inputs"][0]["kind"] == "nan"


def test_check_spec_proves_safe_kernels_unsat_with_dual_solver():
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # Safe NaN-propagating min
        o_smin = compile_c_to_macho(
            "double safe_min(double a, double b) { return (a != a || b != b) ? (a + b) : (a < b ? a : b); }",
            ["-O2"],
            tdp / "smin.o",
        )
        s_smin = parse_macho_sci_obj(o_smin)[0]
        has_bw = shutil.which("bitwuzla") is not None
        r = check_scientific_spec_z3(
            s_smin,
            "nan_propagates",
            n_fp_args=2,
            emit_smt2_path=tdp / "smin.smt2",
            replay_bitwuzla=has_bw,
            strict_cert=has_bw,
        )
        assert r["ok"] is True
        assert r["verdict"] == "spec_proved_unsat"
        assert (tdp / "smin.smt2").exists()
        if has_bw:
            assert r["certificate"]["independent_solver_confirmed"] is True

        # Safe unit-interval clamp
        o_cl = compile_c_to_macho(
            "double clamp01(double x) { if (x != x) return x; if (x < 0.0) return 0.0; if (x > 1.0) return 1.0; return x; }",
            ["-O2"],
            tdp / "cl.o",
        )
        s_cl = parse_macho_sci_obj(o_cl)[0]
        r_cl = check_scientific_spec_z3(s_cl, "unit_interval", n_fp_args=1, replay_bitwuzla=has_bw)
        assert r_cl["ok"] is True
        assert r_cl["verdict"] == "spec_proved_unsat"


def test_diff_c_catches_fma_contraction_and_fast_math_nan_drop():
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 1. FMA contraction (`a*b + c`) differs between `-ffp-contract=off` and `-ffp-contract=fast`
        #    (nonlinear f32 QF_BVFP multiplication+FMA needs Bitwuzla for sub-second solving)
        if shutil.which("bitwuzla") is not None:
            fma_c = "float fma_test(float a, float b, float c) { return a * b + c; }"
            ref_o = compile_c_to_macho(fma_c, ["-O2", "-ffp-contract=off"], tdp / "ref_fma.o")
            tgt_o = compile_c_to_macho(fma_c, ["-O2", "-ffp-contract=fast"], tdp / "tgt_fma.o")
            res = diff_symbols_z3(
                parse_macho_sci_obj(ref_o)[0],
                parse_macho_sci_obj(tgt_o)[0],
                n_fp_args=3,
                fp_width=32,
                ret_type="f32",
                cmp_mode="ieee_val",
                finite_inputs_only=True,
                confirm_m1=True,
            )
            assert res["verdict"] == "divergence_witness_sat"
            if is_apple_silicon_oracle_supported():
                assert res["witness"]["m1_silicon"]["disagreement_confirmed"] is True

        # 2. `-O2` vs `-O3 -ffast-math` on `min(a, b)` drops NaN via `fminnm`
        min_c = "double min2(double a, double b) { return (a != a || b != b) ? (a + b) : (a < b ? a : b); }"
        ref2 = compile_c_to_macho(min_c, ["-O2", "-fno-fast-math"], tdp / "ref_m.o")
        tgt2 = compile_c_to_macho(min_c, ["-O3", "-ffast-math"], tdp / "tgt_m.o")
        res2 = diff_symbols_z3(
            parse_macho_sci_obj(ref2)[0],
            parse_macho_sci_obj(tgt2)[0],
            n_fp_args=2,
            fp_width=64,
            ret_type="f64",
            cmp_mode="ieee_val",
            confirm_m1=True,
        )
        assert res2["verdict"] == "divergence_witness_sat"
        if is_apple_silicon_oracle_supported():
            assert res2["witness"]["m1_silicon"]["disagreement_confirmed"] is True


def test_cli_and_mcp_sci_audit_integration():
    p = subprocess.run(
        [
            str(ROOT / "anc"),
            "sci-audit",
            "check-spec",
            "--c-code",
            "double my_abs(double x) { return __builtin_fabs(x); }",
            "--n-fp-args",
            "1",
            "--spec",
            "nonnegative",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True
    assert data["verdict"] == "spec_proved_unsat"

    from mlx_compiler.mcp_server import anc_sci_audit

    mcp_res = anc_sci_audit(
        mode="check-spec",
        c_code="double bad_min(double a, double b) { return a < b ? a : b; }",
        spec="nan_propagates",
        n_fp_args=2,
    )
    assert mcp_res["ok"] is False
    assert mcp_res["verdict"] == "spec_violated_sat"


def test_bridge_sci_audit_endpoint_and_flag_allowlist():
    import io
    from anc_opt.bridge_protocol import BRIDGE_PROTOCOL_VERSION
    from anc_opt.bridge_server import AncBridgeState, BRIDGE_METHODS, make_bridge_handler

    assert "sci_audit" in BRIDGE_METHODS
    state = AncBridgeState(session_token="test-sci-token")
    handler_cls = make_bridge_handler(state)

    def _call(body: dict, req_id: str) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8")
        headers = {
            "Host": "127.0.0.1:8765",
            "Content-Type": "application/json",
            "Content-Length": str(len(raw)),
            "X-ANC-Token": "test-sci-token",
            "X-ANC-Protocol": BRIDGE_PROTOCOL_VERSION,
            "X-ANC-Catalog-SHA256": state.handshake.catalog_sha256,
            "X-ANC-Request-ID": req_id,
        }
        buf = io.BytesIO()
        h = handler_cls.__new__(handler_cls)
        h.path = "/sci-audit"
        h.headers = headers
        h.rfile = io.BytesIO(raw)
        h.wfile = buf
        h.request_version = "HTTP/1.1"
        h.client_address = ("127.0.0.1", 55555)
        h.close_connection = True
        status_holder: list[int] = []

        def _send_resp(code, message=None):
            status_holder.append(int(code))

        h.send_response = _send_resp
        h.send_header = lambda k, v: None
        h.end_headers = lambda: None
        h.do_POST()
        return status_holder[0], json.loads(buf.getvalue().decode("utf-8"))

    # 1. Disallowed compiler flag must be rejected with HTTP 400
    st_bad, body_bad = _call(
        {
            "mode": "check-spec",
            "c_code": "double f(double x) { return x; }",
            "spec": "nonnegative",
            "flags": "-O2 -Xclang -load=/tmp/evil.so",
            "n_fp_args": 1,
        },
        "sci-bad-flag-1",
    )
    assert st_bad == 400
    assert body_bad["ok"] is False

    # 2. Valid `check-spec` runs isolated `sci_fp_z3.py` and synthesizes NaN counterexample
    st_ok, body_ok = _call(
        {
            "mode": "check-spec",
            "c_code": "double bad_min(double a, double b) { return a < b ? a : b; }",
            "spec": "nan_propagates",
            "flags": "-O2",
            "n_fp_args": 2,
        },
        "sci-valid-1",
    )
    assert st_ok == 200
    assert body_ok["ok"] is True
    assert body_ok["result"]["verdict"] == "spec_violated_sat"

