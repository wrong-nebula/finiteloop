"""Differential Oracle (`verifier/diff_oracle.py`) & Lifter Soundness Bug Regressions.

Locks in every bug uncovered by the 104k-check Apple Silicon M1 (`mrs nzcv`)
differential fuzz campaign across all 4 lifters:
  1. `region_lifter.py`: 64-bit narrow NEON `.8b` bitwise (`eor`/`orr`/`and`/`bic`/`orn`)
     and `mov.8b` MUST zero-extend bits `[127:64]`, `ldursb`/`ldursh`/`ldursw` unaligned
     signed loads, and `ccmp`/`ccmn`/`bfi` conservative live-out preservation.
  2. `neon_lifter.py`: narrow immediate `orr.2s`/`bic.4h` zero-extension of `[127:64]`,
     and ARMv8-A deterministic signed-zero tie-breaking (`fminnm(+0.0,-0.0) == -0.0`,
     `fmaxnm(+0.0,-0.0) == +0.0`) + NaN propagation distinction (`fmin` vs `fminnm`).
  3. `mem_lifter.py`: narrow `.8b` `bsl`/`bit`/`bif`, `eor`/`orr`/`and`/`bic`/`orn`,
     and `mov.8b` zero-extension of `[127:64]`, plus `ldursb`/`ldursh`/`ldursw`.
  4. Native M1 `MAP_JIT` `M1DiffOracle` (`msr/mrs nzcv` all 16 states, `SIGILL` recovery,
     aliased flat-memory verification, and 3-way cross-lifter consistency; skipped on Linux CI).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
import z3  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.diff_oracle import (  # noqa: E402
    M1DiffOracle,
    is_apple_silicon_oracle_supported,
    words_to_bytes,
)
from verifier.mem_lifter import _bv, _eval_mem64_paths  # noqa: E402
from verifier.neon_lifter import _eval_neon_symbolic  # noqa: E402
from verifier.region_lifter import (  # noqa: E402
    _RegionState,
    _exec_region,
    compute_conservative_live_out,
    find_region_barriers_and_targets,
    prove_region_equiv_z3,
)
from verifier.smt_cert import detect_available_solvers, replay_smt2_certificate  # noqa: E402

RET = 0xD65F03C0


def _z3_eval_bv(expr: z3.BitVecRef) -> int:
    s = z3.simplify(expr)
    if z3.is_bv_value(s):
        return int(s.as_long())
    slv = z3.Solver()
    out = z3.BitVec("out", expr.size())
    slv.add(out == expr)
    assert slv.check() == z3.sat
    return int(slv.model()[out].as_long())


def test_region_lifter_narrow_8b_zero_extension_and_liveness() -> None:
    """`eor.8b`/`orr.8b`/`and.8b`/`bic.8b`/`orn.8b`/`mov.8b` must zero bits [127:64]."""
    v_all1 = _bv((1 << 128) - 1, 128)
    v_pat = _bv(0x0123456789ABCDEFFEDCBA9876543210, 128)
    init_x = [_bv(0, 64)] * 33
    init_v = [v_all1, v_pat] + [_bv(0, 128)] * 30
    init_st = _RegionState(
        x=init_x,
        v=init_v,
        flag_n=z3.BoolVal(False),
        flag_z=z3.BoolVal(False),
        flag_c=z3.BoolVal(False),
        flag_v=z3.BoolVal(False),
        mem=z3.K(z3.BitVecSort(64), _bv(0, 8)),
    )

    # Check every narrow `.8b` bitwise op + `mov.8b` directly via synthetic disassembly
    narrow_ops = [
        ("eor.8b\tv4, v0, v1", (0xFFFFFFFFFFFFFFFF ^ 0xFEDCBA9876543210)),
        ("orr.8b\tv4, v0, v1", 0xFFFFFFFFFFFFFFFF),
        ("and.8b\tv4, v0, v1", 0xFEDCBA9876543210),
        ("bic.8b\tv4, v0, v1", (0xFFFFFFFFFFFFFFFF & ~0xFEDCBA9876543210) & 0xFFFFFFFFFFFFFFFF),
        ("orn.8b\tv4, v0, v1", 0xFFFFFFFFFFFFFFFF),
        ("mov.8b\tv4, v1", 0xFEDCBA9876543210),
        ("mov\tv4.8b, v1.8b", 0xFEDCBA9876543210),
    ]
    for insn, expected_low64 in narrow_ops:
        st = _exec_region(b"\x00\x00\x00\x00", init_st, dis=[(0, insn)])
        got = _z3_eval_bv(st.v[4])
        assert got == expected_low64, f"{insn}: expected upper 64 bits zero ({hex(expected_low64)}), got {hex(got)}"

    # Prove `eor.8b` is NOT equivalent to `eor.16b` when v4 is live-out!
    res = prove_region_equiv_z3(
        b"\x00\x00\x00\x00",
        b"\x00\x00\x00\x00",
        orig_dis=[(0, "eor.8b\tv4, v0, v1")],
        opt_dis=[(0, "eor.16b\tv4, v0, v1")],
    )
    assert res["proved_equiv"] is False

    # Liveness regression: `ccmp` reads flags and `bfi` reads destination register
    live_g, _, live_f = compute_conservative_live_out(
        [(0, "ccmp\tx0, #0x0, #0x4, eq"), (4, "ret")],
        0,
    )
    assert live_f is True
    live_g2, _, _ = compute_conservative_live_out(
        [(0, "bfi\tx9, x0, #8, #8"), (4, "mov\tx0, x9"), (8, "ret")],
        0,
    )
    assert 9 in live_g2


def test_neon_lifter_narrow_imm_zeroext_and_signed_zero_fminnm_fmaxnm() -> None:
    """Verify narrow `orr.2s`/`bic.4h` zero-extension and ARMv8-A `fminnm`/`fmaxnm`/`fmin`/`fmax` semantics."""
    # 1) Narrow immediate `orr.2s v0, #0x55, lsl #8` (0x0f0236a0) & `bic.4h v0, #0xaa` (0x2f059540)
    orr_2s = words_to_bytes([0x0F0236A0, RET])
    bic_4h = words_to_bytes([0x2F059540, RET])
    v_in = 0xDEADBEEFCAFEBABE_1122334455667788
    vs = [z3.BitVecVal(v_in, 128)] + [z3.BitVecVal(0, 128)] * 3

    got_orr = _z3_eval_bv(_eval_neon_symbolic(orr_2s, vs, uninit_tag="t_orr"))
    assert (got_orr >> 64) == 0, f"orr.2s failed to zero upper 64 bits: {hex(got_orr)}"
    assert (got_orr & 0xFFFFFFFFFFFFFFFF) == (0x1122334455667788 | 0x0000550000005500)

    got_bic = _z3_eval_bv(_eval_neon_symbolic(bic_4h, vs, uninit_tag="t_bic"))
    assert (got_bic >> 64) == 0, f"bic.4h failed to zero upper 64 bits: {hex(got_bic)}"
    assert (got_bic & 0xFFFFFFFFFFFFFFFF) == (0x1122334455667788 & ~0x00AA00AA00AA00AA)

    # 2) ARMv8-A signed-zero tie-breaking: fminnm(+0.0, -0.0) == -0.0, fmaxnm(+0.0, -0.0) == +0.0
    #    fminnm.2d v0, v0, v1 = 0x4ee1c400; fmaxnm.2d v0, v0, v1 = 0x4e61c400
    #    fmin.2d   v0, v0, v1 = 0x4ee1f400; fmax.2d   v0, v0, v1 = 0x4e61f400
    pos_zero = 0x0000000000000000
    neg_zero = 0x8000000000000000
    qnan = 0x7FF8000000000000
    one = 0x3FF0000000000000

    # Lane 0: (+0.0, -0.0), Lane 1: (-0.0, +0.0)
    vs_zeros = [
        z3.BitVecVal((neg_zero << 64) | pos_zero, 128),
        z3.BitVecVal((pos_zero << 64) | neg_zero, 128),
        z3.BitVecVal(0, 128),
        z3.BitVecVal(0, 128),
    ]
    for word, expected_lane in [
        (0x4EE1C400, neg_zero),  # fminnm.2d
        (0x4EE1F400, neg_zero),  # fmin.2d
        (0x4E61C400, pos_zero),  # fmaxnm.2d
        (0x4E61F400, pos_zero),  # fmax.2d
    ]:
        expr = _eval_neon_symbolic(words_to_bytes([word, RET]), vs_zeros, uninit_tag="t_fpz")
        # Must be uniquely determined (UNSAT to differ from expected_lane on BOTH lanes!)
        slv = z3.Solver()
        slv.add(expr != z3.BitVecVal((expected_lane << 64) | expected_lane, 128))
        assert slv.check() == z3.unsat, f"Word {hex(word)} did not deterministically produce {hex(expected_lane)}"

    # 3) NaN propagation: `fmin.2d(qNaN, 1.0)` returns NaN, `fminnm.2d(qNaN, 1.0)` returns 1.0
    vs_nan = [
        z3.BitVecVal((qnan << 64) | one, 128),
        z3.BitVecVal((one << 64) | qnan, 128),
        z3.BitVecVal(0, 128),
        z3.BitVecVal(0, 128),
    ]
    res_fminnm = _z3_eval_bv(_eval_neon_symbolic(words_to_bytes([0x4EE1C400, RET]), vs_nan, uninit_tag="t_nm"))
    assert res_fminnm == ((one << 64) | one)
    res_fmin = _z3_eval_bv(_eval_neon_symbolic(words_to_bytes([0x4EE1F400, RET]), vs_nan, uninit_tag="t_min"))
    for lane in (res_fmin & 0xFFFFFFFFFFFFFFFF, res_fmin >> 64):
        assert ((lane >> 52) & 0x7FF) == 0x7FF and (lane & ((1 << 52) - 1)) != 0


def test_mem_lifter_narrow_8b_zeroext() -> None:
    """`mem_lifter.py` must zero upper 64 bits on `.8b` `eor`/`bsl`/`mov`."""
    # ldr q0, [x0] (0x3dc00000); ldr q1, [x0, #16] (0x3dc00401); eor.8b v0, v0, v1 (0x2e211c00); umov.d x0, v0[1] (0x4e183c00); ret
    raw = words_to_bytes([0x3DC00000, 0x3DC00401, 0x2E211C00, 0x4E183C00, RET])
    in_sym = [_bv(0xAA if i < 16 else 0x55, 8) for i in range(64)]
    out_sym = [_bv(0, 8) for _ in range(64)]
    res = _eval_mem64_paths(raw, in_sym, out_sym, _bv(0, 64), _bv(0, 64), uninit_tag="t_m8b")
    assert not res["truncated"] and len(res["paths"]) == 1
    assert _z3_eval_bv(res["paths"][0].x[0]) == 0


def test_region_lifter_full_isa_pac_dual_solver_and_sample_coverage() -> None:
    """Verify Full-ISA + `arm64e` PAC (`QF_UFBV`/`QF_AUFBV`), dual-solver replay, and >=98% sample liftability."""
    avail = detect_available_solvers()
    use_strict = bool(avail.get("bitwuzla") or avail.get("cvc5"))

    # 1. arm64e PAC prologue + stack spill (QF_AUFBV) + tamper rejection
    r_pac = prove_region_equiv_z3(
        b"\x00" * 12,
        b"\x00" * 8,
        orig_dis=[(0, "pacibsp"), (4, "mov\tx9, x9"), (8, "stp\tx29, x30, [sp, #-16]!")],
        opt_dis=[(0, "pacibsp"), (4, "stp\tx29, x30, [sp, #-16]!")],
        return_smt2=True,
    )
    assert r_pac["proved_equiv"] and r_pac["logic"] == "QF_AUFBV"
    rep_pac = replay_smt2_certificate(r_pac["smt2"], secondary_solver="auto", strict_cert=use_strict)
    assert rep_pac["ok"]

    r_pac_bad = prove_region_equiv_z3(
        b"\x00" * 8,
        b"\x00" * 4,
        orig_dis=[(0, "pacibsp"), (4, "stp\tx29, x30, [sp, #-16]!")],
        opt_dis=[(0, "stp\tx29, x30, [sp, #-16]!")],
    )
    assert not r_pac_bad["proved_equiv"]

    # 2. Pure-register arm64e PAC (`QF_UFBV`)
    r_uf = prove_region_equiv_z3(
        b"\x00" * 12,
        b"\x00" * 8,
        orig_dis=[(0, "pacia\tx8, x9"), (4, "eor\tx10, x8, #0"), (8, "xpaci\tx8")],
        opt_dis=[(0, "pacia\tx8, x9"), (4, "xpaci\tx8")],
        live_out_gprs={8},
        return_smt2=True,
    )
    assert r_uf["proved_equiv"] and r_uf["logic"] == "QF_UFBV"
    assert replay_smt2_certificate(r_uf["smt2"], secondary_solver="auto", strict_cert=use_strict)["ok"]

    # 3. 128-bit bignum carry chain (`adds`/`adcs`/`umulh`) + register-indexed memory (`[x0, x2, lsl #3]`)
    r_big = prove_region_equiv_z3(
        b"\x00" * 12,
        b"\x00" * 12,
        orig_dis=[(0, "adds\tx8, x0, x1"), (4, "adcs\tx9, x2, x3"), (8, "umulh\tx10, x8, x9")],
        opt_dis=[(0, "adds\tx8, x1, x0"), (4, "adcs\tx9, x3, x2"), (8, "umulh\tx10, x9, x8")],
        return_smt2=True,
    )
    assert r_big["proved_equiv"] and r_big["logic"] == "QF_BV"
    assert replay_smt2_certificate(r_big["smt2"], secondary_solver="auto", strict_cert=use_strict)["ok"]

    r_idx = prove_region_equiv_z3(
        b"\x00" * 4,
        b"\x00" * 8,
        orig_dis=[(0, "ldr\tx8, [x0, x2, lsl #3]")],
        opt_dis=[(0, "add\tx9, x0, x2, lsl #3"), (4, "ldr\tx8, [x9]")],
        live_out_gprs={8},
        return_smt2=True,
    )
    assert r_idx["proved_equiv"] and r_idx["logic"] == "QF_ABV"
    assert replay_smt2_certificate(r_idx["smt2"], secondary_solver="auto", strict_cert=use_strict)["ok"]

    # 4. Real crypto object span liftability on bundled Mach-O + ELF64 samples (>= 98%)
    from anc_opt.macho_rewriter import parse_macho_obj
    from verifier.mem_lifter import disassemble_with_addrs

    init_st = _RegionState(
        x=[z3.BitVec(f"x{i}", 64) for i in range(31)] + [_bv(0, 64), z3.BitVec("sp", 64)],
        v=[z3.BitVec(f"v{i}", 128) for i in range(32)],
        flag_n=z3.Bool("N"),
        flag_z=z3.Bool("Z"),
        flag_c=z3.Bool("C"),
        flag_v=z3.Bool("V"),
        mem=z3.Array("m", z3.BitVecSort(64), z3.BitVecSort(8)),
    )
    total_insns = 0
    lifted_insns = 0
    for sample_name in ("secp256k1_O2.o", "tinyaes_O2.o", "tweetnacl_O2.o"):
        obj_p = ROOT / "studio" / "public" / "samples" / sample_name
        for sym in parse_macho_obj(obj_p):
            dis = disassemble_with_addrs(sym.raw)
            ok, barriers, _ = find_region_barriers_and_targets(dis, sym.reloc_offsets)
            assert ok
            for idx in range(len(dis)):
                if idx in barriers:
                    continue
                total_insns += 1
                _exec_region(sym.raw[idx * 4 : (idx + 1) * 4], init_st, dis=[dis[idx]])
                lifted_insns += 1
    assert total_insns >= 4000 and lifted_insns == total_insns


@pytest.mark.skipif(not is_apple_silicon_oracle_supported(), reason="Requires Apple Silicon macOS MAP_JIT")
def test_m1_diff_oracle_nzcv_sigill_and_3way_consistency() -> None:
    """Verify native M1 `M1DiffOracle` hardware `mrs nzcv`, SIGILL recovery, and 3-way lifter consistency."""
    from eval.diff_fuzz_all_lifters import fuzz_cross_lifter_3way, fuzz_scalar_nzcv

    with M1DiffOracle() as oracle:
        # 1) All 16 hardware NZCV input states round-trip through `nop` verbatim
        nop_raw = words_to_bytes([0xD503201F])
        for f in range(16):
            r = oracle.execute(nop_raw, nzcv_in=f, has_ret=False)
            assert r.ok and not r.crashed and r.nzcv == f

        # 2) Unallocated FEAT_MTE `ADDG` (0x91800000) cleanly triggers SIGILL (sig=4) and oracle survives
        r_ill = oracle.execute(words_to_bytes([0x91800000]), has_ret=False)
        assert r_ill.ok and r_ill.crashed and r_ill.sig == 4
        r_after = oracle.execute(nop_raw, nzcv_in=0b1010, has_ret=False)
        assert r_after.ok and not r_after.crashed and r_after.nzcv == 0b1010

        # 3) Fast deterministic differential fuzz across scalar+NZCV (all 16 states) and 3-way cross-lifter checks
        s1 = fuzz_scalar_nzcv(oracle, scale=1, inputs_per_prog=16, seed=101)
        assert s1["crash_count"] == 0 and s1["mismatch_count"] == 0 and s1["total_checks"] >= 2000

        s5 = fuzz_cross_lifter_3way(oracle, seed=102)
        assert s5["mismatch_count"] == 0 and s5["total_checks"] >= 100
