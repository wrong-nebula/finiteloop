"""Tests for Bounded SESE Acyclic CFG Diamond Lifter & Branchless CT Rewrite (`#5`).

Covers:
  1. Static SESE validator fail-closed invariants (loops, interior entry, exterior exit, relocs, calls).
  2. Memory-updating 128-bit NEON `cswap16` (`cbz` -> `bsl.16b`) `QF_ABV` proof (zero aliasing
     assumptions) + tamper rejection + dual-solver `Z3 + Bitwuzla --strict-cert` replay.
  3. End-to-end relocation-bearing Mach-O `.o` hardening:
     - `verifier.relational_ct` catches secret-dependent branches in original `.o`
     - `anc_opt.diamond_ct` rewrites consecutive SESE diamonds to branchless `csel`/`cneg`
     - Clean-room `verifier/recheck_obj.py --require-ct --strict-cert` certifies `VERIFIED_EQUIV`
     - Tampering with the branchless patch is rejected by `recheck_obj.py` (exit 2)
     - Native M1 silicon `M1DiffOracle` verifies bit-for-bit equivalence on macOS arm64
  4. Strict TCB isolation for `verifier.sese_diamond` and `verifier.recheck_obj`.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.diamond_ct import rewrite_symbol_sese_diamonds_ct  # noqa: E402
from anc_opt.macho_rewriter import parse_macho_obj  # noqa: E402
from verifier.diff_oracle import M1DiffOracle, is_apple_silicon_oracle_supported  # noqa: E402
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3  # noqa: E402
from verifier.sese_diamond import (  # noqa: E402
    prove_sese_diamond_equiv_z3,
    split_sese_subregions,
    validate_sese_region,
)
from verifier.smt_cert import detect_available_solvers, replay_smt2_certificate  # noqa: E402


def _strict_replay(smt2: str) -> None:
    avail = detect_available_solvers()
    use_strict = bool(avail.get("bitwuzla") or avail.get("cvc5"))
    rep = replay_smt2_certificate(smt2, secondary_solver="auto", strict_cert=use_strict)
    assert rep["ok"] is True, rep
    if use_strict:
        assert rep["independent_solver_confirmed"] is True


def test_sese_validator_fail_closed_invariants() -> None:
    """Reject backward loops, interior external jumps, exterior exits, relocs, and calls."""
    # 1) Backward branch (loop) rejected
    loop_dis = [(0x0, "subs\tx8, x8, #0x1"), (0x4, "b.ne\t0x0")]
    v_loop = validate_sese_region(loop_dis, 0, 2)
    assert not v_loop.ok and "backward" in v_loop.reason

    # 2) External jump into interior of `[1, 4)` rejected
    ext_in = [
        (0x0, "cbz\tx9, 0x8"),
        (0x4, "cbz\tx2, 0xc"),
        (0x8, "add\tx8, x0, x1"),
        (0xC, "ret"),
    ]
    v_ext = validate_sese_region(ext_in, 1, 3)
    assert not v_ext.ok and "external_branch_into_interior" in v_ext.reason

    # 3) Branch exiting past `end` rejected
    exit_past = [
        (0x0, "cbz\tx2, 0xc"),
        (0x4, "add\tx8, x0, x1"),
        (0x8, "add\tx8, x8, #0x1"),
        (0xC, "ret"),
    ]
    v_past = validate_sese_region(exit_past, 0, 2)
    assert not v_past.ok and "exits_past_sese_end" in v_past.reason

    # 4) Relocation inside region rejected
    valid_diamond = [
        (0x0, "cbz\tw2, 0xc"),
        (0x4, "add\tx8, x0, x1"),
        (0x8, "b\t0x10"),
        (0xC, "sub\tx8, x0, x1"),
    ]
    assert validate_sese_region(valid_diamond, 0, 4).ok is True
    assert validate_sese_region(valid_diamond, 0, 4, reloc_indices={1}).ok is False

    # 5) Consecutive diamonds split cleanly at SESE cut-point
    two_diamonds = [
        (0x0, "cbz\tw2, 0xc"),
        (0x4, "add\tx8, x0, x1"),
        (0x8, "b\t0x10"),
        (0xC, "sub\tx8, x0, x1"),
        (0x10, "tbz\tw3, #0x0, 0x18"),
        (0x14, "neg\tx8, x8"),
    ]
    two_branchless = [
        (0x0, "add\tx16, x0, x1"),
        (0x4, "sub\tx17, x0, x1"),
        (0x8, "cmp\tw2, #0x0"),
        (0xC, "csel\tx8, x16, x17, ne"),
        (0x10, "tst\tx3, #0x1"),
        (0x14, "cneg\tx8, x8, ne"),
    ]
    assert split_sese_subregions(two_diamonds, two_branchless, 0, 6) == [(0, 4), (4, 6)]


def test_sese_diamond_neon_bsl_cswap16_flat_mem_and_tamper() -> None:
    """Prove 128-bit memory-updating `cswap16` (`cbz` -> `bsl.16b`) under unrestricted flat memory (`QF_ABV`)."""
    cswap_orig = [
        (0x0, "cbz\tw2, 0x14"),
        (0x4, "ldr\tq0, [x0]"),
        (0x8, "ldr\tq1, [x1]"),
        (0xC, "str\tq1, [x0]"),
        (0x10, "str\tq0, [x1]"),
    ]
    cswap_ct = [
        (0x0, "cmp\tw2, #0x0"),
        (0x4, "csetm\tw8, ne"),
        (0x8, "dup.4s\tv2, w8"),
        (0xC, "ldr\tq0, [x0]"),
        (0x10, "ldr\tq1, [x1]"),
        (0x14, "mov.16b\tv3, v2"),
        (0x18, "bsl.16b\tv2, v1, v0"),
        (0x1C, "bsl.16b\tv3, v0, v1"),
        (0x20, "str\tq2, [x0]"),
        (0x24, "str\tq3, [x1]"),
    ]
    res_ok = prove_sese_diamond_equiv_z3(
        b"\x00" * 20,
        b"\x00" * 40,
        orig_dis=cswap_orig,
        opt_dis=cswap_ct,
        live_out_gprs=set(),
        live_out_vregs=set(),
        live_out_flags=False,
        return_smt2=True,
    )
    assert res_ok["proved_equiv"] is True
    assert res_ok["logic"] == "QF_ABV"
    assert res_ok["opt_branchless"] is True
    _strict_replay(res_ok["smt2"])

    # Inverted condition (`eq` instead of `ne`) MUST fail with counterexample
    cswap_bug = list(cswap_ct)
    cswap_bug[1] = (0x4, "csetm\tw8, eq")
    res_bad = prove_sese_diamond_equiv_z3(
        b"\x00" * 20,
        b"\x00" * 40,
        orig_dis=cswap_orig,
        opt_dis=cswap_bug,
        live_out_gprs=set(),
        live_out_vregs=set(),
        live_out_flags=False,
    )
    assert res_bad["proved_equiv"] is False
    assert res_bad["status"] == "sese_counterexample_found"


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Requires macOS arm64 clang")
def test_sese_diamond_reloc_obj_end_to_end_recheck_and_m1_silicon(tmp_path: Path) -> None:
    """End-to-end reloc-bearing Mach-O `.o` SESE diamond rewrite + clean-room `recheck_obj` + M1 silicon check."""
    asm = """
.text
.p2align 2
.globl _secret_branch_reloc_fn
_secret_branch_reloc_fn:
  stp x29, x30, [sp, #-16]!
  cbz w2, L_else
  add x8, x0, x1
  b L_join1
L_else:
  sub x8, x0, x1
L_join1:
  tbz x3, #0, L_join2
  neg x8, x8
L_join2:
  mov x0, x8
  bl _ext_sink
  ldp x29, x30, [sp], #16
  ret
"""
    env = dict(os.environ)
    if "DEVELOPER_DIR" not in env and Path("/Library/Developer/CommandLineTools").exists():
        env["DEVELOPER_DIR"] = "/Library/Developer/CommandLineTools"

    s_p = tmp_path / "reloc_diamond.s"
    orig_o = tmp_path / "orig.o"
    opt_o = tmp_path / "opt.o"
    tampered_o = tmp_path / "tampered.o"
    s_p.write_text(asm)
    subprocess.run(["/usr/bin/clang", "-arch", "arm64", "-c", str(s_p), "-o", str(orig_o)], check=True, env=env)

    sym = parse_macho_obj(orig_o)[0]
    assert sym.has_relocs
    reloc_rel = [r - sym.text_off for r in sym.reloc_offsets if 0 <= (r - sym.text_off) < len(sym.raw)]

    # 1) Relational CT flags the secret branch in original `.o`
    r_ct = prove_cfg_relational_ct_z3(sym.raw, policy=CTPolicy.from_preset("abi_secret_all_args"), reloc_offsets=reloc_rel)
    assert r_ct["ct_proved"] is False and r_ct["status"] == "ct_leak_found:branch_cond"

    # 2) Rewrite both SESE diamonds to branchless CT in-place
    avail = detect_available_solvers()
    use_strict = bool(avail.get("bitwuzla") or avail.get("cvc5"))
    rew = rewrite_symbol_sese_diamonds_ct(sym.raw, reloc_offsets=reloc_rel, strict_cert=use_strict)
    assert rew["patched"] is True and rew["patch_count"] == 2

    opt_buf = bytearray(orig_o.read_bytes())
    opt_buf[sym.file_off : sym.file_off + len(rew["raw"])] = rew["raw"]
    opt_o.write_bytes(bytes(opt_buf))

    # 3) Clean-room `recheck_obj.py --require-ct` (+ `--strict-cert`) verifies `VERIFIED_EQUIV`
    cmd = [sys.executable, str(ROOT / "verifier/recheck_obj.py"), str(orig_o), str(opt_o), "--require-ct", "--json"]
    if use_strict:
        cmd.append("--strict-cert")
    chk = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert chk.returncode == 0, f"{chk.stdout}\n{chk.stderr}"
    rep = json.loads(chk.stdout)
    assert rep["verified"] is True and rep["verdict"] == "VERIFIED_EQUIV"
    m0 = rep["modified_symbols"][0]
    assert m0["sese_diamonds_verified"] == 2
    assert m0["ct_static"] is True

    # 4) Tamper test: replace `cneg` with `nop` -> clean-room `recheck_obj` MUST reject (exit 2)
    bad_buf = bytearray(opt_buf)
    bad_buf[sym.file_off + 6 * 4 : sym.file_off + 7 * 4] = struct.pack("<I", 0xD503201F)
    tampered_o.write_bytes(bytes(bad_buf))
    chk_bad = subprocess.run(
        [sys.executable, str(ROOT / "verifier/recheck_obj.py"), str(orig_o), str(tampered_o), "--require-ct", "--json"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert chk_bad.returncode == 2
    assert json.loads(chk_bad.stdout)["verified"] is False

    # 5) Live M1 silicon equivalence check across both rewritten slices
    if is_apple_silicon_oracle_supported():
        with M1DiffOracle() as oracle:
            for p in rew["patches"]:
                s_i, e_i = p["start_idx"], p["end_idx"]
                o_sl = sym.raw[s_i * 4 : e_i * 4]
                n_sl = rew["raw"][s_i * 4 : e_i * 4]
                for x0, x1, x2, x3 in [
                    (0, 0, 0, 0),
                    (10, 3, 1, 0),
                    (10, 3, 0, 1),
                    (0x8000000000000000, 1, 1, 1),
                    (0xFFFFFFFFFFFFFFFF, 0x12345678, 0, 2),
                ]:
                    r1 = oracle.execute(o_sl, x=[x0, x1, x2, x3, 0, 0, 0, 0, 42], has_ret=False)
                    r2 = oracle.execute(n_sl, x=[x0, x1, x2, x3, 0, 0, 0, 0, 42], has_ret=False)
                    assert r1.ok and not r1.crashed and r2.ok and not r2.crashed
                    assert r1.x[8] == r2.x[8]


def test_sese_diamond_and_recheck_obj_tcb_isolation() -> None:
    """`verifier.sese_diamond` and `verifier.recheck_obj` must remain strictly TCB-isolated."""
    iso = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, verifier.sese_diamond, verifier.recheck_obj; "
                "bad = [m for m in sys.modules if m.startswith(('anc_opt', 'cryptogate', 'mlx_compiler', 'mlx'))]; "
                "assert not bad, f'TCB contaminated: {bad}'"
            ),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert iso.returncode == 0, iso.stderr
