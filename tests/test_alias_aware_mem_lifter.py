"""Tests for Direction #2: Alias-aware symbolic-base `verifier/mem_lifter.py` and `recheck_obj --alias-mode`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.arm64_asm_encoder import encode_arm64_asm
from verifier.mem_lifter import VALID_ALIAS_MODES, prove_mem64_equiv_z3
from verifier.recheck_obj import parse_obj_cleanroom, recheck_object_pair, replay_smt2_certificate


def test_alias_unsound_store_before_load_caught_by_all_alias_modes() -> None:
    """A store-before-load reorder passes `disjoint` but MUST be rejected under `partitions`, `same_or_disjoint`, and `any`."""
    base_swap = encode_arm64_asm(
        "ldr x8, [x0]\n"
        "ldr x9, [x0, #8]\n"
        "str x9, [x1]\n"
        "str x8, [x1, #8]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw
    bad_swap = encode_arm64_asm(
        "ldr x9, [x0, #8]\n"
        "str x9, [x1]\n"
        "ldr x8, [x0]\n"
        "str x8, [x1, #8]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw

    r_dis = prove_mem64_equiv_z3(base_swap, bad_swap, alias_mode="disjoint")
    assert r_dis["proved_equiv"] is True

    r_part = prove_mem64_equiv_z3(base_swap, bad_swap, alias_mode="partitions")
    assert r_part["proved_equiv"] is False
    assert r_part["failing_partition"] == "eq_01"

    r_sd = prove_mem64_equiv_z3(base_swap, bad_swap, alias_mode="same_or_disjoint")
    assert r_sd["proved_equiv"] is False
    assert r_sd["counterexample"]["alias_relation"] == "eq_01"

    r_any = prove_mem64_equiv_z3(base_swap, bad_swap, alias_mode="any")
    assert r_any["proved_equiv"] is False
    assert "alias_counterexample_found" in r_any["status"]


def test_partial_overlap_distinguished_between_same_or_disjoint_and_any() -> None:
    """`ldp`/`stp` widening is sound for `same_or_disjoint` (Bitwuzla-certified) but unsound under partial overlap (`any`)."""
    base_cpy = encode_arm64_asm(
        "ldr x8, [x0]\n"
        "str x8, [x1]\n"
        "ldr x9, [x0, #8]\n"
        "str x9, [x1, #8]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw
    wide_cpy = encode_arm64_asm(
        "ldp x8, x9, [x0]\n"
        "stp x8, x9, [x1]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw
    safe_cpy = encode_arm64_asm(
        "ldr x10, [x0]\n"
        "str x10, [x1]\n"
        "ldr x11, [x0, #8]\n"
        "str x11, [x1, #8]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw

    r_part = prove_mem64_equiv_z3(base_cpy, wide_cpy, alias_mode="partitions")
    assert r_part["proved_equiv"] is True
    assert r_part["partitions_checked"] == ["disjoint", "eq_01"]

    r_sd = prove_mem64_equiv_z3(base_cpy, wide_cpy, alias_mode="same_or_disjoint", return_smt2=True)
    assert r_sd["proved_equiv"] is True
    assert r_sd.get("smt2") is not None
    if shutil.which("bitwuzla"):
        rep = replay_smt2_certificate(r_sd["smt2"], secondary_solver="bitwuzla", strict_cert=True)
        assert rep["ok"] is True

    r_any_bad = prove_mem64_equiv_z3(base_cpy, wide_cpy, alias_mode="any")
    assert r_any_bad["proved_equiv"] is False
    assert "partial_overlap_01" in r_any_bad["counterexample"]["alias_relation"]

    r_any_good = prove_mem64_equiv_z3(base_cpy, safe_cpy, alias_mode="any", return_smt2=True)
    assert r_any_good["proved_equiv"] is True
    if shutil.which("bitwuzla"):
        rep2 = replay_smt2_certificate(r_any_good["smt2"], secondary_solver="bitwuzla", strict_cert=True)
        assert rep2["ok"] is True


def test_three_buffer_aliasing_catches_eq_02_in_partitions_and_symbolic() -> None:
    """3-buffer `fn(r /* x0 */, a /* x1 */, b /* x2 */)`: writing `x0[0]` before reading `x2[0]` breaks `r == b` (`eq_02`)."""
    base_3 = encode_arm64_asm(
        "ldr x8, [x1]\n"
        "ldr x9, [x2]\n"
        "add x8, x8, x9\n"
        "str x8, [x0]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw
    bad_3 = encode_arm64_asm(
        "ldr x8, [x1]\n"
        "str x8, [x0]\n"
        "ldr x9, [x2]\n"
        "add x8, x8, x9\n"
        "str x8, [x0]\n"
        "mov x0, #0\n"
        "ret\n",
        require_ret=True,
    ).raw

    assert prove_mem64_equiv_z3(base_3, bad_3, in_rw=True, x2_is_buf=True, alias_mode="disjoint")["proved_equiv"] is True

    r_part = prove_mem64_equiv_z3(base_3, bad_3, in_rw=True, x2_is_buf=True, alias_mode="partitions")
    assert r_part["proved_equiv"] is False
    assert r_part["failing_partition"] == "eq_02"

    r_sd = prove_mem64_equiv_z3(base_3, bad_3, in_rw=True, x2_is_buf=True, alias_mode="same_or_disjoint")
    assert r_sd["proved_equiv"] is False
    assert "eq_02" in r_sd["counterexample"]["alias_relation"]


def test_real_crypto_objects_and_recheck_obj_alias_mode(tmp_path: Path) -> None:
    """Verify real TweetNaCl vs Monocypher `verify16` under `any` and real `secp256k1_O2.o` in-place patch via `recheck_obj`."""
    tweet_o = ROOT / "studio/public/samples/tweetnacl_O2.o"
    mono_o = ROOT / "studio/public/samples/monocypher_O2.o"
    secp_o = ROOT / "studio/public/samples/secp256k1_O2.o"
    if not (tweet_o.exists() and mono_o.exists() and secp_o.exists()):
        pytest.skip("Bundled sample .o files not present")

    _, _, t_syms = parse_obj_cleanroom(tweet_o)
    _, _, m_syms = parse_obj_cleanroom(mono_o)
    t_map = {s.name: s.active_raw for s in t_syms}
    m_map = {s.name: s.active_raw for s in m_syms}
    r16 = prove_mem64_equiv_z3(t_map["_crypto_verify_16_tweet"], m_map["_crypto_verify16"], alias_mode="any", return_smt2=True)
    assert r16["proved_equiv"] is True
    if shutil.which("bitwuzla"):
        assert replay_smt2_certificate(r16["smt2"], secondary_solver="bitwuzla", strict_cert=True)["ok"] is True

    # Patch `_audit_secp256k1_fe_add` in a copy of `secp256k1_O2.o` with 40B NEON `add.2d` + NOP tail
    _, secp_bytes, s_syms = parse_obj_cleanroom(secp_o)
    fe_sym = next(s for s in s_syms if s.name == "_audit_secp256k1_fe_add")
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
    pad = b"\x1f\x20\x03\xd5" * ((fe_sym.slot_bytes - len(neon_fe_add)) // 4)
    opt_bytes = bytearray(secp_bytes)
    opt_bytes[fe_sym.file_off : fe_sym.file_off + fe_sym.slot_bytes] = neon_fe_add + pad
    opt_o = tmp_path / "secp256k1_opt.o"
    opt_o.write_bytes(bytes(opt_bytes))

    # Passes clean-room recheck under `same_or_disjoint` (with Bitwuzla --strict-cert when installed)
    rep_sd = recheck_object_pair(
        secp_o,
        opt_o,
        require_ct=True,
        strict_cert=bool(shutil.which("bitwuzla")),
        alias_mode="same_or_disjoint",
    )
    assert rep_sd["verified"] is True
    assert rep_sd["summary"]["alias_mode"] == "same_or_disjoint"

    # Rejected under `any` because partial overlap `x1 = x0 - 8` diverges
    rep_any = recheck_object_pair(secp_o, opt_o, require_ct=True, alias_mode="any")
    assert rep_any["verified"] is False
    assert "alias_counterexample_found" in str(rep_any["modified_symbols"][0]["z3_status"])
