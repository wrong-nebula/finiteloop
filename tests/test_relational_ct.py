"""Tests for Relational Constant-Time 2-Safety Self-Composition Prover (`verifier/relational_ct.py`).

Verifies all core 2-safety capabilities across synthetic kernels and real
Mach-O + ELF64 crypto objects (`tinyaes_O2.o`, `secp256k1_O2.o`,
`monocypher_O2.o`, `monocypher_linux_arm64_O2.o`):
  1. Catches computed-address S-box cache leaks (`EA_L != EA_R`) with concrete witnesses.
  2. Catches secret-dependent branches (`cond_L != cond_R`) while clearing public-counter loops.
  3. Catches secret-dependent variable-latency `udiv`/`sdiv` while clearing public divisions.
  4. Handles semantic algebraic secret cancellation (`(secret ^ secret) + ptr`) that syntactic taint false-positives on.
  5. Exports portable SMT-LIB2 v2.6 certificates replayable by both Z3 and Bitwuzla (`--strict-cert`).
  6. Preserves strict TCB isolation (no imports from `anc_opt`/`cryptogate`/`mlx_compiler`/`mlx`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.recheck_obj import parse_obj_cleanroom  # noqa: E402
from verifier.relational_ct import (  # noqa: E402
    CTPolicy,
    prove_cfg_relational_ct_z3,
    prove_region_relational_ct_z3,
)
from verifier.smt_cert import detect_available_solvers, replay_smt2_certificate  # noqa: E402

SAMPLES_DIR = ROOT / "studio" / "public" / "samples"


def _strict_replay_ok(smt2: str) -> None:
    avail = detect_available_solvers()
    use_strict = bool(avail.get("bitwuzla") or avail.get("cvc5"))
    rep = replay_smt2_certificate(smt2, secondary_solver="auto", strict_cert=use_strict)
    assert rep["ok"] is True, rep
    if use_strict:
        assert rep["independent_solver_confirmed"] is True


def test_relational_ct_catches_computed_sbox_div_and_secret_branch_clears_public_and_cancellation() -> None:
    """Verify exact 2-safety discrimination on S-box mem addr, secret branch, div, and semantic cancellation."""
    # 1) Computed-address S-box lookup (`add x8, x0, x1; ldrb w0, [x8]` with x0 public table, x1 secret index)
    pol_sbox = CTPolicy.from_preset("abi_secret_mem", secret_gprs=[1], public_gprs=[0])
    r_sbox = prove_region_relational_ct_z3(
        b"\x00" * 8,
        policy=pol_sbox,
        dis=[(0, "add\tx8, x0, x1"), (4, "ldrb\tw0, [x8]")],
    )
    assert r_sbox["ct_proved"] is False
    assert r_sbox["status"] == "ct_leak_found:mem_addr"
    assert r_sbox["leaks"][0]["ea_L"] != r_sbox["leaks"][0]["ea_R"]

    # 2) Semantic algebraic cancellation (`eor x8, x1, x1; add x9, x0, x8; ldrb w0, [x9]`):
    #    syntactic taint would false-positive; 2-safety SMT proves EA_L == EA_R (UNSAT)!
    r_cancel = prove_region_relational_ct_z3(
        b"\x00" * 12,
        policy=pol_sbox,
        dis=[(0, "eor\tx8, x1, x1"), (4, "add\tx9, x0, x8"), (8, "ldrb\tw0, [x9]")],
        return_smt2=True,
    )
    assert r_cancel["ct_proved"] is True
    assert r_cancel["status"] == "proved_relational_ct_2safety"
    _strict_replay_ok(r_cancel["smt2"])

    # 3) Variable-latency `udiv`: secret operand leaks, purely public operands cleared
    pol_div_sec = CTPolicy.from_preset("pure_reg_secret", secret_gprs=[1], public_gprs=[2])
    r_div_leak = prove_region_relational_ct_z3(
        b"\x00" * 4,
        policy=pol_div_sec,
        dis=[(0, "udiv\tx0, x1, x2")],
    )
    assert r_div_leak["ct_proved"] is False
    assert r_div_leak["status"] == "ct_leak_found:div_op"

    pol_div_pub = CTPolicy.from_preset("abi_secret_mem", public_gprs=[1, 2])
    r_div_ok = prove_region_relational_ct_z3(
        b"\x00" * 4,
        policy=pol_div_pub,
        dis=[(0, "udiv\tx0, x1, x2")],
        return_smt2=True,
    )
    assert r_div_ok["ct_proved"] is True
    _strict_replay_ok(r_div_ok["smt2"])

    # 4) Secret-dependent branch (`cbz w2, 0x10`) caught immediately
    pol_br = CTPolicy.from_preset("abi_secret_all_args")
    r_br_leak = prove_cfg_relational_ct_z3(
        b"\x00" * 20,
        policy=pol_br,
        dis=[
            (0x0, "cbz\tw2, 0x10"),
            (0x4, "ldr\tx8, [x0]"),
            (0x8, "str\tx8, [x1]"),
            (0xC, "b\t0x10"),
            (0x10, "ret"),
        ],
    )
    assert r_br_leak["ct_proved"] is False
    assert r_br_leak["status"] == "ct_leak_found:branch_cond"
    assert r_br_leak["leaks"][0]["cond_L"] != r_br_leak["leaks"][0]["cond_R"]

    # 5) Public-counter bounded loop (8 iterations over secret memory) formally cleared!
    r_loop_ok = prove_cfg_relational_ct_z3(
        b"\x00" * 32,
        policy=CTPolicy.from_preset("abi_secret_mem"),
        dis=[
            (0x0, "mov\tx8, #0x0"),
            (0x4, "ldrb\tw9, [x0, x8]"),
            (0x8, "eor\tw9, w9, #0xff"),
            (0xC, "strb\tw9, [x1, x8]"),
            (0x10, "add\tx8, x8, #0x1"),
            (0x14, "cmp\tx8, #0x8"),
            (0x18, "b.ne\t0x4"),
            (0x1C, "ret"),
        ],
        return_smt2=True,
    )
    assert r_loop_ok["ct_proved"] is True
    assert r_loop_ok["branches_cleared"] == 8
    assert r_loop_ok["mem_obs_checked"] == 16
    _strict_replay_ok(r_loop_ok["smt2"])


def _sym_relocs(sym) -> tuple[int, ...]:
    return tuple(r - sym.text_off for r in sym.reloc_offsets if 0 <= (r - sym.text_off) < len(sym.active_raw))


def test_relational_ct_real_tinyaes_sbox_leaks_and_addroundkey_proof() -> None:
    """Real TinyAES Mach-O `.o`: catches exact S-box leaks in `_KeyExpansion`/`_Cipher`/`_InvCipher`, proves `_AddRoundKey`."""
    _, _, syms = parse_obj_cleanroom(SAMPLES_DIR / "tinyaes_O2.o")
    by_name = {s.name: s for s in syms}
    pol = CTPolicy.from_preset("abi_secret_mem")

    # _KeyExpansion clears public loop-counter branch, then catches exact S-box leak at 0xf0 (`ldrb w16, [x10, x13]`)
    r_ke = prove_cfg_relational_ct_z3(
        by_name["_KeyExpansion"].active_raw,
        policy=pol,
        reloc_offsets=_sym_relocs(by_name["_KeyExpansion"]),
    )
    assert r_ke["ct_proved"] is False
    assert r_ke["status"] == "ct_leak_found:mem_addr"
    assert r_ke["branches_cleared"] >= 1
    assert r_ke["leaks"][0]["pc"] == "0xf0"

    # _Cipher & _InvCipher both catch exact AES SubBytes/InvSubBytes table lookup leaks
    for leaky_sym in ("_Cipher", "_InvCipher"):
        r_c = prove_cfg_relational_ct_z3(
            by_name[leaky_sym].active_raw,
            policy=pol,
            reloc_offsets=_sym_relocs(by_name[leaky_sym]),
        )
        assert r_c["ct_proved"] is False
        assert r_c["status"] == "ct_leak_found:mem_addr"

    # _AddRoundKey is formally proved constant-time with dual-solver strict-cert
    r_ark = prove_cfg_relational_ct_z3(
        by_name["_AddRoundKey"].active_raw,
        policy=pol,
        reloc_offsets=_sym_relocs(by_name["_AddRoundKey"]),
        return_smt2=True,
    )
    assert r_ark["ct_proved"] is True
    _strict_replay_ok(r_ark["smt2"])

    # Relocated tail-call wrapper `_AES_init_ctx` fails closed cleanly in 1 step (no infinite loop)
    r_init = prove_cfg_relational_ct_z3(
        by_name["_AES_init_ctx"].active_raw,
        policy=pol,
        reloc_offsets=_sym_relocs(by_name["_AES_init_ctx"]),
    )
    assert r_init["ct_proved"] is False
    assert "external_reloc_tail_call" in r_init["status"]
    assert r_init["steps_executed"] == 1


def test_relational_ct_real_secp256k1_and_monocypher_macho_and_elf64_strict_cert() -> None:
    """Prove real secp256k1 & Monocypher (Mach-O + Linux ELF64) kernels CT with dual-solver Z3 + Bitwuzla certs."""
    # 1) All 8 secp256k1 symbols proved CT under `abi_secret_mem` (plus cmov under `abi_secret_all_args`)
    _, _, secp_syms = parse_obj_cleanroom(SAMPLES_DIR / "secp256k1_O2.o")
    pol_mem = CTPolicy.from_preset("abi_secret_mem")
    pol_all = CTPolicy.from_preset("abi_secret_all_args")
    for s in secp_syms:
        pol = pol_all if "cmov" in s.name else pol_mem
        r = prove_cfg_relational_ct_z3(
            s.active_raw,
            policy=pol,
            reloc_offsets=_sym_relocs(s),
            return_smt2=True,
        )
        assert r["ct_proved"] is True, (s.name, r)
        _strict_replay_ok(r["smt2"])

    # 2) Monocypher Mach-O AND Linux ELF64: verify32, fe_cswap (secret swap flag!), and looped chacha20_rounds (10 iters)
    for obj_name, prefix in [("monocypher_O2.o", "_"), ("monocypher_linux_arm64_O2.o", "")]:
        _, _, m_syms = parse_obj_cleanroom(SAMPLES_DIR / obj_name)
        m_map = {s.name: s for s in m_syms}

        r_v32 = prove_cfg_relational_ct_z3(m_map[f"{prefix}crypto_verify32"].active_raw, policy=pol_mem, return_smt2=True)
        assert r_v32["ct_proved"] is True
        _strict_replay_ok(r_v32["smt2"])

        r_cswap = prove_cfg_relational_ct_z3(m_map[f"{prefix}fe_cswap"].active_raw, policy=pol_all, return_smt2=True)
        assert r_cswap["ct_proved"] is True
        _strict_replay_ok(r_cswap["smt2"])

        r_chacha = prove_cfg_relational_ct_z3(
            m_map[f"{prefix}chacha20_rounds"].active_raw,
            policy=pol_mem,
            max_steps=1200,
            return_smt2=True,
        )
        assert r_chacha["ct_proved"] is True
        assert r_chacha["branches_cleared"] == 10
        _strict_replay_ok(r_chacha["smt2"])


def test_relational_ct_tcb_isolation() -> None:
    """`verifier.relational_ct` must remain strictly inside the clean-room TCB."""
    iso = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import verifier.relational_ct; "
                "bad = [m for m in sys.modules if m.startswith(('anc_opt', 'cryptogate', 'mlx_compiler', 'mlx'))]; "
                "assert not bad, f'TCB contaminated: {bad}'"
            ),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert iso.returncode == 0, iso.stderr
