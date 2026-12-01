"""CPU-only formal soundness & adversarial tamper tests for:
  1. Sound Lockstep Loop-Induction Prover (`verifier/loop_induction.py`)
  2. Reloc-Safe Intra-Function Straight-Line Region Superoptimizer
     (`verifier/region_lifter.py` + `anc_opt/region_opt.py`)
  3. Clean-Room Mach-O & Linux ELF64 Dual-Solver Recheck (`verifier/recheck_obj.py`)
"""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.elf_rewriter import parse_elf_obj
from anc_opt.macho_rewriter import ARM64_NOP, parse_macho_obj, patch_macho_obj
from anc_opt.optimizer import optimize_object_file
from anc_opt.region_opt import optimize_symbol_regions
from verifier.loop_induction import extract_fixed_trip_loop, prove_mem64_loop_inductive_equiv_z3
from verifier.recheck_obj import recheck_object_pair
from verifier.region_lifter import prove_region_equiv_z3
from verifier.smt_cert import replay_smt2_certificate

MONOCYPHER_C = ROOT / "third_party_crypto" / "monocypher" / "monocypher.c"

NEON_CHACHA20_ASM = """
.text
.global _chacha20_rounds_neon
.p2align 2
_chacha20_rounds_neon:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    mov w8, #10
1:
    add.4s v0, v0, v1
    eor.16b v3, v3, v0
    rev32.8h v3, v3
    add.4s v2, v2, v3
    eor.16b v1, v1, v2
    shl.4s v4, v1, #12
    sri.4s v4, v1, #20
    add.4s v0, v0, v4
    eor.16b v3, v3, v0
    shl.4s v5, v3, #8
    sri.4s v5, v3, #24
    add.4s v2, v2, v5
    eor.16b v1, v4, v2
    shl.4s v4, v1, #7
    sri.4s v4, v1, #25

    ext.16b v1, v4, v4, #4
    ext.16b v2, v2, v2, #8
    ext.16b v3, v5, v5, #12

    add.4s v0, v0, v1
    eor.16b v3, v3, v0
    rev32.8h v3, v3
    add.4s v2, v2, v3
    eor.16b v1, v1, v2
    shl.4s v4, v1, #12
    sri.4s v4, v1, #20
    add.4s v0, v0, v4
    eor.16b v3, v3, v0
    shl.4s v5, v3, #8
    sri.4s v5, v3, #24
    add.4s v2, v2, v5
    eor.16b v1, v4, v2
    shl.4s v4, v1, #7
    sri.4s v4, v1, #25

    ext.16b v1, v4, v4, #12
    ext.16b v2, v2, v2, #8
    ext.16b v3, v5, v5, #4

    subs w8, w8, #1
    b.ne 1b
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    ret
"""


def _asm_macho(tmp_path: Path, name: str, asm_text: str) -> bytes:
    sp = tmp_path / f"{name}.s"
    op = tmp_path / f"{name}.o"
    sp.write_text(asm_text)
    subprocess.run(
        ["/usr/bin/clang", "-arch", "arm64", "-mcpu=apple-m1", "-c", str(sp), "-o", str(op)],
        check=True,
    )
    return parse_macho_obj(op)[0].raw


def test_lockstep_loop_induction_chacha20_and_adversarial(tmp_path: Path) -> None:
    """Prove 20-round Monocypher `_chacha20_rounds` == NEON loop via Z3 + Bitwuzla, and reject tampers."""
    mono_o = tmp_path / "mono.o"
    subprocess.run(
        ["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(MONOCYPHER_C), "-o", str(mono_o)],
        check=True,
    )
    mono_raw = {s.name: s.raw for s in parse_macho_obj(mono_o)}["_chacha20_rounds"]
    neon_raw = _asm_macho(tmp_path, "neon_ok", NEON_CHACHA20_ASM)

    lp_m = extract_fixed_trip_loop(mono_raw)
    lp_n = extract_fixed_trip_loop(neon_raw)
    assert lp_m is not None and lp_m.trip_count == 10
    assert lp_n is not None and lp_n.trip_count == 10

    res = prove_mem64_loop_inductive_equiv_z3(mono_raw, neon_raw, in_rw=True, timeout_ms=20000, return_smt2=True)
    assert res["proved_equiv"] is True
    assert res["proof_method"] == "lockstep_loop_induction"
    assert res["induction_trip_count"] == 10

    cert = replay_smt2_certificate(res["smt2"], strict_cert=True, secondary_solver="auto")
    assert cert["ok"] is True
    assert cert["status"] == "dual_solver_unsat_confirmed"

    # Adversarial 1: wrong trip count (K=9 != K=10)
    bad_k9 = _asm_macho(tmp_path, "neon_k9", NEON_CHACHA20_ASM.replace("mov w8, #10", "mov w8, #9"))
    r_k9 = prove_mem64_loop_inductive_equiv_z3(mono_raw, bad_k9, in_rw=True)
    assert r_k9["proved_equiv"] is False
    assert "trip_count_mismatch" in r_k9["status"]

    # Adversarial 2: subtle 1-bit rotation bug (#7 -> #6)
    bad_rot = _asm_macho(tmp_path, "neon_badrot", NEON_CHACHA20_ASM.replace("#7", "#6", 1))
    r_rot = prove_mem64_loop_inductive_equiv_z3(mono_raw, bad_rot, in_rw=True)
    assert r_rot["proved_equiv"] is False
    assert "inductive_step_failed" in r_rot["status"]

    # Adversarial 3: hidden loop-carried state in v6 (not reloaded by prologue!)
    hidden_asm = """
.text
.global _hidden_state
.p2align 2
_hidden_state:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    movi.2d v6, #0
    mov w8, #4
1:
    add.4s v0, v0, v6
    add.4s v6, v6, v1
    subs w8, w8, #1
    b.ne 1b
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    ret
"""
    hidden_raw = _asm_macho(tmp_path, "hidden", hidden_asm)
    r_hid = prove_mem64_loop_inductive_equiv_z3(hidden_raw, hidden_raw, in_rw=True)
    assert r_hid["proved_equiv"] is False
    assert "loop_closure_hidden_state_detected" in r_hid["status"]


def test_region_lifter_catches_aliasing_and_partial_wipe(tmp_path: Path) -> None:
    """Flat-memory `QF_ABV` region prover must catch pointer aliasing and dropped wipe bytes."""
    # Unsound load/store reorder across distinct bases x0, x1 (fails when x0 == x1!)
    orig_alias = _asm_macho(
        tmp_path,
        "alias_a",
        ".text\n.global _a\n_a:\n  ldr w8, [x1]\n  str w8, [x0]\n  ldr w9, [x1, #4]\n  str w9, [x0, #4]\n",
    )
    opt_alias = _asm_macho(
        tmp_path,
        "alias_b",
        ".text\n.global _b\n_b:\n  ldr x8, [x1]\n  str x8, [x0]\n  nop\n  nop\n",
    )
    opt_alias = opt_alias[: len(orig_alias)]
    if len(opt_alias) < len(orig_alias):
        opt_alias += ARM64_NOP * ((len(orig_alias) - len(opt_alias)) // 4)
    r_al = prove_region_equiv_z3(orig_alias, opt_alias, live_out_gprs=set(), live_out_vregs=set(), live_out_flags=False)
    assert r_al["proved_equiv"] is False
    assert r_al["status"] == "region_counterexample_found"

    # Dropped 1 byte of 16-byte stack zeroization -> MUST be rejected (SAT)!
    orig_wipe = _asm_macho(
        tmp_path,
        "wipe_a",
        ".text\n.global _wa\n_wa:\n" + "".join(f"  strb wzr, [sp, #{i}]\n" for i in range(16)),
    )
    bad_wipe = _asm_macho(
        tmp_path,
        "wipe_b",
        ".text\n.global _wb\n_wb:\n  str xzr, [sp]\n  str wzr, [sp, #8]\n  strh wzr, [sp, #12]\n  strb wzr, [sp, #14]\n"
        + "  nop\n" * 12,
    )
    if len(bad_wipe) < len(orig_wipe):
        bad_wipe += ARM64_NOP * ((len(orig_wipe) - len(bad_wipe)) // 4)
    r_wipe = prove_region_equiv_z3(orig_wipe, bad_wipe)
    assert r_wipe["proved_equiv"] is False
    assert r_wipe["status"] == "region_counterexample_found"


def test_reloc_safe_region_opt_macho_and_elf64_with_tampers(tmp_path: Path) -> None:
    """Verify reloc-safe region superopt + clean-room `--strict-cert` on BOTH Mach-O and ELF64, plus tampers."""
    src_c = tmp_path / "reloc_wipe.c"
    src_c.write_text(
        """
#include <stdint.h>
extern uint64_t ext_sink(const uint8_t *p);

uint64_t wipe_and_call(uint64_t x, uint64_t cond) {
    uint8_t buf[32];
    for (int i = 0; i < 32; i++) buf[i] = (uint8_t)(x + (uint64_t)i);
    uint64_t r = ext_sink(buf);
    if (cond) {
        r ^= 0x55aa;
    }
    volatile uint8_t *vp = buf;
    for (int i = 0; i < 32; i++) vp[i] = 0;
    return r;
}
"""
    )

    for fmt, target_flags in [
        ("macho", ["-arch", "arm64"]),
        ("elf64", ["--target=aarch64-linux-gnu"]),
    ]:
        orig_o = tmp_path / f"rw_{fmt}.o"
        opt_o = tmp_path / f"rw_{fmt}.opt.o"
        subprocess.run(
            ["/usr/bin/clang", "-O2", *target_flags, "-c", str(src_c), "-o", str(orig_o)],
            check=True,
        )
        man = optimize_object_file(orig_o, opt_o, repair_ct=True, enable_regions=True)
        assert man["summary"]["patched_symbols"] >= 1
        assert man["summary"]["region_patched_symbols"] >= 1
        assert man["summary"]["region_insns_eliminated"] >= 20

        rec = recheck_object_pair(orig_o, opt_o, require_ct=True, strict_cert=True, secondary_solver="auto")
        assert rec["verified"] is True, rec
        assert rec["object_format"] == ("macho64" if fmt == "macho" else "elf64")
        assert rec["modified_symbols"][0]["smt2_cert"]["status"] == "dual_solver_unsat_confirmed"

        # Tamper A: modify a relocation instruction word -> MUST be rejected by patcher AND rechecker!
        syms = parse_macho_obj(orig_o) if fmt == "macho" else parse_elf_obj(orig_o)
        sym = next(s for s in syms if s.has_relocs)
        rel_word = (sym.reloc_offsets[0] - sym.text_off) & ~3
        tampered_raw = bytearray(sym.raw)
        tampered_raw[rel_word : rel_word + 4] = ARM64_NOP
        with pytest.raises(ValueError, match="relocation word"):
            patch_macho_obj(orig_o, tmp_path / f"bad_rel_{fmt}.o", {sym.name: bytes(tampered_raw)}, allow_reloc_safe=True)

        raw_obj = bytearray(opt_o.read_bytes())
        raw_obj[sym.file_off + rel_word : sym.file_off + rel_word + 4] = ARM64_NOP
        tampered_obj = tmp_path / f"tampered_reloc_{fmt}.o"
        tampered_obj.write_bytes(bytes(raw_obj))
        rec_bad = recheck_object_pair(orig_o, tampered_obj, require_ct=True, strict_cert=True)
        assert rec_bad["verified"] is False
        assert any("reloc_instruction_modified" in e for m in rec_bad["modified_symbols"] for e in m["errors"])


def test_region_opt_xar2d_and_csneg_in_reloc_function(tmp_path: Path) -> None:
    """Verify FEAT_SHA3 `xar.2d` and scalar `csneg` fusion inside a relocation-bearing function."""
    asm_s = tmp_path / "mixed.s"
    orig_o = tmp_path / "mixed.o"
    opt_o = tmp_path / "mixed.opt.o"
    asm_s.write_text(
        """
.text
.global _mixed_reloc_fn
.p2align 2
_mixed_reloc_fn:
    stp x29, x30, [sp, #-16]!
    bl _external_helper
    eor.16b v2, v0, v1
    ushr.2d v0, v2, #32
    sli.2d v0, v2, #32
    neg x9, x0
    cmp x0, #0
    csel x0, x0, x9, ge
    ldp x29, x30, [sp], #16
    ret
"""
    )
    subprocess.run(["/usr/bin/clang", "-arch", "arm64", "-mcpu=apple-m1", "-c", str(asm_s), "-o", str(orig_o)], check=True)
    sym = parse_macho_obj(orig_o)[0]
    assert sym.has_relocs is True
    r = optimize_symbol_regions(sym)
    assert r["patched"] is True
    assert "region_xar2d_rot32" in r["candidate_name"]
    assert "region_csneg_fold" in r["candidate_name"]
    assert r["insns_eliminated"] == 3

    patch_macho_obj(orig_o, opt_o, {sym.name: r["new_raw"]}, allow_reloc_safe=True)
    rec = recheck_object_pair(orig_o, opt_o, require_ct=True, strict_cert=True, secondary_solver="auto")
    assert rec["verified"] is True, rec
    assert rec["modified_symbols"][0]["regions_verified"] >= 1
    assert rec["modified_symbols"][0]["smt2_cert"]["status"] == "dual_solver_unsat_confirmed"
