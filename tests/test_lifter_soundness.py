"""Soundness & Trust-Boundary Regression Suite (`tests/test_lifter_soundness.py`).

Locks in all 6 Palomar / `formal-math`-inspired soundness pillars (100% CPU-only, zero GPU load):
  1. Scalar/NEON/Mem64/Studio Z3 lifter soundness regressions (all 5 Python + 9 Studio TS counterexamples)
     plus live Apple Silicon M1 (`MAP_JIT`) differential consistency checks.
  2. Clean-room standalone Mach-O `.o` re-checker (`./anc verify-obj-equiv` / `verifier/recheck_obj.py`):
     hard TCB import isolation, real Clang `-O2` -> `./anc opt` proof, and tamper detection.
  3. Portable SMT-LIB2 (`QF_BV`/`QF_ABV`) certificate export, clean-room `z3 -smt2` CLI replay,
     and `--strict-cert` fail-closed semantics when no independent secondary solver is present.
  4. Explicit `assumptions_and_departures` trust-boundary ledger across CLI/MCP/re-checker outputs
     + deterministic Z3 `rlimit` enforcement.
  5. Hardened `anc_run` Seatbelt sandbox (env secret scrubbing + fail-closed sandbox check).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import (  # noqa: E402
    decode_arm64_insn,
    decode_arm64_sequence,
    prove_arm64_equiv_z3,
)
from verifier.client import ARM64VerifierPool, is_pure_register_leaf_arm64  # noqa: E402
from verifier.smt_cert import detect_available_solvers, replay_smt2_certificate  # noqa: E402
from verifier.trust_boundary import get_assumptions_and_departures  # noqa: E402

RET = 0xD65F03C0


def _pack(*words: int) -> bytes:
    return b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in words)


def test_scalar_lifter_rejects_all_5_fuzz_counterexample_classes() -> None:
    """Every bug class uncovered by the 116k-check M1 differential fuzzer must fail closed."""
    # 1. FEAT_MTE ADDG/SUBG (op1 == 0b011) is unallocated on M1 (caused SIGILL before fix)
    mte_word = 0x91800000
    assert decode_arm64_insn(mte_word) is None
    ok_leaf, why = is_pure_register_leaf_arm64(_pack(mte_word, RET))
    assert not ok_leaf and why == "mte_addsub_tags"
    z3_mte = prove_arm64_equiv_z3(_pack(mte_word, RET), _pack(RET))
    assert not z3_mte["proved_equiv"]

    # 2. addsub_imm reading SP (rn==31) or writing SP (rd==31, setflags==0)
    add_from_sp = 0x910023E0  # add x0, sp, #8
    add_to_sp = 0x9100201F    # add sp, x0, #8
    assert decode_arm64_insn(add_from_sp) is None
    assert decode_arm64_insn(add_to_sp) is None
    # Meanwhile, `cmp x0, #8` (subs xzr, x0, #8 -> setflags=1, rd=31, rn=0) MUST still decode!
    cmp_x0_8 = 0xF100201F
    assert decode_arm64_insn(cmp_x0_8) is not None

    # 3. addsub_ext reading SP (rn==31) or writing SP (rd==31, setflags==0)
    add_ext_from_sp = 0x8B2163E0  # add x0, sp, x1, uxtx
    add_ext_to_sp = 0x8B21601F    # add sp, x0, x1, uxtx
    assert decode_arm64_insn(add_ext_from_sp) is None
    assert decode_arm64_insn(add_ext_to_sp) is None

    # 4. logic_imm writing SP when opc != 3 (`and sp, x0, #0xff`), while `tst` (`ands xzr, x0, #0xff`) is valid
    and_to_sp = 0x92401C1F  # and sp, x0, #0xff (opc=0, rd=31)
    tst_x0_ff = 0xF2401C1F  # ands xzr, x0, #0xff (opc=3, rd=31)
    assert decode_arm64_insn(and_to_sp) is None
    assert decode_arm64_insn(tst_x0_ff) is not None

    # 5. Callee-saved / platform / LR register clobbers (`x18..x30`) rejected in stackless leaf prover
    clobber_x19 = _pack(0xD2800033, RET)  # movz x19, #1; ret
    clobber_lr = _pack(0xD280001E, RET)   # movz x30, #0; ret
    assert decode_arm64_sequence(clobber_x19) is None
    assert decode_arm64_sequence(clobber_lr) is None
    assert not prove_arm64_equiv_z3(clobber_x19, _pack(RET))["proved_equiv"]
    assert not prove_arm64_equiv_z3(clobber_lr, _pack(RET))["proved_equiv"]

    # 6. 32-bit dp1 opcode==3 (`rev64 w0, w0`) and 32-bit bitfield/extr out-of-range immediates
    assert decode_arm64_insn(0x5AC00C00) is None  # 32-bit rev64 (unallocated)
    assert decode_arm64_insn(0x53200000) is None  # 32-bit bitfield immr=32
    assert decode_arm64_insn(0x13808000) is None  # 32-bit extr imms=32


def test_scalar_lifter_rlimit_and_smt2_certificate_replay(tmp_path: Path) -> None:
    """Verify deterministic Z3 `rlimit`, `.smt2` export, clean-room CLI replay, and `--strict-cert`."""
    # `add x0, x0, x0; ret` == `lsl x0, x0, #1; ret`
    base = _pack(0x8B000000, RET)
    cand = _pack(0xD37FF800, RET)

    res = prove_arm64_equiv_z3(base, cand, timeout_ms=2000, return_smt2=True)
    assert res["proved_equiv"] is True
    assert "smt2" in res and "(set-logic QF_BV)" in res["smt2"]
    assert res["rlimit"] > 0

    cert_file = tmp_path / "double_x0.smt2"
    replay = replay_smt2_certificate(res["smt2"], save_path=cert_file, secondary_solver="auto", strict_cert=False)
    assert cert_file.exists()
    assert replay["ok"] is True
    assert len(replay["smt2_sha256"]) == 64

    # Strict-cert must fail closed if neither bitwuzla nor cvc5 is installed
    avail = detect_available_solvers()
    strict_rep = replay_smt2_certificate(res["smt2"], secondary_solver="auto", strict_cert=True)
    if avail.get("bitwuzla") or avail.get("cvc5"):
        assert strict_rep["ok"] is True and strict_rep["independent_solver_confirmed"] is True
    else:
        assert strict_rep["ok"] is False
        assert strict_rep["status"] == "strict_cert_missing_independent_solver"

    # NEON QF_BVFP regression: must emit pure standard SMT-LIB2 v2.6 (no Z3-only `fp.to_ieee_bv` or unary `(or x)`)
    from verifier.neon_lifter import prove_neon_equiv_z3

    # `_CGRectGetMinX`: dead-lane `mov.d v2[1], v3[0]` before `fminnm.2d v1, v2, v1; fadd d0, d0, d1; ret`
    fp_base = bytes.fromhex("6204186e01e4006f41c4e14e0028611ec0035fd6")
    fp_cand = bytes.fromhex("01e4006f41c4e14e0028611ec0035fd6")
    fp_res = prove_neon_equiv_z3(fp_base, fp_cand, timeout_ms=4000, return_smt2=True)
    assert fp_res["proved_equiv"] is True
    assert "fp.to_ieee_bv" not in fp_res["smt2"]
    if avail.get("bitwuzla") or avail.get("cvc5"):
        fp_rep = replay_smt2_certificate(fp_res["smt2"], secondary_solver="auto", strict_cert=True)
        assert fp_rep["ok"] is True and fp_rep["independent_solver_confirmed"] is True

    # Cross-check live on Apple Silicon M1 MAP_JIT
    pool = ARM64VerifierPool(num_workers=1)
    try:
        vecs = [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0x7FFFFFFFFFFFFFFF, 0, 0, 0, 0, 0], [0xFFFFFFFFFFFFFFFF, 0, 0, 0, 0, 0]]
        rb = pool.verify_one(base.hex(), vecs, expected=None, bench_iters=0, return_outputs=True)
        rc = pool.verify_one(cand.hex(), vecs, expected=rb.outputs, bench_iters=0)
        assert not rb.crashed and not rc.crashed and rc.passed == rc.total
    finally:
        pool.close()


def test_studio_ts_z3_prover_soundness_under_node(tmp_path: Path) -> None:
    """Run the real TypeScript `studio/src/engine/z3Prover.ts` under Node.js + Z3-Wasm (0 regressions)."""
    esbuild = ROOT / "studio" / "node_modules" / ".bin" / "esbuild"
    if not esbuild.exists() or shutil.which("node") is None:
        return  # Skip gracefully only if studio npm deps are not installed
    scratch = ROOT / "studio" / ".pytest_z3_soundness_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                str(esbuild),
                str(ROOT / "studio" / "src" / "engine" / "z3Prover.ts"),
                "--bundle",
                "--format=esm",
                "--platform=node",
                "--external:z3-solver",
                f"--outfile={scratch / 'z3Prover.js'}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        shutil.copyfile(ROOT / "eval" / "check_studio_soundness.mjs", scratch / "run.mjs")
        p = subprocess.run(["node", str(scratch / "run.mjs")], capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, f"Studio z3Prover soundness failed: {p.stdout}\n{p.stderr}"
        rep = json.loads(p.stdout)
        assert rep["ok"] is True and rep["failures"] == 0 and rep["checked"] >= 20
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_cleanroom_recheck_obj_isolation_and_tamper_detection(tmp_path: Path) -> None:
    """Verify `./anc verify-obj-equiv` hard TCB split, real Mach-O `.o` proof, SMT2 export, and tamper rejection."""
    # 1. Hard TCB import isolation check in a fresh python process
    iso = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import verifier.recheck_obj; "
                "forbidden = [m for m in sys.modules if m.startswith(('anc_opt', 'cryptogate', 'mlx_compiler', 'mlx'))]; "
                "assert not forbidden, f'TCB contaminated: {forbidden}'"
            ),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert iso.returncode == 0, iso.stderr

    # 2. Build a real Mach-O .o via Clang -O2 and optimize with `./anc opt`
    from eval.anc_opt_e2e_demo import CRYPTO_DEMO_LIB_C

    lib_c = tmp_path / "lib.c"
    lib_c.write_text(CRYPTO_DEMO_LIB_C)
    orig_o = tmp_path / "lib_orig.o"
    opt_o = tmp_path / "lib_opt.o"
    smt_dir = tmp_path / "smt2_certs"

    subprocess.run(["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(lib_c), "-o", str(orig_o)], check=True)
    opt_p = subprocess.run(
        [sys.executable, str(ROOT / "mlx_compiler" / "anc_cli.py"), "opt", str(orig_o), "-o", str(opt_o), "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert opt_p.returncode == 0, opt_p.stderr
    opt_manifest = json.loads(opt_p.stdout)
    assert "assumptions_and_departures" in opt_manifest

    # 3. Run clean-room `./anc verify-obj-equiv` in isolated subprocess + emit SMT-LIB2 certs
    chk_p = subprocess.run(
        [
            sys.executable,
            str(ROOT / "mlx_compiler" / "anc_cli.py"),
            "verify-obj-equiv",
            str(orig_o),
            str(opt_o),
            "--require-ct",
            "--alias-mode",
            "disjoint",
            "--emit-smt2",
            str(smt_dir),
            "--json",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert chk_p.returncode == 0, f"{chk_p.stdout}\n{chk_p.stderr}"
    rep = json.loads(chk_p.stdout)
    assert rep["verified"] is True
    assert rep["verdict"] == "VERIFIED_EQUIV"
    assert rep["summary"]["modified_symbols"] == rep["summary"]["verified_modified_symbols"] >= 6
    assert rep["assumptions_and_departures"]["schema"] == "anc-trust-boundary-v1"
    assert list(smt_dir.glob("*.smt2")), "Expected .smt2 proof certificates to be exported"

    # 4. Tamper test A: corrupt 1 byte inside an optimized symbol -> MUST FAIL (exit 2)
    from verifier.recheck_obj import parse_macho_cleanroom

    orig_bytes, orig_syms = parse_macho_cleanroom(orig_o)
    opt_bytes, opt_syms = parse_macho_cleanroom(opt_o)
    mod_sym = next(s2 for s1, s2 in zip(orig_syms, opt_syms) if s1.slot_raw != s2.slot_raw)
    bad_code_o = tmp_path / "lib_tampered_code.o"
    buf_a = bytearray(opt_bytes)
    buf_a[mod_sym.file_off : mod_sym.file_off + 4] = struct.pack("<I", 0xD2800000)  # mov x0, #0
    bad_code_o.write_bytes(bytes(buf_a))
    p_a = subprocess.run(
        [sys.executable, str(ROOT / "verifier" / "recheck_obj.py"), str(orig_o), str(bad_code_o), "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p_a.returncode == 2
    assert json.loads(p_a.stdout)["verified"] is False

    # 5. Tamper test B: flip 1 byte outside modified symbol slots -> MUST FAIL (untracked_bytes_modified)
    unchanged_sym = next(s1 for s1, s2 in zip(orig_syms, opt_syms) if s1.slot_raw == s2.slot_raw and s1.has_relocs)
    bad_outside_o = tmp_path / "lib_tampered_outside.o"
    buf_b = bytearray(opt_bytes)
    buf_b[unchanged_sym.file_off] ^= 0x01
    bad_outside_o.write_bytes(bytes(buf_b))
    p_b = subprocess.run(
        [sys.executable, str(ROOT / "verifier" / "recheck_obj.py"), str(orig_o), str(bad_outside_o), "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p_b.returncode == 2
    rep_b = json.loads(p_b.stdout)
    assert rep_b["verified"] is False
    assert any("modified_symbol_has_relocs" in e for m in rep_b["modified_symbols"] for e in m["errors"])


def test_trust_boundary_manifest_and_hardened_anc_run_env_scrub(monkeypatch) -> None:
    """Verify `SPEC_LIMITS.md`, `assumptions_and_departures` in capabilities, and Seatbelt env scrubbing."""
    assert (ROOT / "SPEC_LIMITS.md").exists()
    tb = get_assumptions_and_departures()
    assert tb["schema"] == "anc-trust-boundary-v1"
    assert tb["deterministic_budgets"]["scalar_z3_rlimit"] > 0

    cap_p = subprocess.run(
        [sys.executable, str(ROOT / "mlx_compiler" / "anc_cli.py"), "capabilities", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cap = json.loads(cap_p.stdout)
    assert cap["assumptions_and_departures"]["schema"] == "anc-trust-boundary-v1"
    assert "verify-obj-equiv" in cap["commands"]

    # Verify Seatbelt child does NOT inherit secret environment variables from parent!
    from mlx_compiler.mcp_server import anc_run

    monkeypatch.setenv("ANC_SECRET_CANARY_TOKEN", "do-not-leak-me")
    res = anc_run("import os\nreturn {'leaked': os.environ.get('ANC_SECRET_CANARY_TOKEN')}", timeout_s=15)
    assert res["ok"] is True
    assert res["sandboxed"] is True
    assert res["result"]["leaked"] is None


def test_anc_cc_curve_field_and_mbedtls_strict_cert(tmp_path: Path) -> None:
    """Verify CC=./anc-cc auto-patches secp256k1 (`in_rw`) + Mbed-TLS FEAT_DIT idioms under --strict-cert."""
    from verifier.smt_cert import detect_available_solvers

    src = tmp_path / "curve_ct.c"
    src.write_text(
        """
#include <stdint.h>

typedef struct { uint64_t d[4]; } sc_t;
typedef struct { uint64_t n[5]; } fe_t;

void my_scalar_cmov(sc_t *r, const sc_t *a, int flag) {
    volatile int vf = flag;
    uint64_t mask0 = (uint64_t)(-(int64_t)vf);
    uint64_t mask1 = ~mask0;
    for (int i = 0; i < 4; i++) r->d[i] = (r->d[i] & mask1) | (a->d[i] & mask0);
}

void my_fe_cmov(fe_t *r, const fe_t *a, int flag) {
    volatile int vf = flag;
    uint64_t mask0 = (uint64_t)(-(int64_t)vf);
    uint64_t mask1 = ~mask0;
    for (int i = 0; i < 5; i++) r->n[i] = (r->n[i] & mask1) | (a->n[i] & mask0);
}

void my_fe_add(fe_t *r, const fe_t *a) {
    for (int i = 0; i < 5; i++) r->n[i] += a->n[i];
}

int my_scalar_eq(const sc_t *a, const sc_t *b) {
    return ((a->d[0] ^ b->d[0]) | (a->d[1] ^ b->d[1]) | (a->d[2] ^ b->d[2]) | (a->d[3] ^ b->d[3])) == 0;
}

uint32_t my_ct_uint_lt(uint32_t x, uint32_t y) {
    uint32_t ret = ((x ^ y) | ((x - y) ^ y)) ^ x;
    return (uint32_t)(-(int32_t)(ret >> 31));
}
"""
    )
    orig_o = tmp_path / "orig.o"
    opt_o = tmp_path / "opt.o"
    subprocess.run(["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(src), "-o", str(orig_o)], check=True)
    subprocess.run([str(ROOT / "anc-cc"), "-O2", "-arch", "arm64", "-c", str(src), "-o", str(opt_o)], cwd=str(ROOT), check=True)

    cmd = [
        sys.executable,
        str(ROOT / "mlx_compiler" / "anc_cli.py"),
        "verify-obj-equiv",
        str(orig_o),
        str(opt_o),
        "--require-ct",
        "--json",
    ]
    solvers = detect_available_solvers()
    if solvers.get("bitwuzla") or solvers.get("cvc5"):
        cmd.append("--strict-cert")
    chk = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert chk.returncode == 0, f"{chk.stdout}\n{chk.stderr}"
    rep = json.loads(chk.stdout)
    assert rep["verified"] is True
    patched_syms = {m["symbol"] for m in rep["modified_symbols"] if m["verified"]}
    assert "_my_scalar_cmov" in patched_syms
    assert "_my_fe_cmov" in patched_syms
    assert "_my_fe_add" in patched_syms
    assert "_my_ct_uint_lt" in patched_syms


def test_mem_lifter_bfxil_semantics() -> None:
    """Verify `bfxil` in verifier/mem_lifter.py matches direct bitmasking (used in Monocypher EdDSA trim)."""
    from cryptogate.repair import _assemble_arm64_snippet
    from verifier.mem_lifter import prove_mem64_equiv_z3

    bfxil_prog = _assemble_arm64_snippet(
        """
        ldr w8, [x1]
        mov w9, #0x40
        bfxil w9, w8, #0, #6
        str w9, [x0]
        ret
        """
    )
    mask_prog = _assemble_arm64_snippet(
        """
        ldr w8, [x1]
        and w8, w8, #0x3f
        orr w8, w8, #0x40
        str w8, [x0]
        ret
        """
    )
    res = prove_mem64_equiv_z3(bfxil_prog, mask_prog, in_rw=True)
    assert res["proved_equiv"] is True, res


def test_elf64_aarch64_anccc_and_cleanroom_recheck(tmp_path: Path) -> None:
    """Verify ELF64 AArch64 `.o` (including `-ffunction-sections`) patching, strict-cert recheck, and tamper rejection."""
    from verifier.smt_cert import detect_available_solvers

    mc_c = ROOT / "third_party_crypto/monocypher/monocypher.c"
    for label, extra in [("default", []), ("func_sections", ["-ffunction-sections"])]:
        orig_o = tmp_path / f"mc_{label}_orig.o"
        opt_o = tmp_path / f"mc_{label}_opt.o"
        flags = ["--target=aarch64-unknown-linux-gnu", "-O2", "-c", str(mc_c), f"-I{mc_c.parent}", *extra]
        subprocess.run(["/usr/bin/clang", *flags, "-o", str(orig_o)], check=True)
        subprocess.run([str(ROOT / "anc-cc"), *flags, "-o", str(opt_o)], cwd=str(ROOT), check=True)
        assert opt_o.read_bytes()[:4] == b"\x7fELF"

        cmd = [
            sys.executable,
            str(ROOT / "verifier" / "recheck_obj.py"),
            str(orig_o),
            str(opt_o),
            "--require-ct",
            "--alias-mode",
            "disjoint",
            "--json",
        ]
        solvers = detect_available_solvers()
        if solvers.get("bitwuzla") or solvers.get("cvc5"):
            cmd.append("--strict-cert")
        chk = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        assert chk.returncode == 0, f"{label}: {chk.stdout}\n{chk.stderr}"
        rep = json.loads(chk.stdout)
        assert rep["verified"] is True
        assert rep["object_format"] == "elf64"
        assert rep["summary"]["verified_modified_symbols"] >= 35

        # Tamper 1 byte outside modified slots -> MUST reject fail-closed
        tampered = tmp_path / f"mc_{label}_tampered.o"
        b = bytearray(opt_o.read_bytes())
        b[7] ^= 0x01  # EI_OSABI byte in ELF header
        tampered.write_bytes(bytes(b))
        bad = subprocess.run(
            [sys.executable, str(ROOT / "verifier" / "recheck_obj.py"), str(orig_o), str(tampered), "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0
        bad_rep = json.loads(bad.stdout)
        assert bad_rep["verified"] is False
        assert any("untracked_bytes_modified" in e for e in bad_rep["structural_errors"])


def test_hotpath_crypto_multilimb_and_chacha_strict_cert(tmp_path: Path) -> None:
    """Verify CC=./anc-cc auto-patches 256-bit carry/borrow field math + ChaCha20 quarter-round under --strict-cert, and lifts ldpsw/smull/smaddl."""
    from verifier.mem_lifter import analyze_mem64_z3
    from verifier.smt_cert import detect_available_solvers
    from anc_opt.macho_rewriter import parse_macho_obj

    src = tmp_path / "hotpath.c"
    src.write_text(
        """
#include <stdint.h>

uint64_t u256_add_portable(uint64_t out[4], const uint64_t a[4], const uint64_t b[4]) {
    uint64_t c = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t ai = a[i], bi = b[i];
        uint64_t s1 = ai + bi;
        uint64_t c1 = (s1 < ai) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        out[i] = s2;
        c = c1 | c2;
    }
    return c;
}

uint64_t u256_sub_portable(uint64_t out[4], const uint64_t a[4], const uint64_t b[4]) {
    uint64_t bw = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t ai = a[i], bi = b[i];
        uint64_t d1 = ai - bi;
        uint64_t b1 = (ai < bi) ? 1ULL : 0ULL;
        uint64_t d2 = d1 - bw;
        uint64_t b2 = (d1 < bw) ? 1ULL : 0ULL;
        out[i] = d2;
        bw = b1 | b2;
    }
    return bw;
}

static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
void chacha_qr_portable(uint32_t s[4]) {
    volatile uint32_t a = s[0], b = s[1], c = s[2], d = s[3];
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
    s[0] = a; s[1] = b; s[2] = c; s[3] = d;
}
"""
    )
    orig_o = tmp_path / "hot_orig.o"
    opt_o = tmp_path / "hot_opt.o"
    flags = ["-O2", "-arch", "arm64", "-c", str(src)]
    subprocess.run(["/usr/bin/clang", *flags, "-o", str(orig_o)], check=True)
    subprocess.run([str(ROOT / "anc-cc"), *flags, "-o", str(opt_o)], cwd=str(ROOT), check=True)

    cmd = [sys.executable, str(ROOT / "verifier" / "recheck_obj.py"), str(orig_o), str(opt_o), "--require-ct", "--json"]
    solvers = detect_available_solvers()
    if solvers.get("bitwuzla") or solvers.get("cvc5"):
        cmd.append("--strict-cert")
    chk = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr
    rep = json.loads(chk.stdout)
    assert rep["verified"] is True
    assert rep["summary"]["verified_modified_symbols"] == 3, rep

    # Also verify Curve25519 `_fe_mul_small` (`ldpsw`, `smull`, `smaddl`) lifts and proves CT + bounds
    mc_o = tmp_path / "mc.o"
    mc_c = ROOT / "third_party_crypto/monocypher/monocypher.c"
    subprocess.run(["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(mc_c), f"-I{mc_c.parent}", "-o", str(mc_o)], check=True)
    fe_mul_small = {s.name: s.raw for s in parse_macho_obj(mc_o)}["_fe_mul_small"]
    an = analyze_mem64_z3(fe_mul_small, in_rw=True)
    assert an["bounds_proved"] is True and an["ct_static"] is True, an



