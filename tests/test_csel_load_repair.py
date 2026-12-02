"""Tests for `anc_opt/csel_load_repair.py`, `anc-opt` CT auto-repair, and bridge fallback.

Covers:
1. Pattern detection of `csel xD, xA, xB, cc; ldr* rT, [xD]` secret-address load sites.
2. General straight-line local dual-load + `csel` rewrite on custom `csel -> ldr` kernels
   (verified with Z3 2-safety CT + bit-exact functional equivalence).
3. End-to-end `optimize_object_file(repair_ct=True)` auto-repair on real Apple Clang `-O2`,
   `-O3`, and `-Os` compiled OpenSSL-style `ct_cmov_xor32` & `ct_cswap_u64x4` Mach-O objects,
   verified by independent clean-room `verifier.recheck_obj.recheck_object_pair(..., require_ct=True)`.
4. End-to-end `optimize_object_file(repair_ct=True)` auto-repair on stock `rustc` `-O2`/`-O3`/`-Os`
   objects when `rustc` is installed.
5. Bridge server `/relational-ct-repair` fallback when a leaking symbol has zero SESE diamonds
   (such as `rustc -O2` / Clang `-O2` branchless `ldr q0, [csel]`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.csel_load_repair import detect_csel_load_sites, repair_csel_load_symbol
from anc_opt.macho_rewriter import parse_macho_obj
from anc_opt.optimizer import optimize_object_file
from verifier.mem_lifter import disassemble_with_addrs
from verifier.recheck_obj import recheck_object_pair
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3
from verifier.toolchain import find_clang

_IS_DARWIN_ARM64 = sys.platform == "darwin"
_HAS_RUSTC = shutil.which("rustc") is not None


def _assemble_arm64(asm_lines: list[str]) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        s_path = Path(td) / "k.s"
        o_path = Path(td) / "k.o"
        body = "\n".join(f"  {ln}" for ln in asm_lines)
        s_path.write_text(f".text\n.globl _k\n.p2align 2\n_k:\n{body}\n")
        subprocess.run(
            [find_clang(), "-arch", "arm64", "-c", str(s_path), "-o", str(o_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        syms = parse_macho_obj(o_path)
        assert syms, "assembler produced no text symbol"
        return syms[0].raw


def test_detect_csel_load_sites_matches_and_ignores_clean():
    leaking = [
        (0x00, "tst\tw2, #0x1"),
        (0x04, "csel\tx10, x0, x1, eq"),
        (0x08, "ldr\tq0, [x10]"),
        (0x0C, "stp\tq0, q1, [x0]"),
        (0x10, "ret"),
    ]
    sites = detect_csel_load_sites(leaking)
    assert len(sites) == 1
    assert sites[0]["rd_ptr"] == "x10"
    assert sites[0]["ptr_true"] == "x0"
    assert sites[0]["ptr_false"] == "x1"
    assert sites[0]["cond"] == "eq"
    assert sites[0]["load_mnem"] == "ldr"
    assert sites[0]["load_rt"] == "q0"

    clean = [
        (0x00, "ldr\tx8, [x0]"),
        (0x04, "ldr\tx9, [x1]"),
        (0x08, "tst\tw2, #0x1"),
        (0x0C, "csel\tx0, x8, x9, eq"),
        (0x10, "ret"),
    ]
    assert detect_csel_load_sites(clean) == []

    # Linux AArch64 instruction-scheduled interleaved csel->ldr pairs
    interleaved = [
        (0x00, "csel\tx10, x0, x1, eq"),
        (0x04, "csel\tx8, x8, x9, eq"),
        (0x08, "ldr\tq0, [x10]"),
        (0x0C, "ldr\tq1, [x8]"),
        (0x10, "ret"),
    ]
    isites = detect_csel_load_sites(interleaved)
    assert len(isites) == 2
    assert isites[0]["rd_ptr"] == "x10" and isites[0]["load_rt"] == "q0" and isites[0]["adjacent"] is False
    assert isites[1]["rd_ptr"] == "x8" and isites[1]["load_rt"] == "q1" and isites[1]["adjacent"] is False

    # Hoisted Clang 18 -Os csel -> add offset -> ldrb pattern
    hoisted = [
        (0x00, "tst\tw2, #0x1"),
        (0x04, "csel\tx9, x0, x1, eq"),
        (0x08, "mov\tx8, xzr"),
        (0x0C, "add\tx10, x9, x8"),
        (0x10, "ldrb\tw10, [x10]"),
        (0x14, "ret"),
    ]
    hsites = detect_csel_load_sites(hoisted)
    assert len(hsites) == 1
    assert hsites[0]["rd_ptr"] == "x9" and hsites[0]["load_rt"] == "w10" and hsites[0]["adjacent"] is False


@pytest.mark.parametrize("opt_flag", ["-O2", "-O3", "-Os"])
def test_elf64_optimize_object_file_repairs_csel_load_and_tbz(opt_flag: str):
    """Cross-platform (Linux + macOS) end-to-end AArch64 ELF64 CT auto-repair + clean-room recheck."""
    c_src = """
#include <stdint.h>
void elf_ct_cmov32(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)-(cond & 1ULL);
    for (int i = 0; i < 32; i++) dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
}
void elf_ct_cmov40(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)-(cond & 1ULL);
    for (int i = 0; i < 40; i++) dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
}
void elf_ct_cswap32(uint64_t *a, uint64_t *b, uint64_t cond) {
    uint64_t mask = -(cond & 1ULL);
    for (int i = 0; i < 4; i++) {
        uint64_t t = (a[i] ^ b[i]) & mask;
        a[i] ^= t;
        b[i] ^= t;
    }
}
"""
    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "elf_ct.c"
        o_in = Path(td) / "in.elf.o"
        o_out = Path(td) / "out.elf.o"
        c_path.write_text(c_src)
        subprocess.run(
            [
                find_clang(),
                "--target=aarch64-unknown-linux-gnu",
                "-ffreestanding",
                opt_flag,
                "-c",
                str(c_path),
                "-o",
                str(o_in),
            ],
            check=True,
        )
        from anc_opt.elf_rewriter import parse_elf_obj

        pol = CTPolicy.from_preset("abi_secret_all_args")
        before_audit = [
            (s.name, prove_cfg_relational_ct_z3(s.raw, policy=pol, timeout_ms=4000, max_steps=512, max_paths=32))
            for s in parse_elf_obj(o_in)
        ]
        leaks_before = [
            (name, ct.get("status"), (ct.get("leaks") or [])[:1])
            for name, ct in before_audit
            if str(ct.get("status", "")).startswith("ct_leak_found")
        ]

        m = optimize_object_file(str(o_in), str(o_out), repair_ct=True, alias_mode="partitions")
        assert m["object_format"] == "elf64"
        assert o_out.exists()
        if opt_flag in ("-O2", "-O3"):
            assert m["summary"]["ct_leaks_repaired"] >= 2, (
                f"expected >=2 ELF64 CT repairs at {opt_flag}: {m['summary']}"
            )
            rc = recheck_object_pair(str(o_in), str(o_out), require_ct=True, alias_mode="partitions")
            assert rc["verdict"] == "VERIFIED_EQUIV", f"ELF64 recheck failed at {opt_flag}: {rc}"
            assert rc["object_format"] == "elf64"
        else:
            dis_diag = {s.name: disassemble_with_addrs(s.raw) for s in parse_elf_obj(o_in)}
            assert m["summary"]["ct_leaks_repaired"] >= len(leaks_before), (
                f"expected all {len(leaks_before)} leaking ELF64 symbols repaired at {opt_flag}: "
                f"leaks_before={leaks_before}, syms={m['symbols']}, dis={dis_diag}"
            )
            if m["summary"]["patched_symbols"] > 0:
                rc = recheck_object_pair(str(o_in), str(o_out), require_ct=True, alias_mode="partitions")
                assert rc["verdict"] == "VERIFIED_EQUIV", f"ELF64 recheck failed at {opt_flag}: {rc}"
                assert rc["object_format"] == "elf64"


@pytest.mark.silicon
@pytest.mark.skipif(not _IS_DARWIN_ARM64, reason="Mach-O ARM64 Clang assembler required")
def test_local_straight_line_csel_load_rewrite_proves_ct_and_equiv():
    # Custom straight-line function (not in the 16/32/64B cmov bank!):
    # loads a single 64-bit word from secret-selected pointer x0 vs x1 and returns it in x0.
    orig = _assemble_arm64(
        [
            "tst w2, #0x1",
            "csel x10, x0, x1, eq",
            "ldr x0, [x10]",
            "ret",
        ]
    )
    # Give 4 extra bytes of slot room (e.g. NOP padding / alignment slot) so 1 extra load fits.
    rep = repair_csel_load_symbol(
        orig,
        slot_bytes=len(orig) + 4,
        alias_mode="partitions",
        timeout_ms=8000,
    )
    assert rep["repaired"] is True, f"expected local rewrite to succeed: {rep}"
    assert rep["strategy"].startswith("local_dual_load_csel_")
    assert rep["after_ct_proved"] is True
    assert str(rep["z3_equiv_status"]).startswith("proved_")
    # Confirm repaired machine code has zero csel->ldr sites
    assert detect_csel_load_sites(disassemble_with_addrs(rep["raw"])) == []


@pytest.mark.silicon
@pytest.mark.skipif(not _IS_DARWIN_ARM64, reason="Mach-O ARM64 Clang assembler required")
def test_cfg_multiblock_loop_csel_load_rewrite_proves_ct_and_equiv():
    # Custom multi-block counted loop summing 4 selected u64s (NOT in any cmov/cswap bank!):
    # proves branch-relocating CFG csel->ldr dual-load rewriter works on arbitrary loop bodies.
    orig = _assemble_arm64(
        [
            "mov x8, #0x0",
            "mov x9, #0x0",
            "1:",
            "add x10, x0, x8",
            "add x11, x1, x8",
            "tst w2, #0x1",
            "csel x12, x10, x11, eq",
            "ldr x12, [x12]",
            "add x9, x9, x12",
            "add x8, x8, #0x8",
            "cmp x8, #0x20",
            "b.ne 1b",
            "mov x0, x9",
            "ret",
        ]
    )
    rep = repair_csel_load_symbol(
        orig,
        slot_bytes=len(orig) + 8,
        alias_mode="partitions",
        timeout_ms=8000,
    )
    assert rep["repaired"] is True, f"expected CFG loop rewrite to succeed: {rep}"
    assert rep["strategy"].startswith("cfg_dual_load_csel_")
    assert rep["after_ct_proved"] is True
    assert str(rep["z3_equiv_status"]).startswith("proved_")
    assert detect_csel_load_sites(disassemble_with_addrs(rep["raw"])) == []


@pytest.mark.silicon
@pytest.mark.skipif(not _IS_DARWIN_ARM64, reason="Apple Silicon Mach-O toolchain required")
@pytest.mark.parametrize("opt_flag", ["-O2", "-O3", "-Os"])
def test_generalized_40b_curve25519_and_48b_p384_ct_repair(opt_flag: str):
    c_src = """
#include <stdint.h>
void curve25519_cmov40(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)-(cond & 1ULL);
    for (int i = 0; i < 40; i++) dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
}
void p384_cmov48(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)-(cond & 1ULL);
    for (int i = 0; i < 48; i++) dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
}
void curve25519_cswap40(uint64_t *a, uint64_t *b, uint64_t cond) {
    uint64_t mask = -(cond & 1ULL);
    for (int i = 0; i < 5; i++) {
        uint64_t t = (a[i] ^ b[i]) & mask;
        a[i] ^= t;
        b[i] ^= t;
    }
}
"""
    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "curves.c"
        o_in = Path(td) / "in.o"
        o_out = Path(td) / "out.o"
        c_path.write_text(c_src)
        subprocess.run([find_clang(), opt_flag, "-c", str(c_path), "-o", str(o_in)], check=True)
        m = optimize_object_file(str(o_in), str(o_out), repair_ct=True, alias_mode="partitions")
        assert m["summary"]["ct_leaks_repaired"] >= 2, f"expected >=2 curve CT repairs at {opt_flag}: {m['summary']}"
        rc = recheck_object_pair(str(o_in), str(o_out), require_ct=True, alias_mode="partitions")
        assert rc["verdict"] == "VERIFIED_EQUIV", f"curve recheck failed at {opt_flag}: {rc}"


@pytest.mark.silicon
@pytest.mark.skipif(not _IS_DARWIN_ARM64, reason="Apple Silicon Mach-O toolchain required")
@pytest.mark.parametrize("opt_flag", ["-O2", "-O3", "-Os"])
def test_anc_opt_repairs_clang_ct_cmov_and_cswap_and_rechecks(opt_flag: str):
    c_src = """
#include <stdint.h>
void openssl_ct_select_buf32_raw(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)-(cond & 1ULL);
    for (int i = 0; i < 32; i++) {
        dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
    }
}
void openssl_ct_cswap_u64x4(uint64_t *a, uint64_t *b, uint64_t cond) {
    uint64_t mask = -(cond & 1ULL);
    for (int i = 0; i < 4; i++) {
        uint64_t t = (a[i] ^ b[i]) & mask;
        a[i] ^= t;
        b[i] ^= t;
    }
}
"""
    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "ct.c"
        o_in = Path(td) / "in.o"
        o_out = Path(td) / "out.o"
        c_path.write_text(c_src)
        subprocess.run([find_clang(), opt_flag, "-c", str(c_path), "-o", str(o_in)], check=True)

        # Verify at least one symbol leaks before repair on Apple Clang
        pol = CTPolicy.from_preset("abi_secret_all_args")
        leaks_before = []
        for sym in parse_macho_obj(o_in):
            ct = prove_cfg_relational_ct_z3(sym.raw, policy=pol, timeout_ms=4000, max_steps=512, max_paths=32)
            if not ct.get("ct_proved"):
                leaks_before.append(sym.name)
        assert leaks_before, f"expected Clang {opt_flag} to emit at least one CT leak"

        res = optimize_object_file(
            str(o_in),
            str(o_out),
            repair_ct=True,
            alias_mode="partitions",
        )
        assert o_out.exists()
        patched_syms = [s for s in res.get("symbols", []) if s.get("patched")]
        assert len(patched_syms) >= len(leaks_before), (
            f"expected every leaking symbol in Clang {opt_flag} to be repaired: "
            f"leaks_before={leaks_before}, res={res.get('symbols')}"
        )

        # Clean-room independent recheck: equivalence + 2-safety CT on every symbol
        rc = recheck_object_pair(
            str(o_in),
            str(o_out),
            require_ct=True,
            alias_mode="partitions",
        )
        assert rc["verdict"] == "VERIFIED_EQUIV", f"clean-room recheck failed for {opt_flag}: {rc}"


@pytest.mark.silicon
@pytest.mark.skipif(not (_IS_DARWIN_ARM64 and _HAS_RUSTC), reason="macOS ARM64 + rustc required")
@pytest.mark.parametrize("opt_level", ["2", "3", "s"])
def test_anc_opt_repairs_rustc_ct_cmov_and_rechecks(opt_level: str):
    rs_path = ROOT / "docs" / "llvm_reports" / "06_rustc_release_vectorized_ct_leak" / "repro.rs"
    assert rs_path.exists()
    with tempfile.TemporaryDirectory() as td:
        o_in = Path(td) / f"repro_O{opt_level}.o"
        o_out = Path(td) / f"repro_O{opt_level}_repaired.o"
        subprocess.run(
            [
                "rustc",
                "--crate-type=lib",
                "-C",
                f"opt-level={opt_level}",
                "--emit=obj",
                str(rs_path),
                "-o",
                str(o_in),
            ],
            check=True,
        )
        res = optimize_object_file(
            str(o_in),
            str(o_out),
            repair_ct=True,
            alias_mode="partitions",
        )
        assert o_out.exists()
        patched = [s for s in res.get("symbols", []) if s.get("patched")]
        assert len(patched) >= 1, f"rustc -C opt-level={opt_level} was not repaired: {res}"

        rc = recheck_object_pair(
            str(o_in),
            str(o_out),
            require_ct=True,
            alias_mode="partitions",
        )
        assert rc["verdict"] == "VERIFIED_EQUIV", f"recheck failed on rustc -O{opt_level}: {rc}"


@pytest.mark.silicon
@pytest.mark.skipif(not _IS_DARWIN_ARM64, reason="Apple Silicon Mach-O toolchain required")
def test_bridge_relational_ct_repair_fallback_handles_csel_load():
    import base64
    import hashlib
    import json
    import socket
    import threading
    from anc_opt.bridge_server import AncBridgeState, make_bridge_handler

    c_src = """
#include <stdint.h>
void ct_cmov_xor32(uint8_t *dst, const uint8_t *src, uint64_t cond) {
    uint8_t mask = (uint8_t)-(cond & 1ULL);
    for (int i = 0; i < 32; i++) {
        dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
    }
}
"""
    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "k.c"
        o_path = Path(td) / "k.o"
        c_path.write_text(c_src)
        subprocess.run([find_clang(), "-O2", "-c", str(c_path), "-o", str(o_path)], check=True)
        raw_obj = o_path.read_bytes()

        state = AncBridgeState()
        handler_cls = make_bridge_handler(state)
        body = json.dumps(
            {
                "protocol_version": state.handshake.protocol_version,
                "catalog_sha256": state.handshake.catalog_sha256,
                "filename": "k.o",
                "payload_b64": base64.b64encode(raw_obj).decode("ascii"),
                "declared_sha256": hashlib.sha256(raw_obj).hexdigest(),
                "policy_preset": "abi_secret_all_args",
                "alias_mode": "partitions",
            }
        ).encode("utf-8")

        client_sock, server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        wire = (
            "POST /relational-ct-repair HTTP/1.1\r\n"
            "Host: 127.0.0.1:8765\r\n"
            f"X-ANC-Token: {state.session_token}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8") + body

        def _serve_one() -> None:
            try:
                handler_cls(server_sock, ("127.0.0.1", 50000), object())
            finally:
                server_sock.close()

        t = threading.Thread(target=_serve_one, daemon=True)
        t.start()
        try:
            client_sock.sendall(wire)
            chunks: list[bytes] = []
            while True:
                buf = client_sock.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
        finally:
            client_sock.close()
        t.join(timeout=30)

        raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
        head, _, resp_body = raw_resp.partition("\r\n\r\n")
        assert "200" in head.splitlines()[0], f"unexpected HTTP status: {head}\n{resp_body}"
        out = json.loads(resp_body)
        assert out.get("ok") is True, f"bridge /relational-ct-repair failed: {out}"
        assert out.get("diamonds_patched", 0) >= 1, f"expected csel->ldr fallback to patch: {out}"
        assert out.get("recheck_verdict") == "VERIFIED_EQUIV", out
        assert out.get("recheck_verified") is True, out
        assert out["symbols"][0]["before_ct_proved"] is False
        assert out["symbols"][0]["after_ct_proved"] is True


def test_normalize_capstone_arm64_branch_targets_and_neon():
    """Capstone emits single-digit branch targets without 0x (`#4`, `#8`); normalize to canonical hex."""
    from verifier.mem_lifter import _normalize_capstone_arm64

    assert _normalize_capstone_arm64("b.ne", "#4") == "b.ne\t0x4"
    assert _normalize_capstone_arm64("cbnz", "x8, #8") == "cbnz\tx8, 0x8"
    assert _normalize_capstone_arm64("tbz", "w2, #0, #0x3c") == "tbz\tw2, #0, 0x3c"
    assert _normalize_capstone_arm64("b", "#0x10") == "b\t0x10"
    assert _normalize_capstone_arm64("dup", "v4.16b, w8") == "dup.16b\tv4, w8"
    assert _normalize_capstone_arm64("bsl", "v4.16b, v2.16b, v0.16b") == "bsl.16b\tv4, v2, v0"

