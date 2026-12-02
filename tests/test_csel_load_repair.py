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
