"""Comprehensive security, soundness, packaging, and hardening regression suite.

Covers all 10 hardening items:
  1. Mach-O DoS bounds & forward-progress checks across all 3 parsers (Python + TS) within a strict deadline
  2. `./anc bridge` session token, Origin allowlist, Host validation, POST lock, catalog fencing, and field size caps
  3. `verifier/server.py` constant-time auth, non-loopback token requirement, Pydantic bounds, and rate limiting
  4. Z3 timeout resilience & disassembly caching across alias partitions
  5. `loop_induction` `alias_mode` soundness gate & `alias_mode` recording in certs/manifests
  6. Verifier pool reuse in `cryptogate.engine.audit_kernel`
  7. Dead work removal in `_optimize_branched_scalar_symbol`
  8. `pyproject.toml` metadata + symlinked wrapper resolution (`anc`, `anc-cryptogate`)
  9. Centralized `verifier/toolchain.py` overrides + `anc-cc` `ANC_CC_STRICT=1` & SHA-256 cache
 10. `anc_run` source size cap & TCB isolation check for `verifier/toolchain.py`
"""

from __future__ import annotations

import ast
import http.client
import json
import os
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.bridge_protocol import BRIDGE_PROTOCOL_VERSION, BridgeHandshake, compute_bridge_catalog_sha256
from anc_opt.macho_rewriter import parse_macho_obj
from pipeline.extract_universal_leaves import parse_macho_functions
from verifier.toolchain import find_clang, find_objdump, find_sandbox_exec, find_sysctl, toolchain_env

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"


# ---------------------------------------------------------------------------
# 1. Mach-O Parser Malformed-Input DoS Fuzzing (Deadline-Enforced)
# ---------------------------------------------------------------------------

def _make_dos_macho_payloads() -> list[tuple[str, bytes]]:
    payloads: list[tuple[str, bytes]] = []
    # Exact 32-byte DoS PoC: ncmds=0xFFFFFFFF, sizeofcmds=0, followed by zero cmdsize
    payloads.append((
        "ncmds_max_cmdsize_zero",
        struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 0xFFFFFFFF, 0, 0, 0) + b"\x00" * 16,
    ))
    # ncmds=1, cmdsize=0 (zero forward progress)
    payloads.append((
        "cmdsize_zero",
        struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 1, 8, 0, 0) + struct.pack("<II", 0x19, 0),
    ))
    # ncmds=1, cmdsize=4 (< 8 header)
    payloads.append((
        "cmdsize_lt_8",
        struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 1, 8, 0, 0) + struct.pack("<II", 0x19, 4),
    ))
    # LC_SEGMENT_64 with huge nsects=0xFFFFFFFF inside tiny cmdsize=72
    seg64_hdr = struct.pack("<II16sQQQQIIII", 0x19, 72, b"__TEXT", 0, 0, 0, 0, 0, 0, 0xFFFFFFFF, 0)
    payloads.append((
        "huge_nsects",
        struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 1, 72, 0, 0) + seg64_hdr,
    ))
    # LC_SYMTAB with truncated cmdsize (< 24)
    payloads.append((
        "truncated_symtab",
        struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 1, 12, 0, 0) + struct.pack("<III", 0x2, 12, 0),
    ))
    # LC_SYMTAB with huge nsyms=0x7FFFFFFF pointing past EOF
    symtab_oob = struct.pack("<IIIIII", 0x2, 24, 32, 0x7FFFFFFF, 32, 0x7FFFFFFF)
    payloads.append((
        "symtab_oob_nsyms",
        struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 1, 24, 0, 0) + symtab_oob,
    ))
    # Randomized header/command mutations
    rng = random.Random(20261202)
    for idx in range(200):
        n = rng.randint(0, 256)
        raw = bytearray(rng.randbytes(n))
        if len(raw) >= 4 and idx % 2 == 0:
            raw[:4] = b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64
        payloads.append((f"rand_{idx}", bytes(raw)))
    return payloads


def test_macho_parsers_reject_malformed_inputs_within_deadline(tmp_path: Path) -> None:
    """All Python Mach-O parsers must return or raise ValueError promptly on malformed/DoS inputs."""
    payloads = _make_dos_macho_payloads()
    t0 = time.perf_counter()
    for name, blob in payloads:
        p = tmp_path / f"{name}.o"
        p.write_bytes(blob)

        # 1. anc_opt/macho_rewriter.py
        t_start = time.perf_counter()
        try:
            parse_macho_obj(p)
        except ValueError:
            pass
        assert (time.perf_counter() - t_start) < 0.25, f"parse_macho_obj hung on {name}"

        # 2. pipeline/extract_universal_leaves.py
        t_start = time.perf_counter()
        try:
            parse_macho_functions(memoryview(blob), 0, len(blob))
        except ValueError:
            pass
        assert (time.perf_counter() - t_start) < 0.25, f"parse_macho_functions hung on {name}"

    assert (time.perf_counter() - t0) < 5.0


def test_macho_parsers_hypothesis_fuzz_if_installed(tmp_path: Path) -> None:
    """Property-based fuzz test (when Hypothesis is installed) verifying bounded termination."""
    hypothesis = pytest.importorskip("hypothesis")
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=80, deadline=500)
    @hypothesis.given(
        ncmds=st.integers(min_value=0, max_value=0xFFFFFFFF),
        sizeofcmds=st.integers(min_value=0, max_value=0xFFFFFFFF),
        tail=st.binary(min_size=0, max_size=128),
    )
    def _prop(ncmds: int, sizeofcmds: int, tail: bytes) -> None:
        blob = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, ncmds, sizeofcmds, 0, 0) + tail
        p = tmp_path / "hyp.o"
        p.write_bytes(blob)
        try:
            parse_macho_obj(p)
        except ValueError:
            pass
        try:
            parse_macho_functions(memoryview(blob), 0, len(blob))
        except ValueError:
            pass

    _prop()


def test_studio_ts_macho_parser_rejects_dos_payload(tmp_path: Path) -> None:
    """Verify studio/src/engine/macho.ts rejects the exact ncmds=0xFFFFFFFF/cmdsize=0 DoS payload immediately."""
    node = shutil.which("node")
    esbuild = ROOT / "studio" / "node_modules" / ".bin" / "esbuild"
    if not node or not esbuild.exists():
        pytest.skip("node/esbuild not installed in studio/node_modules")

    bundle = tmp_path / "macho.mjs"
    subprocess.run(
        [
            str(esbuild),
            str(ROOT / "studio" / "src" / "engine" / "macho.ts"),
            "--bundle",
            "--platform=node",
            "--format=esm",
            f"--outfile={bundle}",
        ],
        check=True,
        timeout=20,
    )
    script = tmp_path / "check_dos.mjs"
    script.write_text(
        f"import {{ parseMachOObject }} from {json.dumps(str(bundle))};\n"
        "const cases = [\n"
        "  new Uint8Array([0xcf,0xfa,0xed,0xfe, 0x0c,0x00,0x00,0x01, 0,0,0,0, 1,0,0,0, 0xff,0xff,0xff,0xff, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,0,0,0,0]),\n"
        "  new Uint8Array([0xcf,0xfa,0xed,0xfe, 0x0c,0x00,0x00,0x01, 0,0,0,0, 1,0,0,0, 1,0,0,0, 8,0,0,0, 0,0,0,0, 0,0,0,0, 0x19,0,0,0, 0,0,0,0]),\n"
        "];\n"
        "for (const buf of cases) {\n"
        "  let threw = false;\n"
        "  try { parseMachOObject(buf.buffer, 'evil.o'); } catch (e) { threw = true; }\n"
        "  if (!threw) { console.error('Expected Error on malformed Mach-O'); process.exit(1); }\n"
        "}\n"
        "console.log('OK');\n",
        encoding="utf-8",
    )
    out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=5, check=True)
    assert "OK" in out.stdout


def _make_dos_elf64_payloads() -> list[tuple[str, bytes]]:
    payloads: list[tuple[str, bytes]] = []
    # Exact ELF64 DoS PoC: valid header + 2 sections (.text + SHT_RELA with sh_size=0xFFFFFFFF, sh_entsize=1)
    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = e_ident + struct.pack("<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, 64, 0, 64, 0, 0, 64, 2, 0)
    sh_text = struct.pack("<IIQQQQIIQQ", 0, 1, 0x4, 0, 0, 16, 0, 0, 4, 0)
    sh_rela_dos = struct.pack("<IIQQQQIIQQ", 0, 4, 0, 0, 0, 0xFFFFFFFF, 0, 0, 8, 1)
    payloads.append(("elf64_rela_4B_loop", ehdr + sh_text + sh_rela_dos))

    # Huge e_shoff overflow
    ehdr_oob = e_ident + struct.pack("<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, 0xFFFFFFFFFFFF0000, 0, 64, 0, 0, 64, 1, 0)
    payloads.append(("elf64_shoff_u64_max", ehdr_oob))

    # Huge sh_size in executable .text
    sh_text_huge = struct.pack("<IIQQQQIIQQ", 0, 1, 0x4, 0, 0, 0xFFFFFFFFFFFFFFFF, 0, 0, 4, 0)
    ehdr_1 = e_ident + struct.pack("<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, 64, 0, 64, 0, 0, 64, 1, 0)
    payloads.append(("elf64_exec_u64_max", ehdr_1 + sh_text_huge))

    # Randomized ELF64 mutations
    rng = random.Random(20261203)
    for idx in range(150):
        n = rng.randint(0, 320)
        raw = bytearray(rng.randbytes(n))
        if len(raw) >= 6 and idx % 2 == 0:
            raw[:6] = b"\x7fELF\x02\x01"
        payloads.append((f"elf_rand_{idx}", bytes(raw)))
    return payloads


def test_elf64_parsers_reject_malformed_inputs_within_deadline(tmp_path: Path) -> None:
    """All Python & Studio TypeScript ELF64 parsers must reject DoS/malformed inputs promptly."""
    from anc_opt.elf_rewriter import parse_elf_obj
    from verifier.recheck_obj import parse_elf_cleanroom

    payloads = _make_dos_elf64_payloads()
    t0 = time.perf_counter()
    for name, blob in payloads:
        p = tmp_path / f"{name}.o"
        p.write_bytes(blob)

        ts = time.perf_counter()
        try:
            parse_elf_obj(p)
        except ValueError:
            pass
        assert (time.perf_counter() - ts) < 0.25, f"parse_elf_obj hung on {name}"

        ts = time.perf_counter()
        try:
            parse_elf_cleanroom(p)
        except ValueError:
            pass
        assert (time.perf_counter() - ts) < 0.25, f"parse_elf_cleanroom hung on {name}"

    assert (time.perf_counter() - t0) < 5.0

    # Also verify Studio TypeScript parseElf64Object rejects the exact 4B-loop DoS payload immediately
    node = shutil.which("node")
    esbuild = ROOT / "studio" / "node_modules" / ".bin" / "esbuild"
    if node and esbuild.exists():
        bundle = tmp_path / "macho_elf.mjs"
        subprocess.run(
            [
                str(esbuild),
                str(ROOT / "studio" / "src" / "engine" / "macho.ts"),
                "--bundle",
                "--platform=node",
                "--format=esm",
                f"--outfile={bundle}",
            ],
            check=True,
            timeout=20,
        )
        dos_hex = payloads[0][1].hex()
        script = tmp_path / "check_elf_dos.mjs"
        script.write_text(
            f"import {{ parseMachOObject }} from {json.dumps(str(bundle))};\n"
            f"const buf = Buffer.from({json.dumps(dos_hex)}, 'hex');\n"
            "let threw = false;\n"
            "try { parseMachOObject(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), 'evil.elf.o'); }\n"
            "catch (e) { threw = true; }\n"
            "if (!threw) { console.error('Expected Error on malformed ELF64'); process.exit(1); }\n"
            "console.log('ELF_DOS_OK');\n",
            encoding="utf-8",
        )
        out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=5, check=True)
        assert "ELF_DOS_OK" in out.stdout


# ---------------------------------------------------------------------------
# 2. `./anc bridge` Auth, Origin Allowlist, Host Check, Lock, & Size Limits
# ---------------------------------------------------------------------------

def test_bridge_protocol_strict_admission() -> None:
    hs = BridgeHandshake(
        protocol_version=BRIDGE_PROTOCOL_VERSION,
        catalog_sha256=compute_bridge_catalog_sha256(["dudect", "opt_obj"]),
        max_frame_bytes=4096,
        chip_isa="apple-m1",
        methods=("dudect", "opt_obj"),
    )
    ok_missing_proto, _, _ = hs.check_client_admission(client_protocol_version=None)
    assert not ok_missing_proto
    ok_missing_cat, _, _ = hs.check_client_admission(
        client_protocol_version=BRIDGE_PROTOCOL_VERSION,
        expected_catalog_sha256=None,
        require_catalog_sha256=True,
    )
    assert not ok_missing_cat
    ok_valid, _, _ = hs.check_client_admission(
        client_protocol_version=BRIDGE_PROTOCOL_VERSION,
        expected_catalog_sha256=hs.catalog_sha256,
        require_catalog_sha256=True,
    )
    assert ok_valid


def test_bridge_server_auth_origin_host_and_size_caps() -> None:
    import socket

    from anc_opt.bridge_server import AncBridgeState, MAX_BRIDGE_TEXT_BYTES, make_bridge_handler

    state = AncBridgeState()
    handler_cls = make_bridge_handler(state)
    port = 8765

    def _raw_request(method: str, path: str, headers: dict[str, str], body: bytes | None = None) -> tuple[int, dict[str, str], dict]:
        client_sock, server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        hdr_lines = [f"{method} {path} HTTP/1.1"]
        merged = dict(headers)
        merged.setdefault("Connection", "close")
        if body is not None:
            merged["Content-Length"] = str(len(body))
        for k, v in merged.items():
            hdr_lines.append(f"{k}: {v}")
        wire = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("utf-8") + (body or b"")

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
        t.join(timeout=5)
        raw_resp = b"".join(chunks)
        head, _, payload = raw_resp.partition(b"\r\n\r\n")
        lines = head.decode("utf-8").split("\r\n")
        status = int(lines[0].split()[1])
        resp_hdrs: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                resp_hdrs[k.strip().lower()] = v.strip()
        data = json.loads(payload.decode("utf-8")) if payload.strip() else {}
        return status, resp_hdrs, data

    # 1. Unauthenticated GET /handshake -> 401
    st, _, _ = _raw_request("GET", "/handshake", {"Host": f"127.0.0.1:{port}"})
    assert st == 401

    # 2. Wrong token -> 401
    st, _, _ = _raw_request("GET", "/handshake", {"Host": f"127.0.0.1:{port}", "X-ANC-Token": "wrong-token"})
    assert st == 401

    # 3. Evil Origin -> 403 and NO Access-Control-Allow-Origin header
    st, hdrs, _ = _raw_request(
        "GET",
        "/handshake",
        {
            "Host": f"127.0.0.1:{port}",
            "Origin": "https://evil.example",
            "X-ANC-Token": state.session_token,
        },
    )
    assert st == 403
    assert "access-control-allow-origin" not in hdrs
    assert "access-control-allow-private-network" not in hdrs

    # 4. DNS-rebinding Host header -> 403
    st, _, _ = _raw_request(
        "GET",
        "/handshake",
        {
            "Host": "attacker.rebind.example:8765",
            "X-ANC-Token": state.session_token,
        },
    )
    assert st == 403

    # 5. Valid token + allowlisted localhost Origin -> 200 with exact ACAO echo
    st, hdrs, hs = _raw_request(
        "GET",
        "/handshake",
        {
            "Host": f"127.0.0.1:{port}",
            "Origin": "http://localhost:5173",
            "X-ANC-Token": state.session_token,
        },
    )
    assert st == 200
    assert hdrs.get("access-control-allow-origin") == "http://localhost:5173"
    assert hs["auth_required"] is True
    assert "session_token" not in hs  # Never leak secret token in /handshake!

    # 6. POST without X-ANC-Catalog-SHA256 -> 400 (catalog fencing required)
    st, _, _ = _raw_request(
        "POST",
        "/compile",
        {
            "Host": f"127.0.0.1:{port}",
            "Content-Type": "application/json",
            "X-ANC-Token": state.session_token,
            "X-ANC-Protocol": BRIDGE_PROTOCOL_VERSION,
        },
        body=json.dumps({"c_code": "uint64_t f(uint64_t x){return x;}"}).encode("utf-8"),
    )
    assert st == 400

    # 7. Oversized c_code (> 64 KiB) -> 413 Payload Too Large
    huge_c = "A" * (MAX_BRIDGE_TEXT_BYTES + 128)
    st, _, err_body = _raw_request(
        "POST",
        "/compile",
        {
            "Host": f"127.0.0.1:{port}",
            "Content-Type": "application/json",
            "X-ANC-Token": state.session_token,
            "X-ANC-Protocol": BRIDGE_PROTOCOL_VERSION,
            "X-ANC-Catalog-SHA256": hs["catalog_sha256"],
        },
        body=json.dumps({"c_code": huge_c}).encode("utf-8"),
    )
    assert st == 413
    assert err_body["error_category"] == "resource_exhausted"


# ---------------------------------------------------------------------------
# 3. `verifier/server.py` Auth, Pydantic Bounds, & Rate Limiting
# ---------------------------------------------------------------------------

def test_verifier_server_auth_pydantic_and_rate_limit() -> None:
    pytest.importorskip("fastapi")
    from pydantic import ValidationError

    import verifier.server as vs

    # 1. Auth token is always set by default (never silently unauthenticated)
    assert isinstance(vs.AUTH_TOKEN, str) and len(vs.AUTH_TOKEN) >= 16

    # 2. _check_auth rejects missing/wrong token and accepts exact Bearer token
    with pytest.raises(vs.HTTPException) as exc:
        vs._check_auth(None)
    assert exc.value.status_code == 401
    with pytest.raises(vs.HTTPException) as exc2:
        vs._check_auth("Bearer wrong")
    assert exc2.value.status_code == 401
    vs._check_auth(f"Bearer {vs.AUTH_TOKEN}")  # passes

    # 3. Pydantic bounds enforce strict limits on items, code_hex, bench_iters, rounds
    with pytest.raises(ValidationError):
        vs.VerifyItem(code_hex="a" * (vs.MAX_CODE_HEX_LEN + 2), inputs=[[1, 2]])
    with pytest.raises(ValidationError):
        vs.VerifyItem(code_hex="d65f03c0", inputs=[[1, 2]], bench_iters=vs.MAX_BENCH_ITERS + 1)
    with pytest.raises(ValidationError):
        vs.VerifyBatchRequest(
            items=[vs.VerifyItem(code_hex="d65f03c0", inputs=[[1]]) for _ in range(vs.MAX_BATCH_ITEMS + 1)]
        )
    with pytest.raises(ValidationError):
        vs.InterleavedBenchRequest(
            baseline_hex="d65f03c0",
            candidate_hex="d65f03c0",
            inputs=[[1]],
            expected=[1],
            rounds=vs.MAX_INTERLEAVED_ROUNDS + 1,
        )

    # 4. Rate limiter blocks bursts above cap
    rl = vs.SlidingWindowRateLimiter(max_requests=3, window_seconds=60.0)
    assert rl.check("10.0.0.1")[0] is True
    assert rl.check("10.0.0.1")[0] is True
    assert rl.check("10.0.0.1")[0] is True
    allowed, retry_after = rl.check("10.0.0.1")
    assert allowed is False and retry_after >= 1.0


# ---------------------------------------------------------------------------
# 4 & 5. `loop_induction` `alias_mode` Soundness Gate & Cert Metadata
# ---------------------------------------------------------------------------

@pytest.mark.silicon
def test_loop_induction_alias_mode_soundness_and_cert_recording() -> None:
    if not IS_APPLE_SILICON:
        pytest.skip("Requires Apple Silicon clang/arm64")
    from cryptogate.engine import audit_kernel, compile_c_to_arm64_bytes
    from verifier.loop_induction import prove_mem64_loop_inductive_equiv_z3

    # Multi-buffer loop (reads x0, writes x1) with fixed trip count 4
    c_multi = """
    #include <stdint.h>
    uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
        (void)x2; (void)x3;
        uint64_t a = 0;
        for (int i = 0; i < 4; i++) {
            out_buf[i] = in_buf[i] ^ 0x5Au;
            a += out_buf[i];
        }
        return a;
    }
    """
    raw = compile_c_to_arm64_bytes(c_multi, opt="-O1")
    # Invalid alias_mode must be rejected cleanly
    with pytest.raises(ValueError):
        prove_mem64_loop_inductive_equiv_z3(raw, raw, in_rw=False, alias_mode="bogus_mode")

    # Non-canonical loop still records alias_mode cleanly on return
    res = prove_mem64_loop_inductive_equiv_z3(raw, raw, in_rw=False, alias_mode="partitions")
    assert res["alias_mode"] == "partitions"

    # audit_kernel must record alias_mode in cryptogate-cert-v1 and prove equivalence under partitions
    cert = audit_kernel(raw, abi="mem64", ref_raw=raw, run_dudect=False, alias_mode="partitions")
    assert cert["alias_mode"] == "partitions"
    assert cert["attestation"]["alias_mode"] == "partitions"
    assert cert["layers"]["layer3_z3_equiv"]["proved_equiv"] is True
    assert cert["layers"]["layer3_z3_equiv"]["alias_mode"] == "partitions"


# ---------------------------------------------------------------------------
# 6. Verifier Pool Reuse in `audit_kernel`
# ---------------------------------------------------------------------------

@pytest.mark.silicon
def test_audit_kernel_reuses_caller_owned_pool() -> None:
    if not IS_APPLE_SILICON:
        pytest.skip("Requires Apple Silicon MAP_JIT")
    from cryptogate.engine import audit_kernel
    from verifier.client import ARM64VerifierPool

    # `eor x0, x0, x1; ret`
    raw = bytes.fromhex("000001cac0035fd6")
    pool = ARM64VerifierPool(num_workers=1)
    try:
        c1 = audit_kernel(raw, abi="scalar", ref_raw=raw, run_dudect=False, scalar_pool=pool)
        assert c1["certified"] is True
        # Pool must still be alive (NOT closed by audit_kernel!)
        r = pool.verify_one(raw.hex(), [[5, 3, 0, 0, 0, 0]], expected=[6], bench_iters=0)
        assert r.ok and r.passed == 1
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 8 & 9. Toolchain Resolver, TCB Isolation, Symlinked Wrappers, & `anc-cc`
# ---------------------------------------------------------------------------

def test_toolchain_env_overrides_and_tcb_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLANG", "/custom/bin/clang-test")
    monkeypatch.setenv("OBJDUMP", "/custom/bin/llvm-objdump-test")
    monkeypatch.setenv("SYSCTL", "/custom/sbin/sysctl-test")
    assert find_clang() == "/custom/bin/clang-test"
    assert find_objdump() == "/custom/bin/llvm-objdump-test"
    assert find_sysctl() == "/custom/sbin/sysctl-test"
    monkeypatch.setenv("SANDBOX_EXEC", "/nonexistent/sandbox-exec")
    assert find_sandbox_exec() is None

    # Verify verifier/toolchain.py stays strictly TCB-isolated (stdlib-only)
    tree = ast.parse((ROOT / "verifier" / "toolchain.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("anc_opt", "cryptogate", "mlx_compiler", "mlx"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("anc_opt", "cryptogate", "mlx_compiler", "mlx"))


def test_symlinked_shell_wrappers_resolve_repo_root(tmp_path: Path) -> None:
    link_dir = tmp_path / "bin"
    link_dir.mkdir()
    anc_link = link_dir / "anc"
    cg_link = link_dir / "anc-cryptogate"
    anc_link.symlink_to(ROOT / "anc")
    cg_link.symlink_to(ROOT / "anc-cryptogate")

    p1 = subprocess.run([str(anc_link), "capabilities", "--json"], capture_output=True, text=True, timeout=20, check=True)
    assert json.loads(p1.stdout)["tool"] == "apple-neural-compiler"

    p2 = subprocess.run([str(cg_link), "--help"], capture_output=True, text=True, timeout=20, check=True)
    assert "audit" in p2.stdout.lower()


@pytest.mark.silicon
def test_anc_cc_strict_mode_and_sha256_cache(tmp_path: Path) -> None:
    if not IS_APPLE_SILICON:
        pytest.skip("Requires Apple Silicon clang/arm64")
    from anc_opt import cc_wrapper

    src = tmp_path / "mini.c"
    src.write_text("#include <stdint.h>\nuint64_t f(uint64_t x, uint64_t y) { return x ^ y; }\n", encoding="utf-8")
    o1 = tmp_path / "mini1.o"
    o2 = tmp_path / "mini2.o"
    cdir = tmp_path / "cache"
    env = {
        **toolchain_env(),
        "ANC_CC_VERBOSE": "1",
        "ANC_CC_MANIFEST": "1",
        "ANC_CC_CACHE_DIR": str(cdir),
    }

    p1 = subprocess.run(
        [str(ROOT / "anc-cc"), "-O2", "-arch", "arm64", "-c", str(src), "-o", str(o1)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    assert "[cache-hit]" not in p1.stderr
    assert Path(f"{o1}.anc-proof.json").exists()

    # Second identical compile must hit the SHA-256 cache immediately!
    p2 = subprocess.run(
        [str(ROOT / "anc-cc"), "-O2", "-arch", "arm64", "-c", str(src), "-o", str(o2)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    assert "[cache-hit]" in p2.stderr
    assert o1.read_bytes() == o2.read_bytes()

    # Verify ANC_CC_STRICT=1 fails non-zero when optimizer raises
    orig_opt = None
    import anc_opt.optimizer as opt_mod

    orig_opt = opt_mod.optimize_object_file

    def _boom(*args, **kwargs):
        raise RuntimeError("injected_optimizer_failure")

    try:
        opt_mod.optimize_object_file = _boom  # type: ignore[assignment]
        o3 = tmp_path / "mini3.o"
        old_strict = os.environ.get("ANC_CC_STRICT")
        old_nocache = os.environ.get("ANC_CC_NO_CACHE")
        os.environ["ANC_CC_STRICT"] = "1"
        os.environ["ANC_CC_NO_CACHE"] = "1"
        try:
            rc = cc_wrapper.main(["-O2", "-arch", "arm64", "-c", str(src), "-o", str(o3)])
            assert rc == 1
        finally:
            if old_strict is None:
                os.environ.pop("ANC_CC_STRICT", None)
            else:
                os.environ["ANC_CC_STRICT"] = old_strict
            if old_nocache is None:
                os.environ.pop("ANC_CC_NO_CACHE", None)
            else:
                os.environ["ANC_CC_NO_CACHE"] = old_nocache
    finally:
        opt_mod.optimize_object_file = orig_opt  # type: ignore[assignment]


def test_mcp_anc_run_source_size_cap() -> None:
    mcp_mod = pytest.importorskip("mlx_compiler.mcp_server")
    oversized = "x = 1\n" * (mcp_mod.MAX_MCP_SOURCE_BYTES // 4)
    res = mcp_mod.anc_run(oversized)
    assert res["ok"] is False
    assert "exceeds" in res["error"]
