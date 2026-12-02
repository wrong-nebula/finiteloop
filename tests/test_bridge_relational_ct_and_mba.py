"""Tests for bridge `/relational-ct-repair` endpoint and sound MBA de-obfuscation."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.bridge_server import BRIDGE_METHODS, create_bridge_server
from eval.mba_deobfuscator_bench import MBA_BENCHMARKS, _build_candidate_pool, _eval_vec_oracle
from mlx_compiler.arm64_asm_encoder import encode_arm64_asm
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.diff_oracle import M1DiffOracle


def _clang_env() -> dict[str, str]:
    env = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    env.setdefault("TMPDIR", "/tmp")
    return env


def test_bridge_methods_include_relational_ct_repair() -> None:
    assert "relational_ct_repair" in BRIDGE_METHODS


def test_mba_deobfuscation_sound_z3_proof() -> None:
    """Verify M1 I/O fingerprinting + deterministic encoder + Z3 prove MBA collapse."""
    oracle = M1DiffOracle()
    pool = _build_candidate_pool()
    pool_fps = [(asm, raw, _eval_vec_oracle(oracle, raw)) for asm, raw in pool]

    for name, obf_asm in MBA_BENCHMARKS[:4]:
        enc = encode_arm64_asm(obf_asm, require_ret=True)
        assert enc.ok
        target_fp = _eval_vec_oracle(oracle, enc.raw)
        proved = False
        for _asm, cand_raw, cand_fp in pool_fps:
            if cand_fp == target_fp and prove_arm64_equiv_z3(enc.raw, cand_raw, timeout_ms=3000)["proved_equiv"]:
                assert len(cand_raw) < len(enc.raw)
                proved = True
                break
        assert proved, f"Failed to soundly simplify {name}"


def test_bridge_relational_ct_repair_endpoint_end_to_end(tmp_path: Path) -> None:
    """Compile a leaky SESE-diamond Mach-O `.o`, send over `/relational-ct-repair`, verify Bitwuzla-certified CT patch."""
    try:
        server, state = create_bridge_server(host="127.0.0.1", port=0)
    except OSError:
        pytest.skip("Localhost socket bind blocked in sandbox")

    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        src = tmp_path / "leaky.c"
        obj = tmp_path / "leaky.o"
        src.write_text(
            "#include <stdint.h>\n"
            "uint64_t leaky_sel(uint64_t a, uint64_t b, uint64_t sel) {\n"
            "  uint64_t out;\n"
            "  __asm__ volatile(\"cbz %[s], 1f\\nadd %[o], %[a], %[b]\\nb 2f\\n1:\\nsub %[o], %[a], %[b]\\n2:\\n\"\n"
            "    : [o] \"=&r\"(out) : [s] \"r\"(sel), [a] \"r\"(a), [b] \"r\"(b));\n"
            "  return out;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.check_call(
            ["/usr/bin/clang", "-arch", "arm64", "-O2", "-c", str(src), "-o", str(obj)],
            env=_clang_env(),
        )
        raw_o = obj.read_bytes()
        sha = hashlib.sha256(raw_o).hexdigest()

        # 1. Handshake (disable any env HTTP_PROXY for loopback)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            hs_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/handshake",
                headers={"X-ANC-Token": state.session_token},
                method="GET",
            )
            with opener.open(hs_req, timeout=5) as r:
                hs = json.loads(r.read().decode())
        except Exception as exc:
            pytest.skip(f"Localhost HTTP blocked in sandbox: {exc}")
        assert hs["ok"] is True
        assert "relational_ct_repair" in hs["methods"]

        # 2. POST /relational-ct-repair
        payload = json.dumps({
            "filename": "leaky.o",
            "declared_sha256": sha,
            "payload_b64": base64.b64encode(raw_o).decode("ascii"),
            "policy_preset": "abi_secret_all_args",
            "alias_mode": "same_or_disjoint",
            "strict_cert": bool(shutil.which("bitwuzla")),
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/relational-ct-repair",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-ANC-Token": state.session_token,
                "X-ANC-Protocol": hs["protocol_version"],
                "X-ANC-Catalog-SHA256": hs["catalog_sha256"],
                "X-ANC-Request-ID": "test-relct-1",
            },
        )
        with opener.open(req, timeout=20) as r:
            resp = json.loads(r.read().decode())
        assert resp["ok"] is True
        assert resp["diamonds_patched"] >= 1
        assert resp["recheck_verified"] is True
        assert resp["recheck_verdict"] == "VERIFIED_EQUIV"
        sym0 = resp["symbols"][0]
        assert sym0["before_ct_proved"] is False
        assert sym0["after_ct_proved"] is True
        patched_bytes = base64.b64decode(resp["output_b64"])
        assert hashlib.sha256(patched_bytes).hexdigest() == resp["output_sha256"]
    finally:
        server.shutdown()
        server.server_close()
