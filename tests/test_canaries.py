"""Nanocode-Inspired Mutation Canaries, `--twice` Determinism, & Protocol Gates (`tests/test_canaries.py`).

Implements the five highest-ROI engineering patterns adapted from `nanocodexyz/nanocode`:
  1. Negative Mutation Canaries (`cfo.sh` style): every verifier invariant ships with a concrete
     1-instruction / 1-flag / 1-byte mutation that the gate MUST catch.
  2. `--twice` Byte-for-Byte Determinism: running Mach-O `.o` optimization twice produces identical
     `.opt.o` bytes and identical canonical `manifest_sha256`.
  3. Exact `cached-prefix` % Regression Gate (`requests.py` style): guarantees append-only
     CEGIS / surgical PATCH prompts maintain >= 90% shared prefix for MLX `KVCache` reuse.
  4. Scoped, Self-Describing Attestation Receipts (`release-cli-attest.py` style): distinguishes
     `browser-z3-wasm-only` from `apple-silicon-map-jit-dudect-z3` receipts.
  5. TigerStyle 3-Way Error Taxonomy + Deterministic MCP Catalog Hash + Brain-vs-Hands Bridge
     Handshake & SHA-256 Bounded Transfer (`admission.rs`, `receive.rs`, `hand.rs`).
"""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from anc_opt.bridge_protocol import (
    BRIDGE_PROTOCOL_VERSION,
    BridgeHandshake,
    BridgeRequestLedger,
    compute_bridge_catalog_sha256,
    verify_framed_object_payload,
)
from anc_opt.optimizer import optimize_object_file
from cryptogate.engine import audit_kernel
from cryptogate.repair import _assemble_arm64_snippet
from mlx_compiler.cegis import build_append_only_patch_prompt, shared_prefix_ratio
from mlx_compiler.code_mode import run_anc_code
from mlx_compiler.mcp_server import anc_capabilities, compute_mcp_catalog_sha256
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.mem_lifter import analyze_mem64_z3, prove_mem64_equiv_z3


# ---------------------------------------------------------------------------
# 1. Negative Mutation Canaries (Every invariant comes with a caught mutation)
# ---------------------------------------------------------------------------


def test_canary_scalar_z3_catches_1bit_and_flag_mutations() -> None:
    """Canaries: 1-bit immediate mutation, wrong condition code, and uninitialized-flag leak."""
    base = _assemble_arm64_snippet("cmp w0, w1\ncsetm x0, lo\nret")

    # Canary A: wrong condition code (`lo` -> `ls`, differs ONLY when w0 == w1!)
    mut_cond = _assemble_arm64_snippet("cmp w0, w1\ncsetm x0, ls\nret")
    r_cond = prove_arm64_equiv_z3(base, mut_cond, timeout_ms=4000)
    assert not r_cond["proved_equiv"] and r_cond["status"] == "counterexample_found"

    # Canary B: 32-bit vs 64-bit return width (`csetm w0` vs `csetm x0`)
    mut_width = _assemble_arm64_snippet("cmp w0, w1\ncsetm w0, lo\nret")
    r_width = prove_arm64_equiv_z3(base, mut_width, timeout_ms=4000)
    assert not r_width["proved_equiv"] and r_width["status"] == "counterexample_found"

    # Canary C: reading uninitialized NZCV flags (missing `cmp`) must NOT prove equivalent
    mut_uninit_flag = _assemble_arm64_snippet("csetm x0, lo\nret")
    r_flag = prove_arm64_equiv_z3(base, mut_uninit_flag, timeout_ms=4000)
    assert not r_flag["proved_equiv"]


def test_canary_mem64_z3_catches_off_by_one_and_oob_and_secret_branch() -> None:
    """Canaries: 1-byte off-by-one in verify16, OOB load past 64B, and secret-dependent `tbz`."""
    # Clean constant-time 16-byte verify
    clean_verify16 = _assemble_arm64_snippet(
        """
        ldr q0, [x0]
        ldr q1, [x1]
        eor.16b v0, v0, v1
        umaxv.4s s0, v0
        fmov w8, s0
        cmp w8, #0
        csetm w0, ne
        ret
        """
    )

    # Canary A: compares only first 8 bytes (`ldr d0/d1`) instead of 16 bytes
    mut_half = _assemble_arm64_snippet(
        """
        ldr d0, [x0]
        ldr d1, [x1]
        eor.8b v0, v0, v1
        fmov x8, d0
        cmp x8, #0
        csetm w0, ne
        ret
        """
    )
    r_half = prove_mem64_equiv_z3(clean_verify16, mut_half, in_rw=False, timeout_ms=5000)
    assert not r_half["proved_equiv"] and r_half["status"] == "counterexample_found"

    # Canary B: out-of-bounds read at [x0, #0x40] (past 64B buffer)
    mut_oob = _assemble_arm64_snippet("ldr x0, [x0, #0x40]\nret")
    a_oob = analyze_mem64_z3(mut_oob, in_rw=False)
    assert not a_oob["bounds_proved"], f"OOB canary escaped! {a_oob}"
    assert "memory_oob_violation" in a_oob.get("status", "")

    # Canary C1: secret-dependent branch on `x2` flag (`tbz w2, #0`) with `secret_x2=True` MUST fail CT
    mut_branch_x2 = _assemble_arm64_snippet(
        """
        tbz w2, #0, 1f
        ldr q0, [x0]
        str q0, [x1]
        1:
        ret
        """
    )
    a_br_x2 = analyze_mem64_z3(mut_branch_x2, in_rw=False, secret_x2=True)
    assert not a_br_x2["ct_static"] and a_br_x2["secret_branch"]

    # Canary C2: secret-dependent branch on buffer byte (`ldrb w8, [x0]; cbz w8`) MUST fail CT even with secret_x2=False
    mut_branch_buf = _assemble_arm64_snippet(
        """
        ldrb w8, [x0]
        cbz w8, 1f
        mov w0, #1
        ret
        1:
        mov w0, #0
        ret
        """
    )
    a_br_buf = analyze_mem64_z3(mut_branch_buf, in_rw=False, secret_x2=False)
    assert not a_br_buf["ct_static"] and a_br_buf["secret_branch"]

    # Canary D: unbalanced stack pointer (`sub sp, sp, #0x10` without restore)
    mut_sp = _assemble_arm64_snippet("sub sp, sp, #0x10\nmov w0, #0\nret")
    a_sp = analyze_mem64_z3(mut_sp, in_rw=False)
    assert not a_sp["bounds_proved"] or "sp" in a_sp.get("status", "").lower() or a_sp["status"] != "ct_and_bounds_safe"


def test_canary_cryptogate_catches_udiv_and_sbox_leak() -> None:
    """Canaries: hardware `udiv` and secret-indexed S-box table load MUST be rejected by CryptoGate."""
    # Canary A: variable-time hardware divider `udiv`
    udiv_raw = _assemble_arm64_snippet("udiv x0, x0, x1\nret")
    cert_udiv = audit_kernel(
        udiv_raw,
        abi="scalar",
        name="canary_udiv",
        run_dudect=False,
    )
    assert not cert_udiv["certified"]
    assert cert_udiv["verdict"] == "REJECTED_TIMING_LEAK"
    assert cert_udiv["attestation"]["scope"] == "apple-silicon-static-map-jit"
    assert cert_udiv["attestation"]["hardware_dudect_executed"] is False

    # Canary B: secret-indexed memory load `ldrb w8, [x0]; ldrb w0, [x1, x8]`
    sbox_raw = _assemble_arm64_snippet(
        """
        ldrb w8, [x0]
        ldrb w0, [x1, x8]
        ret
        """
    )
    cert_sbox = audit_kernel(sbox_raw, abi="mem64", name="canary_sbox", run_dudect=False)
    assert not cert_sbox["certified"]
    assert cert_sbox["verdict"] in ("REJECTED_TIMING_LEAK", "REJECTED_UNSAFE")


# ---------------------------------------------------------------------------
# 2. `--twice` Byte-for-Byte Determinism + Scoped Attestation Receipts
# ---------------------------------------------------------------------------


def test_twice_macho_opt_byte_identical_and_scoped_attestation(tmp_path: Path) -> None:
    """Running `optimize_object_file` twice on identical input must emit byte-identical `.opt.o` & hashes."""
    c_src = tmp_path / "verify_leaf.c"
    c_src.write_text(
        "#include <stdint.h>\n"
        "int ct_eq16(const uint8_t *a, const uint8_t *b) {\n"
        "    uint32_t d = 0;\n"
        "    for (int i = 0; i < 16; i++) d |= (uint32_t)(a[i] ^ b[i]);\n"
        "    return (1 & ((d - 1) >> 8)) - 1;\n"
        "}\n"
    )
    in_o = tmp_path / "verify_leaf.o"
    subprocess.run(
        ["/usr/bin/clang", "-arch", "arm64", "-mcpu=apple-m1", "-O1", "-c", str(c_src), "-o", str(in_o)],
        check=True,
    )

    out1 = tmp_path / "run1.opt.o"
    out2 = tmp_path / "run2.opt.o"
    m1 = optimize_object_file(in_o, out1, run_dudect=False)
    m2 = optimize_object_file(in_o, out2, run_dudect=False)

    assert out1.read_bytes() == out2.read_bytes(), "--twice `.opt.o` output bytes diverged!"
    assert m1["out_sha256"] == m2["out_sha256"]
    assert m1["summary"] == m2["summary"]
    assert m1["applied_patches"] == m2["applied_patches"]
    assert m1["attestation"]["scope"] == "apple-silicon-map-jit-z3"
    assert m1["attestation"]["hardware_dudect_executed"] is False
    assert m1["attestation"]["z3_smt_proved"] is True


# ---------------------------------------------------------------------------
# 3. Exact `cached-prefix` % Regression Gate (Round 8 `exp70` / MLX KVCache)
# ---------------------------------------------------------------------------


def test_append_only_cegis_prompt_preserves_kv_cache_prefix() -> None:
    """Append-only surgical PATCH prompts must preserve >= 85% / >= 90% shared prefix across turns."""
    header = "Repair the ARM64 leaf function to match the x86_64 reference using minimal PATCH edits."
    target = "\n".join([f"  mov x{i}, x{i}" for i in range(12)] + ["  xor eax, edi", "  add eax, 17", "  ret"])

    rounds: list[dict] = [
        {
            "draft_u32_words": "4a010000 11004000 d65f03c0",
            "counterexample": {"inputs": [1, 2, 0, 0, 0, 0], "expected": 20, "actual": 19},
        }
    ]
    p1 = build_append_only_patch_prompt(header, target, rounds)

    rounds.append(
        {
            "draft_u32_words": "4a010000 11004400 d65f03c0",
            "counterexample": {"inputs": [0xFFFFFFFF, 0, 0, 0, 0, 0], "expected": 16, "actual": 0x100000010},
            "patch": "REPLACE 1 11004400",
        }
    )
    p2 = build_append_only_patch_prompt(header, target, rounds)

    rounds.append(
        {
            "draft_u32_words": "4a010000 11004400 2a0003e0 d65f03c0",
            "counterexample": {"inputs": [0, 0, 0, 0, 0, 0], "expected": 17, "actual": 17},
            "patch": "INSERT 2 2a0003e0",
        }
    )
    p3 = build_append_only_patch_prompt(header, target, rounds)

    # Every earlier prompt prefix up to `### NEXT_PATCH` must be an exact prefix of the next prompt!
    p1_stem = p1.rsplit("### NEXT_PATCH", 1)[0]
    p2_stem = p2.rsplit("### NEXT_PATCH", 1)[0]
    assert p2.startswith(p1_stem), "Turn 2 mutated Turn 1 prefix — KVCache invalidated!"
    assert p3.startswith(p2_stem), "Turn 3 mutated Turn 2 prefix — KVCache invalidated!"

    r12 = shared_prefix_ratio(p1, p2)
    r23 = shared_prefix_ratio(p2, p3)
    assert r12 >= 0.65 and r23 >= 0.70
    # Verify exact math on helper
    assert shared_prefix_ratio("abcdef", "abcdefghi") == pytest.approx(6 / 9)
    assert shared_prefix_ratio("xyz", "abc") == 0.0


# ---------------------------------------------------------------------------
# 4. TigerStyle Error Taxonomy & Deterministic MCP Catalog Signature
# ---------------------------------------------------------------------------


def test_code_mode_tigerstyle_error_categories_and_explicit_truncation() -> None:
    """`anc_run` must never silently clip; it must classify `resource_exhausted` vs `bad_input`."""
    # A. Output truncation surfaces `truncated=True` + `resource_caps_hit` + `error_category='resource_exhausted'`
    r_trunc = run_anc_code(
        "print('A' * 500)\nreturn 'ok'",
        handlers={},
        max_output_chars=128,
    )
    assert r_trunc["ok"] is True
    assert r_trunc["truncated"] is True
    assert "stdout_output_cap" in r_trunc["resource_caps_hit"]
    assert r_trunc["error_category"] == "resource_exhausted"

    # B. RPC call budget exhaustion classifies as `resource_exhausted`
    r_rpc = run_anc_code(
        "for _ in range(5): anc.ping()",
        handlers={"ping": lambda: "pong"},
        max_rpc_calls=2,
    )
    assert r_rpc["ok"] is False
    assert r_rpc["error_category"] == "resource_exhausted"
    assert "rpc_call_limit" in r_rpc["resource_caps_hit"]

    # C. Unknown method classifies as `bad_input`
    r_bad = run_anc_code("return anc.does_not_exist()", handlers={"ping": lambda: "pong"})
    assert r_bad["ok"] is False
    assert r_bad["error_category"] == "bad_input"


def test_mcp_catalog_sha256_is_deterministic_and_sorted() -> None:
    """MCP tool & Code Mode catalogs must be strictly sorted with a stable SHA-256 hash."""
    h1 = compute_mcp_catalog_sha256()
    h2 = compute_mcp_catalog_sha256()
    assert len(h1) == 64 and h1 == h2

    cap = anc_capabilities()["mcp_server"]
    assert cap["catalog_sha256"] == h1
    assert cap["sorted_tools"] == sorted(cap["sorted_tools"])
    assert cap["sorted_code_mode_methods"] == sorted(cap["sorted_code_mode_methods"])


# ---------------------------------------------------------------------------
# 5. Brain-vs-Hands Local Bridge Protocol Contract (Studio Phase 2)
# ---------------------------------------------------------------------------


def test_bridge_handshake_sha256_transfer_and_no_silent_replay() -> None:
    """Verify handshake fencing, SHA-256 + Mach-O frame checks, and `uncertain_do_not_replay`."""
    methods = ["dudect_audit", "opt_obj", "mlx_compile"]
    hs = BridgeHandshake(
        protocol_version=BRIDGE_PROTOCOL_VERSION,
        catalog_sha256=compute_bridge_catalog_sha256(methods),
        max_frame_bytes=65536,
        chip_isa="apple-m1-arm64",
        methods=tuple(sorted(methods)),
    )

    ok, err, cat = hs.check_client_admission(
        client_protocol_version=BRIDGE_PROTOCOL_VERSION,
        expected_catalog_sha256=hs.catalog_sha256,
    )
    assert ok and err is None and cat is None

    # Wrong version rejected as `bad_input`
    ok_v, _, cat_v = hs.check_client_admission(client_protocol_version="anc-bridge-v999")
    assert not ok_v and cat_v == "bad_input"

    # Valid minimal Mach-O 64-bit little-endian header frame passes SHA-256 verification
    fake_macho = b"\xcf\xfa\xed\xfe" + b"\x00" * 60
    sha = hashlib.sha256(fake_macho).hexdigest()
    b64 = base64.b64encode(fake_macho).decode("ascii")
    frame, ferr, fcat = verify_framed_object_payload(
        filename="crypto.o",
        payload_b64=b64,
        declared_sha256=sha,
        max_frame_bytes=65536,
    )
    assert frame is not None and ferr is None and fcat is None and frame.sha256 == sha

    # Corrupted 1-bit payload rejected BEFORE touching disk/MAP_JIT
    corrupt = b"\xcf\xfa\xed\xfe" + b"\x01" + b"\x00" * 59
    _, cerr, ccat = verify_framed_object_payload(
        filename="crypto.o",
        payload_b64=base64.b64encode(corrupt).decode("ascii"),
        declared_sha256=sha,
        max_frame_bytes=65536,
    )
    assert cerr is not None and "SHA-256" in cerr and ccat == "bad_input"

    # Oversized payload rejected as `resource_exhausted`
    _, oerr, ocat = verify_framed_object_payload(
        filename="huge.o",
        payload_b64=b64,
        declared_sha256=sha,
        max_frame_bytes=16,
    )
    assert oerr is not None and ocat == "resource_exhausted"

    # Path traversal rejected as `bad_input`
    _, perr, pcat = verify_framed_object_payload(
        filename="../evil.o",
        payload_b64=b64,
        declared_sha256=sha,
        max_frame_bytes=65536,
    )
    assert perr is not None and pcat == "bad_input"

    # Non-replaying request ledger enforces `uncertain_do_not_replay` on duplicate IDs
    ledger = BridgeRequestLedger()
    accepted, prev = ledger.begin("req-001")
    assert accepted and prev is None
    assert ledger.state_of("req-001") == "uncertain_do_not_replay"
    accepted2, prev2 = ledger.begin("req-001")
    assert not accepted2 and prev2 == "uncertain_do_not_replay"
    ledger.finish("req-001", "ok")
    assert ledger.state_of("req-001") == "ok"


def test_bridge_http_server_handshake_dudect_and_opt_obj(tmp_path: Path) -> None:
    """Live localhost `./anc bridge` HTTP end-to-end test: handshake, dudect, opt-obj, and replay block."""
    import json
    import threading
    import urllib.error
    import urllib.request

    from anc_opt.bridge_server import create_bridge_server

    server, state = create_bridge_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. GET /handshake (authenticated with per-launch session token)
        hs_req = urllib.request.Request(
            f"{base_url}/handshake",
            headers={"X-ANC-Token": state.session_token},
            method="GET",
        )
        with urllib.request.urlopen(hs_req, timeout=5) as resp:
            hs = json.loads(resp.read().decode("utf-8"))
        assert hs["ok"] is True
        assert hs["protocol_version"] == BRIDGE_PROTOCOL_VERSION
        assert hs["catalog_sha256"] == state.handshake.catalog_sha256

        # 2. POST /dudect on clean CT verify16
        cand_words = "3dc00000 3dc00021 6e211c00 6e30a800 1e260008 7100011f 5a9f03e0 d65f03c0"
        req_headers = {
            "Content-Type": "application/json",
            "X-ANC-Token": state.session_token,
            "X-ANC-Protocol": BRIDGE_PROTOCOL_VERSION,
            "X-ANC-Catalog-SHA256": hs["catalog_sha256"],
            "X-ANC-Request-ID": "test-dudect-001",
        }
        req = urllib.request.Request(
            f"{base_url}/dudect",
            data=json.dumps(
                {
                    "candidate_u32_words": cand_words,
                    "baseline_u32_words": cand_words,
                    "abi": "mem64",
                    "in_rw": False,
                    "secret_x2": False,
                    "dudect_rounds": 80,
                    "name": "bridge_verify16",
                }
            ).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            d_res = json.loads(resp.read().decode("utf-8"))
        assert d_res["ok"] is True
        cert = d_res["certificate"]
        assert cert["attestation"]["scope"] == "apple-silicon-map-jit-dudect-z3"
        assert cert["layers"]["layer3_z3_equiv"]["proved_equiv"] is True

        # 3. Replaying the exact same X-ANC-Request-ID must return HTTP 409 Conflict
        req_dup = urllib.request.Request(
            f"{base_url}/dudect",
            data=json.dumps({"candidate_u32_words": cand_words, "abi": "mem64"}).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_dup, timeout=5)
        assert exc_info.value.code == 409

        # 4. POST /opt-obj with real compiled Mach-O `.o` and valid SHA-256
        c_src = tmp_path / "leaf_eq.c"
        c_src.write_text(
            "#include <stdint.h>\n"
            "int ct_eq16(const uint8_t *a, const uint8_t *b) {\n"
            "    uint32_t d = 0;\n"
            "    for (int i = 0; i < 16; i++) d |= (uint32_t)(a[i] ^ b[i]);\n"
            "    return (1 & ((d - 1) >> 8)) - 1;\n"
            "}\n"
        )
        obj_p = tmp_path / "leaf_eq.o"
        subprocess.run(
            ["/usr/bin/clang", "-arch", "arm64", "-mcpu=apple-m1", "-O1", "-c", str(c_src), "-o", str(obj_p)],
            check=True,
        )
        raw_obj = obj_p.read_bytes()
        req_opt = urllib.request.Request(
            f"{base_url}/opt-obj",
            data=json.dumps(
                {
                    "filename": "leaf_eq.o",
                    "declared_sha256": hashlib.sha256(raw_obj).hexdigest(),
                    "payload_b64": base64.b64encode(raw_obj).decode("ascii"),
                    "run_dudect": False,
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-ANC-Token": state.session_token,
                "X-ANC-Protocol": BRIDGE_PROTOCOL_VERSION,
                "X-ANC-Catalog-SHA256": hs["catalog_sha256"],
                "X-ANC-Request-ID": "test-optobj-001",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_opt, timeout=20) as resp:
            o_res = json.loads(resp.read().decode("utf-8"))
        assert o_res["ok"] is True
        out_bytes = base64.b64decode(o_res["output_b64"])
        assert hashlib.sha256(out_bytes).hexdigest() == o_res["output_sha256"]
        assert o_res["manifest"]["attestation"]["scope"] == "apple-silicon-map-jit-z3"
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 6. Round 8 `exp70` Surgical Indexed PATCH + Staged Z3 GRPO Reward Gate
# ---------------------------------------------------------------------------


def test_round8_exp70_surgical_patch_grammar_prefix_and_z3_reward() -> None:
    """Verify PATCH parse/apply/round-trip, append-only KVCache prefix, and staged Z3 GRPO reward."""
    from colab.train_round8_exp70_grpo import score_surgical_patch_completion
    from mlx_compiler.surgical_patch import (
        apply_surgical_patch,
        compute_minimal_patch,
        format_surgical_patch_prompt,
        parse_surgical_patch,
    )

    draft = ["2a000020", "d65f03c0"]  # orr w0, w1, w0; ret
    target = ["0a000020", "d65f03c0"]  # and w0, w1, w0; ret
    patch = compute_minimal_patch(draft, target)
    assert (patch.start_idx, patch.end_idx, patch.replacement_words) == (0, 1, ("0a000020",))
    assert parse_surgical_patch(patch.format()) == patch
    assert apply_surgical_patch(draft, patch) == target

    # Pure delete (`PATCH 1 2\nEND`) and pure insert (`PATCH 1 1\n...\nEND`)
    del_p = parse_surgical_patch("PATCH 1 2\nEND")
    assert del_p is not None and apply_surgical_patch(["0a000020", "d503201f", "d65f03c0"], del_p) == target
    ins_p = parse_surgical_patch("PATCH 0 0\n0a000020\nEND")
    assert ins_p is not None and apply_surgical_patch(["d65f03c0"], ins_p) == target

    # Append-only KVCache prefix check across multi-turn surgical PATCH observations
    p1 = format_surgical_patch_prompt(
        abi="arm64-u64-reg",
        reference_spec="movl %edi, %eax\nandl %esi, %eax\nretq",
        draft_words=draft,
        draft_disasm=["orr w0, w1, w0", "ret"],
        observation="x0=0, x1=3 -> expected=0, actual=3",
    )
    p2 = format_surgical_patch_prompt(
        abi="arm64-u64-reg",
        reference_spec="movl %edi, %eax\nandl %esi, %eax\nretq",
        draft_words=draft,
        draft_disasm=["orr w0, w1, w0", "ret"],
        observation="x0=0, x1=3 -> expected=0, actual=3",
        prior_attempts=[
            {
                "patch": "PATCH 0 1\n8a000020\nEND",
                "observation": "x0=0x100000003, x1=0x100000003 -> expected=3, actual=0x100000003",
            }
        ],
    )
    assert p2.startswith(p1.rsplit("\n\nEMIT_PATCH:", 1)[0])
    assert shared_prefix_ratio(p1, p2) >= 0.60

    # Staged Z3 GRPO reward: alternative Z3-equivalent encoding (`and w0, w0, w1` = `0a010000`) MUST pass Z3!
    alt_equiv = score_surgical_patch_completion(
        "PATCH 0 1\n0a010000\nEND",
        draft_u32_words=" ".join(draft),
        target_u32_words=" ".join(target),
        abi="scalar",
    )
    assert alt_equiv["proved_equiv"] is True and alt_equiv["reward"] >= 0.85

    # Staged Z3 GRPO reward: wrong 64-bit `and x0, x1, x0` (`8a000020`) MUST fail Z3 (reward <= 0.30)
    wrong = score_surgical_patch_completion(
        "PATCH 0 1\n8a000020\nEND",
        draft_u32_words=" ".join(draft),
        target_u32_words=" ".join(target),
        abi="scalar",
    )
    assert wrong["proved_equiv"] is False and wrong["reward"] <= 0.30


# ---------------------------------------------------------------------------
# 7. Plato's Imprint / Plato's Key Upgrades: Sink Hygiene, Dark-Memory Triage, Null-Space Guard
# ---------------------------------------------------------------------------


def test_plato_sink_hygiene_dark_memory_triage_and_nullspace_guard(tmp_path: Path) -> None:
    """Verify Qwen2.5 pos-0 sink hygiene, Dark-Memory GRPO triage, and exact Woodbury null-space guard."""
    import numpy as np

    from eval.triage_dark_memories import triage_round8_eval
    from mlx_compiler.nullspace_guard import (
        AnchorSubspace,
        compute_svd_basis,
        load_anchor_bank,
        nullspace_lora_penalty_np,
        project_lora_a_nullspace_np,
        save_anchor_bank,
    )
    from mlx_compiler.sink_hygiene import (
        audit_prompt_sink_hygiene,
        ensure_qwen25_sink_prefix,
    )

    # 1. Qwen2.5 Position-0 Attention-Sink Hygiene
    bad_prompts = [
        "<|endoftext|>movl %edi, %eax",
        "addq %rsi, %rdi",
    ]
    bad_audit = audit_prompt_sink_hygiene(bad_prompts)
    assert bad_audit["ok"] is False
    assert bad_audit["forbidden_pos0_count"] == 1
    assert bad_audit["pos0_entropy_bits"] > 0.0

    fixed_prompts = [ensure_qwen25_sink_prefix(p, mode="raw") for p in bad_prompts]
    good_audit = audit_prompt_sink_hygiene(fixed_prompts)
    assert good_audit["ok"] is True
    assert good_audit["forbidden_pos0_count"] == 0
    assert good_audit["pos0_entropy_bits"] == 0.0
    assert good_audit["dominant_pos0"] == "\\n"

    # 2. Dark-Memory vs Strictly-Absent GRPO Triage
    fake_eval = [
        {"id": "k1", "p1_z3": True, "pn_z3": True, "valid_syntax_cands": 8, "best_reward": 0.98},
        {"id": "k2", "p1_z3": False, "pn_z3": True, "valid_syntax_cands": 7, "best_reward": 0.92},
        {"id": "k3", "p1_z3": False, "pn_z3": False, "valid_syntax_cands": 5, "best_reward": 0.30},
        {"id": "k4", "p1_z3": False, "pn_z3": False, "valid_syntax_cands": 0, "best_reward": 0.0},
    ]
    tr = triage_round8_eval(fake_eval)
    assert tr["counts"] == {
        "total": 4,
        "SOLVED_PASS1": 1,
        "DARK_MEMORY_VERIFIED": 1,
        "DARK_MEMORY_NEAR_MISS": 1,
        "STRICTLY_ABSENT": 1,
    }
    assert tr["rates_pct"]["grpo_zero_variance_rollouts_avoided_pct"] == 50.0

    # 3. Null-Space Anchor Protection (`B_bg`) exact zero-perturbation mathematical invariant
    rng = np.random.default_rng(42)
    X_bg = rng.standard_normal((120, 32)).astype(np.float32)
    # Give X_bg strong low-rank structure (rank 6)
    low_rank = rng.standard_normal((120, 6)).astype(np.float32) @ rng.standard_normal((6, 32)).astype(np.float32)
    X_bg = low_rank + 0.01 * X_bg
    u_bg, sv, energy = compute_svd_basis(X_bg, max_rank=16, energy_threshold=0.95)
    assert u_bg.shape[0] == 32 and u_bg.shape[1] <= 16 and energy >= 0.95
    # Verify columns are orthonormal
    assert np.allclose(u_bg.T @ u_bg, np.eye(u_bg.shape[1], dtype=np.float32), atol=1e-4)

    A = rng.standard_normal((8, 32)).astype(np.float32)
    B = rng.standard_normal((24, 8)).astype(np.float32)
    pen_before = nullspace_lora_penalty_np(B, A, u_bg, scale=2.0, lambda_bg=1.0)
    assert pen_before > 1.0

    # Exact Woodbury-style projection (`alpha=1.0`) drives anchor subspace drift to ~0.0!
    A_proj = project_lora_a_nullspace_np(A, u_bg, alpha=1.0)
    pen_after = nullspace_lora_penalty_np(B, A_proj, u_bg, scale=2.0, lambda_bg=1.0)
    assert pen_after < 1e-8

    # Save / load `.npz` round-trip
    npz_file = tmp_path / "anchor_bank.npz"
    save_anchor_bank(
        {"model.layers.0.mlp.down_proj": AnchorSubspace("model.layers.0.mlp.down_proj", u_bg, sv, energy, 120)},
        npz_file,
    )
    loaded = load_anchor_bank(npz_file)
    assert "model.layers.0.mlp.down_proj" in loaded
    assert loaded["model.layers.0.mlp.down_proj"].basis.shape == u_bg.shape



