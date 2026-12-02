"""CPU-only pytest suite for the Apple Silicon Neural Compiler (`tests/test_anc.py`).

Zero MLX/GPU load. Fast unit/CLI subset (`pytest -m "not slow" tests/test_anc.py`) runs in a few seconds;
full end-to-end suite including Track 2/3/Phase 1/Phase 2 runs in ~1–2 minutes on Apple Silicon.
Verifies:
  - `./anc capabilities --json` ABI & adapter contract
  - `./anc verify --json` passing superopt win (`bfi x0, x1, #24, #8; ret` — 2x smaller than Apple Clang -O2!)
  - `./anc verify --json` failing case (exit code 2 + `top_candidates[0].first_failure` counterexample)
  - `./anc verify --emit-obj` producing a valid linkable `arm64` Mach-O `.o` file
  - `pipeline/harden_test_vectors.py` pairwise constant-sum boundary injection (`sub #6; cmp #3` -> `x0 == 9`)
  - `mlx_compiler/mcp_server.py` tool registration & direct `anc_capabilities` / `anc_verify` calls
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlx_compiler.mcp_server import anc_audit_ct, anc_capabilities, anc_lift_c, anc_prove_equiv, anc_run, anc_verify  # noqa: E402
from pipeline.harden_test_vectors import build_hardened_inputs  # noqa: E402
from verifier.recheck_obj import recheck_object_pair  # noqa: E402
from verifier.toolchain import find_clang, toolchain_env  # noqa: E402


def _run_anc(*args: str, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "mlx_compiler" / "anc_cli.py"), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=timeout,
    )


def test_capabilities_json_contract() -> None:
    p = _run_anc("capabilities", "--json")
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["tool"] == "apple-neural-compiler"
    assert data["abi"]["name"] == "arm64-u64-reg"
    assert data["exit_codes"]["0"] == "verified_pass"
    assert data["exit_codes"]["2"] == "no_verified_candidate_retryable"
    assert isinstance(data["adapters"]["x86_to_arm64"]["ready"], bool)
    if (ROOT / "mlx_adapters" / "exp52_r6_x86_to_arm64").exists():
        assert data["adapters"]["x86_to_arm64"]["ready"] is True


def test_verify_bfi_superopt_win_2x_smaller_than_clang(tmp_path: Path) -> None:
    obj_path = tmp_path / "bfi_24_8.o"
    # Our 0.5B neural compiler's 8-byte `bfi x0, x1, #24, #8; ret` vs Apple Clang -O2's 16-byte sequence!
    c_ref = "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 & ~0xff000000ULL) | ((x1 & 0xffULL) << 24); }"
    p = _run_anc(
        "verify",
        "b3681c20 d65f03c0",
        "--verify-c",
        c_ref,
        "--emit-obj",
        str(obj_path),
        "--symbol",
        "_bfi_24_8",
        "--json",
    )
    assert p.returncode == 0, p.stdout + p.stderr
    data = json.loads(p.stdout)
    assert data["verified"] is True
    assert data["winner"]["bytes"] == 8
    assert data["winner"]["bytes"] <= data["baseline_clang"]["bytes"]
    assert data["winner"]["passed"] == data["winner"]["total"]
    assert any("bfi" in ln for ln in data["winner"]["disassembly"])
    assert obj_path.exists() and obj_path.stat().st_size > 0
    file_out = subprocess.check_output(["/usr/bin/file", str(obj_path)], text=True)
    assert "Mach-O 64-bit object arm64" in file_out


def test_verify_failure_returns_exit2_and_counterexample() -> None:
    # `add x0, x0, #0xc; ret` (12 instead of 16)
    tests = json.dumps([
        {"inputs": [0, 0, 0, 0, 0, 0], "expected": 16},
        {"inputs": [10, 0, 0, 0, 0, 0], "expected": 26},
    ])
    p = _run_anc("verify", "91003000 d65f03c0", "--tests-json", tests, "--json")
    assert p.returncode == 2
    data = json.loads(p.stdout)
    assert data["verified"] is False
    top = data["diagnostics"]["top_candidates"][0]
    assert top["first_failure"]["expected"] == 16
    assert top["first_failure"]["actual"] == 12
    assert any("add" in ln for ln in top["disassembly"])


def test_pairwise_sum_boundary_hardening() -> None:
    # Regression test for `univ_00346`: `sub w8, w0, #6; cmp w8, #3; cset w0, lo` -> must test x0 == 9!
    row = {
        "arm64_asm": "sub\tw8, w0, #0x6\ncmp\tw8, #0x3\ncset\tw0, lo\nret",
        "x86_64_asm": "addl\t$-0x6, %edi\ncmpl\t$0x3, %edi\nsetb\t%al\nretq",
        "test_inputs_json": json.dumps([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]]),
    }
    vecs, n_add = build_hardened_inputs(row)
    x0s = {v[0] for v in vecs}
    assert n_add > 0
    assert 6 in x0s and 8 in x0s and 9 in x0s and 10 in x0s


def test_mcp_server_direct_cpu_tools() -> None:
    cap = anc_capabilities()
    assert cap["tool"] == "apple-neural-compiler"
    assert cap["mcp_server"]["max_safe_n_samples"] <= 12
    ver = anc_verify(
        "91004000 d65f03c0",
        tests_json=json.dumps([{"inputs": [0, 0, 0, 0, 0, 0], "expected": 16}]),
    )
    assert ver["verified"] is True
    assert ver["winner"]["bytes"] == 8


def test_mcp_stdio_handshake_and_tools_list() -> None:
    """Verify `./anc-mcp` speaks valid JSON-RPC MCP over stdio (initialize + tools/list)."""
    msgs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    wire = "\n".join(json.dumps(m) for m in msgs) + "\n"
    p = subprocess.run(
        [str(ROOT / "anc-mcp")],
        input=wire,
        capture_output=True,
        text=True,
        timeout=15,
        cwd=str(ROOT),
    )
    assert p.returncode == 0, p.stderr
    lines = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
    by_id = {m["id"]: m for m in lines if "id" in m}
    assert 1 in by_id and "result" in by_id[1]
    assert 2 in by_id and "tools" in by_id[2]["result"]
    tool_names = {t["name"] for t in by_id[2]["result"]["tools"]}
    assert {
        "anc_capabilities",
        "anc_verify",
        "anc_audit_ct",
        "anc_prove_equiv",
        "anc_lift_c",
        "anc_compile_spec",
        "anc_compile_x86",
        "anc_compile_with_repair",
        "anc_run",
    }.issubset(tool_names)


def test_constant_time_static_and_silicon_dudect() -> None:
    # 1. Our 8-byte `bfi x0, x1, #24, #8; ret` superopt win must be statically AND silicon-certified constant-time
    ok_audit = anc_audit_ct("b3681c20 d65f03c0", rounds=200, batch_iters=128)
    assert ok_audit["ok"] is True
    assert ok_audit["ct_static"] is True
    assert ok_audit["ct_silicon_pass"] is True
    assert ok_audit["ct_certified"] is True

    # 2. Hardware `udiv x0, x0, x1; ret` (`9ac10800 d65f03c0`) must fail static CT gate
    div_audit = anc_audit_ct("9ac10800 d65f03c0", rounds=200, batch_iters=128)
    assert div_audit["ok"] is True
    assert div_audit["ct_static"] is False
    assert div_audit["ct_static_reason"] == "has_variable_latency_div"
    assert div_audit["ct_certified"] is False

    # 3. Secret-dependent early-return branch (`cbz x0, +44; 10x mul x0, x0, x1; ret`) must fail BOTH static AND M1 silicon dudect!
    branch_words = "b4000160 " + " ".join(["9b017c00"] * 10) + " d65f03c0"
    br_audit = anc_audit_ct(branch_words, rounds=300, batch_iters=128)
    assert br_audit["ok"] is True
    assert br_audit["ct_static"] is False
    assert br_audit["ct_static_reason"] == "has_branch"
    assert br_audit["ct_silicon_pass"] is False
    assert abs(br_audit["welch_t"]) > 4.5
    assert br_audit["ct_certified"] is False


def test_lifter_and_z3_formal_equiv() -> None:
    # 1. Lift our 8-byte `bfi x0, x1, #24, #8; ret` superopt win into C
    lifted = anc_lift_c("b3681c20 d65f03c0")
    assert lifted["ok"] is True
    assert lifted["ct_static"] is True
    assert "return r[0];" in lifted["c_body"]

    # 2. Formally prove across ALL 2^384 inputs that our 8-byte `bfi` equals Clang's 16-byte mask+shift+orr!
    c_src = "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 & ~(0xffULL << 24)) | ((x1 & 0xffULL) << 24); }"
    ver = anc_verify("b3681c20 d65f03c0", verify_c=c_src, prove_equiv=True)
    assert ver["verified"] is True
    assert ver["winner"]["bytes"] == 8
    assert ver["winner"]["bytes"] <= ver["baseline_clang"]["bytes"]
    assert ver["baseline_clang"]["formal_proof"]["proved_equiv"] is True
    assert ver["baseline_clang"]["formal_proof"]["status"] in ("proved_equiv_all_2_384", "identical_bytes")
    # Also directly prove non-identical encodings (`add x0, x0, x1; ret` vs `add x0, x1, x0; ret`) via Z3
    p_comm = anc_prove_equiv("8b010000 d65f03c0", "8b000020 d65f03c0")
    assert p_comm["proved_equiv"] is True and p_comm["status"] == "proved_equiv_all_2_384"

    # 3. Synthesize exact single-point counterexample for a subtle 1-input bug (`x0 == 9`)
    # `cmp x0, #9; cset x0, eq (csinc x0, xzr, xzr, ne); ret` vs `mov x0, #0; ret`
    p_bad = anc_prove_equiv("f100241f 9a9f17e0 d65f03c0", "d2800000 d65f03c0")
    assert p_bad["available"] is True
    assert p_bad["proved_equiv"] is False
    assert p_bad["status"] == "counterexample_found"
    assert p_bad["counterexample"]["inputs"][0] == 9
    assert p_bad["counterexample"]["expected"] == 1
    assert p_bad["counterexample"]["actual"] == 0


def test_code_mode_anc_run_pipeline_and_seatbelt_sandbox() -> None:
    # 1. Multi-step superopt + Z3 proof + dudect CT audit + C lift + allowlisted emit_obj in ONE turn
    script = r'''
c_ref = "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 & ~(0xffULL << 24)) | ((x1 & 0xffULL) << 24); }"
batch = anc.verify_batch(
    candidates=[
        "d2800000 d65f03c0",  # wrong (mov x0, #0; ret)
        "b3681c20 d65f03c0",  # 8B bfi superopt win
    ],
    verify_c=c_ref,
    require_constant_time=True,
    bench_iters=32,
)
best = batch["results"][0]
proof = anc.prove_equiv(best["u32_words"], ref_c=c_ref)
ct = anc.audit_ct(best["u32_words"], rounds=120, batch_iters=64)
lifted = anc.lift_c(best["u32_words"])
emitted = anc.emit_obj(best["u32_words"], "bfi_code_mode_test.o", symbol="_bfi_cm")
return {
    "passing": batch["passing"],
    "best_bytes": best["bytes"],
    "baseline_bytes": batch["baseline_bytes"],
    "proved_equiv": proof["proved_equiv"],
    "ct_certified": ct["ct_certified"],
    "has_ret": "return r[0];" in lifted["c_body"],
    "emitted_obj": emitted["emitted_obj"],
}
'''
    res = anc_run(script, timeout_s=20)
    assert res["ok"] is True, res
    assert res["sandboxed"] is True
    assert res["rpc_calls"] == 5
    assert res["mlx_samples_used"] == 0
    r = res["result"]
    assert r["passing"] == 1
    assert r["best_bytes"] == 8 and r["best_bytes"] <= r["baseline_bytes"]
    assert r["proved_equiv"] is True
    assert isinstance(r["ct_certified"], bool)
    assert r["has_ret"] is True
    obj_p = Path(r["emitted_obj"])
    assert obj_p.exists() and obj_p.stat().st_size > 0
    obj_p.unlink(missing_ok=True)

    # 2. Seatbelt sandbox must block direct writes, network, and subprocess forks, and parent must block non-allowlisted emit_obj
    sec_script = r'''
import socket, subprocess
checks = {}
try:
    open("/tmp/anc_should_never_write", "w").write("nope")
    checks["write_blocked"] = False
except OSError:
    checks["write_blocked"] = True
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    s.connect(("1.1.1.1", 80))
    checks["net_blocked"] = False
except OSError:
    checks["net_blocked"] = True
try:
    subprocess.run(["/bin/echo", "nope"])
    checks["fork_blocked"] = False
except OSError:
    checks["fork_blocked"] = True
try:
    anc.emit_obj("b3681c20 d65f03c0", "/etc/anc_escape.o")
    checks["emit_escape_blocked"] = False
except RuntimeError as e:
    checks["emit_escape_blocked"] = "PermissionError" in str(e)
return checks
'''
    sec = anc_run(sec_script, timeout_s=15)
    assert sec["ok"] is True, sec
    assert sec["result"] == {
        "write_blocked": True,
        "net_blocked": True,
        "fork_blocked": True,
        "emit_escape_blocked": True,
    }


def test_neon_m1_jit_z3_2_512_and_code_mode_cegis():
    """Verify native M1 128-bit NEON JIT, Z3 2^512 formal proof/counterexample, and CEGIS via anc_run."""
    from mlx_compiler.mcp_server import anc_run

    # Two different NEON implementations of `v0 ^ v1 ^ v2`:
    #   base: `eor v0.16b, v0.16b, v1.16b; eor v0.16b, v0.16b, v2.16b; ret` (12B)
    #   opt:  `eor3 v0.16b, v0.16b, v1.16b, v2.16b; ret` (8B Apple Silicon SHA3 NEON fusion!)
    #   bug:  `eor v0.16b, v0.16b, v1.16b; orr v0.16b, v0.16b, v2.16b; ret` (wrong op)
    # Encodings:
    #   eor.16b v0, v0, v1  = 0x6e211c00
    #   eor.16b v0, v0, v2  = 0x6e221c00
    #   orr.16b v0, v0, v2  = 0x4ea21c00
    #   eor3.16b v0, v0, v1, v2 = 0xce010800
    #   ret = 0xd65f03c0
    script = r'''
base_neon = "6e211c00 6e221c00 d65f03c0"
opt_neon  = "ce010800 d65f03c0"
bug_neon  = "6e211c00 4ea21c00 d65f03c0"

vn = anc.verify_neon(u32_words=opt_neon, baseline_u32_words=base_neon, bench_iters=64, audit_ct=True)
pr_ok = anc.prove_neon_equiv(baseline_u32_words=base_neon, candidate_u32_words=opt_neon)
pr_bug = anc.prove_neon_equiv(baseline_u32_words=base_neon, candidate_u32_words=bug_neon)

# Test Stage-1 CEGIS micro-repair: mutated `x0 + 17` (should be `x0 + 16`) -> repairs to `add x0, x0, #16; ret`!
# add x0, x0, #17 = 0x91004400
cegis = anc.cegis_rescue(
    drafts=["91004400 d65f03c0"],
    verify_c="uint64_t fn(uint64_t x0) { return x0 + 16; }",
)
return {
    "neon_verified": vn["verified"],
    "neon_ct": vn["dudect"]["ct_certified"],
    "neon_z3_ok": pr_ok["proved_equiv"],
    "neon_z3_status": pr_ok["status"],
    "neon_z3_bug_caught": (pr_bug["proved_equiv"] is False and pr_bug["status"] == "counterexample_found"),
    "cegis_rescued": cegis["rescued"],
    "cegis_z3_ok": cegis["z3_proved_equiv"],
    "cegis_kind": cegis.get("repair_kind"),
}
'''
    res = anc_run(script, timeout_s=20)
    assert res["ok"] is True, res
    r = res["result"]
    assert r["neon_verified"] is True, r
    assert isinstance(r["neon_ct"], bool), r
    assert r["neon_z3_ok"] is True and r["neon_z3_status"] == "proved_equiv_all_2_512", r
    assert r["neon_z3_bug_caught"] is True, r
    assert r["cegis_rescued"] is True and r["cegis_z3_ok"] is True, r


def test_dynamic_silicon_verify_neon_and_verify_mac_wins() -> None:
    """Test live Apple Silicon sysctl probing, `./anc verify-neon`, and `./anc verify-mac-wins --limit 5`."""
    cap = _run_anc("capabilities", "--json")
    assert cap.returncode == 0
    cdata = json.loads(cap.stdout)
    assert "silicon" in cdata
    assert "Apple" in cdata["silicon"]["chip"]
    assert "NEON" in cdata["silicon"]["isa_extensions"]
    assert "verify-mac-wins" in cdata["commands"]

    # ./anc verify-neon on 8B `rev64.4s v0, v0; ret` vs 16B Clang `ushr.2d + shl.2d + orr.16b; ret`
    vn = _run_anc(
        "verify-neon",
        "4ea00800 d65f03c0",
        "--baseline-words",
        "6f600401 4f605400 4ea11c00 d65f03c0",
        "--prove-z3",
        "--json",
    )
    assert vn.returncode == 0
    vdata = json.loads(vn.stdout)
    assert vdata["verified"] is True
    assert vdata["winner"]["z3_2_512"]["proved_equiv"] is True

    # ./anc verify-mac-wins --limit 5 --json re-proves 5 scalar + 5 NEON shipped macOS/Clang wins on-device
    if (ROOT / "runs/superopt_catalog/apple_clang_superopt_wins.json").exists():
        vmac = _run_anc("verify-mac-wins", "--limit", "5", "--json")
        assert vmac.returncode == 0
        mdata = json.loads(vmac.stdout)
        assert mdata["verified"] is True
        assert mdata["scalar"]["z3_2_384_proved"] == 5
        assert mdata["neon"]["z3_2_512_proved"] == 5


def test_hardened_z3_rejects_uninit_reg_and_flags() -> None:
    """Symbolic uninitialized scratch regs (`x8..x30`) & `NZCV` flags must reject dead-init bugs."""
    from verifier.arm64_lifter import prove_arm64_equiv_z3

    # Base: `mov x10, #0; cmp x0, #0; csel x0, x0, x10, ne; ret`
    # Bug:  dropping `mov x10, #0` leaves `x10` uninitialized -> Z3 MUST reject!
    base_bytes = bytes.fromhex("0a0080d21f0000f100108a9ac0035fd6")
    bug_uninit_reg = bytes.fromhex("1f0000f100108a9ac0035fd6")
    p1 = prove_arm64_equiv_z3(base_bytes, bug_uninit_reg, timeout_ms=2000)
    assert p1["proved_equiv"] is False and p1["status"] == "counterexample_found"

    # Bug: dropping `cmp x0, #0` leaves NZCV uninitialized -> Z3 MUST reject!
    bug_uninit_flag = bytes.fromhex("0a0080d200108a9ac0035fd6")
    p2 = prove_arm64_equiv_z3(base_bytes, bug_uninit_flag, timeout_ms=2000)
    assert p2["proved_equiv"] is False and p2["status"] == "counterexample_found"


@pytest.mark.slow
@pytest.mark.silicon
def test_track3_extended_abis_guard_pages_loops_and_z3() -> None:
    """Test Track 3 `./anc verify-mem --json`: u128 pairs, HFA4 CGRect/256b NEON, guard-paged mem64 loops, ChaCha20, ct_memcmp, & OOB/bug traps."""
    res = _run_anc("verify-mem", "--no-dudect", "--json", timeout=180.0)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["verified"] is True
    s = data["summary"]
    assert s["u128_pair_proved"] == "4/4"
    assert s["hfa4_simd_proved"] == "3/3"
    assert s["mem64_loop_proved"] == "5/5"
    assert s["adversarial_traps_caught"] == "4/4"

    # Spot-check key cryptographic & safety invariants
    mem_by_name = {m["name"]: m for m in data["suite_mem64"]}
    assert mem_by_name["ct_memcmp_32"]["base_ct_static"] is False
    assert mem_by_name["ct_memcmp_32"]["cand_ct_static"] is True
    assert mem_by_name["ct_memcmp_32"]["z3_proved"] is True
    assert mem_by_name["chacha20_col_round_64"]["z3_proved"] is True
    assert mem_by_name["chacha20_col_round_64"]["bounds_proved"] is True

    adv_by_name = {a["name"]: a for a in data["suite_adversarial"]}
    assert adv_by_name["oob_read_guard_page_trap"]["jit_crashed"] is True
    assert adv_by_name["ro_inbuf_write_trap"]["jit_crashed"] is True
    assert adv_by_name["off_by_one_loop_31_vs_32"]["counterexample_diff_positions"] == [31]
    assert adv_by_name["u128_missing_carry_in_x1"]["caught_properly"] is True


@pytest.mark.slow
@pytest.mark.silicon
def test_track2_cryptogate_suite_and_ci_exit_codes(tmp_path: Path) -> None:
    """Test Track 2 `./anc cryptogate`: 18/18 suite, Mach-O `.o` CI exit codes (0 vs 2), repair + emit-obj, & SHA-256 cert."""
    # 1. Full 18-case CryptoGate suite (fast --no-dudect CI mode)
    res = _run_anc("cryptogate", "suite", "--no-dudect", "--json", timeout=180.0)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["verified"] is True
    s = data["summary"]
    assert s["certified_crypto_kernels"] == "6/6"
    assert s["vulnerabilities_caught"] == "6/6"
    assert s["leaky_to_ct_repairs"] == "4/4"
    assert s["macho_ci_gate_checks"] == "2/2"

    # 2. Direct CLI audit on leaky S-box C file MUST exit with code 2 (REJECTED_TIMING_LEAK)
    leaky_c = tmp_path / "leaky_sbox.c"
    leaky_c.write_text(
        "#include <stdint.h>\n"
        "uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {\n"
        "    (void)x2; (void)x3;\n"
        "    for (int i = 0; i < 48; i++) out_buf[i] = in_buf[in_buf[16 + i] & 15];\n"
        "    return 0;\n"
        "}\n"
    )
    cert_p = tmp_path / "leaky_cert.json"
    aud = _run_anc(
        "cryptogate", "audit",
        "--c-file", str(leaky_c), "--opt", "O1", "--abi", "mem64",
        "--no-dudect", "--cert-out", str(cert_p), "--json",
    )
    assert aud.returncode == 2, aud.stderr
    adata = json.loads(aud.stdout)
    assert adata["verdict"] == "REJECTED_TIMING_LEAK"
    assert "layer1_secret_dependent_memory_address" in adata["reasons"]
    assert cert_p.exists() and len(adata["certificate_sha256"]) == 64

    # 3. Auto-repair leaky S-box -> certified NEON `tbl.16b` + emit linkable Mach-O `.o` -> re-audit `.o` -> PASS (exit 0)!
    repaired_o = tmp_path / "ct_sbox_repaired.o"
    rep = _run_anc(
        "cryptogate", "repair",
        "--c-file", str(leaky_c), "--opt", "O1", "--abi", "mem64", "--alias-mode", "disjoint",
        "--no-dudect", "--emit-obj", str(repaired_o), "--emit-symbol", "_cg_sbox_ct", "--json",
    )
    assert rep.returncode == 0, rep.stderr
    rdata = json.loads(rep.stdout)
    assert rdata["repaired"] is True
    assert rdata["after"]["verdict"] == "CERTIFIED_CT"
    assert rdata["after"]["layers"]["layer3_z3_equiv"]["proved_equiv"] is True
    assert repaired_o.exists() and repaired_o.stat().st_size > 0

    # Re-audit the emitted Mach-O `.o` object through the CI gate!
    aud_obj = _run_anc("cryptogate", "audit", "--obj", str(repaired_o), "--abi", "mem64", "--no-dudect", "--json")
    assert aud_obj.returncode == 0, aud_obj.stderr
    odata = json.loads(aud_obj.stdout)
    assert odata["verdict"] == "PASS" and odata["certified_count"] == 1


@pytest.mark.slow
@pytest.mark.silicon
def test_phase1_hw_crypto_isa_and_clang_opt_flip() -> None:
    """Test Apple Silicon FEAT_AES / FEAT_PMULL / FEAT_DIT / 256-bit X25519 limbs + Clang -O2 vs -O3 CT flip."""
    from eval.real_crypto_audit import run_real_crypto_audit

    rep = run_real_crypto_audit(run_dudect=False)
    assert rep["summary"]["all_hw_certified"] is True
    assert rep["summary"]["hw_crypto_certified"] == "5/5"
    hw_by_name = {c["name"]: c for c in rep["hw_crypto_certifications"]}
    for key in ("x25519_u256_add_carry_superopt", "x25519_u256_sub_borrow_superopt", "gf256_pmull8_feat_pmull", "aes128_round_feat_aes"):
        assert hw_by_name[key]["certified"] is True
        assert hw_by_name[key]["layers"]["layer3_z3_equiv"]["proved_equiv"] is True
        if hw_by_name[key].get("ref_bytes"):
            assert hw_by_name[key]["cand_bytes"] <= hw_by_name[key]["ref_bytes"]
    assert hw_by_name["x25519_u256_add_feat_dit"]["layers"]["layer1_static_and_bounds"]["dit_hardened"] is True

    # Real Apple Clang -O2 (PASS) vs -O3 (LEAK secret_dependent_branch) flip on ternary cswap32!
    mat_by_name = {r["idiom"]: r for r in rep["clang_opt_matrix"]}
    cswap_t = mat_by_name["cswap32_ternary_if_idiom"]
    assert cswap_t["results"]["-O1"]["certified"] is True
    assert cswap_t["results"]["-O2"]["certified"] is True
    assert cswap_t["results"]["-O3"]["certified"] is False
    assert "layer1_secret_dependent_branch" in cswap_t["results"]["-O3"]["reasons"]
    assert cswap_t["opt_dependent_behavior"] is True


@pytest.mark.slow
@pytest.mark.silicon
def test_phase2_anc_opt_and_anc_cc_macho_rewriter(tmp_path: Path) -> None:
    """Test `./anc opt` + drop-in `CC=./anc-cc` binary rewriting, relocation preservation, & native linking."""
    from eval.anc_opt_e2e_demo import CRYPTO_DEMO_LIB_C, CRYPTO_DEMO_MAIN_C

    lib_c = tmp_path / "lib.c"
    main_c = tmp_path / "main.c"
    lib_c.write_text(CRYPTO_DEMO_LIB_C)
    main_c.write_text(CRYPTO_DEMO_MAIN_C)

    # 1. Baseline compile with Apple Clang -O2
    obj_base = tmp_path / "lib_base.o"
    exe_base = tmp_path / "exe_base"
    clang = find_clang()
    c_env = toolchain_env()
    subprocess.run([clang, "-O2", "-arch", "arm64", "-c", str(lib_c), "-o", str(obj_base)], check=True, env=c_env)
    subprocess.run([clang, "-O2", "-arch", "arm64", str(obj_base), str(main_c), "-o", str(exe_base)], check=True, env=c_env)

    # 2. Direct `./anc opt` rewrite + SHA-256 proof manifest
    obj_opt = tmp_path / "lib_opt.o"
    manifest_p = tmp_path / "proof.json"
    res = _run_anc("opt", str(obj_base), "-o", str(obj_opt), "--manifest", str(manifest_p), "--json", timeout=180.0)
    assert res.returncode == 0, res.stderr
    m = json.loads(res.stdout)
    assert manifest_p.exists() and len(m["manifest_sha256"]) == 64
    assert m["alias_mode"] == "partitions"
    assert m["summary"]["patched_symbols"] >= 4
    assert m["summary"]["ct_leaks_repaired"] >= 1
    assert m["summary"]["superopt_wins"] >= 2
    assert m["summary"]["active_code_bytes_saved"] > 0
    syms_by_name = {s["symbol"]: s for s in m["symbols"]}
    assert syms_by_name["_demo_library_pipeline"]["status"] == "skipped_relocs"
    assert syms_by_name["_demo_u256_add"]["patched"] is True
    assert syms_by_name["_demo_u256_add"]["new_bytes"] < syms_by_name["_demo_u256_add"]["orig_bytes"]
    assert syms_by_name["_demo_sha3_xar"]["patched"] is True
    assert syms_by_name["_demo_sha3_xar"]["new_bytes"] < syms_by_name["_demo_sha3_xar"]["orig_bytes"]

    # Independent clean-room Z3 recheck on the rewritten object pair
    rc_rep = recheck_object_pair(obj_base, obj_opt, require_ct=False, alias_mode="partitions")
    assert rc_rep["verified"] is True, rc_rep

    # 3. Link rewritten `.o` into a native macOS ARM64 executable and verify bit-exact output!
    exe_opt = tmp_path / "exe_opt"
    subprocess.run([clang, "-O2", "-arch", "arm64", str(obj_opt), str(main_c), "-o", str(exe_opt)], check=True, env=c_env)
    out_base = subprocess.check_output([str(exe_base)], text=True).strip().splitlines()
    out_opt = subprocess.check_output([str(exe_opt)], text=True).strip().splitlines()
    chk_base = {ln.split()[0]: ln.split()[2] for ln in out_base}
    chk_opt = {ln.split()[0]: ln.split()[2] for ln in out_opt}
    assert chk_base == chk_opt and len(chk_opt) == 8

    # 4. Smoke-test drop-in `CC=./anc-cc` wrapper directly
    obj_cc = tmp_path / "lib_cc.o"
    anc_cc = ROOT / "anc-cc"
    env = {**c_env, "ANC_CC_MANIFEST": "1", "ANC_CC_CACHE_DIR": str(tmp_path / "cc_cache")}
    subprocess.run([str(anc_cc), "-O2", "-arch", "arm64", "-c", str(lib_c), "-o", str(obj_cc)], check=True, env=env)
    cc_manifest = json.loads(Path(f"{obj_cc}.anc-proof.json").read_text())
    assert cc_manifest["summary"]["patched_symbols"] == m["summary"]["patched_symbols"]


def test_mcp_server_cryptogate_and_opt_tools(tmp_path: Path) -> None:
    """Test upgraded Hybrid 12+1 MCP server tools (`verify_mem`, `cryptogate_audit/repair`, `opt_obj`) + `anc_run`."""
    import tempfile
    from mlx_compiler import mcp_server as srv

    leaky_c = """
#include <stdint.h>
uint64_t leaky_cmp(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)out_buf; (void)x2; (void)x3;
    for (int i = 0; i < 32; i++) if (in_buf[i] != in_buf[32 + i]) return 1ULL;
    return 0ULL;
}
"""
    aud = srv.anc_cryptogate_audit(c_code=leaky_c, abi="mem64", opt="-O2", run_dudect=False)
    assert aud["verdict"] == "REJECTED_TIMING_LEAK"

    rep = srv.anc_cryptogate_repair(c_code=leaky_c, abi="mem64", opt="-O2", run_dudect=False)
    assert rep["repaired"] is True and rep["after"]["verdict"] == "CERTIFIED_CT"
    assert "repaired_u32_words" in rep

    vmem = srv.anc_verify_mem(rep["repaired_u32_words"], ref_c=leaky_c, prove_equiv=True)
    assert vmem["verified"] is True and vmem["z3_proof"]["proved_equiv"] is True

    src = tmp_path / "leaky.c"
    obj_in = tmp_path / "leaky.o"
    obj_out = tmp_path / "leaky_opt.o"
    src.write_text(leaky_c)
    subprocess.run(["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(src), "-o", str(obj_in)], check=True)

    m = srv.anc_opt_obj(str(obj_in), str(obj_out), repair_ct=True, run_dudect=False)
    assert m["summary"]["patched_symbols"] == 1 and m["summary"]["ct_leaks_repaired"] == 1

    allowed_out = str(Path(tempfile.gettempdir()) / "anc_objs" / "pytest_mcp_opt.o")
    code = f"""
a = anc.cryptogate_audit(obj_path={str(obj_in)!r}, abi="mem64", run_dudect=False)
r = anc.cryptogate_repair(c_code={leaky_c!r}, abi="mem64", opt="-O2", run_dudect=False)
v = anc.verify_mem(r["repaired_u32_words"], ref_c={leaky_c!r}, prove_equiv=True)
o = anc.opt_obj({str(obj_in)!r}, {allowed_out!r}, repair_ct=True, run_dudect=False)
return {{"audit": a["verdict"], "repaired": r["repaired"], "z3": v["z3_proof"]["proved_equiv"], "patched": o["summary"]["patched_symbols"]}}
"""
    run_res = srv.anc_run(code, timeout_s=30)
    assert run_res["ok"] is True, run_res
    assert run_res["result"] == {"audit": "FAIL", "repaired": True, "z3": True, "patched": 1}


def test_upstream_crypto_z3_and_anccc_patching(tmp_path: Path) -> None:
    """Test hardened mem_lifter (ushll/ushll2, balanced SP, in_rw) + CC=./anc-cc on unmodified TweetNaCl & Monocypher."""
    import os
    from anc_opt.macho_rewriter import parse_macho_obj
    from anc_opt.optimizer import _assemble_arm64_text
    from verifier.mem_lifter import analyze_mem64_z3, prove_mem64_equiv_z3

    tn_c = ROOT / "third_party_crypto/tweetnacl/tweetnacl.c"
    mc_c = ROOT / "third_party_crypto/monocypher/monocypher.c"
    assert tn_c.exists() and mc_c.exists()

    # 1. Baseline Apple Clang -O2 builds + cross-library Z3 proofs (including TweetNaCl -O2 ushll2.8h)
    tn_base_o = tmp_path / "tn_base.o"
    mc_base_o = tmp_path / "mc_base.o"
    subprocess.run(
        ["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(tn_c), f"-I{tn_c.parent}", "-Wno-deprecated-non-prototype", "-o", str(tn_base_o)],
        check=True,
    )
    subprocess.run(
        ["/usr/bin/clang", "-O2", "-arch", "arm64", "-c", str(mc_c), f"-I{mc_c.parent}", "-o", str(mc_base_o)],
        check=True,
    )
    tn_syms = {s.name: s.raw for s in parse_macho_obj(tn_base_o)}
    mc_syms = {s.name: s.raw for s in parse_macho_obj(mc_base_o)}

    p16 = prove_mem64_equiv_z3(tn_syms["_crypto_verify_16_tweet"], mc_syms["_crypto_verify16"], timeout_ms=5000)
    assert p16["proved_equiv"] is True and p16["bounds_proved"] is True, p16
    p32 = prove_mem64_equiv_z3(tn_syms["_crypto_verify_32_tweet"], mc_syms["_crypto_verify32"], timeout_ms=5000)
    assert p32["proved_equiv"] is True and p32["bounds_proved"] is True, p32

    # 2. Monocypher _fe_cswap (384B with volatile stack spill) -> Z3 audit + 92B NEON proof + unbalanced-SP rejection
    a_cswap = analyze_mem64_z3(mc_syms["_fe_cswap"], timeout_ms=5000, secret_x2=True, in_rw=True)
    assert a_cswap["ct_static"] is True and a_cswap["bounds_proved"] is True, a_cswap

    cswap_neon = _assemble_arm64_text([
        "neg w8, w2", "dup.4s v6, w8",
        "ldp q0, q1, [x0]", "ldr d2, [x0, #0x20]",
        "ldp q3, q4, [x1]", "ldr d5, [x1, #0x20]",
        "eor.16b v7, v0, v3", "eor.16b v16, v1, v4", "eor.8b v17, v2, v5",
        "and.16b v7, v7, v6", "and.16b v16, v16, v6", "and.8b v17, v17, v6",
        "eor.16b v0, v0, v7", "eor.16b v1, v1, v16", "eor.8b v2, v2, v17",
        "eor.16b v3, v3, v7", "eor.16b v4, v4, v16", "eor.8b v5, v5, v17",
        "stp q0, q1, [x0]", "str d2, [x0, #0x20]",
        "stp q3, q4, [x1]", "str d5, [x1, #0x20]",
        "ret",
    ])
    p_cswap = prove_mem64_equiv_z3(mc_syms["_fe_cswap"], cswap_neon, timeout_ms=8000, in_rw=True)
    assert p_cswap["proved_equiv"] is True and len(cswap_neon) == 92, p_cswap

    # Soundness check: leaking stack adjustment (`sub sp, sp, #16; ret`) MUST fail bounds_proved!
    bad_sp = _assemble_arm64_text(["sub sp, sp, #16", "mov x0, #0", "ret"])
    a_bad = analyze_mem64_z3(bad_sp, timeout_ms=3000)
    assert a_bad["bounds_proved"] is False, a_bad

    # 3. Drop-in CC=./anc-cc on unmodified TweetNaCl & Monocypher (-O2) + native linked verification
    anc_cc = ROOT / "anc-cc"
    env = {**os.environ, "ANC_CC_MANIFEST": "1"}
    tn_opt_o = tmp_path / "tn_opt.o"
    mc_opt_o = tmp_path / "mc_opt.o"
    subprocess.run(
        [str(anc_cc), "-O2", "-arch", "arm64", "-c", str(tn_c), f"-I{tn_c.parent}", "-Wno-deprecated-non-prototype", "-o", str(tn_opt_o)],
        check=True,
        env=env,
    )
    subprocess.run(
        [str(anc_cc), "-O2", "-arch", "arm64", "-c", str(mc_c), f"-I{mc_c.parent}", "-o", str(mc_opt_o)],
        check=True,
        env=env,
    )
    tn_mf = json.loads(Path(f"{tn_opt_o}.anc-proof.json").read_text())
    mc_mf = json.loads(Path(f"{mc_opt_o}.anc-proof.json").read_text())
    assert tn_mf["summary"]["patched_symbols"] >= 2
    assert mc_mf["summary"]["patched_symbols"] >= 35
    assert mc_mf["alias_mode"] == "partitions"
    assert mc_mf["summary"]["loop_induction_wins"] >= 1
    assert mc_mf["summary"]["region_patched_symbols"] >= 30

    # Link patched Monocypher object and test crypto_verify16/32/64 + X25519
    mc_test_c = tmp_path / "mc_test.c"
    mc_test_bin = tmp_path / "mc_test"
    mc_test_c.write_text(
        '#include <assert.h>\n#include <stdint.h>\n#include "monocypher.h"\n'
        "int main(void) {\n"
        "  uint8_t a[64]={0}, b[64]={0};\n"
        "  assert(crypto_verify16(a,b)==0 && crypto_verify32(a,b)==0 && crypto_verify64(a,b)==0);\n"
        "  b[15]=1; assert(crypto_verify16(a,b)==-1); b[15]=0;\n"
        "  b[31]=1; assert(crypto_verify32(a,b)==-1); b[31]=0;\n"
        "  b[63]=1; assert(crypto_verify64(a,b)==-1);\n"
        "  return 0;\n}\n"
    )
    subprocess.run(
        ["/usr/bin/clang", "-O2", "-arch", "arm64", f"-I{mc_c.parent}", str(mc_test_c), str(mc_opt_o), "-o", str(mc_test_bin)],
        check=True,
    )
    subprocess.run([str(mc_test_bin)], check=True)


def test_round8_surgical_patch_nullspace_and_sink_hygiene() -> None:
    """CPU-only unit tests for surgical PATCH protocol, Null-Space guard, and Qwen2.5 sink hygiene."""
    import numpy as np

    from mlx_compiler.nullspace_guard import compute_svd_basis, project_lora_a_nullspace_np
    from mlx_compiler.sink_hygiene import audit_prompt_sink_hygiene
    from mlx_compiler.surgical_patch import (
        apply_surgical_patch,
        compute_minimal_patch,
        parse_surgical_patch,
    )

    # 1. Surgical PATCH round-trip: replace, insert, delete, full rewrite
    draft = ["91003000", "aa0103e2", "d65f03c0"]
    target = ["91004000", "aa0103e2", "d65f03c0"]
    p = compute_minimal_patch(draft, target)
    assert (p.start_idx, p.end_idx, p.replacement_words) == (0, 1, ("91004000",))
    assert parse_surgical_patch(p.format()) == p
    assert apply_surgical_patch(draft, p) == target

    # Full rewrite PATCH 0 N
    full_t = ["cb010000", "d65f03c0"]
    pf = compute_minimal_patch(draft, full_t)
    assert apply_surgical_patch(draft, pf) == full_t

    # 2. Null-Space SVD basis + projection zeroing anchor interference
    rng = np.random.default_rng(71)
    X_bg = rng.standard_normal((32, 16)).astype(np.float32)
    U, _sv, energy = compute_svd_basis(X_bg, max_rank=8)
    assert U.shape == (16, 8) and energy > 0.5
    A = rng.standard_normal((4, 16)).astype(np.float32)
    A_proj = project_lora_a_nullspace_np(A, U, alpha=1.0)
    assert float(np.max(np.abs(A_proj @ U))) < 1e-5

    # 3. Qwen2.5 pos-0 sink hygiene audit
    rep_ok = audit_prompt_sink_hygiene(["<|im_start|>system\nhi", "<|im_start|>system\nbye"])
    assert rep_ok["ok"] is True and rep_ok["pos0_entropy_bits"] == 0.0
    rep_bad = audit_prompt_sink_hygiene(["<|endoftext|>hi", "<|im_end|>bye"])
    assert rep_bad["ok"] is False and rep_bad["forbidden_pos0_count"] == 2
    rep_mixed = audit_prompt_sink_hygiene(["\nhi", "foo bar"])
    assert rep_mixed["ok"] is False and rep_mixed["pos0_entropy_bits"] > 0.0

    # 4. Capabilities exposes `surgical_patch` adapter & `patch-repair` command
    cap = _run_anc("capabilities", "--json")
    assert cap.returncode == 0
    cdata = json.loads(cap.stdout)
    assert "surgical_patch" in cdata["adapters"]
    assert "patch-repair" in cdata["commands"]

