"""Regression & integration tests for optional non-TCB Zword enrichment in `ct_hunter`."""

from __future__ import annotations

import ast
import json
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ct_hunter.scanner import analyze_symbol, diff_binaries, scan_binary, scan_object_matrix
from ct_hunter.zword_bridge import (
    ZwordSession,
    enrich_findings,
    find_zword_bin,
)

SAMPLES_DIR = ROOT / "studio" / "public" / "samples"


def _write_fake_zword(tmp_path: Path) -> Path:
    """Create a deterministic mock `zword` CLI script exercising preparing retries & symbol fallback."""
    script = tmp_path / "fake_zword.py"
    script.write_text(
        """#!/usr/bin/env python3
import json, pathlib, sys

args = sys.argv[1:]
if "--version" in args:
    print("zword 0.1.0-mock (test)")
    raise SystemExit(0)

subcmd = args[0]
target = args[1]
symbol = args[2]
store_idx = args.index("--store")
store = pathlib.Path(args[store_idx + 1])

# Exercise a single `preparing` retry on first decompile call
marker = store / "prep_once"
if subcmd == "decompile" and not marker.exists():
    marker.write_text("1")
    print(json.dumps({"status": "preparing", "progress": 0.5}))
    raise SystemExit(0)

# Require leading underscore on symbol lookup to verify fallback handling
if not symbol.startswith("_"):
    print(json.dumps({
        "status": "not_found",
        "name": symbol,
        "similar": [{"name": "_" + symbol, "address": "0x1000"}],
    }))
    raise SystemExit(0)

if subcmd == "decompile":
    body = "\\n".join([f"    uint64_t v{i} = x0 + {i};" for i in range(25)])
    code = f"uint64_t {symbol.lstrip('_')}(uint64_t x0) {{\\n{body}\\n    return v0;\\n}}\\n"
    print(json.dumps({
        "status": "complete",
        "analysis_status": "complete",
        "address": "0x12488",
        "binary_id": "a" * 64,
        "inferred": ["pseudocode"],
        "decompilation": {
            "status": "complete",
            "ir_status": "complete",
            "line_count": 28,
            "confidence": {"min": "high"},
            "unmodeled_instructions": [],
        },
        "pseudocode": code,
    }))
    raise SystemExit(0)

if subcmd == "callers":
    print(json.dumps({
        "status": "complete",
        "total": 1,
        "callers": [
            {"name": "_lookup_add", "address": "0x12608", "via": "call", "call_sites": ["0x12ad8"]}
        ],
    }))
    raise SystemExit(0)

if subcmd == "callees":
    print(json.dumps({
        "status": "complete",
        "total": 1,
        "callees": [
            {"name": "_helper_fn", "address": "0x12000", "via": "call", "call_sites": ["0x12490"]}
        ],
    }))
    raise SystemExit(0)

print(json.dumps({"status": "error", "message": f"unexpected subcmd {subcmd}"}))
raise SystemExit(1)
"""
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_verifier_tcb_never_imports_zword_or_ct_hunter() -> None:
    """TCB isolation: nothing under `verifier/` may import `ct_hunter` or `zword_bridge`."""
    verifier_dir = ROOT / "verifier"
    for py_file in sorted(verifier_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("ct_hunter"), f"{py_file} imports {alias.name}"
                    assert "zword" not in alias.name, f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("ct_hunter"), f"{py_file} imports from {mod}"
                assert "zword" not in mod, f"{py_file} imports from {mod}"


def test_graceful_degradation_when_zword_missing(tmp_path: Path) -> None:
    """Missing zword binary degrades cleanly without raising or mutating scores/signals."""
    sample = SAMPLES_DIR / "tinyaes_O2.o"
    if not sample.exists():
        pytest.skip("tinyaes_O2.o sample not present")

    findings = [
        {
            "symbol": "_Cipher",
            "obj_path": str(sample),
            "score": 85.0,
            "signals": ["secret_table_load"],
            "z3_status": "skipped_large",
        }
    ]
    summary = enrich_findings(
        findings,
        top_k=5,
        zword_bin=str(tmp_path / "does_not_exist_zword"),
    )
    assert summary["enabled"] is True
    assert summary["available"] is False
    assert summary["tcb"] is False
    assert summary["provenance"] == "inferred_decompilation"
    assert summary["enriched"] == 0
    assert "zword" not in findings[0]
    assert findings[0]["score"] == 85.0
    assert findings[0]["signals"] == ["secret_table_load"]


def test_mock_zword_retry_fallback_truncation_and_provenance(tmp_path: Path) -> None:
    """Mock Zword verifies preparing retry, underscore fallback, truncation, callers/callees, and non-TCB tags."""
    fake_bin = _write_fake_zword(tmp_path)
    dummy_img = tmp_path / "linked.bin"
    dummy_img.write_bytes(b"MOCK_LINKED_BINARY_HEADER_BYTES_0000")

    findings = [
        {
            "symbol": "fe_cswap",
            "obj_path": str(dummy_img),
            "score": 92.5,
            "signals": ["csel_load"],
        }
    ]
    summary = enrich_findings(
        findings,
        top_k=3,
        zword_bin=str(fake_bin),
        max_lines=10,
        max_chars=2048,
    )
    assert summary["available"] is True
    assert summary["tcb"] is False
    assert summary["zword_version"] == "zword 0.1.0-mock (test)"
    assert summary["attempted"] == 1
    assert summary["enriched"] == 1
    assert summary["failed"] == 0

    zw = findings[0]["zword"]
    assert zw["tcb"] is False
    assert zw["provenance"] == "inferred_decompilation"
    assert zw["status"] == "complete"
    assert zw["queried_symbol"] == "_fe_cswap"
    assert zw["confidence_min"] == "high"
    assert zw["line_count"] == 28
    assert zw["unmodeled_count"] == 0
    assert zw["pseudocode_truncated"] is True
    assert len(zw["pseudocode"].splitlines()) == 10
    assert zw["callers_total"] == 1
    assert zw["callers"][0]["name"] == "_lookup_add"
    assert zw["callees_total"] == 1
    assert zw["callees"][0]["name"] == "_helper_fn"
    # Score & signals must be strictly invariant
    assert findings[0]["score"] == 92.5
    assert findings[0]["signals"] == ["csel_load"]


@pytest.mark.skipif(find_zword_bin() is None, reason="zword binary not installed locally")
def test_live_zword_macho_shim_decompile_and_callers() -> None:
    """Live integration: Mach-O .o auto-links to temp dylib and decompiles _fe_cswap with caller."""
    sample = SAMPLES_DIR / "monocypher_O2.o"
    if not sample.exists():
        pytest.skip("monocypher_O2.o sample not present")

    with ZwordSession() as sess:
        assert sess.available
        info = sess.enrich_symbol(sample, "fe_cswap", max_lines=80)

    assert info["tcb"] is False
    assert info["provenance"] == "inferred_decompilation"
    assert info["target_mode"] == "macho_temp_dylib"
    assert info["status"] == "complete"
    assert info["confidence_min"] == "high"
    assert "fe_cswap" in info["pseudocode"]
    assert "local_4" in info["pseudocode"]
    assert info["callers_total"] >= 1
    assert any(c.get("name") == "_lookup_add" for c in info["callers"])


@pytest.mark.skipif(find_zword_bin() is None, reason="zword binary not installed locally")
def test_live_scan_object_matrix_zword_preserves_scores_and_attaches_c() -> None:
    """Live integration: `scan_object_matrix(..., zword_top_k=3)` keeps scores identical while adding C context."""
    samples = [p for p in (SAMPLES_DIR / "tinyaes_O2.o", SAMPLES_DIR / "monocypher_O2.o") if p.exists()]
    if not samples:
        pytest.skip("Mach-O crypto samples not present")

    base = scan_object_matrix({"-O2": samples}, run_z3_top_k=0, map_sources_top_k=0)
    enriched = scan_object_matrix(
        {"-O2": samples},
        run_z3_top_k=0,
        map_sources_top_k=0,
        zword_top_k=3,
        zword_max_lines=40,
    )

    assert len(base["findings"]) == len(enriched["findings"])
    for b, e in zip(base["findings"], enriched["findings"]):
        assert b["symbol"] == e["symbol"]
        assert b["score"] == e["score"]
        assert b["signals"] == e["signals"]
        assert b.get("z3_status") == e.get("z3_status")

    assert "zword" in enriched
    assert enriched["zword"]["available"] is True
    assert enriched["zword"]["tcb"] is False
    assert enriched["zword"]["enriched"] >= 1
    top_zw = [f["zword"] for f in enriched["findings"][:3] if "zword" in f]
    assert any(z.get("pseudocode") and z.get("tcb") is False for z in top_zw)


def test_arm64e_pac_trap_branch_is_not_flagged_as_ct_leak() -> None:
    """Apple arm64e PAC failure trap (`tbz x16, #0x3e, +8; brk #0xc471`) must not trigger ct_named_inbody_branch."""
    sym = {
        "name": "_ge_cmov",
        "obj_path": "/fake/libcorecrypto.dylib",
        "size": 20,
        "has_relocs": False,
        "raw": b"\x00" * 20,
        "dis": [
            (0x0, "autibsp"),
            (0x4, "eor x16, x30, x30, lsl #1"),
            (0x8, "tbz x16, #0x3e, 0x10"),
            (0xC, "brk #0xc471"),
            (0x10, "ret"),
        ],
    }
    rec = analyze_symbol(sym, "binary", assume_crypto=True)
    assert rec["inbody_branch_count"] == 0
    assert rec["tbz_count"] == 0
    assert "ct_named_inbody_branch" not in rec["signals"]


def test_scan_binary_degrades_cleanly_when_zword_missing(tmp_path: Path) -> None:
    """`scan_binary` reports `zword_unavailable` cleanly when zword is absent."""
    dummy = tmp_path / "dummy.bin"
    dummy.write_bytes(b"\x00" * 64)
    res = scan_binary(dummy, zword_bin=str(tmp_path / "missing_zword"))
    assert res["status"] == "zword_unavailable"
    assert res["findings"] == []


@pytest.mark.skipif(find_zword_bin() is None, reason="zword binary not installed locally")
def test_live_scan_binary_on_stripped_macho_dylib(tmp_path: Path) -> None:
    """Live integration: `scan_binary` discovers stripped `sub_0x...` functions, Z3-proves leak, and decompiles by address."""
    import shutil
    import subprocess

    sample = SAMPLES_DIR / "tinyaes_O2.o"
    clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    strip_bin = "/Library/Developer/CommandLineTools/usr/bin/strip"
    if not sample.exists() or not Path(clang).exists() or not Path(strip_bin).exists():
        pytest.skip("macOS CommandLineTools or tinyaes_O2.o not present")

    dylib = tmp_path / "stripped_tinyaes.dylib"
    env = dict(os.environ, DEVELOPER_DIR="/Library/Developer/CommandLineTools", TMPDIR="/tmp")
    subprocess.run(
        [clang, "-nostdlib", "-shared", "-Wl,-undefined,dynamic_lookup", "-o", str(dylib), str(sample)],
        check=True,
        env=env,
    )
    subprocess.run([strip_bin, "-x", str(dylib)], check=True, env=env)

    report = scan_binary(
        dylib,
        assume_crypto=True,
        run_z3_top_k=3,
        zword_top_k=3,
        zword_max_lines=30,
    )
    assert report["status"] == "ok"
    assert report["symbols_scanned"] >= 10
    assert report["total_flagged"] >= 2
    stripped_hits = [f for f in report["findings"] if f["symbol"].startswith("sub_0x")]
    assert stripped_hits, "expected stripped sub_0x... function to be discovered and flagged"
    top = report["findings"][0]
    assert top.get("z3_status", "").startswith("ct_leak_found")
    zw = top.get("zword", {})
    assert zw.get("tcb") is False
    assert zw.get("status") == "complete"
    assert zw.get("pseudocode")
    assert zw.get("callers_total", 0) >= 1


def test_diff_binaries_degrades_cleanly_when_zword_missing(tmp_path: Path) -> None:
    """`diff_binaries` reports `zword_unavailable` cleanly when zword is absent."""
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"\x00" * 64)
    b.write_bytes(b"\x00" * 64)
    res = diff_binaries(a, b, zword_bin=str(tmp_path / "missing_zword"))
    assert res["status"] == "zword_unavailable"
    assert res["regressions_found"] == 0


@pytest.mark.skipif(find_zword_bin() is None, reason="zword binary not installed locally")
def test_live_diff_binaries_catches_ct_branch_regression(tmp_path: Path) -> None:
    """Live integration: `diff_binaries` catches a branchless->branched CT regression in a synthetic C build."""
    import subprocess

    clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    if not Path(clang).exists():
        pytest.skip("macOS CommandLineTools clang not present")

    v1_c = tmp_path / "v1.c"
    v2_c = tmp_path / "v2.c"
    v1_c.write_text(
        """#include <stdint.h>
uint64_t ct_select_u64(uint64_t a, uint64_t b, uint64_t flag) {
    uint64_t m = -(flag & 1ULL);
    return (a & ~m) | (b & m);
}
void ct_cmov_pair(uint64_t *dst, const uint64_t *src, uint64_t flag) {
    uint64_t m = -(flag & 1ULL);
    dst[0] = (dst[0] & ~m) | (src[0] & m);
    dst[1] = (dst[1] & ~m) | (src[1] & m);
}
"""
    )
    v2_c.write_text(
        """#include <stdint.h>
uint64_t ct_select_u64(uint64_t a, uint64_t b, uint64_t flag) {
    uint64_t m = -(flag & 1ULL);
    return (a & ~m) | (b & m);
}
void ct_cmov_pair(uint64_t *dst, const uint64_t *src, uint64_t flag) {
    if (flag & 1ULL) {
        dst[0] = src[0];
        dst[1] = src[1];
    }
}
"""
    )
    v1_dylib = tmp_path / "v1.dylib"
    v2_dylib = tmp_path / "v2.dylib"
    env = dict(os.environ, DEVELOPER_DIR="/Library/Developer/CommandLineTools", TMPDIR="/tmp")
    for src, out in ((v1_c, v1_dylib), (v2_c, v2_dylib)):
        subprocess.run(
            [clang, "-O2", "-nostdlib", "-shared", "-Wl,-undefined,dynamic_lookup", "-o", str(out), str(src)],
            check=True,
            env=env,
        )

    rep = diff_binaries(v1_dylib, v2_dylib, run_z3_top_k=5, zword_top_k=5, zword_max_lines=40)
    assert rep["status"] == "ok"
    assert rep["diff_counts"].get("changed") == 1
    assert rep["diff_counts"].get("identical") == 1
    assert rep["regressions_found"] == 1
    f = rep["findings"][0]
    assert f["symbol"] == "_ct_cmov_pair"
    assert f["diff_kind"] == "changed_regression"
    assert "opt_branch_regression" in f["signals"]
    assert f["binary_diff"]["old_metrics"]["inbody_branches"] == 0
    assert f["binary_diff"]["new_metrics"]["inbody_branches"] >= 1
    assert f.get("z3_status", "").startswith("ct_leak_found")
    zw = f.get("zword", {})
    assert zw.get("tcb") is False
    assert zw.get("status") == "complete"
    assert zw.get("pair_diff", {}).get("tcb") is False
    assert zw.get("pair_diff", {}).get("old_blocks") == 1
    assert zw.get("pair_diff", {}).get("new_blocks") >= 2

    # Also verify `./anc ct-diff --fail-on-regression` exits 2 and `anc_ct_diff_binary` MCP tool returns ok=False
    p_cli = subprocess.run(
        [
            str(ROOT / "anc"),
            "ct-diff",
            "--target",
            "synthetic-ct",
            "--old",
            str(v1_dylib),
            "--new",
            str(v2_dylib),
            "--fail-on-regression",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert p_cli.returncode == 2, p_cli.stderr
    cli_data = json.loads(p_cli.stdout)
    assert cli_data["regressions_found"] == 1

    mcp_mod = pytest.importorskip("mlx_compiler.mcp_server")
    mcp_res = mcp_mod.anc_ct_diff_binary(str(v1_dylib), str(v2_dylib), run_z3_top_k=5, zword_top_k=3)
    assert mcp_res["ok"] is False
    assert mcp_res["regressions_found"] == 1
    assert "tcb=false" in mcp_res["tcb_note"]


def test_mcp_ct_diff_binary_validates_missing_paths(tmp_path: Path) -> None:
    mcp_mod = pytest.importorskip("mlx_compiler.mcp_server")
    assert "anc_ct_diff_binary" in mcp_mod._CANONICAL_MCP_TOOLS
    assert "ct_diff_binary" in mcp_mod._CANONICAL_CODE_MODE_METHODS
    res = mcp_mod.anc_ct_diff_binary(str(tmp_path / "missing_old.dylib"), str(tmp_path / "missing_new.dylib"))
    assert res["ok"] is False
    assert res["status"] == "invalid_input"



