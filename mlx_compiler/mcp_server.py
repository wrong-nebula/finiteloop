"""Warm, Mac-Safe MCP Server for the Offline Apple Silicon Neural Compiler (`anc-mcp`).

Exposes structured, agent-friendly tools over stdio MCP (`FastMCP`) using a Hybrid 12+1 Code Mode design:
  - `anc_capabilities`: Machine-readable ABI contract, ready adapters, and resource limits (zero model load).
  - `anc_verify`: Verify, disassemble, interleaved-benchmark vs Clang -O2, Z3 prove, and emit `.o` (zero LLM load).
  - `anc_verify_mem`: Verify guarded 64B RO/RW `arm64-mem64-leaf` (`PROT_NONE` guard pages) + Z3 `2^512` bounds/equiv (zero LLM load).
  - `anc_prove_equiv`: Z3 SMT formal equivalence prover across all `2^384` inputs (zero LLM load).
  - `anc_lift_c`: Deterministic ARM64 -> bit-exact SSA C lifter (zero LLM load).
  - `anc_audit_ct`: Static + live Apple Silicon `dudect` Welch's t-test constant-time auditor (zero LLM load).
  - `anc_cryptogate_audit`: 3-layer CryptoGate CI gate (`mem64`/`neon`/`scalar`, C / Mach-O `.o` / raw words, SHA-256 CT cert).
  - `anc_cryptogate_repair`: Auto-repair leaky crypto kernel -> Z3+dudect certified ARM64/NEON (+ optional `.o` emit).
  - `anc_opt_obj`: Drop-in Mach-O `.o` binary-rewriting superoptimizer & CT hardener (`./anc-opt` + optional `--neural` MLX).
  - `anc_compile_spec`: Compile plain-English spec -> verified ARM64 via warm 8-bit MLX adapter (`Best-of-N`).
  - `anc_compile_x86`: Translate C leaf (`c_code`) or raw x86_64 assembly (`x86_asm`) -> verified ARM64 + M1 bench vs Clang.
  - `anc_compile_with_repair`: Multi-pass agentic compile loop with full attempt trace.
  - `anc_run`: Sandboxed Python Code Mode (`sandbox-exec` Seatbelt + zero-FS `socketpair` RPC) to run multi-step
    compile -> patch -> batch verify -> Z3 prove -> CryptoGate audit/repair -> Mach-O `opt_obj` loops in ONE turn.

Mac Resource Safety:
  - Keeps at most ONE 8-bit fused MLX adapter warm in unified memory at a time (~550 MB),
    evicting & calling `mx.clear_cache()` when switching adapters, with Metal cache capped at 256 MiB.
  - Reuses a single persistent 2-worker `ARM64VerifierPool` across tool & Code Mode calls.
  - Caps per-call `n_samples <= 12` and script-wide `anc_run` MLX samples `<= 24` so CoreAudio / WindowServer stay smooth.

Run:
    python3 mlx_compiler/mcp_server.py
"""

from __future__ import annotations

import atexit
import gc
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from mcp.server.fastmcp import FastMCP  # noqa: E402
except ImportError:
    from mcp.server.mcpserver import MCPServer as FastMCP  # noqa: E402

from mlx_compiler.anc_cli import (  # noqa: E402
    decode_candidate_bytes,
    format_prompt,
)
from mlx_compiler.anc_cli import (  # noqa: E402
    ADAPTERS,
    BASE_MLX_REPO,
    assemble_x86_snippet,
    capabilities_payload,
    compile_c_to_both_arches,
    default_test_vectors,
    disassemble_arm64,
    emit_macho_object,
    generate_candidates,
    load_fused_mlx_compiler,
    parse_tests_json,
    select_best_verified,
)
from mlx_compiler.code_mode import run_anc_code, seatbelt_available  # noqa: E402
from verifier.arm64_lifter import lift_arm64_to_c, prove_arm64_equiv_z3  # noqa: E402
from verifier.client import ARM64VerifierPool, is_constant_time_arm64, is_pure_register_leaf_arm64  # noqa: E402

mcp = FastMCP("apple-neural-compiler")

# Single-slot warm MLX model cache (never holds >1 model in unified RAM)
_WARM_STATE: dict[str, Any] = {"adapter_key": None, "model": None, "tokenizer": None}
_POOL_LOCK = threading.Lock()
_VERIFIER_POOL: ARM64VerifierPool | None = None
MAX_SAFE_N = 12
MAX_SCRIPT_MLX_SAMPLES = 24


def _get_verifier_pool() -> ARM64VerifierPool:
    """Lazy persistent 2-worker M1 MAP_JIT verifier pool shared across MCP & Code Mode calls."""
    global _VERIFIER_POOL
    with _POOL_LOCK:
        if _VERIFIER_POOL is None:
            _VERIFIER_POOL = ARM64VerifierPool(num_workers=2)
        return _VERIFIER_POOL


def _close_verifier_pool() -> None:
    global _VERIFIER_POOL
    with _POOL_LOCK:
        if _VERIFIER_POOL is not None:
            try:
                _VERIFIER_POOL.close()
            except Exception:
                pass
            _VERIFIER_POOL = None


atexit.register(_close_verifier_pool)


def _get_warm_model(adapter_key: str):
    if _WARM_STATE["adapter_key"] == adapter_key and _WARM_STATE["model"] is not None:
        return _WARM_STATE["model"], _WARM_STATE["tokenizer"]
    # Evict prior adapter cleanly before loading another
    if _WARM_STATE["model"] is not None:
        _WARM_STATE["model"] = None
        _WARM_STATE["tokenizer"] = None
        _WARM_STATE["adapter_key"] = None
        gc.collect()
        try:
            import mlx.core as mx
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass
    model, tok = load_fused_mlx_compiler(adapter_key, quiet=True)
    _WARM_STATE.update({"adapter_key": adapter_key, "model": model, "tokenizer": tok})
    return model, tok


def _build_oracle(tests_json: str | None, verify_c: str | None):
    inputs = expected = baseline_arm64 = None
    if tests_json:
        inputs, expected = parse_tests_json(tests_json)
    elif verify_c:
        _, _, baseline_arm64 = compile_c_to_both_arches(verify_c)
        inputs = default_test_vectors()
        pool = _get_verifier_pool()
        ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
        expected = [int(x) for x in (ro.outputs or [])]
    return inputs, expected, baseline_arm64


def _format_result(
    res: dict[str, Any],
    task: str,
    adapter_key: str | None,
    n_samples: int,
    elapsed_ms: float,
    baseline_arm64: bytes | None,
    emit_obj: str | None,
    symbol: str,
    prove_equiv: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "ok" if res.get("verified") else "no_verified_candidate",
        "verified": bool(res.get("verified")),
        "task": task,
        "model": BASE_MLX_REPO if adapter_key else None,
        "adapter": str(ADAPTERS[adapter_key].name) if adapter_key else None,
        "n_samples": n_samples,
        "elapsed_ms": round(elapsed_ms, 1),
        "diagnostics": res.get("diagnostics", {}),
    }
    if res.get("verified"):
        raw = res["winner_bytes"]
        obj_path = Path(emit_obj) if emit_obj else None
        if obj_path is not None:
            emit_macho_object(raw, obj_path, symbol=symbol)
        ct_ok, ct_why = is_constant_time_arm64(raw)
        payload["winner"] = {
            "sample_idx": res["winner_sample_idx"],
            "u32_words": res["winner_text"],
            "hex": raw.hex(),
            "bytes": len(raw),
            "disassembly": disassemble_arm64(raw),
            "ns_per_call": res["winner_ns"],
            "ct_static": ct_ok,
            "ct_static_reason": ct_why,
            "passed": res.get("passed"),
            "total": res.get("total"),
            "smoke_only": bool(res.get("smoke_only", False)),
            "smoke_io": res.get("smoke_io"),
            "emitted_obj": str(obj_path) if obj_path else None,
            "symbol": symbol if obj_path else None,
        }
        if baseline_arm64 is not None:
            formal_proof = None
            if prove_equiv:
                formal_proof = (
                    {"available": True, "status": "identical_bytes", "proved_equiv": True}
                    if raw == baseline_arm64
                    else prove_arm64_equiv_z3(baseline_arm64, raw, timeout_ms=1500)
                )
            payload["baseline_clang"] = {
                "hex": baseline_arm64.hex(),
                "bytes": len(baseline_arm64),
                "identical_bytes": raw == baseline_arm64,
                "interleaved_bench": res.get("interleaved_bench"),
                "formal_proof": formal_proof,
            }
    return payload


_CANONICAL_MCP_TOOLS = sorted([
    "anc_audit_ct",
    "anc_capabilities",
    "anc_compile_spec",
    "anc_compile_with_repair",
    "anc_compile_x86",
    "anc_cryptogate_audit",
    "anc_cryptogate_repair",
    "anc_ct_diff_binary",
    "anc_lift_c",
    "anc_opt_obj",
    "anc_prove_equiv",
    "anc_run",
    "anc_sci_audit",
    "anc_verify",
    "anc_verify_mem",
])

_CANONICAL_CODE_MODE_METHODS = sorted([
    "audit_ct",
    "capabilities",
    "cegis_rescue",
    "compile_spec",
    "compile_x86",
    "cryptogate_audit",
    "cryptogate_repair",
    "ct_diff_binary",
    "disassemble",
    "emit_obj",
    "lift_c",
    "opt_obj",
    "prove_equiv",
    "prove_neon_equiv",
    "sci_audit",
    "verify",
    "verify_batch",
    "verify_mem",
    "verify_neon",
])


def compute_mcp_catalog_sha256() -> str:
    """Deterministic SHA-256 fingerprint of sorted MCP tool & Code Mode RPC catalogs.

    Preserves prompt-cache stability across `./anc-mcp` restarts and supports
    Brain-vs-Hands capability fencing (borrowed from `nanocode`'s `code_mode_order.rs`).
    """
    import hashlib

    canonical = json.dumps(
        {
            "mcp_tools": _CANONICAL_MCP_TOOLS,
            "code_mode_methods": _CANONICAL_CODE_MODE_METHODS,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@mcp.tool()
def anc_capabilities() -> dict[str, Any]:
    """Return the Apple Silicon Neural Compiler ABI contract, ready offline MLX adapters, and safe limits."""
    cap = capabilities_payload()
    cap["mcp_server"] = {
        "warm_adapter": _WARM_STATE["adapter_key"],
        "max_safe_n_samples": MAX_SAFE_N,
        "max_script_mlx_samples": MAX_SCRIPT_MLX_SAMPLES,
        "metal_cache_limit_mib": 256,
        "persistent_verifier_pool": True,
        "code_mode_tool": "anc_run",
        "seatbelt_sandbox": seatbelt_available(),
        "sorted_tools": _CANONICAL_MCP_TOOLS,
        "sorted_code_mode_methods": _CANONICAL_CODE_MODE_METHODS,
        "catalog_sha256": compute_mcp_catalog_sha256(),
    }
    return cap


@mcp.tool()
def anc_verify(
    u32_words: str,
    tests_json: str | None = None,
    verify_c: str | None = None,
    require_constant_time: bool = False,
    prove_equiv: bool = False,
    emit_obj: str | None = None,
    symbol: str = "_anc_fn",
) -> dict[str, Any]:
    """Verify, disassemble, interleaved-benchmark vs Clang -O2, optionally formally prove equivalence via Z3, and emit `.o` for raw ARM64 u32_words (zero LLM load)."""
    t0 = time.perf_counter()
    inputs, expected, baseline_arm64 = _build_oracle(tests_json, verify_c)
    res = select_best_verified(
        [u32_words],
        inputs=inputs,
        expected=expected,
        baseline_arm64=baseline_arm64,
        require_constant_time=bool(require_constant_time),
        pool=_get_verifier_pool(),
    )
    return _format_result(
        res,
        "verify_only",
        None,
        1,
        (time.perf_counter() - t0) * 1000.0,
        baseline_arm64,
        emit_obj,
        symbol,
        prove_equiv=bool(prove_equiv),
    )


@mcp.tool()
def anc_prove_equiv(
    baseline_u32_words: str,
    candidate_u32_words: str,
    timeout_ms: int = 1500,
) -> dict[str, Any]:
    """Formally prove bit-exact equivalence across ALL 2^384 (x0..x5) inputs via Z3 SMT bitvectors, or return an exact counterexample (zero LLM load)."""
    base_raw = decode_candidate_bytes(baseline_u32_words, "u32_words")
    cand_raw = decode_candidate_bytes(candidate_u32_words, "u32_words")
    if not base_raw or not cand_raw:
        return {"available": False, "proved_equiv": False, "error": "malformed_u32_words"}
    if base_raw == cand_raw:
        return {
            "available": True,
            "status": "identical_bytes",
            "proved_equiv": True,
            "baseline_bytes": len(base_raw),
            "candidate_bytes": len(cand_raw),
        }
    out = prove_arm64_equiv_z3(base_raw, cand_raw, timeout_ms=max(100, min(int(timeout_ms), 10000)))
    out["baseline_bytes"] = len(base_raw)
    out["candidate_bytes"] = len(cand_raw)
    out["baseline_disassembly"] = disassemble_arm64(base_raw)
    out["candidate_disassembly"] = disassemble_arm64(cand_raw)
    return out


@mcp.tool()
def anc_lift_c(u32_words: str) -> dict[str, Any]:
    """Lift a straight-line pure-register ARM64 leaf function into bit-exact SSA-style C (zero LLM load)."""
    raw = decode_candidate_bytes(u32_words, "u32_words")
    if not raw:
        return {"ok": False, "error": "malformed_u32_words"}
    body = lift_arm64_to_c(raw)
    ct_ok, ct_why = is_constant_time_arm64(raw)
    return {
        "ok": body is not None,
        "bytes": len(raw),
        "ct_static": ct_ok,
        "ct_static_reason": ct_why,
        "disassembly": disassemble_arm64(raw),
        "c_body": body,
    }


@mcp.tool()
def anc_audit_ct(
    u32_words: str,
    rounds: int = 400,
    batch_iters: int = 128,
) -> dict[str, Any]:
    """Audit raw ARM64 u32_words for constant-time execution via BOTH static screening (no branches, no udiv/sdiv, no loads/stores) AND real Apple Silicon `dudect` Welch's t-test (zero LLM load)."""
    raw = decode_candidate_bytes(u32_words, "u32_words")
    if not raw:
        return {"ok": False, "ct_certified": False, "error": "malformed_u32_words"}
    pool = _get_verifier_pool()
    audit = pool.dudect_audit(
        raw.hex(),
        rounds=max(40, min(int(rounds), 2000)),
        batch_iters=max(32, min(int(batch_iters), 512)),
    )
    audit["u32_words"] = u32_words
    audit["bytes"] = len(raw)
    audit["disassembly"] = disassemble_arm64(raw)
    return audit


@mcp.tool()
def anc_verify_mem(
    u32_words: str,
    ref_c: str | None = None,
    ref_u32_words: str | None = None,
    opt: str = "-O2",
    prove_equiv: bool = True,
    timeout_ms: int = 4000,
) -> dict[str, Any]:
    """Verify a guarded 64B RO/RW `arm64-mem64-leaf` (`PROT_NONE` guard pages) on native M1 + optional Z3 `2^512` proof."""
    from cryptogate.engine import compile_c_to_arm64_bytes
    from verifier.extended_client import ExtendedVerifierPool, default_mem64_vectors
    from verifier.mem_lifter import prove_mem64_equiv_z3

    raw = decode_candidate_bytes(u32_words, "u32_words")
    if not raw:
        return {"ok": False, "verified": False, "error": "malformed_u32_words"}

    ref_raw: bytes | None = None
    if ref_u32_words:
        ref_raw = decode_candidate_bytes(ref_u32_words, "u32_words")
        if not ref_raw:
            return {"ok": False, "verified": False, "error": "malformed_ref_u32_words"}
    elif ref_c:
        try:
            ref_raw = compile_c_to_arm64_bytes(ref_c, opt=opt)
        except Exception as exc:
            return {"ok": False, "verified": False, "error": f"ref_c compile failed: {exc}"}

    vecs = default_mem64_vectors(24)
    pool = ExtendedVerifierPool(num_workers=1)
    try:
        ref_res = pool.verify_mem64(ref_raw.hex(), vecs, bench_iters=0, return_outputs=True) if ref_raw else None
        expected = ref_res.outputs if (ref_res and not ref_res.crashed and ref_res.outputs) else None
        cand_res = pool.verify_mem64(raw.hex(), vecs, expected=expected, bench_iters=32)
    finally:
        pool.close()

    m1_ok = (not cand_res.crashed) and cand_res.ok and (cand_res.passed == cand_res.total)
    outputs_match: bool | None = None
    if ref_res is not None:
        outputs_match = bool(m1_ok and (not ref_res.crashed) and expected is not None)

    z3_res = None
    if prove_equiv and ref_raw is not None:
        z3_res = prove_mem64_equiv_z3(ref_raw, raw, timeout_ms=max(200, min(int(timeout_ms), 15000)))

    return {
        "ok": True,
        "verified": bool(m1_ok and (outputs_match is not False)),
        "bytes": len(raw),
        "disassembly": disassemble_arm64(raw),
        "m1_guard_page_jit": {
            "crashed": cand_res.crashed,
            "passed": cand_res.passed,
            "total": cand_res.total,
            "ns_per_call": round(cand_res.ns_per_call, 2) if m1_ok else None,
            "outputs_match_ref": outputs_match,
        },
        "z3_proof": z3_res,
    }


@mcp.tool()
def anc_cryptogate_audit(
    c_code: str | None = None,
    obj_path: str | None = None,
    u32_words: str | None = None,
    abi: str = "mem64",
    opt: str = "-O2",
    run_dudect: bool = False,
    dudect_rounds: int = 120,
    timeout_ms: int = 6000,
    name: str = "mcp_kernel",
) -> dict[str, Any]:
    """Run the 3-layer CryptoGate constant-time CI gate on C source, a compiled Mach-O `.o`, or raw ARM64 words."""
    from cryptogate.engine import audit_kernel, audit_macho_object, compile_c_to_arm64_bytes

    t_ms = max(200, min(int(timeout_ms), 15000))
    rounds = max(60, min(int(dudect_rounds), 300))
    if obj_path:
        return audit_macho_object(
            Path(obj_path),
            abi=abi,
            run_dudect=bool(run_dudect),
            dudect_rounds=rounds,
        )
    if c_code:
        raw = compile_c_to_arm64_bytes(c_code, opt=opt)
        return audit_kernel(
            raw,
            abi=abi,
            ref_raw=None,
            name=name,
            run_dudect=bool(run_dudect),
            dudect_rounds=rounds,
            timeout_ms=t_ms,
        )
    if u32_words:
        raw = decode_candidate_bytes(u32_words, "u32_words")
        if not raw:
            return {"ok": False, "certified": False, "error": "malformed_u32_words"}
        return audit_kernel(
            raw,
            abi=abi,
            ref_raw=None,
            name=name,
            run_dudect=bool(run_dudect),
            dudect_rounds=rounds,
            timeout_ms=t_ms,
        )
    return {"ok": False, "certified": False, "error": "Provide one of `c_code`, `obj_path`, or `u32_words`."}


@mcp.tool()
def anc_cryptogate_repair(
    c_code: str | None = None,
    u32_words: str | None = None,
    abi: str = "mem64",
    opt: str = "-O2",
    run_dudect: bool = False,
    dudect_rounds: int = 120,
    emit_obj: str | None = None,
    symbol: str = "_cg_repaired",
    timeout_ms: int = 6000,
    name: str = "mcp_repair",
) -> dict[str, Any]:
    """Auto-repair a timing-leaky cryptographic kernel into a Z3-proved constant-time ARM64/NEON implementation."""
    from cryptogate.engine import compile_c_to_arm64_bytes
    from cryptogate.repair import repair_leaky_kernel

    if c_code:
        raw = compile_c_to_arm64_bytes(c_code, opt=opt)
    elif u32_words:
        raw = decode_candidate_bytes(u32_words, "u32_words")
        if not raw:
            return {"ok": False, "repaired": False, "error": "malformed_u32_words"}
    else:
        return {"ok": False, "repaired": False, "error": "Provide either `c_code` or `u32_words`."}

    res = repair_leaky_kernel(
        raw,
        abi=abi,
        name=name,
        run_dudect=bool(run_dudect),
        dudect_rounds=max(60, min(int(dudect_rounds), 300)),
    )
    if res.get("repaired") and res.get("repaired_hex"):
        from verifier.client import bytes_hex_to_u32_words

        res["repaired_u32_words"] = bytes_hex_to_u32_words(res["repaired_hex"])
        if emit_obj:
            target = Path(emit_obj)
            emit_macho_object(bytes.fromhex(res["repaired_hex"]), target, symbol=symbol)
            res["emitted_obj"] = str(target)
            res["emitted_symbol"] = symbol
    return res


@mcp.tool()
def anc_opt_obj(
    input_obj: str,
    output_obj: str | None = None,
    repair_ct: bool = True,
    run_dudect: bool = False,
    dudect_rounds: int = 120,
    neural: bool = False,
    neural_n: int = 4,
    manifest_out: str | None = None,
    timeout_ms: int = 6000,
) -> dict[str, Any]:
    """Run `./anc-opt` Z3-verified in-place ARM64 Mach-O `.o` binary superoptimizer & CryptoGate CT hardener."""
    from anc_opt.optimizer import optimize_object_file

    in_p = Path(input_obj)
    if not in_p.exists():
        return {"ok": False, "error": f"input_obj not found: {input_obj}"}
    out_p = Path(output_obj) if output_obj else in_p
    return optimize_object_file(
        in_p,
        out_p,
        repair_ct=bool(repair_ct),
        run_dudect=bool(run_dudect),
        dudect_rounds=max(60, min(int(dudect_rounds), 300)),
        timeout_ms=max(200, min(int(timeout_ms), 15000)),
        neural=bool(neural),
        neural_n=max(1, min(int(neural_n), 8)),
        manifest_out=Path(manifest_out) if manifest_out else None,
    )


MAX_MCP_SOURCE_BYTES = 64 * 1024  # 64 KiB cap for c_code / x86_asm / anc_run source


def _check_mcp_source_size(text: str | None, field_name: str) -> str | None:
    if text is None:
        return None
    if len(text.encode("utf-8")) > MAX_MCP_SOURCE_BYTES:
        raise ValueError(f"{field_name} exceeds {MAX_MCP_SOURCE_BYTES}-byte limit")
    return text


@mcp.tool()
def anc_compile_spec(
    spec: str,
    tests_json: str | None = None,
    verify_c: str | None = None,
    n_samples: int = 8,
    temperature: float = 0.85,
    adapter: str = "spec_to_arm64",
    require_constant_time: bool = False,
    emit_obj: str | None = None,
    symbol: str = "_anc_fn",
) -> dict[str, Any]:
    """Compile a plain-English leaf function specification directly into M1-verified raw ARM64 machine code."""
    _check_mcp_source_size(spec, "spec")
    _check_mcp_source_size(verify_c, "verify_c")
    _check_mcp_source_size(tests_json, "tests_json")
    n = max(1, min(int(n_samples), MAX_SAFE_N))
    adapter_key = adapter if adapter in ("spec_to_arm64", "spec_para_to_arm64") else "spec_to_arm64"
    inputs, expected, baseline_arm64 = _build_oracle(tests_json, verify_c)
    msgs = format_prompt({"seen_prompt": spec, "paraphrase_prompts_json": "[]"}, task="spec_to_arm64", target_format="u32_words")
    model, tok = _get_warm_model(adapter_key)
    cands, gen_ms = generate_candidates(model, tok, msgs, n_samples=n, temperature=float(temperature))
    res = select_best_verified(
        cands,
        inputs=inputs,
        expected=expected,
        baseline_arm64=baseline_arm64,
        require_constant_time=bool(require_constant_time),
        pool=_get_verifier_pool(),
    )
    return _format_result(res, "spec_to_arm64", adapter_key, n, gen_ms, baseline_arm64, emit_obj, symbol)


@mcp.tool()
def anc_compile_x86(
    c_code: str | None = None,
    x86_asm: str | None = None,
    tests_json: str | None = None,
    n_samples: int = 8,
    temperature: float = 0.85,
    require_constant_time: bool = False,
    emit_obj: str | None = None,
    symbol: str = "_anc_fn",
) -> dict[str, Any]:
    """Translate a C leaf function (`c_code`) or raw x86_64 AT&T assembly (`x86_asm`) directly into M1-verified raw ARM64."""
    if not c_code and not x86_asm:
        return {"status": "error", "verified": False, "error": "Provide either `c_code` or `x86_asm`."}
    try:
        _check_mcp_source_size(c_code, "c_code")
        _check_mcp_source_size(x86_asm, "x86_asm")
        _check_mcp_source_size(tests_json, "tests_json")
    except ValueError as exc:
        return {"status": "error", "verified": False, "error": str(exc)}
    n = max(1, min(int(n_samples), MAX_SAFE_N))
    inputs = expected = baseline_arm64 = None
    pool = _get_verifier_pool()
    if c_code:
        x86_spaced, x86_dis, baseline_arm64 = compile_c_to_both_arches(c_code)
        inputs = default_test_vectors()
        ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
        expected = [int(x) for x in (ro.outputs or [])]
    else:
        x86_spaced, x86_dis = assemble_x86_snippet(x86_asm or "")
        if tests_json:
            inputs, expected = parse_tests_json(tests_json)

    msgs = format_prompt({"x86_64_spaced": x86_spaced, "x86_64_asm": x86_dis}, task="x86_to_arm64", target_format="u32_words")
    model, tok = _get_warm_model("x86_to_arm64")
    cands, gen_ms = generate_candidates(model, tok, msgs, n_samples=n, temperature=float(temperature))
    res = select_best_verified(
        cands,
        inputs=inputs,
        expected=expected,
        baseline_arm64=baseline_arm64,
        require_constant_time=bool(require_constant_time),
        pool=pool,
    )
    return _format_result(res, "x86_to_arm64", "x86_to_arm64", n, gen_ms, baseline_arm64, emit_obj, symbol)


@mcp.tool()
def anc_compile_with_repair(
    spec: str | None = None,
    c_code: str | None = None,
    tests_json: str | None = None,
    verify_c: str | None = None,
    max_rounds: int = 2,
    n_per_round: int = 6,
    emit_obj: str | None = None,
    symbol: str = "_anc_fn",
) -> dict[str, Any]:
    """Multi-pass agentic compilation loop with Round 8 surgical `PATCH` repair + diversity escalation."""
    from mlx_compiler.surgical_patch import (
        SYSTEM_MSG_SURGICAL_PATCH,
        apply_surgical_patch,
        format_surgical_patch_prompt,
        normalize_u32_words,
        parse_surgical_patch,
    )

    n = max(1, min(int(n_per_round), MAX_SAFE_N))
    attempts: list[dict[str, Any]] = []
    if c_code:
        # Pass 1: Direct x86 -> ARM64 compilation
        out = anc_compile_x86(c_code=c_code, n_samples=n, temperature=0.80, emit_obj=emit_obj, symbol=symbol)
        attempts.append({"round": 1, "adapter": "x86_to_arm64", "temperature": 0.80, "verified": out["verified"]})
        if out["verified"] or max_rounds <= 1:
            out["repair_trace"] = attempts
            return out

        # Pass 2: Surgical PATCH repair on the highest-scoring failed draft (if surgical_patch adapter is installed)
        top_cands = (out.get("diagnostics") or {}).get("top_candidates") or []
        if ADAPTERS.get("surgical_patch") and ADAPTERS["surgical_patch"].exists() and top_cands:
            top = top_cands[0]
            try:
                draft_words = normalize_u32_words(top.get("u32_words") or "")
            except ValueError:
                draft_words = []
            if draft_words:
                _x86_spaced, x86_dis, baseline_arm64 = compile_c_to_both_arches(c_code)
                pool = _get_verifier_pool()
                inputs = default_test_vectors()
                ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
                expected = [int(x) for x in (ro.outputs or [])]
                dis_lines = [ln.strip() for ln in str(top.get("disassembly") or "").splitlines() if ln.strip()] or None
                ff = top.get("first_failure")
                obs = (
                    f"Verifier result: draft passed {top.get('passed', 0)}/{top.get('total', len(inputs))}; "
                    f"first failure: {json.dumps(ff) if ff else 'mismatch'}."
                )
                user_prompt = format_surgical_patch_prompt(
                    abi="arm64-u64-reg (x0..x5 -> x0)",
                    reference_spec=f"x86_64 assembly:\n{x86_dis}",
                    draft_words=draft_words,
                    draft_disasm=dis_lines,
                    observation=obs,
                )
                msgs = [
                    {"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH},
                    {"role": "user", "content": user_prompt},
                ]
                model, tok = _get_warm_model("surgical_patch")
                raw_patches, gen_ms = generate_candidates(model, tok, msgs, n_samples=n, max_tokens=192, temperature=0.80)
                patched_cands: list[str] = []
                for txt in raw_patches:
                    p = parse_surgical_patch(txt)
                    if p is None:
                        continue
                    try:
                        pw = apply_surgical_patch(draft_words, p)
                    except ValueError:
                        continue
                    if pw and pw != draft_words:
                        patched_cands.append(" ".join(pw))
                if patched_cands:
                    res = select_best_verified(
                        patched_cands,
                        inputs=inputs,
                        expected=expected,
                        baseline_arm64=baseline_arm64,
                        require_constant_time=False,
                        pool=pool,
                    )
                    patch_out = _format_result(res, "surgical_patch", "surgical_patch", len(patched_cands), gen_ms, baseline_arm64, emit_obj, symbol)
                    attempts.append({"round": 2, "adapter": "surgical_patch", "temperature": 0.80, "verified": patch_out["verified"]})
                    if patch_out["verified"]:
                        patch_out["repair_trace"] = attempts
                        return patch_out

        # Fallback Pass (if max_rounds >= 3 or surgical_patch did not verify): high-temp diversity retry
        if len(attempts) < max(1, min(max_rounds, 3)):
            out = anc_compile_x86(c_code=c_code, n_samples=n, temperature=1.00, emit_obj=emit_obj, symbol=symbol)
            attempts.append({"round": len(attempts) + 1, "adapter": "x86_to_arm64", "temperature": 1.00, "verified": out["verified"]})
        out["repair_trace"] = attempts
        return out

    if not spec:
        return {"status": "error", "verified": False, "error": "Provide either `spec` or `c_code`."}

    plan = [
        ("spec_to_arm64", 0.80),
        ("spec_para_to_arm64", 0.95),
        ("spec_to_arm64", 1.05),
    ][: max(1, min(max_rounds, 3))]
    last_out: dict[str, Any] = {}
    for r_idx, (adp, temp) in enumerate(plan, start=1):
        out = anc_compile_spec(
            spec=spec,
            tests_json=tests_json,
            verify_c=verify_c,
            n_samples=n,
            temperature=temp,
            adapter=adp,
            emit_obj=emit_obj,
            symbol=symbol,
        )
        attempts.append({"round": r_idx, "adapter": adp, "temperature": temp, "verified": out["verified"]})
        last_out = out
        if out["verified"]:
            out["repair_trace"] = attempts
            return out
    last_out["repair_trace"] = attempts
    return last_out


def _resolve_allowed_emit_path(out_path: str) -> Path:
    """Restrict `anc_run` object emission to allowlisted output directories."""
    allowed_roots = [
        (Path(tempfile.gettempdir()) / "anc_objs").resolve(),
        (ROOT / "out").resolve(),
    ]
    env_dir = os.environ.get("ANC_EMIT_DIR")
    if env_dir:
        allowed_roots.append(Path(env_dir).expanduser().resolve())

    raw_p = Path(out_path).expanduser()
    target = (allowed_roots[0] / raw_p).resolve() if not raw_p.is_absolute() else raw_p.resolve()
    for base in allowed_roots:
        try:
            target.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            return target
        except ValueError:
            continue
    raise PermissionError(
        f"emit_obj path `{out_path}` is outside allowlisted directories: {[str(r) for r in allowed_roots]}"
    )


def _rpc_disassemble(u32_words: str) -> dict[str, Any]:
    raw = decode_candidate_bytes(u32_words, "u32_words")
    if not raw:
        return {"ok": False, "error": "malformed_u32_words"}
    ok_leaf, leaf_reason = is_pure_register_leaf_arm64(raw)
    ct_ok, ct_reason = is_constant_time_arm64(raw)
    return {
        "ok": True,
        "u32_words": u32_words,
        "hex": raw.hex(),
        "bytes": len(raw),
        "valid_leaf": ok_leaf,
        "leaf_reason": leaf_reason,
        "ct_static": ct_ok,
        "ct_static_reason": ct_reason,
        "disassembly": disassemble_arm64(raw),
    }


def _rpc_emit_obj(u32_words: str, out_path: str, symbol: str = "_anc_fn") -> dict[str, Any]:
    raw = decode_candidate_bytes(u32_words, "u32_words")
    if not raw:
        raise ValueError("malformed_u32_words")
    ok_leaf, leaf_reason = is_pure_register_leaf_arm64(raw)
    if not ok_leaf:
        raise ValueError(f"Rejected non-leaf candidate: {leaf_reason}")
    target = _resolve_allowed_emit_path(out_path)
    emit_macho_object(raw, target, symbol=symbol)
    return {"ok": True, "emitted_obj": str(target), "symbol": symbol, "bytes": len(raw)}


def _rpc_verify_batch(
    candidates: list[str],
    tests_json: str | None = None,
    verify_c: str | None = None,
    require_constant_time: bool = False,
    bench_iters: int = 64,
) -> dict[str, Any]:
    """Batch-verify up to 256 raw ARM64 `u32_words` candidates on native M1 using the persistent pool."""
    if not isinstance(candidates, list) or not candidates:
        return {"ok": False, "error": "candidates must be a non-empty list of u32_words strings"}
    if len(candidates) > 256:
        return {"ok": False, "error": f"Too many candidates ({len(candidates)} > 256 limit)"}
    inputs, expected, baseline_arm64 = _build_oracle(tests_json, verify_c)
    if inputs is None or expected is None:
        return {"ok": False, "error": "Provide either `tests_json` or `verify_c` for verify_batch"}

    pool = _get_verifier_pool()
    iters = max(0, min(int(bench_iters), 512))
    rows: list[dict[str, Any]] = []
    passing_count = 0
    for idx, text in enumerate(candidates):
        raw = decode_candidate_bytes(str(text), "u32_words")
        if not raw:
            rows.append({"idx": idx, "u32_words": str(text), "verified": False, "reason": "malformed_hex"})
            continue
        ok_leaf, reason = is_constant_time_arm64(raw) if require_constant_time else is_pure_register_leaf_arm64(raw)
        if not ok_leaf:
            rows.append({"idx": idx, "u32_words": str(text), "bytes": len(raw), "verified": False, "reason": reason})
            continue
        vr = pool.verify_one(raw.hex(), inputs, expected, bench_iters=iters, return_outputs=True)
        ct_ok, _ = is_constant_time_arm64(raw)
        ok_all = (not vr.crashed) and (vr.passed == vr.total) and (vr.total == len(inputs))
        if ok_all:
            passing_count += 1
        row: dict[str, Any] = {
            "idx": idx,
            "u32_words": str(text),
            "bytes": len(raw),
            "verified": ok_all,
            "passed": vr.passed,
            "total": vr.total,
            "ns_per_call": round(vr.ns_per_call, 3) if ok_all else None,
            "ct_static": ct_ok,
            "reason": "ok" if ok_all else ("crash" if vr.crashed else "wrong_output"),
        }
        if not ok_all and vr.outputs:
            for fi, (got, exp) in enumerate(zip(vr.outputs, expected)):
                if int(got) != int(exp):
                    row["first_failure"] = {
                        "inputs": inputs[fi],
                        "expected": int(exp),
                        "actual": int(got),
                    }
                    break
        rows.append(row)

    rows.sort(
        key=lambda r: (
            0 if r.get("verified") else 1,
            -(r.get("passed") or 0),
            r.get("bytes") or 9999,
            r.get("ns_per_call") if r.get("ns_per_call") is not None else 1e9,
        )
    )
    from verifier.client import bytes_hex_to_u32_words
    return {
        "ok": True,
        "total": len(candidates),
        "passing": passing_count,
        "baseline_bytes": len(baseline_arm64) if baseline_arm64 else None,
        "baseline_u32_words": bytes_hex_to_u32_words(baseline_arm64.hex()) if baseline_arm64 else None,
        "results": rows,
    }


def _rpc_prove_equiv(
    candidate_u32_words: str | None = None,
    baseline_u32_words: str | None = None,
    ref_c: str | None = None,
    timeout_ms: int = 1500,
) -> dict[str, Any]:
    if baseline_u32_words is None and ref_c:
        from verifier.client import bytes_hex_to_u32_words
        _, _, base_raw = compile_c_to_both_arches(ref_c)
        baseline_u32_words = bytes_hex_to_u32_words(base_raw.hex())
    if not baseline_u32_words or not candidate_u32_words:
        return {"available": False, "proved_equiv": False, "error": "Provide baseline_u32_words (or ref_c) and candidate_u32_words."}
    return anc_prove_equiv(baseline_u32_words, candidate_u32_words, timeout_ms=timeout_ms)


_NEON_POOL_STATE: dict[str, Any] = {"pool": None}


def _get_neon_verifier_pool() -> Any:
    if _NEON_POOL_STATE["pool"] is None:
        from verifier.neon_client import NeonVerifierPool
        _NEON_POOL_STATE["pool"] = NeonVerifierPool(num_workers=1)
        atexit.register(lambda: _NEON_POOL_STATE["pool"].close() if _NEON_POOL_STATE["pool"] else None)
    return _NEON_POOL_STATE["pool"]


def _rpc_verify_neon(
    u32_words: str,
    baseline_u32_words: str | None = None,
    bench_iters: int = 64,
    audit_ct: bool = False,
) -> dict[str, Any]:
    """Verify a pure-register 128-bit NEON leaf (`v0..v3 -> v0`) natively on Apple Silicon M1."""
    from verifier.neon_client import default_neon_test_vectors, is_pure_neon_leaf_arm64

    raw = decode_candidate_bytes(u32_words, "u32_words")
    if not raw:
        return {"ok": False, "error": "malformed_u32_words"}
    ok_leaf, why = is_pure_neon_leaf_arm64(raw)
    if not ok_leaf:
        return {"ok": False, "verified": False, "reason": why, "bytes": len(raw)}
    vecs = default_neon_test_vectors(32)
    pool = _get_neon_verifier_pool()
    expected = None
    if baseline_u32_words:
        braw = decode_candidate_bytes(baseline_u32_words, "u32_words")
        if not braw:
            return {"ok": False, "error": "malformed_baseline_u32_words"}
        br = pool.verify_one(braw.hex(), vecs, expected=None, bench_iters=0, return_outputs=True)
        if br.crashed or not br.outputs:
            return {"ok": False, "error": "baseline_neon_crashed"}
        expected = br.outputs
    vr = pool.verify_one(raw.hex(), vecs, expected=expected, bench_iters=max(0, min(int(bench_iters), 512)), return_outputs=False)
    verified = vr.ok and (not vr.crashed) and (vr.passed == vr.total)
    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "bytes": len(raw),
        "passed": vr.passed,
        "total": vr.total,
        "ns_per_call": round(vr.ns_per_call, 3) if verified else None,
        "disassembly": disassemble_arm64(raw),
    }
    if audit_ct and verified:
        out["dudect"] = pool.dudect_audit(raw.hex(), rounds=250, batch_iters=128)
    return out


def _rpc_prove_neon_equiv(
    baseline_u32_words: str,
    candidate_u32_words: str,
    timeout_ms: int = 2500,
) -> dict[str, Any]:
    """Formally prove bit-exact 128-bit NEON equivalence across ALL 2^512 (v0..v3) inputs via Z3."""
    from verifier.neon_lifter import prove_neon_equiv_z3

    braw = decode_candidate_bytes(baseline_u32_words, "u32_words")
    craw = decode_candidate_bytes(candidate_u32_words, "u32_words")
    if not braw or not craw:
        return {"available": False, "proved_equiv": False, "error": "malformed_u32_words"}
    out = prove_neon_equiv_z3(braw, craw, timeout_ms=max(100, min(int(timeout_ms), 10000)))
    out["baseline_bytes"] = len(braw)
    out["candidate_bytes"] = len(craw)
    out["baseline_disassembly"] = disassemble_arm64(braw)
    out["candidate_disassembly"] = disassemble_arm64(craw)
    return out


def _rpc_cegis_rescue(
    drafts: list[str],
    tests_json: str | None = None,
    verify_c: str | None = None,
    baseline_u32_words: str | None = None,
    max_drafts: int = 4,
) -> dict[str, Any]:
    """Run zero-GPU Z3-gated Stage-1 CEGIS micro-repair over near-miss ARM64 drafts."""
    from mlx_compiler.cegis import cegis_deterministic_rescue

    inputs, expected, base_from_c = _build_oracle(tests_json, verify_c)
    if inputs is None or expected is None:
        return {"rescued": False, "error": "Provide tests_json or verify_c"}
    base_raw = decode_candidate_bytes(baseline_u32_words, "u32_words") if baseline_u32_words else base_from_c
    draft_raws = [b for b in (decode_candidate_bytes(str(d), "u32_words") for d in drafts[:16]) if b]
    return cegis_deterministic_rescue(
        draft_raws,
        inputs=inputs,
        expected=expected,
        pool=_get_verifier_pool(),
        baseline_raw=base_raw,
        max_drafts=max(1, min(int(max_drafts), 6)),
    )


def _script_mlx_cost(method: str, kwargs: dict[str, Any]) -> int:
    if method in ("compile_spec", "compile_x86"):
        return max(1, min(int(kwargs.get("n_samples", 8)), MAX_SAFE_N))
    if method == "opt_obj" and kwargs.get("neural"):
        return max(1, min(int(kwargs.get("neural_n", 4)), 8))
    return 0


@mcp.tool()
def anc_run(code: str, timeout_s: int = 30) -> dict[str, Any]:
    """Execute a sandboxed Python Code Mode script against the warm ANC server in ONE turn.

    Runs `code` as the body of `def __anc_main__(anc): ...` inside an isolated `python3 -I`
    child wrapped in macOS Seatbelt (`(deny network*)`, `(deny file-write*)`, `(deny process-fork)`),
    communicating over an inherited Unix socketpair RPC with the warm parent server (single-slot
    8-bit MLX adapter + persistent `ARM64VerifierPool`).

    Available `anc.*` proxy methods inside `code`:
      - `anc.capabilities()`
      - `anc.verify(u32_words, tests_json=..., verify_c=..., require_constant_time=False, prove_equiv=False, emit_obj=None, symbol="_anc_fn")`
      - `anc.verify_mem(u32_words, ref_c=None, ref_u32_words=None, prove_equiv=True, timeout_ms=4000)` (`arm64-mem64-leaf` guard-page JIT + Z3 `2^512`)
      - `anc.verify_batch(candidates, tests_json=..., verify_c=..., require_constant_time=False, bench_iters=64)`
      - `anc.prove_equiv(candidate_u32_words=..., baseline_u32_words=None, ref_c=None, timeout_ms=1500)`
      - `anc.lift_c(u32_words)`
      - `anc.audit_ct(u32_words, rounds=400, batch_iters=128)`
      - `anc.cryptogate_audit(c_code=None, obj_path=None, u32_words=None, abi="mem64", opt="-O2", run_dudect=False)`
      - `anc.cryptogate_repair(c_code=None, u32_words=None, abi="mem64", opt="-O2", run_dudect=False, emit_obj=None)` (allowlisted emit_obj)
      - `anc.ct_diff_binary(old_path, new_path, assume_crypto=False, run_z3_top_k=10, zword_top_k=0)` (build-to-build CT regression diff)
      - `anc.opt_obj(input_obj, output_obj=None, repair_ct=True, run_dudect=False, neural=False, manifest_out=None)` (allowlisted write paths)
      - `anc.disassemble(u32_words)`
      - `anc.emit_obj(u32_words, out_path, symbol="_anc_fn")` (allowlisted dirs only)
      - `anc.verify_neon(u32_words, baseline_u32_words=None, bench_iters=64, audit_ct=False)` (128-bit NEON M1 JIT)
      - `anc.prove_neon_equiv(baseline_u32_words, candidate_u32_words, timeout_ms=2500)` (Z3 `2^512` NEON proof)
      - `anc.cegis_rescue(drafts, tests_json=..., verify_c=..., baseline_u32_words=None)` (Z3-gated CEGIS micro-repair)
      - `anc.compile_spec(...)`, `anc.compile_x86(...)` (script-wide cap: <= 24 total MLX samples)

    Use `return <json-serializable value>` to return structured results (stdout & return capped at 16 KB).
    """
    if len(str(code).encode("utf-8")) > MAX_MCP_SOURCE_BYTES:
        return {
            "ok": False,
            "error": f"anc_run code exceeds {MAX_MCP_SOURCE_BYTES}-byte limit",
        }

    def _safe_verify(**kw: Any) -> dict[str, Any]:
        if kw.get("emit_obj"):
            kw["emit_obj"] = str(_resolve_allowed_emit_path(str(kw["emit_obj"])))
        return anc_verify(**kw)

    def _safe_compile_spec(**kw: Any) -> dict[str, Any]:
        if kw.get("emit_obj"):
            kw["emit_obj"] = str(_resolve_allowed_emit_path(str(kw["emit_obj"])))
        return anc_compile_spec(**kw)

    def _safe_compile_x86(**kw: Any) -> dict[str, Any]:
        if kw.get("emit_obj"):
            kw["emit_obj"] = str(_resolve_allowed_emit_path(str(kw["emit_obj"])))
        return anc_compile_x86(**kw)

    def _safe_cryptogate_repair(*args: Any, **kw: Any) -> dict[str, Any]:
        if kw.get("emit_obj"):
            kw["emit_obj"] = str(_resolve_allowed_emit_path(str(kw["emit_obj"])))
        return anc_cryptogate_repair(*args, **kw)

    def _safe_opt_obj(input_obj: str, output_obj: str | None = None, **kw: Any) -> dict[str, Any]:
        target_out = output_obj or input_obj
        safe_out = str(_resolve_allowed_emit_path(str(target_out)))
        if kw.get("manifest_out"):
            kw["manifest_out"] = str(_resolve_allowed_emit_path(str(kw["manifest_out"])))
        return anc_opt_obj(input_obj, output_obj=safe_out, **kw)

    handlers: dict[str, Any] = {
        "capabilities": anc_capabilities,
        "verify": _safe_verify,
        "verify_mem": anc_verify_mem,
        "verify_batch": _rpc_verify_batch,
        "prove_equiv": _rpc_prove_equiv,
        "lift_c": anc_lift_c,
        "audit_ct": anc_audit_ct,
        "cryptogate_audit": anc_cryptogate_audit,
        "cryptogate_repair": _safe_cryptogate_repair,
        "ct_diff_binary": anc_ct_diff_binary,
        "opt_obj": _safe_opt_obj,
        "disassemble": _rpc_disassemble,
        "emit_obj": _rpc_emit_obj,
        "verify_neon": _rpc_verify_neon,
        "prove_neon_equiv": _rpc_prove_neon_equiv,
        "sci_audit": anc_sci_audit,
        "cegis_rescue": _rpc_cegis_rescue,
        "compile_spec": _safe_compile_spec,
        "compile_x86": _safe_compile_x86,
    }
    return run_anc_code(
        code,
        handlers,
        timeout_s=timeout_s,
        max_rpc_calls=256,
        max_mlx_samples=MAX_SCRIPT_MLX_SAMPLES,
        mlx_sample_counter=_script_mlx_cost,
        max_output_chars=16000,
    )


@mcp.tool()
def anc_sci_audit(
    mode: str = "check-spec",
    c_code: str | None = None,
    ref_c: str | None = None,
    tgt_c: str | None = None,
    ref_obj: str | None = None,
    tgt_obj: str | None = None,
    symbol: str | None = None,
    spec: str | None = None,
    ref_flags: str = "-O1 -fno-fast-math -ffp-contract=off",
    tgt_flags: str = "-O3 -ffast-math",
    flags: str = "-O2",
    cmp_mode: str = "ieee_strict",
    n_fp_args: int = 2,
    fp_width: int = 64,
    n_gpr_args: int = 0,
    ret_type: str = "f64",
    bound: float = 1e150,
    finite_only: bool = False,
    solver: str = "auto",
    timeout_ms: int = 10000,
    replay_bitwuzla: bool = False,
    strict_cert: bool = False,
) -> dict[str, Any]:
    """Run TCB-isolated ARM64 scalar/vector IEEE-754 scientific correctness auditing (`diff-c`, `diff-obj`, or `check-spec`)."""
    import subprocess as _sp

    if mode not in ("diff-c", "diff-obj", "check-spec"):
        return {"ok": False, "error": f"Invalid mode `{mode}` (expected diff-c, diff-obj, or check-spec)"}
    for label, txt in (("c_code", c_code), ("ref_c", ref_c), ("tgt_c", tgt_c)):
        if txt is not None and len(txt.encode("utf-8")) > MAX_MCP_SOURCE_BYTES:
            return {"ok": False, "error": f"{label} exceeds {MAX_MCP_SOURCE_BYTES}-byte limit"}

    cmd = [
        sys.executable,
        str(ROOT / "verifier" / "sci_fp_z3.py"),
        mode,
        "--n-fp-args", str(int(n_fp_args)),
        "--fp-width", str(int(fp_width)),
        "--n-gpr-args", str(int(n_gpr_args)),
        "--ret-type", str(ret_type),
        "--solver", str(solver),
        "--timeout-ms", str(max(200, min(int(timeout_ms), 30000))),
        "--json",
    ]
    if symbol:
        cmd.extend(["--symbol", symbol])
    if replay_bitwuzla:
        cmd.append("--replay-bitwuzla")
    if strict_cert:
        cmd.append("--strict-cert")

    if mode == "diff-c":
        if c_code:
            cmd.extend(["--c-code", c_code])
        if ref_c:
            cmd.extend(["--ref-c", ref_c])
        if tgt_c:
            cmd.extend(["--tgt-c", tgt_c])
        cmd.extend([f"--ref-flags={ref_flags}", f"--tgt-flags={tgt_flags}", "--cmp-mode", cmp_mode])
        if finite_only:
            cmd.append("--finite-only")
    elif mode == "diff-obj":
        if not ref_obj or not tgt_obj:
            return {"ok": False, "error": "diff-obj requires ref_obj and tgt_obj"}
        cmd.extend([str(ref_obj), str(tgt_obj), "--cmp-mode", cmp_mode])
        if finite_only:
            cmd.append("--finite-only")
    else:
        if not spec:
            return {"ok": False, "error": "check-spec requires spec"}
        if c_code:
            cmd.extend(["--c-code", c_code, f"--flags={flags}"])
        elif ref_obj:
            cmd.extend(["--obj", str(ref_obj)])
        else:
            return {"ok": False, "error": "check-spec requires c_code or ref_obj"}
        cmd.extend(["--spec", spec, "--bound", str(float(bound))])

    p = _sp.run(cmd, capture_output=True, text=True, timeout=max(5.0, min(timeout_ms / 1000.0, 30.0) + 10.0))
    if p.stdout.strip():
        try:
            return json.loads(p.stdout)
        except json.JSONDecodeError:
            pass
    return {"ok": False, "returncode": p.returncode, "stderr": p.stderr.strip()[:400], "stdout": p.stdout.strip()[:400]}


@mcp.tool()
def anc_ct_diff_binary(
    old_path: str,
    new_path: str,
    symbol_filter: str | None = None,
    assume_crypto: bool = False,
    include_added: bool = True,
    no_names: bool = False,
    max_pairs: int = 128,
    run_z3_top_k: int = 10,
    z3_timeout_ms: int = 3500,
    zword_top_k: int = 0,
    zword_max_lines: int = 60,
    max_findings: int = 32,
) -> dict[str, Any]:
    """Compare two ARM64 builds of your software and flag newly introduced constant-time regressions.

    Uses optional `zword diff` outside the TCB (`tcb: false`) to match changed/added functions and
    optionally attach decompiled C / pair-diff context; all CT regression detection and formal
    2-safety proofs run independently inside FiniteLoop's Capstone + Z3 pipeline.
    """
    old_p = Path(old_path)
    new_p = Path(new_path)
    if not old_p.is_file():
        return {"ok": False, "status": "invalid_input", "error": f"old_path does not exist: {old_p}"}
    if not new_p.is_file():
        return {"ok": False, "status": "invalid_input", "error": f"new_path does not exist: {new_p}"}

    from ct_hunter.scanner import diff_binaries

    report = diff_binaries(
        old_p,
        new_p,
        symbol_filter=symbol_filter or None,
        assume_crypto=bool(assume_crypto),
        include_added=bool(include_added),
        no_names=bool(no_names),
        max_pairs=max(1, min(int(max_pairs), 256)),
        run_z3_top_k=max(0, min(int(run_z3_top_k), 32)),
        z3_timeout_ms=max(200, min(int(z3_timeout_ms), 15000)),
        zword_top_k=max(0, min(int(zword_top_k), 24)),
        zword_max_lines=max(10, min(int(zword_max_lines), 200)),
    )
    cap = max(1, min(int(max_findings), 128))
    findings = report.get("findings", [])[:cap]
    ok = report.get("status") == "ok" and int(report.get("regressions_found", 0)) == 0
    return {
        "ok": ok,
        "status": report.get("status", "ok"),
        "old_path": report.get("old_path"),
        "new_path": report.get("new_path"),
        "diff_counts": report.get("diff_counts", {}),
        "changed_inspected": report.get("changed_inspected", 0),
        "regressions_found": report.get("regressions_found", 0),
        "added_ct_found": report.get("added_ct_found", 0),
        "total_flagged": report.get("total_flagged", 0),
        "z3_verified_count": report.get("z3_verified_count", 0),
        "findings": findings,
        "zword": report.get("zword"),
        "message": report.get("message"),
        "tcb_note": "Zword matching/decompilation is non-TCB (tcb=false); Z3 2-safety proofs run independently on raw ARM64 bytes.",
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
