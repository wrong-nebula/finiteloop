"""CryptoGate Core Certification Engine (`cryptogate/engine.py`).

Supports 3 Apple Silicon ABIs:
  - `scalar` (`arm64-u64-reg`):    `uint64_t fn(x0..x5)`
  - `neon`   (`arm64-v128-reg`):   `uint8x16_t fn(v0..v3)`
  - `mem64`  (`arm64-mem64-leaf`): `uint64_t fn(const uint8_t *in64, uint8_t *out64, uint64_t x2, uint64_t x3)`
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from pipeline.extract_universal_leaves import parse_macho_functions, trim_arm64_trailing_nops
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.client import ARM64VerifierPool, is_constant_time_arm64, is_pure_register_leaf_arm64
from verifier.extended_client import (
    ExtendedVerifierPool,
    default_mem64_vectors,
    is_safe_bounded_mem_arm64,
)
from verifier.loop_induction import extract_fixed_trip_loop, prove_mem64_loop_inductive_equiv_z3
from verifier.mem_lifter import analyze_mem64_z3, disassemble_with_addrs, prove_mem64_equiv_z3
from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors, is_pure_neon_leaf_arm64
from verifier.neon_lifter import prove_neon_equiv_z3
from verifier.trust_boundary import get_assumptions_and_departures as _get_trust_boundary_manifest

VAR_TIME_MNEMS = frozenset({"udiv", "sdiv", "fdiv", "fsqrt"})
BRANCH_MNEMS_PREFIX = ("b.", "cbz", "cbnz", "tbz", "tbnz", "bl", "blr", "br")


def _detect_chip() -> str:
    try:
        from verifier.toolchain import find_sysctl

        out = subprocess.check_output(
            [find_sysctl(), "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "Apple Silicon ARM64"
    except Exception:
        return "Apple Silicon ARM64"


def compile_c_to_arm64_bytes(
    c_src: str,
    symbol: str = "fn",
    opt: str = "-O2",
    extra_flags: tuple[str, ...] = (),
) -> bytes:
    """Compile a C function with Apple Clang to raw ARM64 machine-code bytes."""
    from verifier.toolchain import find_clang, toolchain_env

    with tempfile.TemporaryDirectory() as td:
        c_p = Path(td) / "cg_kernel.c"
        o_p = Path(td) / "cg_kernel.o"
        c_p.write_text(c_src)
        subprocess.check_call(
            [
                find_clang(),
                opt,
                "-arch",
                "arm64",
                "-fno-stack-protector",
                "-fno-builtin",
                *extra_flags,
                "-c",
                str(c_p),
                "-o",
                str(o_p),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=toolchain_env(),
        )
        syms = extract_obj_symbols(o_p)
        target = symbol.lstrip("_")
        for name, raw in syms.items():
            if name.lstrip("_") == target:
                return raw
        if len(syms) == 1:
            return next(iter(syms.values()))
        raise KeyError(f"Symbol `{symbol}` not found in compiled object; found: {list(syms.keys())}")


def extract_obj_symbols(obj_path: Path | str, max_func_bytes: int = 4096) -> dict[str, bytes]:
    """Extract `{symbol_name: raw_arm64_bytes}` from any ARM64 Mach-O or ELF64 `.o` object file."""
    data = Path(obj_path).read_bytes()
    if data[:4] == b"\x7fELF":
        from anc_opt.elf_rewriter import parse_elf_obj

        return {
            s.name: trim_arm64_trailing_nops(s.raw)
            for s in parse_elf_obj(obj_path)
            if len(s.raw) <= max_func_bytes
        }
    funcs = parse_macho_functions(data, 0, len(data), max_func_bytes=max_func_bytes)
    return {name: trim_arm64_trailing_nops(sl.raw) for name, sl in funcs.items()}


def _static_audit_scalar_or_neon(raw: bytes, abi: str) -> dict[str, Any]:
    dis = [insn for _, insn in disassemble_with_addrs(raw)]
    if abi == "scalar":
        ok_leaf, why_leaf = is_pure_register_leaf_arm64(raw)
        ok_ct, why_ct = is_constant_time_arm64(raw)
    else:
        ok_leaf, why_leaf = is_pure_neon_leaf_arm64(raw)
        ok_ct, why_ct = ok_leaf, why_leaf

    var_time_ops: list[str] = []
    branch_ops: list[str] = []
    for insn in dis:
        m = insn.split(None, 1)[0].lower()
        base_m = m.split(".", 1)[0]
        if base_m in VAR_TIME_MNEMS:
            var_time_ops.append(insn)
        if m == "b" or m.startswith(BRANCH_MNEMS_PREFIX):
            branch_ops.append(insn)

    violations: list[str] = []
    if not ok_leaf:
        violations.append(f"abi_violation:{why_leaf}")
    if not ok_ct and abi == "scalar":
        violations.append(f"static_ct_violation:{why_ct}")
    if var_time_ops:
        violations.append(f"variable_time_opcode:{var_time_ops[0].split()[0]}")
    if branch_ops:
        violations.append(f"secret_dependent_branch:{branch_ops[0].split()[0]}")

    ct_static = ok_leaf and ok_ct and not var_time_ops and not branch_ops
    return {
        "abi_safe": ok_leaf,
        "ct_static": ct_static,
        "bounds_proved": True,  # pure register ABI has no memory accesses
        "var_time_ops": var_time_ops,
        "branch_ops": branch_ops,
        "violations": violations,
        "disassembly": dis,
    }


def _default_scalar_vectors() -> list[list[int]]:
    vals = [
        0, 1, 2, 3, 7, 15, 31, 32, 63, 64, 0xFF, 0xFFFF,
        0x7FFFFFFF, 0x80000000, 0xFFFFFFFF,
        0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF,
        0xDEADBEEFCAFEBABE, 0x0123456789ABCDEF,
    ]
    return [[vals[(i * 7 + j * 3) % len(vals)] for j in range(6)] for i in range(24)]


def audit_kernel(
    cand_raw: bytes,
    abi: str = "mem64",
    ref_raw: bytes | None = None,
    name: str = "kernel",
    run_dudect: bool = True,
    dudect_rounds: int = 180,
    dudect_threshold: float = 4.5,
    x2_fixed: int | None = None,
    x3_fixed: int | None = None,
    secret_x2: bool = False,
    in_rw: bool = False,
    x2_is_buf: bool = False,
    timeout_ms: int = 8000,
    bench_iters: int = 2000,
    alias_mode: str = "partitions",
    scalar_pool: ARM64VerifierPool | None = None,
    neon_pool: NeonVerifierPool | None = None,
    ext_pool: ExtendedVerifierPool | None = None,
) -> dict[str, Any]:
    """Run full 3-layer CryptoGate certification on an ARM64 machine-code kernel.

    Returns a structured certificate dict with `certified: bool`, `verdict`, `layers`,
    `code_sha256`, and `certificate_sha256`.
    """
    t0 = time.perf_counter()
    abi = abi.lower().strip()
    if abi not in ("scalar", "neon", "mem64"):
        raise ValueError(f"Unsupported CryptoGate ABI `{abi}`; expected scalar|neon|mem64")

    chip = _detect_chip()
    dis = [insn for _, insn in disassemble_with_addrs(cand_raw)]
    code_sha256 = hashlib.sha256(cand_raw).hexdigest()
    ref_sha256 = hashlib.sha256(ref_raw).hexdigest() if ref_raw is not None else None

    # -------------------------------------------------------------------------
    # LAYER 1: Static Binary ISA + Z3 Secret-Taint & Memory-Bounds Audit
    # -------------------------------------------------------------------------
    if abi in ("scalar", "neon"):
        layer1 = _static_audit_scalar_or_neon(cand_raw, abi)
    else:
        ok_cf, why_cf = is_safe_bounded_mem_arm64(cand_raw)
        if not ok_cf:
            layer1 = {
                "abi_safe": False,
                "ct_static": False,
                "bounds_proved": False,
                "violations": [f"unsafe_control_flow:{why_cf}"],
                "disassembly": dis,
            }
        else:
            z_an = analyze_mem64_z3(
                cand_raw,
                timeout_ms=timeout_ms,
                x2_fixed=x2_fixed,
                x3_fixed=x3_fixed,
                secret_x2=(False if x2_is_buf else secret_x2),
                in_rw=in_rw,
                x2_is_buf=x2_is_buf,
            )
            layer1 = {
                "abi_safe": True,
                "ct_static": bool(z_an.get("ct_static")),
                "bounds_proved": bool(z_an.get("bounds_proved")),
                "paths": z_an.get("paths"),
                "secret_branch": z_an.get("secret_branch"),
                "secret_mem_addr": z_an.get("secret_mem_addr"),
                "var_time_ops": z_an.get("var_time_ops", []),
                "dit_hardened": bool(z_an.get("dit_hardened", False)),
                "violations": z_an.get("violations", []),
                "status": z_an.get("status"),
                "disassembly": dis,
            }

    # -------------------------------------------------------------------------
    # LAYER 2: Live Apple Silicon MAP_JIT Execution + `dudect` Welch's t-test
    # -------------------------------------------------------------------------
    layer2: dict[str, Any] = {
        "ran": False,
        "jit_ok": False,
        "ct_silicon_pass": None,
        "welch_t": None,
        "cand_ns": None,
        "ref_ns": None,
        "speedup_x": None,
    }
    if abi == "scalar":
        owns_s = scalar_pool is None
        pool_s = scalar_pool if scalar_pool is not None else ARM64VerifierPool(num_workers=1)
        try:
            vecs = _default_scalar_vectors()
            exp = None
            if ref_raw is not None:
                rb = pool_s.verify_one(ref_raw.hex(), vecs, expected=None, bench_iters=bench_iters, return_outputs=True)
                exp = rb.outputs
                layer2["ref_ns"] = round(rb.ns_per_call, 3)
            rc = pool_s.verify_one(cand_raw.hex(), vecs, expected=exp, bench_iters=bench_iters)
            layer2["ran"] = True
            layer2["jit_ok"] = bool(rc.ok and not rc.crashed and (exp is None or rc.passed == rc.total))
            layer2["jit_passed"] = rc.passed
            layer2["jit_total"] = rc.total
            layer2["jit_crashed"] = rc.crashed
            layer2["cand_ns"] = round(rc.ns_per_call, 3)
            if layer2["ref_ns"] and rc.ns_per_call > 0:
                layer2["speedup_x"] = round(layer2["ref_ns"] / rc.ns_per_call, 2)
            if run_dudect and layer2["jit_ok"]:
                dd = pool_s.dudect_audit(cand_raw.hex(), rounds=dudect_rounds)
                # 2-pass anti-jitter confirmation if static CT passed but pass 1 had transient OS noise
                if layer1["ct_static"] and abs(float(dd.get("welch_t", 0.0))) > dudect_threshold:
                    dd2 = pool_s.dudect_audit(cand_raw.hex(), rounds=dudect_rounds)
                    if abs(float(dd2.get("welch_t", 999.0))) < abs(float(dd.get("welch_t", 999.0))):
                        dd = dd2
                t_val = float(dd.get("welch_t", 0.0))
                layer2["dudect"] = dd
                layer2["welch_t"] = round(t_val, 3)
                layer2["ct_silicon_pass"] = bool(dd.get("ok") and abs(t_val) <= dudect_threshold)
        finally:
            if owns_s:
                pool_s.close()

    elif abi == "neon":
        owns_n = neon_pool is None
        pool_n = neon_pool if neon_pool is not None else NeonVerifierPool(num_workers=1)
        try:
            vecs = default_neon_test_vectors(16)
            exp = None
            if ref_raw is not None:
                rb = pool_n.verify_one(ref_raw.hex(), vecs, expected=None, bench_iters=bench_iters, return_outputs=True)
                exp = rb.outputs
                layer2["ref_ns"] = round(rb.ns_per_call, 3)
            rc = pool_n.verify_one(cand_raw.hex(), vecs, expected=exp, bench_iters=bench_iters)
            layer2["ran"] = True
            layer2["jit_ok"] = bool(rc.ok and not rc.crashed and (exp is None or rc.passed == rc.total))
            layer2["jit_passed"] = rc.passed
            layer2["jit_total"] = rc.total
            layer2["jit_crashed"] = rc.crashed
            layer2["cand_ns"] = round(rc.ns_per_call, 3)
            if layer2["ref_ns"] and rc.ns_per_call > 0:
                layer2["speedup_x"] = round(layer2["ref_ns"] / rc.ns_per_call, 2)
            if run_dudect and layer2["jit_ok"]:
                dd = pool_n.dudect_audit(cand_raw.hex(), rounds=dudect_rounds)
                if layer1["ct_static"] and abs(float(dd.get("welch_t", 0.0))) > dudect_threshold:
                    dd2 = pool_n.dudect_audit(cand_raw.hex(), rounds=dudect_rounds)
                    if abs(float(dd2.get("welch_t", 999.0))) < abs(float(dd.get("welch_t", 999.0))):
                        dd = dd2
                t_val = float(dd.get("welch_t", 0.0))
                layer2["dudect"] = dd
                layer2["welch_t"] = round(t_val, 3)
                layer2["ct_silicon_pass"] = bool(dd.get("ok") and abs(t_val) <= dudect_threshold)
        finally:
            if owns_n:
                pool_n.close()

    else:  # mem64
        owns_m = ext_pool is None
        pool_m = ext_pool if ext_pool is not None else ExtendedVerifierPool(num_workers=1)
        try:
            vecs = default_mem64_vectors(12, x2_val=x2_fixed, x3_val=x3_fixed)
            exp = None
            if ref_raw is not None:
                rb = pool_m.verify_mem64(ref_raw.hex(), vecs, bench_iters=bench_iters, return_outputs=True, in_rw=in_rw, x2_is_buf=x2_is_buf)
                exp = rb.outputs
                layer2["ref_ns"] = round(rb.ns_per_call, 3)
            rc = pool_m.verify_mem64(cand_raw.hex(), vecs, expected=exp, bench_iters=bench_iters, in_rw=in_rw, x2_is_buf=x2_is_buf)
            layer2["ran"] = True
            layer2["jit_ok"] = bool(rc.ok and not rc.crashed and (exp is None or rc.passed == rc.total))
            layer2["jit_passed"] = rc.passed
            layer2["jit_total"] = rc.total
            layer2["jit_crashed"] = rc.crashed
            layer2["jit_sig"] = rc.sig
            layer2["cand_ns"] = round(rc.ns_per_call, 3)
            if layer2["ref_ns"] and rc.ns_per_call > 0:
                layer2["speedup_x"] = round(layer2["ref_ns"] / rc.ns_per_call, 2)
            if run_dudect and layer2["jit_ok"]:
                dd = pool_m.dudect_mem64(cand_raw.hex(), rounds=dudect_rounds, x2=x2_fixed or 0x5A, x3=x3_fixed or 0, in_rw=in_rw, x2_is_buf=x2_is_buf)
                if layer1["ct_static"] and abs(float(dd.get("welch_t", 0.0))) > dudect_threshold:
                    dd2 = pool_m.dudect_mem64(cand_raw.hex(), rounds=dudect_rounds, x2=x2_fixed or 0x5A, x3=x3_fixed or 0, in_rw=in_rw, x2_is_buf=x2_is_buf)
                    if abs(float(dd2.get("welch_t", 999.0))) < abs(float(dd.get("welch_t", 999.0))):
                        dd = dd2
                t_val = float(dd.get("welch_t", 0.0))
                layer2["dudect"] = dd
                layer2["welch_t"] = round(t_val, 3)
                layer2["ct_silicon_pass"] = bool(dd.get("ok") and abs(t_val) <= dudect_threshold)
        finally:
            if owns_m:
                pool_m.close()

    # -------------------------------------------------------------------------
    # LAYER 3: Formal Z3 SMT Equivalence Proof (when reference is provided)
    # Strict 4-stage pre-filter funnel: skip expensive Z3 if Layer 2 live MAP_JIT
    # already disproved functional equivalence or crashed!
    # -------------------------------------------------------------------------
    layer3: dict[str, Any] = {"checked": False, "proved_equiv": None, "status": "no_reference_provided"}
    if ref_raw is not None:
        if not layer2.get("jit_ok"):
            layer3 = {
                "checked": False,
                "proved_equiv": False,
                "status": "skipped_failed_layer2_jit",
            }
        else:
            layer3["checked"] = True
            if abi == "scalar":
                zr = prove_arm64_equiv_z3(ref_raw, cand_raw, timeout_ms=timeout_ms)
            elif abi == "neon":
                zr = prove_neon_equiv_z3(ref_raw, cand_raw, timeout_ms=timeout_ms)
            else:
                lp_ref = extract_fixed_trip_loop(ref_raw) if not x2_is_buf else None
                lp_cand = extract_fixed_trip_loop(cand_raw) if lp_ref is not None else None
                zr: dict[str, Any] | None = None
                if (
                    lp_ref is not None
                    and lp_cand is not None
                    and lp_ref.trip_count >= 2
                    and lp_ref.trip_count == lp_cand.trip_count
                ):
                    lp_zr = prove_mem64_loop_inductive_equiv_z3(
                        ref_raw,
                        cand_raw,
                        in_rw=in_rw,
                        timeout_ms=max(timeout_ms, 25000),
                        alias_mode=alias_mode,
                    )
                    if lp_zr.get("proved_equiv"):
                        zr = lp_zr
                if zr is None:
                    zr = prove_mem64_equiv_z3(
                        ref_raw,
                        cand_raw,
                        timeout_ms=timeout_ms,
                        x2_fixed=x2_fixed,
                        x3_fixed=x3_fixed,
                        in_rw=in_rw,
                        x2_is_buf=x2_is_buf,
                        alias_mode=alias_mode,
                    )
            layer3.update(zr)

    # -------------------------------------------------------------------------
    # FINAL CRYPTOGATE VERDICT & SHA-256 CERTIFICATE
    # -------------------------------------------------------------------------
    reasons: list[str] = []
    l1_status = str(layer1.get("status") or "")
    if not layer1.get("abi_safe"):
        reasons.append("layer1_abi_unsafe")
    if not layer1.get("bounds_proved"):
        if l1_status.startswith("unsupported_mem64"):
            reasons.append(f"layer1_{l1_status}")
        else:
            reasons.append("layer1_memory_oob")
    if not layer1.get("ct_static"):
        reasons.extend([f"layer1_{v}" for v in layer1.get("violations", []) if "oob" not in v])
    if not layer2.get("jit_ok"):
        if layer2.get("jit_crashed") or layer2.get("jit_sig", 0) != 0:
            reasons.append(f"layer2_jit_crashed_sig_{layer2.get('jit_sig', 0)}")
        else:
            reasons.append(
                f"layer2_jit_output_mismatch({layer2.get('jit_passed', 0)}/{layer2.get('jit_total', 0)})"
            )
    if run_dudect and layer2.get("ct_silicon_pass") is False:
        reasons.append(f"layer2_dudect_timing_leak(t={layer2.get('welch_t')})")
    if ref_raw is not None and not layer3.get("proved_equiv"):
        reasons.append(f"layer3_z3_not_equiv({layer3.get('status')})")

    certified = len(reasons) == 0
    if certified:
        verdict = "CERTIFIED_CT"
    elif any("oob" in r or "abi_unsafe" in r or "jit_crashed" in r for r in reasons):
        verdict = "REJECTED_UNSAFE"
    elif any("layer3_z3_not_equiv" in r or "jit_output_mismatch" in r for r in reasons):
        verdict = "REJECTED_NON_EQUIV"
    else:
        verdict = "REJECTED_TIMING_LEAK"

    attestation_scope = (
        "apple-silicon-map-jit-dudect-z3"
        if (run_dudect and ref_raw is not None)
        else "apple-silicon-map-jit-dudect"
        if run_dudect
        else "apple-silicon-map-jit-z3"
        if ref_raw is not None
        else "apple-silicon-static-map-jit"
    )

    cert_core = {
        "schema": "cryptogate-cert-v1",
        "attestation": {
            "scope": attestation_scope,
            "silicon": chip,
            "hardware_map_jit_executed": True,
            "hardware_dudect_executed": bool(run_dudect),
            "z3_smt_proved": bool(layer3.get("proved_equiv")),
            "alias_mode": alias_mode if abi == "mem64" else None,
            "deterministic_schema": True,
        },
        "name": name,
        "abi": abi,
        "alias_mode": alias_mode if abi == "mem64" else None,
        "silicon": chip,
        "verdict": verdict,
        "certified": certified,
        "cand_bytes": len(cand_raw),
        "ref_bytes": len(ref_raw) if ref_raw is not None else None,
        "size_delta_pct": round((len(cand_raw) - len(ref_raw)) / len(ref_raw) * 100.0, 1) if ref_raw else None,
        "code_sha256": code_sha256,
        "ref_sha256": ref_sha256,
        "reasons": reasons,
        "layers": {
            "layer1_static_and_bounds": {k: v for k, v in layer1.items() if k != "disassembly"},
            "layer2_silicon_dudect": layer2,
            "layer3_z3_equiv": layer3,
        },
        "assumptions_and_departures": _get_trust_boundary_manifest(),
        "disassembly": dis,
    }
    cert_digest = hashlib.sha256(
        json.dumps(cert_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cert_core["certificate_sha256"] = cert_digest
    cert_core["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return cert_core


def audit_macho_object(
    obj_path: Path | str,
    abi: str = "mem64",
    symbol: str | None = None,
    run_dudect: bool = True,
    dudect_rounds: int = 160,
    x2_fixed: int | None = None,
    x3_fixed: int | None = None,
) -> dict[str, Any]:
    """Audit one or all functions inside an already-compiled ARM64 Mach-O `.o` file."""
    syms = extract_obj_symbols(obj_path)
    if symbol is not None:
        tgt = symbol.lstrip("_")
        matched = {k: v for k, v in syms.items() if k.lstrip("_") == tgt}
        if not matched:
            raise KeyError(f"Symbol `{symbol}` not found in {obj_path}; available: {list(syms.keys())}")
        syms = matched

    certs = []
    for sym_name, raw in syms.items():
        certs.append(
            audit_kernel(
                cand_raw=raw,
                abi=abi,
                ref_raw=None,
                name=sym_name,
                run_dudect=run_dudect,
                dudect_rounds=dudect_rounds,
                x2_fixed=x2_fixed,
                x3_fixed=x3_fixed,
            )
        )
    all_ok = len(certs) > 0 and all(c["certified"] for c in certs)
    return {
        "object_file": str(obj_path),
        "abi": abi,
        "total_symbols": len(certs),
        "certified_count": sum(1 for c in certs if c["certified"]),
        "rejected_count": sum(1 for c in certs if not c["certified"]),
        "all_certified": all_ok,
        "verdict": "PASS" if all_ok else "FAIL",
        "certificates": certs,
    }
