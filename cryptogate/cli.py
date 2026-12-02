#!/usr/bin/env python3
"""CryptoGate CLI (`./cryptogate` / `./anc cryptogate`).

Apple Silicon Constant-Time Cryptographic Certification & CI Gate.
Exit codes:
  0 = CERTIFIED_CT / PASS
  2 = REJECTED (timing leak, memory safety violation, or non-equivalence)
  1 = CLI/build error
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cryptogate.engine import audit_kernel, audit_macho_object, compile_c_to_arm64_bytes
from cryptogate.repair import repair_leaky_kernel


def _parse_hex_or_words(s: str) -> bytes:
    cleaned = s.strip()
    toks = cleaned.split()
    if len(toks) > 1 and all(len(t) == 8 for t in toks):
        return b"".join(int(t, 16).to_bytes(4, "little") for t in toks)
    return bytes.fromhex(cleaned.replace(" ", ""))


def _emit_macho_obj(raw: bytes, out_path: Path, symbol: str) -> None:
    from mlx_compiler.anc_cli import emit_macho_object

    emit_macho_object(raw, out_path, symbol=symbol)


def _print_cert_human(cert: dict[str, Any]) -> None:
    l1 = cert["layers"]["layer1_static_and_bounds"]
    l2 = cert["layers"]["layer2_silicon_dudect"]
    l3 = cert["layers"]["layer3_z3_equiv"]
    print(f"=== CRYPTOGATE CERTIFICATE: {cert['name']} ({cert['abi']}) ===")
    print(f"  Verdict    : {cert['verdict']} (certified={cert['certified']})")
    print(f"  Silicon    : {cert['silicon']} | size={cert['cand_bytes']}B | elapsed={cert['elapsed_ms']}ms")
    print(f"  Layer 1    : ct_static={l1.get('ct_static')} | bounds_proved={l1.get('bounds_proved')} | violations={l1.get('violations', [])}")
    print(f"  Layer 2    : jit_ok={l2.get('jit_ok')} | cand_ns={l2.get('cand_ns')} | speedup={l2.get('speedup_x')}x | dudect_t={l2.get('welch_t')} (pass={l2.get('ct_silicon_pass')})")
    if l3.get("checked"):
        print(f"  Layer 3    : z3_proved={l3.get('proved_equiv')} | status={l3.get('status')}")
    if cert["reasons"]:
        print(f"  Reasons    : {', '.join(cert['reasons'])}")
    print(f"  Code SHA256: {cert['code_sha256'][:16]}...")
    print(f"  Cert SHA256: {cert['certificate_sha256'][:16]}...")


def build_parser(prog: str = "cryptogate") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="CryptoGate: 3-Layer Apple Silicon Constant-Time Cryptographic Certification & CI Gate",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. audit
    pa = sub.add_parser("audit", help="Audit an ARM64 C file, Mach-O `.o` object, or raw machine-code hex")
    src = pa.add_mutually_exclusive_group(required=True)
    src.add_argument("--c-file", type=Path, help="C source file containing the cryptographic kernel")
    src.add_argument("--obj", type=Path, help="Compiled ARM64 Mach-O `.o` object file (audits 1 or all symbols)")
    src.add_argument("--hex", type=str, help="Raw ARM64 hex bytes or space-separated u32_words")
    pa.add_argument("--symbol", type=str, default=None, help="Function symbol name (default: `fn` for --c-file, all symbols for --obj)")
    pa.add_argument("--opt", type=str, default="-O2", help="Clang optimization level for --c-file (default: -O2)")
    pa.add_argument("--abi", choices=("scalar", "neon", "mem64"), default="mem64", help="Target Apple Silicon ABI")
    pa.add_argument("--ref-c-file", type=Path, default=None, help="Optional reference C file for Layer 3 Z3 equivalence proof")
    pa.add_argument("--ref-symbol", type=str, default="fn", help="Symbol name in --ref-c-file (default: fn)")
    pa.add_argument("--ref-hex", type=str, default=None, help="Optional reference raw ARM64 hex for Layer 3 Z3 proof")
    pa.add_argument("--secret-x2", action="store_true", help="Treat `x2` argument as secret in mem64 Layer 1 taint check")
    pa.add_argument(
        "--alias-mode",
        choices=("disjoint", "partitions", "same_or_disjoint", "any"),
        default="partitions",
        help="Pointer aliasing model for mem64 Z3 equivalence proof (default: partitions)",
    )
    pa.add_argument("--no-dudect", action="store_true", help="Skip live Apple Silicon dudect Welch t-test (fast static+Z3 CI mode)")
    pa.add_argument("--dudect-rounds", type=int, default=160, help="Number of dudect measurement rounds (default: 160)")
    pa.add_argument("--cert-out", type=Path, default=None, help="Write JSON CT certificate / CI report to this path")
    pa.add_argument("--json", action="store_true", help="Emit strict JSON on stdout")

    # 2. repair
    pr = sub.add_parser("repair", help="Diagnose a leaky ARM64 kernel and synthesize + certify a CT replacement")
    rsrc = pr.add_mutually_exclusive_group(required=True)
    rsrc.add_argument("--c-file", type=Path, help="C source file containing the leaky kernel")
    rsrc.add_argument("--hex", type=str, help="Raw ARM64 hex bytes or u32_words of the leaky kernel")
    pr.add_argument("--symbol", type=str, default="fn", help="Symbol name in --c-file (default: fn)")
    pr.add_argument("--opt", type=str, default="-O1", help="Clang opt level for --c-file (default: -O1)")
    pr.add_argument("--abi", choices=("scalar", "mem64"), default="mem64")
    pr.add_argument("--secret-x2", action="store_true")
    pr.add_argument(
        "--alias-mode",
        choices=("disjoint", "partitions", "same_or_disjoint", "any"),
        default="partitions",
        help="Pointer aliasing model for mem64 Z3 equivalence proof (default: partitions)",
    )
    pr.add_argument("--no-dudect", action="store_true")
    pr.add_argument("--dudect-rounds", type=int, default=160)
    pr.add_argument("--emit-obj", type=Path, default=None, help="Emit linkable Mach-O `.o` for the certified CT repair")
    pr.add_argument("--emit-symbol", type=str, default="_cg_repaired", help="Symbol name for --emit-obj")
    pr.add_argument("--cert-out", type=Path, default=None, help="Write JSON upgrade certificate to this path")
    pr.add_argument("--json", action="store_true")

    # 3. suite
    ps = sub.add_parser("suite", help="Run the 18-case live Apple Silicon CryptoGate certification & repair suite")
    ps.add_argument("--no-dudect", action="store_true", help="Skip live dudect timing sweeps (fast CI mode)")
    ps.add_argument("--dudect-rounds", type=int, default=160)
    ps.add_argument("--json", action="store_true")

    return p


def main(argv: list[str] | None = None, prog: str = "cryptogate") -> int:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)

    if args.cmd == "audit":
        if args.obj is not None:
            res = audit_macho_object(
                args.obj,
                abi=args.abi,
                symbol=args.symbol,
                run_dudect=not args.no_dudect,
                dudect_rounds=args.dudect_rounds,
            )
            if args.cert_out:
                args.cert_out.parent.mkdir(parents=True, exist_ok=True)
                args.cert_out.write_text(json.dumps(res, indent=2) + "\n")
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"=== CRYPTOGATE MACH-O CI GATE: {res['object_file']} ({res['abi']}) -> {res['verdict']} ===")
                print(f"  Certified: {res['certified_count']}/{res['total_symbols']} | Rejected: {res['rejected_count']}")
                for c in res["certificates"]:
                    _print_cert_human(c)
            return 0 if res["all_certified"] else 2

        if args.c_file is not None:
            sym = args.symbol or "fn"
            opt_flag = args.opt if args.opt.startswith("-") else f"-{args.opt}"
            cand_raw = compile_c_to_arm64_bytes(args.c_file.read_text(), symbol=sym, opt=opt_flag)
            name = f"{args.c_file.name}:{sym}"
        else:
            cand_raw = _parse_hex_or_words(args.hex)
            name = args.symbol or "raw_hex"

        ref_raw = None
        if args.ref_c_file is not None:
            ref_raw = compile_c_to_arm64_bytes(args.ref_c_file.read_text(), symbol=args.ref_symbol, opt="-O1")
        elif args.ref_hex is not None:
            ref_raw = _parse_hex_or_words(args.ref_hex)

        cert = audit_kernel(
            cand_raw=cand_raw,
            abi=args.abi,
            ref_raw=ref_raw,
            name=name,
            run_dudect=not args.no_dudect,
            dudect_rounds=args.dudect_rounds,
            secret_x2=args.secret_x2,
            alias_mode=args.alias_mode,
        )
        if args.cert_out:
            args.cert_out.parent.mkdir(parents=True, exist_ok=True)
            args.cert_out.write_text(json.dumps(cert, indent=2) + "\n")
        if args.json:
            print(json.dumps(cert, indent=2))
        else:
            _print_cert_human(cert)
        return 0 if cert["certified"] else 2

    if args.cmd == "repair":
        if args.c_file is not None:
            opt_flag = args.opt if args.opt.startswith("-") else f"-{args.opt}"
            leaky_raw = compile_c_to_arm64_bytes(args.c_file.read_text(), symbol=args.symbol, opt=opt_flag)
            name = f"{args.c_file.name}:{args.symbol}"
        else:
            leaky_raw = _parse_hex_or_words(args.hex)
            name = args.symbol

        res = repair_leaky_kernel(
            leaky_raw=leaky_raw,
            abi=args.abi,
            name=name,
            run_dudect=not args.no_dudect,
            dudect_rounds=args.dudect_rounds,
            secret_x2=args.secret_x2,
            alias_mode=args.alias_mode,
        )
        if res.get("repaired") and args.emit_obj and res.get("repaired_hex"):
            _emit_macho_obj(bytes.fromhex(res["repaired_hex"]), args.emit_obj, symbol=args.emit_symbol)
            res["emitted_obj"] = str(args.emit_obj)
            res["emitted_symbol"] = args.emit_symbol
        if args.cert_out:
            args.cert_out.parent.mkdir(parents=True, exist_ok=True)
            args.cert_out.write_text(json.dumps(res, indent=2) + "\n")
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"=== CRYPTOGATE LEAKY->CT REPAIR: {name} ({args.abi}) ===")
            print(f"  Before  : {res['before']['verdict']} | reasons={res['before']['reasons']}")
            if res.get("repaired"):
                af = res["after"]
                l2 = af["layers"]["layer2_silicon_dudect"]
                l3 = af["layers"]["layer3_z3_equiv"]
                print(f"  Repaired: YES via `{res['strategy']}` ({af['cand_bytes']}B, {af.get('size_delta_pct')}%)")
                print(f"  After   : {af['verdict']} | speedup={l2.get('speedup_x')}x | dudect_t={l2.get('welch_t')} | Z3={l3.get('status')}")
                print(f"  CertSHA : {af['certificate_sha256'][:16]}...")
            elif res.get("already_certified"):
                print("  Status  : Already CERTIFIED_CT (no repair needed)")
            else:
                print(f"  Repaired: NO ({res.get('status')})")
        ok = bool(res.get("repaired") or res.get("already_certified"))
        return 0 if ok else 2

    if args.cmd == "suite":
        from eval.cryptogate_benchmark import run_cryptogate_suite

        rep = run_cryptogate_suite(run_dudect=not args.no_dudect, dudect_rounds=args.dudect_rounds)
        ok = bool(rep["summary"]["all_passed"])
        if args.json:
            print(json.dumps({"status": "ok" if ok else "failed", "verified": ok, **rep}, indent=2))
        else:
            s = rep["summary"]
            print(f"=== CRYPTOGATE APPLE SILICON SUITE ({s['total_passed']} passed in {s['elapsed_s']}s) ===")
            print(
                f"  Certified crypto: {s['certified_crypto_kernels']} | "
                f"Vulns caught: {s['vulnerabilities_caught']} | "
                f"Leaky->CT repairs: {s['leaky_to_ct_repairs']} | "
                f"Mach-O CI gate: {s['macho_ci_gate_checks']}"
            )
            for p in rep["suite_repairs"]:
                print(
                    f"  [REPAIR] {p['name']}: {p['before_verdict']} -> {p['after_verdict']} "
                    f"({p['strategy']}, {p['speedup_x']}x faster, Z3={p['z3_status']})"
                )
        return 0 if ok else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
