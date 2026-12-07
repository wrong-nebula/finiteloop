#!/usr/bin/env python3
"""CLI runner for the self-improving Constant-Time Hunter (`ct_hunter/runner.py`).

Commands:
  - `scan-objs`: Scan precompiled `.o` directories keyed by `--opt -O2=dir`
  - `feedback`:  Record a triage verdict (`true_positive`, `compiler_regression`,
                 `false_positive`, `needs_review`) and optionally run `evolve`
  - `evolve`:    Recompute weights, mine TP/FP motifs, and register canaries
  - `stats`:     Show knowledge base status and rule evolution summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ct_hunter.knowledge import evolve_rules, load_history, load_rules, record_verdict
from ct_hunter.scanner import diff_binaries, scan_binary, scan_object_matrix
from ct_hunter.zword_bridge import find_zword_bin, find_zword_mcp_bin


def cmd_scan_objs(args: argparse.Namespace) -> int:
    opt_to_objs: dict[str, list[Path]] = {}
    for spec in args.opt_dir:
        if "=" not in spec:
            raise SystemExit(f"Expected --opt-dir OPT=DIR, got: {spec}")
        opt, dir_str = spec.split("=", 1)
        d = Path(dir_str)
        objs = sorted(d.rglob("*.o"))
        opt_to_objs[opt] = objs

    zword_top_k = args.zword_top_k if args.zword_top_k > 0 else (10 if args.zword else 0)
    report = scan_object_matrix(
        opt_to_objs,
        run_z3_top_k=args.z3_top_k,
        z3_timeout_ms=args.z3_timeout_ms,
        map_sources_top_k=args.source_top_k,
        zword_top_k=zword_top_k,
        zword_bin=args.zword_bin or None,
        zword_store=args.zword_store or None,
        zword_max_lines=args.zword_max_lines,
        zword_timeout_s=args.zword_timeout_s,
    )
    report["target"] = args.target

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    stdout_payload = {
        "target": args.target,
        "rules_version": report["rules_version"],
        "objects_scanned": report["objects_scanned"],
        "symbols_scanned": report["symbols_scanned"],
        "opt_regressions_found": report["opt_regressions_found"],
        "total_flagged": report["total_flagged"],
        "z3_verified_count": report["z3_verified_count"],
        "top_findings": report["findings"][: args.show_top],
    }
    if "zword" in report:
        stdout_payload["zword"] = report["zword"]
    print(json.dumps(stdout_payload, indent=2))
    return 0


def cmd_scan_binary(args: argparse.Namespace) -> int:
    zword_top_k = args.zword_top_k if args.zword_top_k > 0 else (10 if args.zword else 0)
    report = scan_binary(
        args.binary,
        image=args.image or None,
        symbol_filter=args.filter or None,
        assume_crypto=args.assume_crypto,
        max_functions=args.max_functions,
        run_z3_top_k=args.z3_top_k,
        z3_timeout_ms=args.z3_timeout_ms,
        zword_top_k=zword_top_k,
        zword_bin=args.zword_bin or None,
        zword_store=args.zword_store or None,
        zword_max_lines=args.zword_max_lines,
        zword_timeout_s=args.zword_timeout_s,
    )
    report["target"] = args.target

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    stdout_payload = {
        "status": report.get("status", "ok"),
        "target": args.target,
        "rules_version": report["rules_version"],
        "binary_path": report.get("binary_path"),
        "mode": report.get("mode"),
        "image": report.get("image"),
        "total_discovered": report.get("total_discovered", 0),
        "symbols_scanned": report["symbols_scanned"],
        "total_flagged": report["total_flagged"],
        "z3_verified_count": report["z3_verified_count"],
        "top_findings": report["findings"][: args.show_top],
    }
    if "message" in report:
        stdout_payload["message"] = report["message"]
    if "zword" in report:
        stdout_payload["zword"] = report["zword"]
    print(json.dumps(stdout_payload, indent=2))
    return 0 if report.get("status") == "ok" else 1


def cmd_diff_binary(args: argparse.Namespace) -> int:
    zword_top_k = args.zword_top_k if args.zword_top_k > 0 else (10 if args.zword else 0)
    report = diff_binaries(
        args.old,
        args.new,
        symbol_filter=args.filter or None,
        assume_crypto=args.assume_crypto,
        include_added=not args.no_added,
        no_names=args.no_names,
        max_pairs=args.max_pairs,
        run_z3_top_k=args.z3_top_k,
        z3_timeout_ms=args.z3_timeout_ms,
        zword_top_k=zword_top_k,
        zword_bin=args.zword_bin or None,
        zword_store=args.zword_store or None,
        zword_max_lines=args.zword_max_lines,
        zword_timeout_s=args.zword_timeout_s,
    )
    report["target"] = args.target

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    stdout_payload = {
        "status": report.get("status", "ok"),
        "target": args.target,
        "rules_version": report["rules_version"],
        "old_path": report.get("old_path"),
        "new_path": report.get("new_path"),
        "diff_counts": report.get("diff_counts", {}),
        "changed_inspected": report.get("changed_inspected", 0),
        "regressions_found": report.get("regressions_found", 0),
        "added_ct_found": report.get("added_ct_found", 0),
        "total_flagged": report["total_flagged"],
        "z3_verified_count": report["z3_verified_count"],
        "top_findings": report["findings"][: args.show_top],
    }
    if "message" in report:
        stdout_payload["message"] = report["message"]
    if "zword" in report:
        stdout_payload["zword"] = report["zword"]
    print(json.dumps(stdout_payload, indent=2))
    if report.get("status") != "ok":
        return 1
    if args.fail_on_regression and report.get("regressions_found", 0) > 0:
        return 2
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    rec = record_verdict(
        target=args.target,
        symbol=args.symbol,
        opt_level=args.opt_level,
        signals=[s.strip() for s in args.signals.split(",") if s.strip()],
        motifs=[m.strip() for m in args.motifs.split(",") if m.strip()],
        asm_fingerprint=args.fingerprint,
        verdict=args.verdict,
        source_loc=args.source_loc,
        notes=args.notes,
        canary_snippet=args.canary_snippet,
    )
    res = {"recorded": rec}
    if args.evolve:
        res["evolution"] = evolve_rules()
    print(json.dumps(res, indent=2))
    return 0


def cmd_evolve(_args: argparse.Namespace) -> int:
    print(json.dumps(evolve_rules(), indent=2))
    return 0


def cmd_stats(_args: argparse.Namespace) -> int:
    rules = load_rules()
    hist = load_history()
    zword_bin = find_zword_bin()
    zword_mcp_bin = find_zword_mcp_bin()
    print(
        json.dumps(
            {
                "rules_version": rules.get("version"),
                "evolution_count": rules.get("evolution_count"),
                "updated_at": rules.get("updated_at"),
                "signal_weights": rules.get("signal_weights"),
                "learned_boost_motifs": len(rules.get("learned_boost_motifs", [])),
                "learned_fp_signatures": len(rules.get("learned_fp_signatures", [])),
                "regression_canaries": len(rules.get("regression_canaries", [])),
                "history_entries": len(hist),
                "zword_available": zword_bin is not None,
                "zword_bin": zword_bin,
                "zword_mcp_bin": zword_mcp_bin,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description="Self-improving ARM64 Constant-Time Hunter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan-objs", help="Scan a multi-opt matrix of .o object files")
    p_scan.add_argument("--target", required=True, help="Target library name (e.g. wolfssl, monero-oxide)")
    p_scan.add_argument("--opt-dir", action="append", required=True, help="Mapping OPT=DIR (repeatable, e.g. -O1=/tmp/o1)")
    p_scan.add_argument("--out", default="", help="Path to write full JSON audit report")
    p_scan.add_argument("--z3-top-k", type=int, default=25, help="Run Z3 2-safety verification on top-K findings")
    p_scan.add_argument("--z3-timeout-ms", type=int, default=3500, help="Per-symbol Z3 timeout in ms")
    p_scan.add_argument("--source-top-k", type=int, default=30, help="Map DWARF source lines for top-K findings")
    p_scan.add_argument("--show-top", type=int, default=15, help="Number of top findings to print to stdout")
    p_scan.add_argument(
        "--zword",
        action="store_true",
        help="Attach optional non-TCB Zword decompiled C and caller/callee context to top-10 findings (gracefully skipped if zword is unavailable)",
    )
    p_scan.add_argument(
        "--zword-top-k",
        type=int,
        default=0,
        help="Enrich top-K findings with Zword (implies --zword when > 0)",
    )
    p_scan.add_argument("--zword-bin", default="", help="Explicit path to `zword` binary (overrides ZWORD_BIN / PATH)")
    p_scan.add_argument("--zword-store", default="", help="Optional private (0700) Zword store directory to reuse across runs")
    p_scan.add_argument("--zword-max-lines", type=int, default=80, help="Maximum pseudocode lines kept per finding")
    p_scan.add_argument("--zword-timeout-s", type=float, default=15.0, help="Per-call Zword subprocess timeout in seconds")
    p_scan.set_defaults(func=cmd_scan_objs)

    p_bin = sub.add_parser(
        "scan-binary",
        help="Scan a linked/stripped ARM64 Mach-O/ELF64 binary or Apple dyld_shared_cache image",
    )
    p_bin.add_argument("--target", required=True, help="Target label (e.g. libcorecrypto, release-bin)")
    p_bin.add_argument("--binary", required=True, help="Path to linked/stripped binary or dyld_shared_cache")
    p_bin.add_argument("--image", default="", help="dyld_shared_cache image query/index (e.g. libcorecrypto or 5)")
    p_bin.add_argument("--filter", default="", help="Optional case-insensitive regex to filter symbol names")
    p_bin.add_argument(
        "--assume-crypto",
        action="store_true",
        help="Treat all scanned functions as crypto-sensitive (enables table-load & div checks on stripped sub_0x... names)",
    )
    p_bin.add_argument("--max-functions", type=int, default=4000, help="Maximum functions to scan")
    p_bin.add_argument("--out", default="", help="Path to write full JSON audit report")
    p_bin.add_argument("--z3-top-k", type=int, default=20, help="Run Z3 2-safety verification on top-K findings")
    p_bin.add_argument("--z3-timeout-ms", type=int, default=3500, help="Per-symbol Z3 timeout in ms")
    p_bin.add_argument(
        "--zword",
        action="store_true",
        help="Attach optional non-TCB Zword decompiled C and caller/callee context to top-10 findings",
    )
    p_bin.add_argument("--zword-top-k", type=int, default=0, help="Enrich top-K findings with Zword (implies --zword when > 0)")
    p_bin.add_argument("--zword-bin", default="", help="Explicit path to `zword` binary")
    p_bin.add_argument("--zword-store", default="", help="Optional private (0700) Zword store directory to reuse")
    p_bin.add_argument("--zword-max-lines", type=int, default=80, help="Maximum pseudocode lines kept per finding")
    p_bin.add_argument("--zword-timeout-s", type=float, default=30.0, help="Per-call Zword subprocess timeout in seconds")
    p_bin.add_argument("--show-top", type=int, default=15, help="Number of top findings to print to stdout")
    p_bin.set_defaults(func=cmd_scan_binary)

    p_diff = sub.add_parser(
        "diff-binary",
        help="Compare two ARM64 builds (or stripped releases) and flag newly introduced CT regressions",
    )
    p_diff.add_argument("--target", required=True, help="Target label (e.g. mylib-v1-vs-v2)")
    p_diff.add_argument("--old", required=True, help="Baseline build path (Mach-O/ELF64 binary or .o)")
    p_diff.add_argument("--new", required=True, help="Candidate build path (Mach-O/ELF64 binary or .o)")
    p_diff.add_argument("--filter", default="", help="Optional case-insensitive regex to filter symbol names")
    p_diff.add_argument("--assume-crypto", action="store_true", help="Treat all changed/added functions as crypto-sensitive")
    p_diff.add_argument("--no-names", action="store_true", help="Match functions without symbol names (for stripped builds)")
    p_diff.add_argument("--no-added", action="store_true", help="Check only changed pairs (skip newly added functions)")
    p_diff.add_argument("--max-pairs", type=int, default=256, help="Maximum changed/added rows to inspect")
    p_diff.add_argument("--fail-on-regression", action="store_true", help="Exit 2 if any CT regression is detected (CI gate)")
    p_diff.add_argument("--out", default="", help="Path to write full JSON diff report")
    p_diff.add_argument("--z3-top-k", type=int, default=20, help="Run Z3 2-safety verification on top-K findings")
    p_diff.add_argument("--z3-timeout-ms", type=int, default=3500, help="Per-symbol Z3 timeout in ms")
    p_diff.add_argument("--zword", action="store_true", help="Attach non-TCB Zword pair-diff + C context to top-10 findings")
    p_diff.add_argument("--zword-top-k", type=int, default=0, help="Enrich top-K findings with Zword (implies --zword when > 0)")
    p_diff.add_argument("--zword-bin", default="", help="Explicit path to `zword` binary")
    p_diff.add_argument("--zword-store", default="", help="Optional private (0700) Zword store directory to reuse")
    p_diff.add_argument("--zword-max-lines", type=int, default=80, help="Maximum pseudocode lines kept per finding")
    p_diff.add_argument("--zword-timeout-s", type=float, default=30.0, help="Per-call Zword subprocess timeout in seconds")
    p_diff.add_argument("--show-top", type=int, default=15, help="Number of top findings to print to stdout")
    p_diff.set_defaults(func=cmd_diff_binary)

    p_fb = sub.add_parser("feedback", help="Record triage verdict to improve future sweeps")
    p_fb.add_argument("--target", required=True)
    p_fb.add_argument("--symbol", required=True)
    p_fb.add_argument("--opt-level", required=True)
    p_fb.add_argument("--signals", required=True, help="Comma-separated signals")
    p_fb.add_argument("--motifs", default="", help="Comma-separated motifs")
    p_fb.add_argument("--fingerprint", default="")
    p_fb.add_argument("--verdict", required=True, choices=["true_positive", "compiler_regression", "false_positive", "needs_review"])
    p_fb.add_argument("--source-loc", default="")
    p_fb.add_argument("--notes", default="")
    p_fb.add_argument("--canary-snippet", default="")
    p_fb.add_argument("--evolve", action="store_true", help="Immediately evolve rules after recording")
    p_fb.set_defaults(func=cmd_feedback)

    p_ev = sub.add_parser("evolve", help="Evolve rule weights & motifs from triage history")
    p_ev.set_defaults(func=cmd_evolve)

    p_st = sub.add_parser("stats", help="Display knowledge base stats")
    p_st.set_defaults(func=cmd_stats)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
