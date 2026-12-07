#!/usr/bin/env python3
"""CLI for `./anc-opt` — Drop-In ARM64 Mach-O Object-File Superoptimizer & CT Hardener."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.optimizer import optimize_object_file


def main(argv: list[str] | None = None, prog: str = "anc-opt") -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Drop-in ARM64 Mach-O `.o` binary-rewriting superoptimizer & CryptoGate CT hardener (Z3 + Apple Silicon MAP_JIT)",
    )
    parser.add_argument("input_obj", type=Path, help="Input ARM64 Mach-O `.o` object file")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output `.o` path (default: overwrite input in-place)")
    parser.add_argument("--no-repair-ct", action="store_true", help="Only apply pure superopts; do not replace leaky functions")
    parser.add_argument("--dudect", action="store_true", help="Also run live Apple Silicon `dudect` Welch's t-test on every patched symbol")
    parser.add_argument("--dudect-rounds", type=int, default=120)
    parser.add_argument("--neural", action="store_true", help="Enable offline MLX neural scalar superopt (`exp52`, 256 MiB Metal cap) for unseen leaf functions")
    parser.add_argument("--neural-n", type=int, default=4, help="Best-of-N MLX samples per symbol when --neural is enabled (capped at <= 8)")
    parser.add_argument("--timeout-ms", type=int, default=6000)
    parser.add_argument(
        "--alias-mode",
        choices=["partitions", "same_or_disjoint", "any", "disjoint"],
        default="partitions",
        help="Pointer aliasing regime for mem64 Z3 proofs (default: partitions — fail-safe for C x0==x1 aliasing)",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Write deterministic SHA-256 proof manifest JSON to path")
    parser.add_argument("--json", action="store_true", help="Print strict JSON manifest to stdout")
    args = parser.parse_args(argv)

    from mlx_compiler.rex_status import StatusReporter

    out_obj = args.output or args.input_obj
    with StatusReporter(app="anc-opt", title=f"anc-opt {args.input_obj.name}") as rex_st:
        rex_st.working(15, f"optimizing {args.input_obj.name}")
        manifest = optimize_object_file(
            args.input_obj,
            out_obj,
            repair_ct=not args.no_repair_ct,
            run_dudect=args.dudect,
            dudect_rounds=args.dudect_rounds,
            timeout_ms=args.timeout_ms,
            neural=args.neural,
            neural_n=max(1, min(int(args.neural_n), 8)),
            alias_mode=args.alias_mode,
            manifest_out=args.manifest,
        )
        s = manifest["summary"]
        rex_st.done(f"patched {s['patched_symbols']}/{s['total_symbols']} (saved {s['active_code_bytes_saved']}B)")

    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        s = manifest["summary"]
        print(
            f"[anc-opt] {args.input_obj.name} -> {out_obj.name} | "
            f"patched={s['patched_symbols']}/{s['total_symbols']} "
            f"(ct_repaired={s['ct_leaks_repaired']}, superopt={s['superopt_wins']}, "
            f"saved={s['active_code_bytes_saved']}B) in {manifest['elapsed_s']}s | "
            f"manifest_sha256={manifest['manifest_sha256'][:16]}..."
        )
        for sym in manifest["symbols"]:
            if sym.get("patched"):
                sp = f", {sym['speedup_x']}x" if sym.get("speedup_x") else ""
                print(
                    f"  [PATCHED] {sym['symbol']} ({sym['abi']}): {sym['orig_bytes']}B -> {sym['new_bytes']}B "
                    f"({sym['size_delta_pct']:+.1f}%{sp}) [{sym['reason']}: {sym['candidate_name']}, Z3={sym['z3_status']}]"
                )
            else:
                print(f"  [KEEP]    {sym['symbol']} ({sym['abi']}): {sym['orig_bytes']}B ({sym['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
