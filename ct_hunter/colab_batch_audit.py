#!/usr/bin/env python3
"""Google Colab Multi-Compiler Linux AArch64 Constant-Time Matrix Sweep (`ct_hunter/colab_batch_audit.py`).

Run in a Google Colab runtime (CPU or GPU) to cross-compile open-source C/C++/Rust
cryptography targets across a matrix of Linux AArch64 compilers (`clang-16..19`,
`gcc-12..14`, `rustc`) and optimization levels (`-O1`, `-O2`, `-O3`, `-Os`), then
execute parallel `ct_hunter` scanning + Z3/Bitwuzla 2-safety verification.

Colab quickstart cell:
    !apt-get -qq update && apt-get -qq install -y clang-18 gcc-aarch64-linux-gnu llvm-18
    !pip -q install z3-solver
    !python3 ct_hunter/colab_batch_audit.py --targets wolfssl aws-lc --compilers clang-18 aarch64-linux-gnu-gcc
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_REPOS = {
    "wolfssl": {
        "repo": "https://github.com/wolfSSL/wolfssl.git",
        "c_globs": ["wolfcrypt/src/*.c"],
        "includes": [".", "wolfssl"],
        "defines": [
            "WOLFSSL_USER_SETTINGS",
            "HAVE_ECC",
            "HAVE_ED25519",
            "HAVE_CURVE25519",
            "HAVE_CHACHA",
            "HAVE_POLY1305",
            "HAVE_AESGCM",
            "HAVE_AESCCM",
            "WOLFSSL_WC_MLKEM",
            "WOLFSSL_WC_DILITHIUM",
            "WOLFSSL_SHA3",
            "WOLFSSL_SHAKE128",
            "WOLFSSL_SHAKE256",
            "WOLFSSL_SP_MATH_ALL",
            "NO_DEV_RANDOM",
            "WOLFSSL_NO_ASM",
        ],
    },
    "aws-lc": {
        "repo": "https://github.com/aws/aws-lc.git",
        "c_globs": ["crypto/fipsmodule/ec/*.c", "crypto/fipsmodule/bn/*.c", "crypto/fipsmodule/cipher/*.c", "crypto/fipsmodule/modes/*.c", "crypto/kyber/*.c"],
        "includes": ["include", "crypto"],
        "defines": ["OPENSSL_NO_ASM"],
    },
}


def compile_file(args: tuple[str, list[str], Path, Path]) -> tuple[str, bool, str]:
    cc, flags, src, out_o = args
    out_o.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cc, *flags, "-g", "-c", str(src), "-o", str(out_o)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return (src.name, proc.returncode == 0, proc.stderr[:300])


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab Multi-Compiler AArch64 CT Audit Matrix")
    ap.add_argument("--targets", nargs="+", default=["wolfssl"], choices=sorted(TARGET_REPOS.keys()))
    ap.add_argument("--compilers", nargs="+", default=["clang-18"])
    ap.add_argument("--opts", nargs="+", default=["-O1", "-O2", "-O3", "-Os"])
    ap.add_argument("--workdir", default="/content/ct_matrix")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from ct_hunter.scanner import scan_object_matrix

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)

    summary = {}
    for tgt in args.targets:
        cfg = TARGET_REPOS[tgt]
        repo_dir = work / "repos" / tgt
        if not repo_dir.exists():
            subprocess.check_call(["git", "clone", "--depth", "1", cfg["repo"], str(repo_dir)])

        c_files = sorted({p for g in cfg["c_globs"] for p in repo_dir.glob(g)})
        inc_flags = [f"-I{repo_dir / inc}" for inc in cfg["includes"]]
        def_flags = [f"-D{d}" for d in cfg["defines"]]

        for cc in args.compilers:
            if not shutil.which(cc):
                print(f"[skip] compiler not found: {cc}")
                continue
            target_flag = ["--target=aarch64-unknown-linux-gnu"] if "clang" in cc else []
            opt_to_objs: dict[str, list[Path]] = {}
            for opt in args.opts:
                out_dir = work / "build" / tgt / cc / opt.lstrip("-")
                jobs = [
                    (cc, [*target_flag, opt, *inc_flags, *def_flags], src, out_dir / f"{src.stem}.o")
                    for src in c_files
                ]
                ok = 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                    for _name, success, _err in ex.map(compile_file, jobs):
                        if success:
                            ok += 1
                opt_to_objs[opt] = sorted(out_dir.glob("*.o"))
                print(f"[{tgt}][{cc}][{opt}] compiled {ok}/{len(c_files)} files")

            report = scan_object_matrix(opt_to_objs, run_z3_top_k=30, z3_timeout_ms=5000)
            out_json = work / f"report_{tgt}_{cc}.json"
            out_json.write_text(json.dumps(report, indent=2) + "\n")
            summary[f"{tgt}:{cc}"] = {
                "symbols": report["symbols_scanned"],
                "opt_regressions": report["opt_regressions_found"],
                "flagged": report["total_flagged"],
                "report": str(out_json),
            }

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
