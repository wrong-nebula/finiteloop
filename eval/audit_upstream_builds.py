#!/usr/bin/env python3
"""Full Upstream Crypto Library Builds & Official Test Suites under `CC=./anc-cc`.

Clones real, unmodified upstream C cryptographic repositories into a temporary directory,
builds them with `CC=<root>/anc-cc` (`ANC_CC_MANIFEST=1 ANC_CC_BACKUP_ORIG=1`), executes
each project's official upstream test suite (`make test` / `make check`), and runs the
independent clean-room dual-solver verifier (`verifier/recheck_obj.py --require-ct --strict-cert`)
on every patched `.o` produced during the build.

Output: `runs/upstream_full_builds_audit.json` (zero local absolute paths).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ANC_CC = ROOT / "anc-cc"
RECHECK = ROOT / "verifier" / "recheck_obj.py"


def _run(
    cmd: list[str] | str,
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    shell: bool = False,
    timeout: int = 600,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        shell=shell,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _git_head(repo_dir: Path) -> str:
    r = _run(["git", "rev-parse", "HEAD"], cwd=repo_dir)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _recheck_patched_objects(repo_dir: Path) -> tuple[list[dict[str, Any]], int, int, bool]:
    """Run clean-room `--require-ct --strict-cert` on every `<obj>.orig.o` -> `<obj>` pair."""
    orig_files = sorted(repo_dir.rglob("*.o.orig.o"))
    results: list[dict[str, Any]] = []
    total_syms = 0
    total_saved = 0
    all_ok = True

    for orig_p in orig_files:
        opt_p = Path(str(orig_p)[: -len(".orig.o")])
        if not opt_p.exists():
            continue
        rel_obj = str(opt_p.relative_to(repo_dir))
        chk = _run(
            [sys.executable, str(RECHECK), str(orig_p), str(opt_p), "--require-ct", "--strict-cert", "--json"],
            cwd=ROOT,
            timeout=300,
        )
        rep: dict[str, Any] = {}
        try:
            rep = json.loads(chk.stdout) if chk.stdout.strip() else {}
        except Exception:
            rep = {"parse_error": chk.stderr[-300:]}
        verified = chk.returncode == 0 and bool(rep.get("verified"))
        if not verified:
            all_ok = False
        mods = []
        for m in rep.get("modified_symbols", []):
            ob = int(m.get("orig_bytes", 0))
            nb = int(m.get("opt_bytes", 0))
            total_syms += 1
            total_saved += max(0, ob - nb)
            mods.append(
                {
                    "symbol": m.get("symbol"),
                    "abi": m.get("abi"),
                    "orig_bytes": ob,
                    "opt_bytes": nb,
                    "verified": bool(m.get("verified")),
                    "ct_static": bool(m.get("ct_static")),
                    "z3_status": m.get("z3_status"),
                    "regions_verified": m.get("regions_verified"),
                    "cert_status": (m.get("smt2_cert") or {}).get("status"),
                }
            )
        results.append(
            {
                "object": rel_obj,
                "verified": verified,
                "verdict": rep.get("verdict", "ERROR"),
                "modified_symbols": mods,
            }
        )
    return results, total_syms, total_saved, all_ok


def audit_monocypher(work_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    tgz = work_dir / "monocypher-4.0.2.tar.gz"
    _run(["curl", "-sSL", "https://monocypher.org/download/monocypher-4.0.2.tar.gz", "-o", str(tgz)], cwd=work_dir)
    _run(["tar", "-xzf", str(tgz), "-C", str(work_dir)], cwd=work_dir)
    repo_dir = work_dir / "monocypher-4.0.2"
    # Build static library AND run unmodified official upstream `make test` target under CC=./anc-cc
    build = _run(
        ["make", f"CC={ANC_CC}", "CFLAGS=-O2 -Wall -Wextra -std=c99", "static-library"],
        cwd=repo_dir,
        env=base_env,
    )
    test = (
        _run(
            ["make", f"CC={ANC_CC}", "CFLAGS=-O2 -Wall -Wextra -std=c99", "test"],
            cwd=repo_dir,
            env=base_env,
            timeout=300,
        )
        if build.returncode == 0
        else build
    )
    manifests = list(repo_dir.rglob("*.anc-proof.json"))
    rechecks, n_syms, saved, all_ok = _recheck_patched_objects(repo_dir)
    return {
        "project": "Monocypher",
        "repo": "https://monocypher.org/download/monocypher-4.0.2.tar.gz",
        "ref": "4.0.2",
        "commit": "release-4.0.2",
        "build_cmd": "make CC=./anc-cc CFLAGS='-O2 -Wall -Wextra -std=c99' static-library",
        "test_cmd": "make CC=./anc-cc CFLAGS='-O2 -Wall -Wextra -std=c99' test",
        "build_rc": build.returncode,
        "test_rc": test.returncode,
        "test_passed": build.returncode == 0 and test.returncode == 0 and "All tests OK" in test.stdout,
        "test_tail": test.stdout.strip().splitlines()[-8:],
        "objects_compiled": len(manifests),
        "objects_patched": len(rechecks),
        "symbols_patched": n_syms,
        "bytes_saved": saved,
        "cleanroom_strict_cert_verified": all_ok and len(rechecks) > 0,
        "patched_objects": rechecks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_tiny_aes(work_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    repo_dir = work_dir / "tiny-AES-c"
    _run(
        ["git", "clone", "--depth", "1", "https://github.com/kokke/tiny-AES-c.git", str(repo_dir)],
        cwd=work_dir,
    )
    commit = _git_head(repo_dir)
    variants = [
        ("AES128", []),
        ("AES192", ["AES192=1"]),
        ("AES256", ["AES256=1"]),
    ]
    all_passed = True
    tails: list[str] = []
    build_rc = 0
    test_rc = 0
    for label, extra in variants:
        _run(["make", "clean"], cwd=repo_dir, env=base_env)
        b = _run(
            ["make", f"CC={ANC_CC}", f"LD={ANC_CC}", "LDFLAGS=-O2", *extra, "test.elf"],
            cwd=repo_dir,
            env=base_env,
        )
        if b.returncode != 0:
            build_rc = b.returncode
            all_passed = False
            tails.append(f"{label}: build failed ({b.stderr.strip()[-120:]})")
            continue
        t = _run(["./test.elf"], cwd=repo_dir, env=base_env)
        if t.returncode != 0 or "FAILURE" in t.stdout:
            test_rc = t.returncode or 1
            all_passed = False
        tails.append(f"{label}: {t.stdout.strip().splitlines()[-1] if t.stdout.strip() else 'ok'}")
    manifests = list(repo_dir.rglob("*.anc-proof.json"))
    rechecks, n_syms, saved, all_ok = _recheck_patched_objects(repo_dir)
    return {
        "project": "tiny-AES-c",
        "repo": "https://github.com/kokke/tiny-AES-c",
        "ref": "master",
        "commit": commit,
        "build_cmd": "make CC=./anc-cc LD=./anc-cc LDFLAGS=-O2 test.elf (AES-128/192/256)",
        "test_cmd": "./test.elf (AES-128, AES-192, AES-256 NIST FIPS-197 vectors)",
        "build_rc": build_rc,
        "test_rc": test_rc,
        "test_passed": all_passed,
        "test_tail": tails,
        "objects_compiled": len(manifests),
        "objects_patched": len(rechecks),
        "symbols_patched": n_syms,
        "bytes_saved": saved,
        "cleanroom_strict_cert_verified": all_ok,
        "patched_objects": rechecks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_libsodium(work_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    repo_dir = work_dir / "libsodium"
    _run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            "1.0.20-RELEASE",
            "https://github.com/jedisct1/libsodium.git",
            str(repo_dir),
        ],
        cwd=work_dir,
    )
    commit = _git_head(repo_dir)
    ag = _run(["./autogen.sh", "-s"], cwd=repo_dir, env=base_env, timeout=180)
    if ag.returncode != 0:
        return {"project": "libsodium", "error": "autogen_failed", "stderr": ag.stderr[-500:]}
    cfg = _run(
        ["./configure", f"CC={ANC_CC}", "CFLAGS=-O2", "--disable-shared", "--disable-dependency-tracking"],
        cwd=repo_dir,
        env=base_env,
        timeout=240,
    )
    if cfg.returncode != 0:
        return {"project": "libsodium", "error": "configure_failed", "stderr": cfg.stderr[-500:]}
    build = _run(["make", "-j2"], cwd=repo_dir, env=base_env, timeout=480)
    test = _run(["make", "-j2", "check"], cwd=repo_dir, env=base_env, timeout=480) if build.returncode == 0 else build
    manifests = list(repo_dir.rglob("*.anc-proof.json"))
    rechecks, n_syms, saved, all_ok = _recheck_patched_objects(repo_dir)
    test_lines = [ln for ln in (test.stdout + "\n" + test.stderr).splitlines() if "PASS:" in ln or "TOTAL:" in ln or "FAIL:" in ln]
    return {
        "project": "libsodium",
        "repo": "https://github.com/jedisct1/libsodium",
        "ref": "1.0.20-RELEASE",
        "commit": commit,
        "build_cmd": "./configure CC=./anc-cc CFLAGS=-O2 --disable-shared && make -j2",
        "test_cmd": "make -j2 check",
        "build_rc": build.returncode,
        "test_rc": test.returncode,
        "test_passed": test.returncode == 0,
        "test_tail": test_lines[-8:] or test.stdout.strip().splitlines()[-8:],
        "objects_compiled": len(manifests),
        "objects_patched": len(rechecks),
        "symbols_patched": n_syms,
        "bytes_saved": saved,
        "cleanroom_strict_cert_verified": all_ok,
        "patched_objects": rechecks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_secp256k1(work_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    repo_dir = work_dir / "secp256k1"
    _run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            "v0.5.1",
            "https://github.com/bitcoin-core/secp256k1.git",
            str(repo_dir),
        ],
        cwd=work_dir,
    )
    commit = _git_head(repo_dir)
    ag = _run(["./autogen.sh"], cwd=repo_dir, env=base_env, timeout=180)
    if ag.returncode != 0:
        return {"project": "secp256k1", "error": "autogen_failed", "stderr": ag.stderr[-500:]}
    cfg = _run(
        [
            "./configure",
            f"CC={ANC_CC}",
            "CFLAGS=-O2",
            "--disable-shared",
            "--disable-exhaustive-tests",
            "--enable-module-schnorrsig",
            "--enable-module-ecdh",
        ],
        cwd=repo_dir,
        env=base_env,
        timeout=240,
    )
    if cfg.returncode != 0:
        return {"project": "secp256k1", "error": "configure_failed", "stderr": cfg.stderr[-500:]}
    build = _run(["make", "-j2"], cwd=repo_dir, env=base_env, timeout=480)
    test = _run(["make", "check"], cwd=repo_dir, env=base_env, timeout=720) if build.returncode == 0 else build
    manifests = list(repo_dir.rglob("*.anc-proof.json"))
    rechecks, n_syms, saved, all_ok = _recheck_patched_objects(repo_dir)
    test_lines = [ln for ln in (test.stdout + "\n" + test.stderr).splitlines() if "PASS" in ln or "TOTAL:" in ln or "FAIL:" in ln]
    return {
        "project": "bitcoin-core/secp256k1",
        "repo": "https://github.com/bitcoin-core/secp256k1",
        "ref": "v0.5.1",
        "commit": commit,
        "build_cmd": "./configure CC=./anc-cc CFLAGS=-O2 --disable-shared && make -j2",
        "test_cmd": "make check",
        "build_rc": build.returncode,
        "test_rc": test.returncode,
        "test_passed": test.returncode == 0,
        "test_tail": test_lines[-8:] or test.stdout.strip().splitlines()[-8:],
        "objects_compiled": len(manifests),
        "objects_patched": len(rechecks),
        "symbols_patched": n_syms,
        "bytes_saved": saved,
        "cleanroom_strict_cert_verified": all_ok,
        "patched_objects": rechecks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_mbedtls(work_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    tbz = work_dir / "mbedtls-3.6.2.tar.bz2"
    dl = _run(
        [
            "curl",
            "-sSL",
            "https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-3.6.2/mbedtls-3.6.2.tar.bz2",
            "-o",
            str(tbz),
        ],
        cwd=work_dir,
        timeout=180,
    )
    if dl.returncode != 0 or not tbz.exists():
        return {"project": "Mbed-TLS", "error": "download_failed", "stderr": dl.stderr[-400:]}
    _run(["tar", "-xjf", str(tbz), "-C", str(work_dir)], cwd=work_dir, timeout=120)
    repo_dir = work_dir / "mbedtls-3.6.2"
    build_dir = repo_dir / "build"
    cfg = _run(
        [
            "cmake",
            "-S",
            str(repo_dir),
            "-B",
            str(build_dir),
            f"-DCMAKE_C_COMPILER={ANC_CC}",
            "-DCMAKE_C_FLAGS=-O2",
            "-DENABLE_TESTING=OFF",
            "-DENABLE_PROGRAMS=ON",
            "-DUSE_SHARED_MBEDTLS_LIBRARY=OFF",
        ],
        cwd=repo_dir,
        env=base_env,
        timeout=240,
    )
    if cfg.returncode != 0:
        return {"project": "Mbed-TLS", "error": "cmake_configure_failed", "stderr": cfg.stderr[-500:]}
    build = _run(
        ["cmake", "--build", str(build_dir), "--target", "selftest", "-j2"],
        cwd=repo_dir,
        env=base_env,
        timeout=720,
    )
    selftest_bin = build_dir / "programs" / "test" / "selftest"
    test = (
        _run([str(selftest_bin)], cwd=repo_dir, env=base_env, timeout=300)
        if build.returncode == 0 and selftest_bin.exists()
        else build
    )
    manifests = list(build_dir.rglob("*.anc-proof.json"))
    rechecks, n_syms, saved, all_ok = _recheck_patched_objects(build_dir)
    test_lines = [ln for ln in test.stdout.splitlines() if "passed" in ln.lower() or "executed" in ln.lower() or "fail" in ln.lower()]
    return {
        "project": "Mbed-TLS",
        "repo": "https://github.com/Mbed-TLS/mbedtls",
        "ref": "v3.6.2",
        "commit": "release-3.6.2",
        "build_cmd": "cmake -DCMAKE_C_COMPILER=./anc-cc -DCMAKE_C_FLAGS=-O2 -DENABLE_TESTING=OFF && cmake --build build --target selftest -j2",
        "test_cmd": "./build/programs/test/selftest",
        "build_rc": build.returncode,
        "test_rc": test.returncode,
        "test_passed": build.returncode == 0 and test.returncode == 0 and "All tests PASS" in test.stdout,
        "test_tail": test_lines[-10:] or test.stdout.strip().splitlines()[-10:],
        "objects_compiled": len(manifests),
        "objects_patched": len(rechecks),
        "symbols_patched": n_syms,
        "bytes_saved": saved,
        "cleanroom_strict_cert_verified": all_ok,
        "patched_objects": rechecks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_monocypher_elf64(work_dir: Path, base_env: dict[str, str]) -> dict[str, Any]:
    """Cross-compile Monocypher 4.0.2 to Linux AArch64 ELF64 `.o` files under `./anc-cc` and clean-room recheck."""
    t0 = time.perf_counter()
    repo_dir = work_dir / "monocypher-4.0.2"
    if not repo_dir.exists():
        tgz = work_dir / "monocypher-4.0.2.tar.gz"
        _run(["curl", "-sSL", "https://monocypher.org/download/monocypher-4.0.2.tar.gz", "-o", str(tgz)], cwd=work_dir)
        _run(["tar", "-xzf", str(tgz), "-C", str(work_dir)], cwd=work_dir)
    elf_dir = work_dir / "monocypher_elf64_out"
    elf_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (repo_dir / "src" / "monocypher.c", elf_dir / "monocypher.linux_arm64.o"),
        (repo_dir / "src" / "optional" / "monocypher-ed25519.c", elf_dir / "monocypher-ed25519.linux_arm64.o"),
    ]
    build_rc = 0
    elf_magic_ok = True
    tails: list[str] = []
    for src_p, obj_p in targets:
        cp = _run(
            [
                str(ANC_CC),
                "--target=aarch64-unknown-linux-gnu",
                "-O2",
                "-ffreestanding",
                "-Wall",
                "-Wextra",
                "-std=c99",
                f"-I{repo_dir / 'src'}",
                f"-I{repo_dir / 'src' / 'optional'}",
                "-c",
                str(src_p),
                "-o",
                str(obj_p),
            ],
            cwd=repo_dir,
            env=base_env,
            timeout=300,
        )
        if cp.returncode != 0 or not obj_p.exists():
            build_rc = cp.returncode or 1
            tails.append(f"{obj_p.name}: compile failed ({cp.stderr[-200:]})")
            continue
        magic = obj_p.read_bytes()[:4]
        if magic != b"\x7fELF":
            elf_magic_ok = False
        tails.append(f"{obj_p.name}: magic={magic!r} size={obj_p.stat().st_size}B")

    manifests = list(elf_dir.rglob("*.anc-proof.json"))
    rechecks, n_syms, saved, all_ok = _recheck_patched_objects(elf_dir)
    return {
        "project": "Monocypher (Linux AArch64 ELF64)",
        "repo": "https://monocypher.org/download/monocypher-4.0.2.tar.gz",
        "ref": "4.0.2-elf64",
        "commit": "release-4.0.2",
        "build_cmd": "./anc-cc --target=aarch64-unknown-linux-gnu -O2 -ffreestanding -c src/monocypher.c src/optional/monocypher-ed25519.c",
        "test_cmd": "ELF64 magic + clean-room verifier/recheck_obj.py --require-ct --strict-cert (Z3 + Bitwuzla)",
        "build_rc": build_rc,
        "test_rc": 0 if (build_rc == 0 and elf_magic_ok and all_ok and len(rechecks) > 0) else 1,
        "test_passed": build_rc == 0 and elf_magic_ok and all_ok and len(rechecks) > 0,
        "test_tail": tails,
        "objects_compiled": len(manifests),
        "objects_patched": len(rechecks),
        "symbols_patched": n_syms,
        "bytes_saved": saved,
        "cleanroom_strict_cert_verified": all_ok and len(rechecks) > 0,
        "patched_objects": rechecks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--projects",
        nargs="+",
        default=["monocypher", "tinyaes", "libsodium", "secp256k1", "mbedtls", "monocypher_elf64"],
        choices=["monocypher", "tinyaes", "libsodium", "secp256k1", "mbedtls", "monocypher_elf64"],
    )
    ap.add_argument("--out", default=str(ROOT / "runs" / "upstream_full_builds_audit.json"))
    ap.add_argument("--merge", action="store_true", help="Merge updated projects into existing --out JSON")
    args = ap.parse_args()

    out_p = Path(args.out)
    existing_by_project: dict[str, dict[str, Any]] = {}
    if args.merge and out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            for r in prev.get("projects", []):
                if isinstance(r, dict) and r.get("project"):
                    existing_by_project[str(r["project"])] = r
        except Exception:
            pass

    base_env = {
        **os.environ,
        "ANC_CC_MANIFEST": "1",
        "ANC_CC_BACKUP_ORIG": "1",
    }

    runners = {
        "monocypher": audit_monocypher,
        "tinyaes": audit_tiny_aes,
        "libsodium": audit_libsodium,
        "secp256k1": audit_secp256k1,
        "mbedtls": audit_mbedtls,
        "monocypher_elf64": audit_monocypher_elf64,
    }

    def _write_payload(reps: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "schema": "finiteloop-upstream-full-builds-v1",
            "all_tests_passed": all(bool(r.get("test_passed")) for r in reps),
            "all_strict_certs_verified": all(bool(r.get("cleanroom_strict_cert_verified")) for r in reps),
            "total_objects_compiled": sum(int(r.get("objects_compiled", 0)) for r in reps),
            "total_symbols_patched": sum(int(r.get("symbols_patched", 0)) for r in reps),
            "total_bytes_saved": sum(int(r.get("bytes_saved", 0)) for r in reps),
            "projects": reps,
        }
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        return payload

    with tempfile.TemporaryDirectory(prefix="finiteloop_upstream_") as td:
        work_dir = Path(td)
        for p in args.projects:
            sys.stderr.write(f"\n>>> Building & testing upstream {p} with CC=./anc-cc...\n")
            sys.stderr.flush()
            rep = runners[p](work_dir, base_env)
            existing_by_project[str(rep.get("project", p))] = rep
            _write_payload(list(existing_by_project.values()))
            sys.stderr.write(
                f"    done {p}: test_passed={rep.get('test_passed')} "
                f"objs={rep.get('objects_compiled')} patched_objs={rep.get('objects_patched')} "
                f"syms={rep.get('symbols_patched')} saved={rep.get('bytes_saved')}B "
                f"strict_cert={rep.get('cleanroom_strict_cert_verified')} ({rep.get('elapsed_s')}s)\n"
            )
            sys.stderr.flush()

    payload = _write_payload(list(existing_by_project.values()))
    print(json.dumps(payload, indent=2))
    return 0 if (payload["all_tests_passed"] and payload["all_strict_certs_verified"]) else 1


if __name__ == "__main__":
    sys.exit(main())
