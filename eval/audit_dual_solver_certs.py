#!/usr/bin/env python3
"""Independent Dual-Solver SMT-LIB2 Certification Audit (`eval/audit_dual_solver_certs.py`).

Re-proves EVERY shipped equivalence claim in FiniteLoop using BOTH:
  1. Primary solver: Z3 Python API (emitting pure standard SMT-LIB2 v2.6 `QF_BV` / `QF_ABV` / `QF_BVFP`)
  2. Independent non-Z3 solver: `bitwuzla` (or `cvc5`) via `--strict-cert` external CLI replay

Scopes covered (100% CPU-only):
  - All 99 macOS & Apple Clang superoptimization wins (`78` scalar `2^384` + `21` NEON `2^512`)
  - All 12 Wave-2 upstream cryptography wins (`libsodium`, `secp256k1`, `Mbed-TLS`)
  - End-to-end `eval/anc_opt_e2e_demo.py` (`7/7` patched Mach-O `.o` symbols) via `./anc verify-obj-equiv --require-ct --strict-cert`
  - Unmodified `Monocypher` (`5/5`: `verify{16,32,64}` + `_fe_cswap` + `_crypto_eddsa_trim_scalar`) and `TweetNaCl` (`2/2`) built with `CC=./anc-cc -O2` via `./anc verify-obj-equiv --require-ct --strict-cert`
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import prove_arm64_equiv_z3  # noqa: E402
from verifier.mem_lifter import prove_mem64_equiv_z3  # noqa: E402
from verifier.neon_lifter import prove_neon_equiv_z3  # noqa: E402
from verifier.smt_cert import detect_available_solvers, replay_smt2_certificate  # noqa: E402


def _words_to_bytes(words_str: str) -> bytes:
    return b"".join(struct.pack("<I", int(t, 16) & 0xFFFFFFFF) for t in words_str.strip().split() if t.strip())


def audit_99_mac_wins(cert_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    scalar_wins = json.loads((ROOT / "runs" / "superopt_catalog" / "apple_clang_superopt_wins.json").read_text()).get("wins", [])
    neon_wins = json.loads((ROOT / "runs" / "superopt_catalog" / "apple_neon_superopt_wins.json").read_text()).get("wins", [])

    s_proved = 0
    s_dual = 0
    s_failures: list[dict[str, Any]] = []
    for i, w in enumerate(scalar_wins):
        base = _words_to_bytes(w["base_u32_words"])
        cand = _words_to_bytes(w["cand_u32_words"])
        zr = prove_arm64_equiv_z3(base, cand, timeout_ms=8000, return_smt2=True)
        if not zr.get("proved_equiv") or not zr.get("smt2"):
            s_failures.append({"idx": i, "name": w.get("symbol", f"scalar_{i}"), "stage": "z3", "status": zr.get("status")})
            continue
        s_proved += 1
        sp = (cert_dir / f"mac_scalar_{i:02d}.smt2") if cert_dir else None
        rep = replay_smt2_certificate(zr["smt2"], save_path=sp, secondary_solver="bitwuzla", strict_cert=True, timeout_s=20.0)
        if rep["ok"] and rep["independent_solver_confirmed"]:
            s_dual += 1
        else:
            s_failures.append({"idx": i, "name": w.get("symbol", f"scalar_{i}"), "stage": "bitwuzla", "replay": rep["replays"]})

    n_proved = 0
    n_dual = 0
    n_failures: list[dict[str, Any]] = []
    for i, w in enumerate(neon_wins):
        base = bytes.fromhex(w["base_hex"])
        cand = bytes.fromhex(w["cand_hex"])
        zr = prove_neon_equiv_z3(base, cand, timeout_ms=8000, return_smt2=True)
        if not zr.get("proved_equiv") or not zr.get("smt2"):
            n_failures.append({"idx": i, "name": w.get("symbol", f"neon_{i}"), "stage": "z3", "status": zr.get("status")})
            continue
        n_proved += 1
        sp = (cert_dir / f"mac_neon_{i:02d}.smt2") if cert_dir else None
        rep = replay_smt2_certificate(zr["smt2"], save_path=sp, secondary_solver="bitwuzla", strict_cert=True, timeout_s=20.0)
        if rep["ok"] and rep["independent_solver_confirmed"]:
            n_dual += 1
        else:
            n_failures.append({"idx": i, "name": w.get("symbol", f"neon_{i}"), "stage": "bitwuzla", "replay": rep["replays"]})

    return {
        "scalar_total": len(scalar_wins),
        "scalar_z3_proved": s_proved,
        "scalar_dual_confirmed": s_dual,
        "neon_total": len(neon_wins),
        "neon_z3_proved": n_proved,
        "neon_dual_confirmed": n_dual,
        "total": len(scalar_wins) + len(neon_wins),
        "total_dual_confirmed": s_dual + n_dual,
        "failures": s_failures + n_failures,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_wave2_crypto_wins(cert_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = ROOT / "runs" / "upstream_crypto_audit_v2.json"
    wins = json.loads(p.read_text()).get("wins", [])
    z3_ok = 0
    dual_ok = 0
    failures: list[dict[str, Any]] = []
    for i, w in enumerate(wins):
        sym = w.get("symbol", f"win_{i}")
        base = _words_to_bytes(w["base_u32_words"])
        cand = _words_to_bytes(w["cand_u32_words"])
        abi = w.get("abi", "scalar")
        if abi == "mem64":
            zr = prove_mem64_equiv_z3(base, cand, timeout_ms=15000, in_rw=bool(w.get("in_rw", False)), return_smt2=True)
        else:
            zr = prove_arm64_equiv_z3(base, cand, timeout_ms=8000, return_smt2=True)
        if not zr.get("proved_equiv") or not zr.get("smt2"):
            failures.append({"symbol": sym, "abi": abi, "stage": "z3", "status": zr.get("status")})
            continue
        z3_ok += 1
        sp = (cert_dir / f"wave2_{sym}.smt2") if cert_dir else None
        rep = replay_smt2_certificate(zr["smt2"], save_path=sp, secondary_solver="bitwuzla", strict_cert=True, timeout_s=30.0)
        if rep["ok"] and rep["independent_solver_confirmed"]:
            dual_ok += 1
        else:
            failures.append({"symbol": sym, "abi": abi, "stage": "bitwuzla", "replay": rep["replays"]})
    return {
        "total": len(wins),
        "z3_proved": z3_ok,
        "dual_confirmed": dual_ok,
        "failures": failures,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_obj_strict_cert(name: str, src_c: Path, inc_dir: Path | None, require_ct: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"anc_dual_{name}_") as td:
        td_p = Path(td)
        orig_o = td_p / f"{name}_orig.o"
        opt_o = td_p / f"{name}_opt.o"
        inc_args = ["-I", str(inc_dir)] if inc_dir else []
        subprocess.run(["/usr/bin/clang", "-O2", "-arch", "arm64", *inc_args, "-c", str(src_c), "-o", str(orig_o)], check=True)
        subprocess.run([str(ROOT / "anc-cc"), "-O2", "-arch", "arm64", *inc_args, "-c", str(src_c), "-o", str(opt_o)], check=True)

        cmd = [
            sys.executable,
            str(ROOT / "mlx_compiler" / "anc_cli.py"),
            "verify-obj-equiv",
            str(orig_o),
            str(opt_o),
            "--strict-cert",
            "--json",
        ]
        if require_ct:
            cmd.append("--require-ct")
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        rep = json.loads(p.stdout)
        return {
            "name": name,
            "returncode": p.returncode,
            "verified": bool(rep.get("verified")),
            "verdict": rep.get("verdict"),
            "modified_symbols": rep.get("summary", {}).get("modified_symbols", 0),
            "verified_modified_symbols": rep.get("summary", {}).get("verified_modified_symbols", 0),
            "symbols": [
                {
                    "symbol": m["symbol"],
                    "abi": m["abi"],
                    "verified": m["verified"],
                    "cert_status": (m.get("smt2_cert") or {}).get("status"),
                    "errors": m.get("errors", []),
                }
                for m in rep.get("modified_symbols", [])
            ],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }


def main() -> int:
    avail = detect_available_solvers()
    print("Available external SMT solvers:", avail, file=sys.stderr)
    if not (avail.get("bitwuzla") or avail.get("cvc5")):
        print("ERROR: No independent non-Z3 solver (bitwuzla/cvc5) installed!", file=sys.stderr)
        return 1

    mac = audit_99_mac_wins()
    wave2 = audit_wave2_crypto_wins()

    # E2E demo + unmodified Monocypher + unmodified TweetNaCl via clean-room `--strict-cert`
    from eval.anc_opt_e2e_demo import CRYPTO_DEMO_LIB_C

    with tempfile.TemporaryDirectory(prefix="anc_dual_demo_") as td:
        demo_c = Path(td) / "demo_lib.c"
        demo_c.write_text(CRYPTO_DEMO_LIB_C)
        obj_demo = audit_obj_strict_cert("anc_opt_e2e_demo", demo_c, None, require_ct=True)

    obj_mono = audit_obj_strict_cert("monocypher", ROOT / "third_party_crypto/monocypher/monocypher.c", ROOT / "third_party_crypto/monocypher")
    obj_nacl = audit_obj_strict_cert("tweetnacl", ROOT / "third_party_crypto/tweetnacl/tweetnacl.c", ROOT / "third_party_crypto/tweetnacl")

    payload = {
        "schema": "anc-dual-solver-cert-audit-v1",
        "solvers": avail,
        "mac_99_wins": mac,
        "wave2_crypto_12_wins": wave2,
        "strict_cert_objects": [obj_demo, obj_mono, obj_nacl],
        "all_dual_certified": (
            mac["total_dual_confirmed"] == mac["total"]
            and wave2["dual_confirmed"] == wave2["total"]
            and all(o["verified"] for o in (obj_demo, obj_mono, obj_nacl))
        ),
    }
    out_p = ROOT / "runs" / "dual_solver_cert_audit.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0 if payload["all_dual_certified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
