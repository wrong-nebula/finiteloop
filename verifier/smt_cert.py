"""Portable SMT-LIB2 Certificate Exporter & Dual-Solver Replay (`verifier/smt_cert.py`).

Modeled on Palomar's `enable_nanoda: true` independent-kernel replay pattern:
  - Exports the exact `QF_BV` / `QF_ABV` / `QF_FPBV` proof obligation emitted by Z3
    to a standalone `.smt2` file with a SHA-256 digest.
  - Replays the `.smt2` certificate in an isolated external subprocess using:
      1. Clean-room `z3 -smt2` CLI binary (if installed), AND/OR
      2. An independent second SMT solver (`bitwuzla` or `cvc5`, if installed).
  - In `--strict-cert` mode, requires an independent non-Z3 solver (`bitwuzla` or `cvc5`)
    to confirm `unsat`; otherwise reports exact replay provenance honestly.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

INDEPENDENT_SOLVERS = ("bitwuzla", "cvc5")


def detect_available_solvers() -> dict[str, str | None]:
    """Discover locally installed external SMT-LIB2 solver binaries."""
    return {
        "bitwuzla": shutil.which("bitwuzla"),
        "cvc5": shutil.which("cvc5"),
        "z3_cli": shutil.which("z3"),
    }


def _run_solver_cli(solver_name: str, bin_path: str, smt2_path: Path, timeout_s: float = 15.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    if solver_name == "bitwuzla":
        cmd = [bin_path, str(smt2_path)]
    elif solver_name == "cvc5":
        cmd = [bin_path, "--lang=smt2", str(smt2_path)]
    else:
        cmd = [bin_path, "-smt2", str(smt2_path)]
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        lines = [ln.strip().lower() for ln in p.stdout.splitlines() if ln.strip()]
        verdict = lines[0] if lines else "empty"
        if verdict not in ("unsat", "sat", "unknown"):
            # Search stdout lines for exact unsat/sat token
            for tok in ("unsat", "sat", "unknown"):
                if tok in lines:
                    verdict = tok
                    break
        return {
            "solver": solver_name,
            "binary": bin_path,
            "verdict": verdict,
            "confirmed_unsat": verdict == "unsat" and p.returncode == 0,
            "returncode": p.returncode,
            "elapsed_ms": elapsed_ms,
            "stderr": p.stderr.strip()[:240] if p.stderr else "",
        }
    except subprocess.TimeoutExpired:
        return {
            "solver": solver_name,
            "binary": bin_path,
            "verdict": "timeout",
            "confirmed_unsat": False,
            "returncode": -1,
            "elapsed_ms": round(timeout_s * 1000.0, 2),
            "stderr": "timeout",
        }


def replay_smt2_certificate(
    smt2_text: str,
    save_path: Path | None = None,
    secondary_solver: str = "auto",
    strict_cert: bool = False,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Write (if requested) and externally replay an SMT-LIB2 certificate.

    Args:
      smt2_text: Complete SMT-LIB2 v2.6 script ending in `(check-sat)`.
      save_path: Optional path to persist the `.smt2` certificate artifact.
      secondary_solver: `"auto"` (use bitwuzla/cvc5 if installed, plus z3_cli), `"bitwuzla"`, `"cvc5"`, `"z3_cli"`, or `"none"`.
      strict_cert: If True, require at least one independent non-Z3 solver (`bitwuzla` or `cvc5`) to return `unsat`.
    """
    normalized = smt2_text.strip()
    if "(check-sat)" not in normalized:
        normalized = normalized + "\n(check-sat)\n"
    else:
        normalized = normalized + "\n"

    sha256 = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    avail = detect_available_solvers()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(normalized)
        cert_file = save_path
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="anc_smt_cert_")
        cert_file = Path(tmp_ctx.name) / "cert.smt2"
        cert_file.write_text(normalized)

    replays: list[dict[str, Any]] = []
    try:
        if secondary_solver == "none":
            targets: list[str] = []
        elif secondary_solver == "auto":
            targets = [s for s in ("bitwuzla", "cvc5", "z3_cli") if avail.get(s)]
        else:
            targets = [secondary_solver] if avail.get(secondary_solver) else []

        for name in targets:
            bp = avail.get(name)
            if bp:
                replays.append(_run_solver_cli(name, bp, cert_file, timeout_s=timeout_s))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    independent_confirmed = any(r["solver"] in INDEPENDENT_SOLVERS and r["confirmed_unsat"] for r in replays)
    cli_confirmed = any(r["confirmed_unsat"] for r in replays)
    any_sat_disagreement = any(r["verdict"] == "sat" for r in replays)

    ok = (not any_sat_disagreement) and (independent_confirmed if strict_cert else (cli_confirmed or secondary_solver == "none" or not replays))
    if strict_cert and not independent_confirmed:
        status = "strict_cert_missing_independent_solver" if not any(avail.get(s) for s in INDEPENDENT_SOLVERS) else "strict_cert_replay_failed"
    elif any_sat_disagreement:
        status = "SOLVER_DISAGREEMENT_SAT"
    elif independent_confirmed:
        status = "dual_solver_unsat_confirmed"
    elif cli_confirmed:
        status = "z3_cli_cleanroom_unsat_confirmed"
    else:
        status = "certificate_exported_no_cli_solver"

    return {
        "ok": ok,
        "status": status,
        "strict_cert": strict_cert,
        "smt2_sha256": sha256,
        "smt2_bytes": len(normalized.encode("utf-8")),
        "saved_path": str(save_path) if save_path is not None else None,
        "available_external_solvers": {k: bool(v) for k, v in avail.items()},
        "independent_solver_confirmed": independent_confirmed,
        "replays": replays,
    }
