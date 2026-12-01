#!/usr/bin/env python3
"""Atomic Experiment Harness (`autoresearch/run_experiment.py`).

Borrows the highest-leverage v2.0 patterns from `pi-autoresearch` and adapts
them natively for `finiteloop` (zero external agent/extension dependency):

  1. Single atomic run command: executes a timed `--measure-cmd`, parses
     `METRIC <k>=<v>` (or Karpathy `val_score:` stdout lines) and `TIMING start/end`
     phase spans (`longest:` bottleneck identification).
  2. Non-timed backpressure gate (`--checks-cmd`, e.g., `pytest`, Z3/Bitwuzla
     clean-room recheck, CryptoGate CT audit) distinguishing `checks_failed`
     from `crash` and `discard`.
  3. MAD-based noise guard (`|delta| / MAD`) to separate genuine metric gains
     from microarchitectural/sampling noise (`--min-mad-z`, `--keep-on-tie`).
  4. Persistent `.auto/log.jsonl` + `.auto/best_state.json` learning ledger
     preserved even when code edits are reverted (`--git-revert-on-discard`),
     plus compact `--resume-summary` for clean `<150k`-token session handoffs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

METRIC_RE = re.compile(r"^METRIC\s+([A-Za-z0-9_.-]+)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
KARPATHY_VAL_RE = re.compile(r"^(val_[a-z0-9_]+):\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
TIMING_RE = re.compile(r"^TIMING\s+(start|end)\s+([A-Za-z0-9_.:-]+)(?:\s+([-+]?\d+(?:\.\d+)?))?\s*$")


def parse_metrics_and_timings(stdout: str) -> tuple[dict[str, float], dict[str, float], str | None]:
    """Parse `METRIC k=v`, Karpathy `val_*: v`, and `TIMING start/end <phase>` lines."""
    metrics: dict[str, float] = {}
    starts: dict[str, float] = {}
    phase_sec: dict[str, float] = {}

    for line in stdout.splitlines():
        s = line.strip()
        m = METRIC_RE.match(s)
        if m:
            metrics[m.group(1)] = float(m.group(2))
            continue
        k = KARPATHY_VAL_RE.match(s)
        if k:
            metrics[k.group(1)] = float(k.group(2))
            continue
        t = TIMING_RE.match(s)
        if t:
            kind, phase, ts_str = t.group(1), t.group(2), t.group(3)
            ts = float(ts_str) if ts_str is not None else time.perf_counter()
            if kind == "start":
                starts[phase] = ts
            elif kind == "end" and phase in starts:
                dur = max(0.0, ts - starts.pop(phase))
                phase_sec[phase] = round(phase_sec.get(phase, 0.0) + dur, 4)

    longest = max(phase_sec, key=lambda p: phase_sec[p]) if phase_sec else None
    return metrics, phase_sec, longest


def compute_mad(values: list[float]) -> float:
    """Compute Median Absolute Deviation (MAD) over historical metric observations."""
    if len(values) < 2:
        return 0.0
    med = statistics.median(values)
    devs = [abs(v - med) for v in values]
    return float(statistics.median(devs))


def decide_outcome(
    *,
    measure_rc: int,
    checks_rc: int | None,
    primary_value: float | None,
    best_value: float | None,
    higher_is_better: bool,
    keep_on_tie: bool,
    history_values: list[float],
    min_mad_z: float,
) -> tuple[str, dict[str, Any]]:
    """Deterministically classify an experiment into keep / discard / checks_failed / crash."""
    if measure_rc != 0 or primary_value is None or math.isnan(primary_value) or math.isinf(primary_value):
        return "crash", {"delta": None, "mad": compute_mad(history_values), "mad_z": None, "noise_guarded": False}

    if checks_rc is not None and checks_rc != 0:
        return "checks_failed", {"delta": None, "mad": compute_mad(history_values), "mad_z": None, "noise_guarded": False}

    mad = compute_mad(history_values)
    if best_value is None:
        return "keep", {"delta": 0.0, "mad": round(mad, 6), "mad_z": None, "noise_guarded": False}

    delta = (primary_value - best_value) if higher_is_better else (best_value - primary_value)
    mad_z = (abs(delta) / mad) if mad > 1e-12 else None

    if delta > 0.0:
        if min_mad_z > 0.0 and mad_z is not None and mad_z < min_mad_z:
            return "discard_noise", {
                "delta": round(delta, 6),
                "mad": round(mad, 6),
                "mad_z": round(mad_z, 3),
                "noise_guarded": True,
            }
        return "keep", {
            "delta": round(delta, 6),
            "mad": round(mad, 6),
            "mad_z": round(mad_z, 3) if mad_z is not None else None,
            "noise_guarded": False,
        }

    if delta == 0.0 and keep_on_tie:
        return "keep", {
            "delta": 0.0,
            "mad": round(mad, 6),
            "mad_z": 0.0 if mad_z is not None else None,
            "noise_guarded": False,
        }

    return "discard", {
        "delta": round(delta, 6),
        "mad": round(mad, 6),
        "mad_z": round(mad_z, 3) if mad_z is not None else None,
        "noise_guarded": False,
    }


def load_ledger(state_dir: Path) -> list[dict[str, Any]]:
    log_p = state_dir / "log.jsonl"
    if not log_p.exists():
        return []
    entries: list[dict[str, Any]] = []
    for ln in log_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            entries.append(json.loads(ln))
    return entries


def format_resume_summary(state_dir: Path, *, max_recent: int = 8) -> str:
    """Emit a compact, deterministic resume contract for fresh `<150k`-token sessions."""
    entries = load_ledger(state_dir)
    best_p = state_dir / "best_state.json"
    best = json.loads(best_p.read_text(encoding="utf-8")) if best_p.exists() else {}
    lines = [
        f"# Autoresearch Resume Summary (`{state_dir}`)",
        f"- Total experiments: {len(entries)}",
        f"- Best metric: `{best.get('metric_name')}` = `{best.get('best_value')}` (exp `{best.get('exp_id')}`)",
        "- Recent runs:",
    ]
    for e in entries[-max_recent:]:
        lines.append(
            f"  - `{e['exp_id']}` [{e['status']}] {e['metric_name']}={e['primary_value']} "
            f"longest={e.get('longest_phase')} — {e.get('hypothesis', '')}"
        )
    return "\n".join(lines)


def run_experiment(
    *,
    measure_cmd: str,
    checks_cmd: str | None,
    metric_name: str,
    hypothesis: str,
    state_dir: Path,
    workdir: Path,
    higher_is_better: bool = True,
    keep_on_tie: bool = False,
    min_mad_z: float = 0.0,
    timeout_s: int = 600,
    git_commit_on_keep: bool = False,
    git_revert_on_discard: bool = False,
) -> dict[str, Any]:
    """Execute one atomic experiment cycle and append to `<state_dir>/log.jsonl`."""
    state_dir.mkdir(parents=True, exist_ok=True)
    history = load_ledger(state_dir)
    exp_id = f"exp_{len(history) + 1:04d}"

    best_p = state_dir / "best_state.json"
    best_state = json.loads(best_p.read_text(encoding="utf-8")) if best_p.exists() else {}
    best_val: float | None = best_state.get("best_value") if best_state.get("metric_name") == metric_name else None
    hist_vals = [
        float(e["primary_value"])
        for e in history
        if e.get("metric_name") == metric_name and isinstance(e.get("primary_value"), (int, float))
    ]

    # 1. Timed measurement phase
    t0 = time.perf_counter()
    try:
        pm = subprocess.run(
            measure_cmd,
            shell=True,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        measure_rc = pm.returncode
        measure_out = pm.stdout
        measure_err = pm.stderr
    except subprocess.TimeoutExpired:
        measure_rc = -1
        measure_out = ""
        measure_err = f"measure_timeout:{timeout_s}s"
    measure_sec = round(time.perf_counter() - t0, 3)

    metrics, timings, longest_phase = parse_metrics_and_timings(measure_out)
    primary_val = metrics.get(metric_name)

    # 2. Non-timed backpressure checks (only if measurement succeeded!)
    checks_rc: int | None = None
    checks_sec = 0.0
    checks_tail = ""
    if checks_cmd and measure_rc == 0 and primary_val is not None:
        tc = time.perf_counter()
        try:
            pc = subprocess.run(
                checks_cmd,
                shell=True,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            checks_rc = pc.returncode
            checks_tail = ((pc.stdout or "") + "\n" + (pc.stderr or "")).strip()[-400:]
        except subprocess.TimeoutExpired:
            checks_rc = -1
            checks_tail = f"checks_timeout:{timeout_s}s"
        checks_sec = round(time.perf_counter() - tc, 3)

    status, stats = decide_outcome(
        measure_rc=measure_rc,
        checks_rc=checks_rc,
        primary_value=primary_val,
        best_value=best_val,
        higher_is_better=higher_is_better,
        keep_on_tie=keep_on_tie,
        history_values=hist_vals,
        min_mad_z=min_mad_z,
    )

    # 3. Optional atomic git action (never touches `.auto/` ledger)
    git_action = "none"
    if status == "keep":
        best_p.write_text(
            json.dumps(
                {
                    "exp_id": exp_id,
                    "metric_name": metric_name,
                    "best_value": primary_val,
                    "hypothesis": hypothesis,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if git_commit_on_keep:
            # Stage tracked changes excluding state_dir
            subprocess.run(["git", "add", "-u"], cwd=str(workdir), check=False)
            c = subprocess.run(
                ["git", "commit", "-m", f"autoresearch({exp_id}): {hypothesis} ({metric_name}={primary_val})"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
            )
            git_action = "committed" if c.returncode == 0 else "commit_skipped"
    elif git_revert_on_discard:
        # Revert tracked working-tree changes while preserving `.auto/` ledger
        r = subprocess.run(["git", "checkout", "--", "."], cwd=str(workdir), capture_output=True, text=True)
        git_action = "reverted" if r.returncode == 0 else "revert_failed"

    record = {
        "exp_id": exp_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "hypothesis": hypothesis,
        "metric_name": metric_name,
        "primary_value": primary_val,
        "best_before": best_val,
        "best_after": primary_val if status == "keep" else best_val,
        "metrics": metrics,
        "delta": stats["delta"],
        "mad": stats["mad"],
        "mad_z": stats["mad_z"],
        "noise_guarded": stats["noise_guarded"],
        "measure_rc": measure_rc,
        "measure_sec": measure_sec,
        "checks_rc": checks_rc,
        "checks_sec": checks_sec,
        "timings_sec": timings,
        "longest_phase": longest_phase,
        "git_action": git_action,
        "checks_tail": checks_tail if checks_rc not in (None, 0) else "",
        "measure_err_tail": measure_err.strip()[-300:] if measure_rc != 0 else "",
    }
    with (state_dir / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description="Atomic experiment harness with formal checks gate & MAD noise guard.")
    ap.add_argument("--measure-cmd", default="", help="Shell command emitting `METRIC <k>=<v>` or `val_score: <v>`")
    ap.add_argument("--checks-cmd", default=None, help="Optional non-timed backpressure check command (pytest/Z3/CT)")
    ap.add_argument("--metric", default="val_score", help="Primary scalar metric name")
    ap.add_argument("--hypothesis", default="experiment", help="Short hypothesis description logged in .auto/log.jsonl")
    ap.add_argument("--state-dir", type=Path, default=Path(".auto"), help="Persistent ledger directory")
    ap.add_argument("--workdir", type=Path, default=Path("."), help="Working directory for commands")
    ap.add_argument("--lower-is-better", action="store_true", help="Minimize primary metric instead of maximizing")
    ap.add_argument("--keep-on-tie", action="store_true", help="Keep equal metric values")
    ap.add_argument("--min-mad-z", type=float, default=0.0, help="Require |delta|/MAD >= threshold to keep")
    ap.add_argument("--timeout", type=int, default=600, help="Per-command timeout in seconds")
    ap.add_argument("--git-commit-on-keep", action="store_true")
    ap.add_argument("--git-revert-on-discard", action="store_true")
    ap.add_argument("--resume-summary", action="store_true", help="Print compact resume contract and exit")
    ap.add_argument("--json", action="store_true", help="Emit strict JSON result")
    args = ap.parse_args()

    if args.resume_summary:
        print(format_resume_summary(args.state_dir))
        return 0
    if not args.measure_cmd:
        ap.error("--measure-cmd is required unless --resume-summary is set")

    rec = run_experiment(
        measure_cmd=args.measure_cmd,
        checks_cmd=args.checks_cmd,
        metric_name=args.metric,
        hypothesis=args.hypothesis,
        state_dir=args.state_dir,
        workdir=args.workdir,
        higher_is_better=not args.lower_is_better,
        keep_on_tie=args.keep_on_tie,
        min_mad_z=args.min_mad_z,
        timeout_s=args.timeout,
        git_commit_on_keep=args.git_commit_on_keep,
        git_revert_on_discard=args.git_revert_on_discard,
    )
    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        print(
            f"[{rec['exp_id']}] status={rec['status']} {rec['metric_name']}={rec['primary_value']} "
            f"(delta={rec['delta']}, mad_z={rec['mad_z']}, longest={rec['longest_phase']}, git={rec['git_action']})"
        )
    return 0 if rec["status"] == "keep" else 2


if __name__ == "__main__":
    raise SystemExit(main())
