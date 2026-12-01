#!/usr/bin/env python3
"""Colab GPU Orchestrator for `exp90`: Stage 2.5 Verified-DPO + Stage 3 Solved-Only GRPO RLVR.

Runs end-to-end on a Colab NVIDIA L4 / A100 / T4 runtime without requiring any
local Apple Silicon GPU load:
  1. Ensures the `finiteloop` repository & Python dependencies (`torch`,
     `transformers`, `peft`, `trl`, `z3-solver`, `capstone`, `pytest`) exist.
  2. Builds/verifies the zero-leakage Z3-proved DPO dataset (`514` train / `41` val).
  3. Launches `bash autoresearch/run_exp90_dpo_grpo.sh gpu` under `run_experiment.py`
     against the immutable `val_score` evaluator.
  4. Archives the resulting LoRA adapter + experiment ledger to `/content/exp90_results.tar.gz`.

Usage (Colab / remote CUDA):
  python3 colab/run_exp90_colab.py --time-budget-sec 1800
  # or via colab-cli:
  colab exec -s finiteloop-exp90 --timeout 0 -f colab/run_exp90_colab.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_URL = "https://github.com/wrong-nebula/finiteloop.git"
DEFAULT_WORK_DIR = Path("/content/finiteloop")
RESULTS_TAR = Path("/content/exp90_results.tar.gz")


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[exp90-colab] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _ensure_repo(work_dir: Path) -> Path:
    here = Path(__file__).resolve().parent.parent
    if (here / "autoresearch" / "run_exp90_dpo_grpo.sh").exists():
        return here
    if not (work_dir / ".git").exists():
        _run(["git", "clone", "--depth", "1", REPO_URL, str(work_dir)])
    return work_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--time-budget-sec", type=int, default=1800)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--dpo-frac", default="0.35")
    ap.add_argument("--dpo-beta", default="0.10")
    ap.add_argument("--dpo-lr", default="2e-5")
    ap.add_argument("--grpo-lr", default="3e-5")
    ap.add_argument("--grpo-g", default="4")
    ap.add_argument("--skip-pip", action="store_true")
    ap.add_argument("--out-tar", type=Path, default=RESULTS_TAR)
    args = ap.parse_args()

    t0 = time.time()
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
    except Exception:
        gpu, vram = "unknown", 0.0
    print(f"[exp90-colab] Device={gpu} ({vram:.1f} GB VRAM)", flush=True)

    repo = _ensure_repo(args.work_dir)

    if not args.skip_pip:
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "transformers>=4.46",
                "peft>=0.13",
                "trl>=0.12",
                "accelerate",
                "datasets",
                "z3-solver",
                "capstone",
                "pytest",
            ],
            cwd=repo,
        )

    # Ensure zero-leakage DPO dataset exists before training
    dpo_path = repo / "data" / "verified_brevity_dpo.jsonl"
    if not dpo_path.exists():
        _run([sys.executable, "pipeline/build_verified_dpo.py", "--max-train-diff", "6000", "--json"], cwd=repo)

    env = os.environ.copy()
    env.update(
        {
            "ANC_MODEL": args.model,
            "TIME_BUDGET_SEC": str(args.time_budget_sec),
            "ANC_DPO_FRAC": str(args.dpo_frac),
            "ANC_DPO_BETA": str(args.dpo_beta),
            "ANC_DPO_LR": str(args.dpo_lr),
            "ANC_GRPO_LR": str(args.grpo_lr),
            "ANC_GRPO_G": str(args.grpo_g),
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    _run(["bash", "autoresearch/run_exp90_dpo_grpo.sh", "gpu"], cwd=repo, env=env)

    # Archive adapter + experiment ledger
    args.out_tar.parent.mkdir(parents=True, exist_ok=True)
    to_pack = [
        repo / "runs" / "exp90_dpo_grpo",
        repo / ".autoresearch",
        repo / "data" / "verified_brevity_dpo_stats.json",
    ]
    with tarfile.open(args.out_tar, "w:gz") as tf:
        for p in to_pack:
            if p.exists():
                tf.add(p, arcname=str(p.relative_to(repo)))

    elapsed = round(time.time() - t0, 1)
    print(f"[exp90-colab] Done in {elapsed}s -> {args.out_tar}", flush=True)


if __name__ == "__main__":
    main()
