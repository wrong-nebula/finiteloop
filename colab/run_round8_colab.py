#!/usr/bin/env python3
"""Colab GPU Orchestrator for Round 8 (`exp70`: Surgical `PATCH` SFT + Staged Z3 GRPO).

Run remotely via:
  colab exec -s anc-r8-exp70 --timeout 0 -f colab/run_round8_colab.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

WORK_DIR = Path("/content/r8")
BUNDLE = Path("/content/round8_exp70_bundle.tar.gz")
OUT_DIR = WORK_DIR / "runs_r8_exp70"
RESULTS_TAR = Path("/content/r8_exp70_results.tar.gz")


def main() -> None:
    t_start = time.time()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[r8-colab] GPU={gpu} ({vram_gb:.1f} GB VRAM)", flush=True)

    if not (WORK_DIR / "data" / "round8_exp70" / "train_patch_sft.jsonl").exists():
        assert BUNDLE.exists(), f"Missing bundle: {BUNDLE}"
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE, "r:gz") as tar:
            tar.extractall(WORK_DIR, filter="data")
        (WORK_DIR / "mlx_compiler" / "__init__.py").touch()
        (WORK_DIR / "verifier" / "__init__.py").touch()

    try:
        import capstone, trl, peft, z3  # noqa: F401
        print(f"[r8-colab] Deps ready (trl={trl.__version__}, peft={peft.__version__}, capstone={capstone.__version__})", flush=True)
    except ImportError:
        print("[r8-colab] Installing dependencies (trl, peft, z3-solver, datasets, accelerate, safetensors, capstone)...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "trl",
                "peft",
                "z3-solver",
                "datasets",
                "accelerate",
                "safetensors",
                "capstone",
            ]
        )

    # Verify staged Z3 reward oracle before spending GPU cycles
    print("[r8-colab] Running CPU dry-run reward check...", flush=True)
    dry = subprocess.run(
        [sys.executable, str(WORK_DIR / "colab" / "train_round8_exp70_grpo.py"), "--dry-run-reward"],
        cwd=str(WORK_DIR),
        capture_output=True,
        text=True,
    )
    if dry.returncode != 0:
        print("[r8-colab] DRY RUN FAILED:\nSTDOUT:\n" + dry.stdout + "\nSTDERR:\n" + dry.stderr, flush=True)
        raise RuntimeError(f"--dry-run-reward failed with exit code {dry.returncode}")
    print("[r8-colab] Dry-run Z3 reward PASS!", flush=True)

    # Auto-adapt batch sizes for VRAM tier (L4 24GB / A100 40GB+ / T4 15GB)
    if vram_gb >= 35.0:
        sft_bs, sft_ga, grpo_bs, grpo_ga, grpo_ng, eval_bs = 32, 1, 8, 1, 8, 32
    elif vram_gb >= 20.0:
        sft_bs, sft_ga, grpo_bs, grpo_ga, grpo_ng, eval_bs = 16, 2, 4, 2, 8, 24
    else:
        sft_bs, sft_ga, grpo_bs, grpo_ga, grpo_ng, eval_bs = 8, 4, 2, 4, 6, 16

    warm_adapter = WORK_DIR / "runs" / "round6_t4" / "exp52_r6_x86_warm_dsc_ct_grpo" / "adapter"
    cmd = [
        sys.executable,
        str(WORK_DIR / "colab" / "train_round8_exp70_grpo.py"),
        "--data-dir", str(WORK_DIR / "data" / "round8_exp70"),
        "--out-dir", str(OUT_DIR),
        "--base-model", "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "--lora-r", "64",
        "--sft-epochs", "2.0",
        "--sft-batch-size", str(sft_bs),
        "--sft-grad-accum", str(sft_ga),
        "--sft-lr", "2.5e-4",
        "--grpo-steps", "75",
        "--grpo-batch-size", str(grpo_bs),
        "--grpo-grad-accum", str(grpo_ga),
        "--grpo-num-generations", str(grpo_ng),
        "--grpo-lr", "1e-5",
        "--grpo-beta", "0.03",
        "--eval-n", "8",
        "--eval-batch-size", str(eval_bs),
    ]
    if warm_adapter.exists():
        cmd += ["--warm-merge-adapter", str(warm_adapter)]
    if (OUT_DIR / "stage1_sft_adapter" / "adapter_model.safetensors").exists():
        cmd += ["--resume-stage1"]

    print("[r8-colab] Launching:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    proc = subprocess.Popen(
        cmd,
        cwd=str(WORK_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"train_round8_exp70_grpo.py exited with code {rc}")

    # Package adapters + reports + eval JSONLs (skip intermediate GRPO checkpoints to keep download crisp)
    keep = [
        "exp70_report.json",
        "stage1_sft_adapter",
        "exp70_r8_surgical_patch_grpo",
        "eval_sft_val_patch.jsonl",
        "eval_sft_onpolicy_exp52.jsonl",
        "eval_sft_upstream_crypto.jsonl",
        "eval_grpo_val_patch.jsonl",
        "eval_grpo_onpolicy_exp52.jsonl",
        "eval_grpo_upstream_crypto.jsonl",
    ]
    with tarfile.open(RESULTS_TAR, "w:gz") as tar:
        for rel in keep:
            p = OUT_DIR / rel
            if p.exists():
                tar.add(p, arcname=rel)

    size_mb = RESULTS_TAR.stat().st_size / (1024 * 1024)
    print(f"[r8-colab] DONE in {time.time() - t_start:.1f}s -> {RESULTS_TAR} ({size_mb:.2f} MB)", flush=True)
    rep_path = OUT_DIR / "exp70_report.json"
    if rep_path.exists():
        print("[r8-colab] SUMMARY:", json.dumps(json.loads(rep_path.read_text()), indent=2), flush=True)


if __name__ == "__main__":
    main()
