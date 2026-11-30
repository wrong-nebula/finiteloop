#!/usr/bin/env python3
"""Remote Colab L4 runner for Round 8.5 (`exp71`): Multi-Scale Null-Space SFT + Dark-Memory GRPO."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_DIR = Path("/content/r8")
BUNDLE = Path("/content/r85_bundle.tar.gz")
OUT_DIR = WORK_DIR / "runs_r85_exp71"
RESULT_TAR = Path("/content/r85_exp71_results.tar.gz")


def main() -> None:
    t0 = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"[r85-colab] GPU={gpu} ({vram_gb:.1f} GB VRAM)", flush=True)

    if BUNDLE.exists():
        print(f"[r85-colab] Extracting {BUNDLE} into {WORK_DIR}...", flush=True)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE, "r:gz") as tar:
            tar.extractall(WORK_DIR, filter="data")

    try:
        import capstone, peft, trl, z3  # noqa: F401
        print(f"[r85-colab] Deps ready (trl={trl.__version__}, peft={peft.__version__}, capstone={capstone.__version__})", flush=True)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "trl", "peft", "z3-solver", "datasets", "accelerate", "safetensors", "capstone"]
        )

    warm_adapter = WORK_DIR / "runs" / "round6_t4" / "exp52_r6_x86_warm_dsc_ct_grpo" / "adapter"
    cmd = [
        sys.executable,
        str(WORK_DIR / "colab" / "train_round8_5_exp71.py"),
        "--data-dir", str(WORK_DIR / "data" / "round8_5_exp71"),
        "--out-dir", str(OUT_DIR),
        "--base-model", "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "--lora-r", "64",
        "--sft-epochs", "2.0",
        "--sft-batch-size", "16",
        "--sft-grad-accum", "2",
        "--sft-lr", "2.0e-4",
        "--nullspace-lambda", "0.15",
        "--triage-per-split", "160",
        "--triage-rollouts", "6",
        "--grpo-steps", "75",
        "--grpo-batch-size", "4",
        "--grpo-grad-accum", "2",
        "--grpo-num-generations", "8",
        "--grpo-lr", "5e-6",
        "--grpo-beta", "0.05",
        "--eval-n", "8",
        "--eval-batch-size", "24",
    ]
    if warm_adapter.exists():
        cmd += ["--warm-merge-adapter", str(warm_adapter)]
    if (OUT_DIR / "stage1_sft_adapter" / "adapter_model.safetensors").exists():
        cmd += ["--resume-stage1"]

    print("[r85-colab] Launching:", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORK_DIR)
    proc = subprocess.Popen(cmd, cwd=str(WORK_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"train_round8_5_exp71.py exited with code {rc}")

    print(f"[r85-colab] Packaging results -> {RESULT_TAR}...", flush=True)
    with tarfile.open(RESULT_TAR, "w:gz") as tar:
        for item in sorted(OUT_DIR.iterdir()):
            if item.name == "stage2_grpo_ckpts":
                continue
            tar.add(item, arcname=item.name)

    size_mb = RESULT_TAR.stat().st_size / (1024 * 1024)
    print(f"[r85-colab] DONE in {time.time() - t0:.1f}s -> {RESULT_TAR} ({size_mb:.2f} MB)", flush=True)
    rep = OUT_DIR / "exp71_report.json"
    if rep.exists():
        print("[r85-colab] SUMMARY:", json.dumps(json.loads(rep.read_text()), indent=2), flush=True)


if __name__ == "__main__":
    main()
