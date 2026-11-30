"""Colab GPU Orchestrator for Round 7 (`exp60` NEON 0.5B + `exp61` Neural CEGIS 0.5B + `exp62` 1.5B Scalar DSC).

Auto-adapts batch size & wall-clock budgets to whatever Colab GPU is assigned (T4 15GB vs L4 24GB vs A100 40GB+),
runs all 3 experiments cleanly, and packages `/content/r7_results.tar.gz` (adapters + Bo16 candidate JSONLs).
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

WORK_DIR = Path("/content/r7")
BUNDLE = Path("/content/round7_bundle.tar.gz")
OUT_ROOT = WORK_DIR / "runs_r7"


def run_step(name: str, args: list[str]) -> dict:
    print(f"\n==================== {name} ====================", flush=True)
    cmd = [sys.executable, str(WORK_DIR / "train_round7_suite.py")] + args
    t0 = time.time()
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    log_lines: list[str] = []
    for ln in proc.stdout:
        log_lines.append(ln)
        print(ln, end="", flush=True)
    proc.wait()
    out_dir = Path(args[args.index("--out-dir") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.log").write_text("".join(log_lines))
    return {"name": name, "rc": proc.returncode, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if BUNDLE.exists():
        with tarfile.open(BUNDLE, "r:gz") as tar:
            tar.extractall(WORK_DIR, filter="data")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"[colab-r7] GPU={gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    # Adaptive batch sizes for T4 (15GB) vs L4/A100 (22GB+)
    big_gpu = vram_gb >= 20.0
    bs_05b = "16" if big_gpu else "8"
    ga_05b = "1" if big_gpu else "2"
    gen_bs_05b = "16" if big_gpu else "8"
    bs_15b = "8" if big_gpu else "4"
    ga_15b = "2" if big_gpu else "4"
    gen_bs_15b = "8" if big_gpu else "4"

    data = WORK_DIR / "data"
    results = []

    # 1. exp60: 128-bit SSE4.2/AVX -> Apple Silicon NEON SIMD (Qwen2.5-Coder-0.5B)
    results.append(run_step("exp60_r7_sse_to_neon_05b", [
        "--mode", "neon",
        "--model", "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "--train-jsonl", str(data / "neon_train.jsonl"),
        "--eval-jsonls", str(data / "neon_test.jsonl"),
        "--out-dir", str(OUT_ROOT / "exp60_r7_sse_to_neon_05b"),
        "--epochs", "5.0",
        "--lr", "3e-4",
        "--lora-r", "64",
        "--batch-size", bs_05b,
        "--grad-accum", ga_05b,
        "--time-budget-sec", "600",
        "--n-samples", "16",
        "--gen-batch-size", gen_bs_05b,
        "--max-new-tokens", "72",
        "--temperature", "0.85",
    ]))

    # 2. exp61: Neural CEGIS Z3-Counterexample Repair (warm-started from Round 6 exp52!)
    exp52_adp = WORK_DIR / "exp52_adapter"
    cegis_args = [
        "--mode", "cegis",
        "--model", "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "--train-jsonl", str(data / "cegis_train.jsonl"),
        "--eval-jsonls", str(data / "cegis_eval_exp52_test.jsonl"), str(data / "cegis_eval_exp52_dsc.jsonl"),
        "--out-dir", str(OUT_ROOT / "exp61_r7_cegis_repair_05b"),
        "--epochs", "3.0",
        "--lr", "1.5e-4",
        "--lora-r", "64",
        "--batch-size", bs_05b,
        "--grad-accum", ga_05b,
        "--time-budget-sec", "720",
        "--n-samples", "16",
        "--gen-batch-size", gen_bs_05b,
        "--max-new-tokens", "88",
        "--temperature", "0.80",
    ]
    if exp52_adp.exists():
        cegis_args.extend(["--resume-adapter", str(exp52_adp)])
    results.append(run_step("exp61_r7_cegis_repair_05b", cegis_args))

    # 3. exp62: Qwen2.5-Coder-1.5B-Instruct Scale-Up on 6,506 verified functions (4,620 real Apple Mach-O!)
    results.append(run_step("exp62_r7_x86_15b_dsc", [
        "--mode", "scalar15b",
        "--model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "--train-jsonl", str(data / "scalar_train_r7.jsonl"),
        "--eval-jsonls", str(data / "scalar_test.jsonl"), str(data / "scalar_test_dsc.jsonl"),
        "--out-dir", str(OUT_ROOT / "exp62_r7_x86_15b_dsc"),
        "--epochs", "3.0",
        "--lr", "2e-4",
        "--lora-r", "64",
        "--batch-size", bs_15b,
        "--grad-accum", ga_15b,
        "--time-budget-sec", "1500",
        "--n-samples", "16",
        "--gen-batch-size", gen_bs_15b,
        "--max-new-tokens", "88",
        "--temperature", "0.85",
    ]))

    (OUT_ROOT / "round7_colab_summary.json").write_text(json.dumps({"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "runs": results}, indent=2))

    # Package compact results tarball (skip intermediate ckpt/ dirs)
    res_tar = Path("/content/r7_results.tar.gz")
    with tarfile.open(res_tar, "w:gz") as tar:
        for p in sorted(OUT_ROOT.rglob("*")):
            if not p.is_file():
                continue
            if "/ckpt/" in str(p):
                continue
            tar.add(p, arcname=str(p.relative_to(OUT_ROOT)))
    mb = res_tar.stat().st_size / (1024 * 1024)
    print(f"\n[colab-r7] ALL DONE! Packaged {res_tar} ({mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
