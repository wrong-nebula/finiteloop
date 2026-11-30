"""Remote Colab CLI runner for Karpathy `autoresearch` SFT + GRPO sweep + held-out test eval.

Executed on a Colab GPU VM via:
    colab upload -s anc-a100 data/colab_bundle/colab_bundle.tar.gz /content/colab_bundle.tar.gz
    colab exec   -s anc-a100 -f colab/run_autoresearch_remote.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path("/content/anc")
BUNDLE_PATH = Path("/content/colab_bundle.tar.gz")
TASK = os.environ.get("ANC_TASK", "x86_to_arm64")
MODEL_NAME = os.environ.get("ANC_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
TIME_BUDGET_SEC = int(os.environ.get("TIME_BUDGET_SEC", "300"))
VERIFIER_MODE = os.environ.get("VERIFIER_MODE", "unicorn")
REMOTE_URL = os.environ.get("REMOTE_VERIFIER_URL", "")
REMOTE_TOKEN = os.environ.get("REMOTE_VERIFIER_TOKEN", "")

WORK_DIR.mkdir(parents=True, exist_ok=True)
if BUNDLE_PATH.exists():
    with tarfile.open(BUNDLE_PATH, "r:gz") as tar:
        tar.extractall(WORK_DIR)

os.chdir(WORK_DIR)
sys.path.insert(0, str(WORK_DIR))

print("=== DATA SUMMARY ===")
print((WORK_DIR / "data" / "summary.json").read_text())

# Smoke-test Unicorn ARM64 verifier before burning GPU minutes
from autoresearch.prepare_eval import verify_candidates

dummy_row = {
    "arm64_bytes": 8,
    "arm64_insns": 2,
    "baseline_ns": 2.5,
    "test_inputs_json": json.dumps([[10, 20, 0, 0, 0, 0], [100, 250, 0, 0, 0, 0]]),
    "test_outputs_json": json.dumps(["30", "350"]),
}
smoke = verify_candidates(["00 00 01 8b c0 03 5f d6"], [dummy_row], "spaced_bytes", VERIFIER_MODE, REMOTE_URL, REMOTE_TOKEN)
print("Verifier smoke:", smoke[0])
assert smoke[0]["reason"] == "exact_pass", f"Verifier smoke failed: {smoke}"

RESULTS_TSV = WORK_DIR / "results.tsv"
BEST_DIR = WORK_DIR / "best_adapter"
RESULTS_TSV.write_text("exp_id\tval_score\tval_pass_at_1\tval_beat_bytes\tval_beat_speed\tstatus\tdescription\n")

# Karpathy autoresearch fixed-budget experiment ladder (5 min/exp on Colab T4!)
EXPERIMENTS = [
    ("exp00_baseline_bytes",     {"ANC_FORMAT": "spaced_bytes", "ANC_SFT_FRAC": "0.75", "ANC_CURRICULUM": "false", "ANC_LORA_R": "32", "ANC_SFT_LR": "3e-4", "ANC_GRPO_G": "4", "ANC_GRPO_BETA": "0.02"}),
    ("exp01_u32_words_sft_grpo", {"ANC_FORMAT": "u32_words",    "ANC_SFT_FRAC": "0.75", "ANC_CURRICULUM": "false", "ANC_LORA_R": "32", "ANC_SFT_LR": "3e-4", "ANC_GRPO_G": "4", "ANC_GRPO_BETA": "0.02"}),
    ("exp02_u32_sft_only",       {"ANC_FORMAT": "u32_words",    "ANC_SFT_FRAC": "1.00", "ANC_CURRICULUM": "false", "ANC_LORA_R": "32", "ANC_SFT_LR": "3e-4"}),
    ("exp03_u32_r64_lr5e4_grpo", {"ANC_FORMAT": "u32_words",    "ANC_SFT_FRAC": "0.70", "ANC_CURRICULUM": "false", "ANC_LORA_R": "64", "ANC_LORA_ALPHA": "128", "ANC_SFT_LR": "5e-4", "ANC_GRPO_G": "8", "ANC_GRPO_BETA": "0.01"}),
]

best_score = -1.0
best_exp_id = ""

for exp_id, overrides in EXPERIMENTS:
    print(f"\n==================== {exp_id} ====================", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    env["ANC_TASK"] = TASK
    env["ANC_MODEL"] = MODEL_NAME
    env["TIME_BUDGET_SEC"] = str(TIME_BUDGET_SEC)
    env.update(overrides)

    out_dir = WORK_DIR / "runs" / exp_id
    cmd = [
        sys.executable, "-m", "autoresearch.train",
        "--data-dir", str(WORK_DIR / "data"),
        "--out-dir", str(out_dir),
        "--verifier-mode", VERIFIER_MODE,
        "--remote-url", REMOTE_URL,
        "--remote-token", REMOTE_TOKEN,
    ]
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    log_lines: list[str] = []
    for line in proc.stdout:
        log_lines.append(line)
        print(line, end="", flush=True)
    proc.wait()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.log").write_text("".join(log_lines))
    rep_path = out_dir / "report.json"
    if proc.returncode != 0 or not rep_path.exists():
        with RESULTS_TSV.open("a") as f:
            f.write(f"{exp_id}\t0.000000\t0.000000\t0.000000\t0.000000\tcrash\t{json.dumps(overrides)}\n")
        continue

    rep = json.loads(rep_path.read_text())
    m = rep["metrics"]
    score = float(m["val_score"])
    if score > best_score:
        best_score = score
        best_exp_id = exp_id
        status = "keep"
        if BEST_DIR.exists():
            shutil.rmtree(BEST_DIR)
        shutil.copytree(out_dir / "adapter", BEST_DIR)
        (BEST_DIR / "report.json").write_text(rep_path.read_text())
    else:
        status = "discard"

    with RESULTS_TSV.open("a") as f:
        f.write(
            f"{exp_id}\t{score:.6f}\t{m['val_pass_at_1']:.6f}\t"
            f"{m['val_beat_bytes']:.6f}\t{m['val_beat_speed']:.6f}\t{status}\t{json.dumps(overrides)}\n"
        )
    print(f"[{status.upper()}] {exp_id}: val_score={score:.4f} pass@1={m['val_pass_at_1']:.4f} (best={best_score:.4f})", flush=True)

print("\n=== KARPATHY AUTORESEARCH LEDGER ===")
print(RESULTS_TSV.read_text(), flush=True)

# Outside-judge evaluation on strictly held-out test.parquet!
if BEST_DIR.exists():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from autoresearch.prepare_eval import evaluate_predictions, load_split
    from autoresearch.train import generate_eval_predictions

    best_rep = json.loads((BEST_DIR / "report.json").read_text())
    cfg = best_rep["cfg"]
    print(f"\n=== HELD-OUT TEST EVAL ({best_exp_id}: {cfg['model_name']} / {cfg['target_format']}) ===", flush=True)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    tok = AutoTokenizer.from_pretrained(BEST_DIR, trust_remote_code=True)
    try:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, BEST_DIR)

    test_rows = load_split(WORK_DIR / "data", "test", cfg["task"])
    preds = generate_eval_predictions(model, tok, test_rows, cfg["task"], cfg["target_format"], cfg["max_completion_tokens"])
    test_metrics = evaluate_predictions(preds, test_rows, cfg["target_format"], VERIFIER_MODE, REMOTE_URL, REMOTE_TOKEN)
    print(json.dumps(test_metrics, indent=2), flush=True)

    # Breakdown specifically on real Apple Universal Mach-O functions!
    macho_pairs = [(p, r) for p, r in zip(preds, test_rows) if r.get("source_kind") == "apple_universal_macho"]
    if macho_pairs:
        mp, mr = zip(*macho_pairs)
        macho_metrics = evaluate_predictions(list(mp), list(mr), cfg["target_format"], VERIFIER_MODE, REMOTE_URL, REMOTE_TOKEN)
        print("\n=== REAL APPLE UNIVERSAL MACH-O HELD-OUT SUBSET ===", flush=True)
        print(json.dumps(macho_metrics, indent=2), flush=True)

    # Save predictions for native M1 hardware verification back on Mac!
    pred_dump = [{"id": r["id"], "prediction": p, "row": r} for p, r in zip(preds, test_rows)]
    (WORK_DIR / "test_predictions.json").write_text(json.dumps(pred_dump))
    (WORK_DIR / "test_metrics.json").write_text(json.dumps({"best_exp": best_exp_id, "cfg": cfg, "test": test_metrics}, indent=2))
    print("\nSaved /content/anc/test_predictions.json and /content/anc/test_metrics.json!", flush=True)
