"""Round 3 on Colab GPU (`anc-gpu`) — Hardened Anti-Reward-Hack Vectors + Both Flagship Experiments!

Experiment A (`exp20_spec_to_arm64_coder05b_u32`):
  - Trains `Qwen/Qwen2.5-Coder-0.5B-Instruct` on `English Spec -> raw ARM64 u32_words`
    across all 2,778 verified specs (including 431 real Apple Universal Mach-O functions!)
  - Fixed 10-minute budget (80% SFT -> 20% GRPO RLVR with constant-hardened Unicorn vectors)
  - Evaluated on strictly held-out `test.parquet` (canonical specs + REAL APPLE MACH-O SUBSET +
    STRICTLY UNSEEN ENGLISH PARAPHRASES!)

Experiment B (`exp21_x86_grpo_rlvr_from_exp10`):
  - Warm-starts directly from Round 2's winning 54.5% `exp10` LoRA adapter (`/content/anc/best_adapter_round2`)
  - Runs 8 minutes of pure GRPO RLVR (`G=8`, `lr=3e-5`, `beta=0.01`) on constant-hardened vectors
    to measure exact RLVR lift on top of a >50% SFT checkpoint!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path("/content/anc")
BUNDLE_PATH = Path("/content/colab_bundle.tar.gz")

WORK_DIR.mkdir(parents=True, exist_ok=True)
if BUNDLE_PATH.exists():
    with tarfile.open(BUNDLE_PATH, "r:gz") as tar:
        tar.extractall(WORK_DIR, filter="data")

os.chdir(WORK_DIR)
sys.path.insert(0, str(WORK_DIR))

print("=== ROUND 3 HARDENED DATA SUMMARY ===", flush=True)
print((WORK_DIR / "data" / "summary.json").read_text(), flush=True)


def run_train(exp_id: str, env_overrides: dict[str, str], resume_adapter: Path | None = None) -> dict:
    print(f"\n==================== {exp_id} ====================", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.update(env_overrides)
    out_dir = WORK_DIR / "runs_r3" / exp_id
    cmd = [
        sys.executable, "-m", "autoresearch.train",
        "--data-dir", str(WORK_DIR / "data"),
        "--out-dir", str(out_dir),
        "--verifier-mode", "unicorn",
    ]
    if resume_adapter is not None:
        cmd.extend(["--resume-adapter", str(resume_adapter)])
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    lines = []
    for ln in proc.stdout:
        lines.append(ln)
        print(ln, end="", flush=True)
    proc.wait()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.log").write_text("".join(lines))
    rep_path = out_dir / "report.json"
    if proc.returncode != 0 or not rep_path.exists():
        return {"error": f"exit={proc.returncode}"}
    return json.loads(rep_path.read_text())


def eval_adapter(adapter_dir: Path, model_name: str, task: str, target_format: str, max_tok: int, tag: str) -> dict:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from autoresearch.prepare_eval import evaluate_predictions, load_split
    from autoresearch.train import generate_eval_predictions

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    try:
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, adapter_dir)

    test_rows = load_split(WORK_DIR / "data", "test", task)
    preds = generate_eval_predictions(model, tok, test_rows, task, target_format, max_tok, batch_size=32)
    m_all = evaluate_predictions(preds, test_rows, target_format, "unicorn")

    out: dict = {"all_test": m_all}
    macho_pairs = [(p, r) for p, r in zip(preds, test_rows) if r.get("source_kind") == "apple_universal_macho"]
    if macho_pairs:
        mp, mr = zip(*macho_pairs)
        out["apple_macho_test"] = evaluate_predictions(list(mp), list(mr), target_format, "unicorn")

    # Save canonical predictions for native M1 verification!
    (WORK_DIR / f"test_predictions_{tag}.json").write_text(
        json.dumps([{"id": r["id"], "prediction": p, "row": r} for p, r in zip(preds, test_rows)])
    )

    if task == "spec_to_arm64":
        p_preds = generate_eval_predictions(model, tok, test_rows, task, target_format, max_tok, use_paraphrase=True, batch_size=32)
        out["unseen_paraphrase_test"] = evaluate_predictions(p_preds, test_rows, target_format, "unicorn")
        mp_pairs = [(p, r) for p, r in zip(p_preds, test_rows) if r.get("source_kind") == "apple_universal_macho"]
        if mp_pairs:
            mpp, mpr = zip(*mp_pairs)
            out["apple_macho_unseen_paraphrase"] = evaluate_predictions(list(mpp), list(mpr), target_format, "unicorn")
        (WORK_DIR / f"test_predictions_{tag}_paraphrase.json").write_text(
            json.dumps([{"id": r["id"], "prediction": p, "row": r} for p, r in zip(p_preds, test_rows)])
        )

    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


summary_r3: dict = {}

# ---------------- EXPERIMENT A: English Spec -> Raw ARM64 (with 431 Real Apple Mach-O Specs!) ----------------
# Train both experiments FIRST in clean child processes (parent holds 0 MiB CUDA VRAM!), then evaluate all adapters!
rep_spec = run_train(
    "exp20_spec_to_arm64_coder05b_u32",
    {
        "ANC_MODEL": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "ANC_TASK": "spec_to_arm64",
        "ANC_FORMAT": "u32_words",
        "TIME_BUDGET_SEC": "600",
        "ANC_SFT_FRAC": "0.80",
        "ANC_SFT_EPOCHS": "5.0",
        "ANC_SFT_BS": "8",
        "ANC_CURRICULUM": "false",
        "ANC_LORA_R": "32",
        "ANC_LORA_ALPHA": "64",
        "ANC_SFT_LR": "4e-4",
        "ANC_GRPO_G": "4",
        "ANC_GRPO_LR": "3e-5",
        "ANC_GRPO_BETA": "0.015",
    },
)
summary_r3["exp20_spec_val"] = rep_spec.get("metrics", rep_spec)

# ---------------- EXPERIMENT B: Pure GRPO RLVR warm-started from 53.3% exp10 (x86_to_arm64) ----------------
exp10_adapter = WORK_DIR / "best_adapter_round2"
if exp10_adapter.exists():
    rep_grpo = run_train(
        "exp21_x86_grpo_rlvr_from_exp10",
        {
            "ANC_MODEL": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
            "ANC_TASK": "x86_to_arm64",
            "ANC_FORMAT": "u32_words",
            "TIME_BUDGET_SEC": "480",
            "ANC_SFT_FRAC": "0.0",
            "ANC_GRPO_G": "8",
            "ANC_GRPO_LR": "3e-5",
            "ANC_GRPO_BETA": "0.01",
            "ANC_GRPO_TEMP": "0.80",
        },
        resume_adapter=exp10_adapter,
    )
    summary_r3["exp21_grpo_val"] = rep_grpo.get("metrics", rep_grpo)

# ---------------- HELD-OUT TEST & UNSEEN PARAPHRASE EVALUATIONS ----------------
spec_adapter = WORK_DIR / "runs_r3" / "exp20_spec_to_arm64_coder05b_u32" / "adapter"
if spec_adapter.exists():
    summary_r3["exp20_spec_test"] = eval_adapter(
        spec_adapter, "Qwen/Qwen2.5-Coder-0.5B-Instruct", "spec_to_arm64", "u32_words", 96, "r3_spec"
    )
    print("\n=== EXP20 SPEC->ARM64 HELD-OUT & UNSEEN PARAPHRASE METRICS ===", flush=True)
    print(json.dumps(summary_r3["exp20_spec_test"], indent=2), flush=True)

if exp10_adapter.exists():
    summary_r3["exp10_before_grpo_hardened_test"] = eval_adapter(
        exp10_adapter, "Qwen/Qwen2.5-Coder-0.5B-Instruct", "x86_to_arm64", "u32_words", 96, "r3_x86_before_grpo"
    )
    print("\n=== EXP10 BASELINE ON HARDENED TEST SET (BEFORE GRPO) ===", flush=True)
    print(json.dumps(summary_r3["exp10_before_grpo_hardened_test"], indent=2), flush=True)

    grpo_adapter = WORK_DIR / "runs_r3" / "exp21_x86_grpo_rlvr_from_exp10" / "adapter"
    if grpo_adapter.exists():
        summary_r3["exp21_after_grpo_hardened_test"] = eval_adapter(
            grpo_adapter, "Qwen/Qwen2.5-Coder-0.5B-Instruct", "x86_to_arm64", "u32_words", 96, "r3_x86_after_grpo"
        )
        print("\n=== EXP21 AFTER GRPO RLVR ON HARDENED TEST SET ===", flush=True)
        print(json.dumps(summary_r3["exp21_after_grpo_hardened_test"], indent=2), flush=True)

(WORK_DIR / "round3_summary.json").write_text(json.dumps(summary_r3, indent=2))
print("\nSaved /content/anc/round3_summary.json!", flush=True)
