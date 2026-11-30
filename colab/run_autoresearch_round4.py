"""Round 4 Flagship Scale-Up on Colab GPU (`anc-gpu`):
`Qwen/Qwen2.5-Coder-1.5B-Instruct` + Direct `u32_words` + Tight-KL GRPO RLVR (`beta=0.04`)!

Combines every winning empirical lesson from Rounds 1–3:
  1. Direct 32-bit ARM64 `u32_words` (beat spaced_bytes +25% and CoT +12%)
  2. 3x parameter scale-up: `Qwen2.5-Coder-1.5B-Instruct` (never tested on direct u32_words before!)
  3. Full `{c-1, c, c+1}` constant-boundary hardening across x0, x1, AND x2
  4. Tight-KL GRPO RLVR (`beta=0.04`) to unlock real Apple Mach-O wins WITHOUT regressing procedural functions
  5. Paraphrase-augmented SFT (`paraphrase[1]` in train; `paraphrase[0]` strictly unseen for test eval!)

Experiments:
  - exp30_coder15b_x86_u32_grpo: `x86_to_arm64` (11 min: 82% SFT -> 18% tight-KL GRPO)
  - exp31_coder15b_spec_u32_grpo: `spec_to_arm64` (11 min: 82% paraphrase-aug SFT -> 18% tight-KL GRPO)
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

print("=== ROUND 4 FLAGSHIP 1.5B DATA SUMMARY ===", flush=True)
print((WORK_DIR / "data" / "summary.json").read_text(), flush=True)


def run_train(exp_id: str, env_overrides: dict[str, str]) -> dict:
    print(f"\n==================== {exp_id} ====================", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.update(env_overrides)
    out_dir = WORK_DIR / "runs_r4" / exp_id
    cmd = [
        sys.executable, "-m", "autoresearch.train",
        "--data-dir", str(WORK_DIR / "data"),
        "--out-dir", str(out_dir),
        "--verifier-mode", "unicorn",
    ]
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
    preds = generate_eval_predictions(model, tok, test_rows, task, target_format, max_tok, batch_size=24)
    m_all = evaluate_predictions(preds, test_rows, target_format, "unicorn")

    out: dict = {"all_test": m_all}
    macho_pairs = [(p, r) for p, r in zip(preds, test_rows) if r.get("source_kind") == "apple_universal_macho"]
    if macho_pairs:
        mp, mr = zip(*macho_pairs)
        out["apple_macho_test"] = evaluate_predictions(list(mp), list(mr), target_format, "unicorn")

    (WORK_DIR / f"test_predictions_{tag}.json").write_text(
        json.dumps([{"id": r["id"], "prediction": p, "row": r} for p, r in zip(preds, test_rows)])
    )

    if task == "spec_to_arm64":
        p_preds = generate_eval_predictions(model, tok, test_rows, task, target_format, max_tok, use_paraphrase=True, batch_size=24)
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


summary_r4: dict = {}
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Train both 1.5B flagship compilers FIRST (parent holds 0 MiB CUDA VRAM!)
rep_x86 = run_train(
    "exp30_coder15b_x86_u32_grpo",
    {
        "ANC_MODEL": MODEL,
        "ANC_TASK": "x86_to_arm64",
        "ANC_FORMAT": "u32_words",
        "TIME_BUDGET_SEC": "660",
        "ANC_SFT_FRAC": "0.82",
        "ANC_SFT_EPOCHS": "5.0",
        "ANC_SFT_BS": "8",
        "ANC_SFT_GA": "1",
        "ANC_CURRICULUM": "false",
        "ANC_LORA_R": "32",
        "ANC_LORA_ALPHA": "64",
        "ANC_SFT_LR": "3e-4",
        "ANC_GRPO_G": "4",
        "ANC_GRPO_LR": "2e-5",
        "ANC_GRPO_BETA": "0.04",
        "ANC_GRPO_TEMP": "0.70",
    },
)
summary_r4["exp30_x86_val"] = rep_x86.get("metrics", rep_x86)

rep_spec = run_train(
    "exp31_coder15b_spec_u32_grpo",
    {
        "ANC_MODEL": MODEL,
        "ANC_TASK": "spec_to_arm64",
        "ANC_FORMAT": "u32_words",
        "TIME_BUDGET_SEC": "660",
        "ANC_SFT_FRAC": "0.82",
        "ANC_SFT_EPOCHS": "5.0",
        "ANC_SFT_BS": "8",
        "ANC_SFT_GA": "1",
        "ANC_AUG_PARA": "true",
        "ANC_CURRICULUM": "false",
        "ANC_LORA_R": "32",
        "ANC_LORA_ALPHA": "64",
        "ANC_SFT_LR": "3e-4",
        "ANC_GRPO_G": "4",
        "ANC_GRPO_LR": "2e-5",
        "ANC_GRPO_BETA": "0.04",
        "ANC_GRPO_TEMP": "0.70",
    },
)
summary_r4["exp31_spec_val"] = rep_spec.get("metrics", rep_spec)

# Evaluate both 1.5B flagship compilers on strictly held-out test sets
x86_adapter = WORK_DIR / "runs_r4" / "exp30_coder15b_x86_u32_grpo" / "adapter"
if x86_adapter.exists():
    summary_r4["exp30_x86_test"] = eval_adapter(x86_adapter, MODEL, "x86_to_arm64", "u32_words", 96, "r4_15b_x86")
    print("\n=== EXP30 1.5B x86->ARM64 HELD-OUT TEST METRICS ===", flush=True)
    print(json.dumps(summary_r4["exp30_x86_test"], indent=2), flush=True)

spec_adapter = WORK_DIR / "runs_r4" / "exp31_coder15b_spec_u32_grpo" / "adapter"
if spec_adapter.exists():
    summary_r4["exp31_spec_test"] = eval_adapter(spec_adapter, MODEL, "spec_to_arm64", "u32_words", 96, "r4_15b_spec")
    print("\n=== EXP31 1.5B SPEC->ARM64 HELD-OUT & UNSEEN PARAPHRASE METRICS ===", flush=True)
    print(json.dumps(summary_r4["exp31_spec_test"], indent=2), flush=True)

(WORK_DIR / "round4_summary.json").write_text(json.dumps(summary_r4, indent=2))
print("\nSaved /content/anc/round4_summary.json!", flush=True)
