"""Round 5 Compute-Optimal Finale on Colab T4 (`anc-gpu`): `Qwen/Qwen2.5-Coder-0.5B-Instruct`!

Synthesizes EVERY empirical discovery from Rounds 1–4:
  - R1: `u32_words` beats `spaced_bytes` (+25%)
  - R2: `Qwen2.5-Coder-0.5B` direct `u32_words` beats `<asm>+<hex>` CoT (+12%) & is compute-optimal on T4
  - R3: GRPO RLVR unlocked real Apple Mach-O passes (`7/56 -> 8/56`, `98%` valid hex), `β=0.01` slightly loose
  - R4: Paraphrase augmentation (`paraphrase[1]` in train, `paraphrase[0]` strictly unseen) doubled unseen paraphrase pass@1 even at 0.5 epochs on 1.5B!

Two 8-minute flagship `0.5B` runs (~17 min total):
  - `exp40_coder05b_spec_para_grpo`: `spec_to_arm64` with paraphrase augmentation (`ANC_AUG_PARA=true`) + 82% SFT -> 18% tight-KL GRPO (`β=0.05`)
  - `exp41_coder05b_x86_sft_tight_grpo`: warm-starts from `exp10` (`best_adapter_round2`), runs 55% low-LR cosine SFT (`1.5e-4`) -> 45% tight-KL GRPO (`β=0.05`, `lr=2e-5`, `G=4`)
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

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def run_train(exp_id: str, env_overrides: dict[str, str], resume_adapter: Path | None = None) -> dict:
    print(f"\n==================== {exp_id} ====================", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.update(env_overrides)
    out_dir = WORK_DIR / "runs_r5" / exp_id
    cmd = [
        sys.executable, "-m", "autoresearch.train",
        "--data-dir", str(WORK_DIR / "data"),
        "--out-dir", str(out_dir),
        "--verifier-mode", "unicorn",
    ]
    if resume_adapter is not None and resume_adapter.exists():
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


def eval_adapter(adapter_dir: Path, task: str, tag: str) -> dict:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from autoresearch.prepare_eval import evaluate_predictions, load_split
    from autoresearch.train import generate_eval_predictions

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    try:
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, adapter_dir)

    test_rows = load_split(WORK_DIR / "data", "test", task)
    preds = generate_eval_predictions(model, tok, test_rows, task, "u32_words", 96, batch_size=32)
    out: dict = {"all_test": evaluate_predictions(preds, test_rows, "u32_words", "unicorn")}
    macho_pairs = [(p, r) for p, r in zip(preds, test_rows) if r.get("source_kind") == "apple_universal_macho"]
    if macho_pairs:
        mp, mr = zip(*macho_pairs)
        out["apple_macho_test"] = evaluate_predictions(list(mp), list(mr), "u32_words", "unicorn")

    (WORK_DIR / f"test_predictions_{tag}.json").write_text(
        json.dumps([{"id": r["id"], "prediction": p, "row": r} for p, r in zip(preds, test_rows)])
    )

    if task == "spec_to_arm64":
        p_preds = generate_eval_predictions(model, tok, test_rows, task, "u32_words", 96, use_paraphrase=True, batch_size=32)
        out["unseen_paraphrase_test"] = evaluate_predictions(p_preds, test_rows, "u32_words", "unicorn")
        mp_pairs = [(p, r) for p, r in zip(p_preds, test_rows) if r.get("source_kind") == "apple_universal_macho"]
        if mp_pairs:
            mpp, mpr = zip(*mp_pairs)
            out["apple_macho_unseen_paraphrase"] = evaluate_predictions(list(mpp), list(mpr), "u32_words", "unicorn")
        (WORK_DIR / f"test_predictions_{tag}_paraphrase.json").write_text(
            json.dumps([{"id": r["id"], "prediction": p, "row": r} for p, r in zip(p_preds, test_rows)])
        )

    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


summary_r5: dict = {}

# Train both compute-optimal 0.5B finale compilers first (0 MiB CUDA in parent!)
rep_spec = run_train(
    "exp40_coder05b_spec_para_grpo",
    {
        "ANC_MODEL": MODEL,
        "ANC_TASK": "spec_to_arm64",
        "ANC_FORMAT": "u32_words",
        "TIME_BUDGET_SEC": "540",
        "ANC_SFT_FRAC": "0.82",
        "ANC_SFT_EPOCHS": "5.0",
        "ANC_SFT_BS": "12",
        "ANC_SFT_GA": "1",
        "ANC_AUG_PARA": "true",
        "ANC_CURRICULUM": "false",
        "ANC_LORA_R": "32",
        "ANC_LORA_ALPHA": "64",
        "ANC_SFT_LR": "4e-4",
        "ANC_GRPO_G": "4",
        "ANC_GRPO_LR": "2e-5",
        "ANC_GRPO_BETA": "0.05",
        "ANC_GRPO_TEMP": "0.70",
    },
)
summary_r5["exp40_spec_val"] = rep_spec.get("metrics", rep_spec)

exp10_adapter = WORK_DIR / "best_adapter_round2"
rep_x86 = run_train(
    "exp41_coder05b_x86_sft_tight_grpo",
    {
        "ANC_MODEL": MODEL,
        "ANC_TASK": "x86_to_arm64",
        "ANC_FORMAT": "u32_words",
        "TIME_BUDGET_SEC": "540",
        "ANC_SFT_FRAC": "0.55",
        "ANC_SFT_EPOCHS": "4.0",
        "ANC_SFT_BS": "16",
        "ANC_SFT_GA": "1",
        "ANC_CURRICULUM": "false",
        "ANC_LORA_R": "32",
        "ANC_LORA_ALPHA": "64",
        "ANC_SFT_LR": "1.5e-4",
        "ANC_GRPO_G": "4",
        "ANC_GRPO_LR": "2e-5",
        "ANC_GRPO_BETA": "0.05",
        "ANC_GRPO_TEMP": "0.70",
    },
    resume_adapter=exp10_adapter if exp10_adapter.exists() else None,
)
summary_r5["exp41_x86_val"] = rep_x86.get("metrics", rep_x86)

spec_adapter = WORK_DIR / "runs_r5" / "exp40_coder05b_spec_para_grpo" / "adapter"
if spec_adapter.exists():
    summary_r5["exp40_spec_test"] = eval_adapter(spec_adapter, "spec_to_arm64", "r5_05b_spec_para")
    print("\n=== EXP40 0.5B SPEC->ARM64 (+PARA AUG + TIGHT GRPO) TEST METRICS ===", flush=True)
    print(json.dumps(summary_r5["exp40_spec_test"], indent=2), flush=True)

x86_adapter = WORK_DIR / "runs_r5" / "exp41_coder05b_x86_sft_tight_grpo" / "adapter"
if x86_adapter.exists():
    summary_r5["exp41_x86_test"] = eval_adapter(x86_adapter, "x86_to_arm64", "r5_05b_x86_finale")
    print("\n=== EXP41 0.5B x86->ARM64 (CONTINUED SFT + TIGHT GRPO) TEST METRICS ===", flush=True)
    print(json.dumps(summary_r5["exp41_x86_test"], indent=2), flush=True)

(WORK_DIR / "round5_summary.json").write_text(json.dumps(summary_r5, indent=2))
print("\nSaved /content/anc/round5_summary.json!", flush=True)
