#!/usr/bin/env python3
"""Round 9 (`exp80`): Neural NEON & `mem64` CEGIS Synthesizer Training Harness (Colab GPU).

Builds a Z3-grounded counterexample-guided surgical `PATCH` dataset for both:
  - 128-bit NEON (`arm64-neon128-leaf`, Z3 `2^512`)
  - 64B RO/RW/AUX `mem64` crypto kernels (`arm64-mem64-leaf`, Z3 `2^512`..`2^1536` + static CT)

Supports two modes:
  1. `--build-dataset-only`: Generates verified `(buggy_draft, Z3 SAT counterexample) -> PATCH`
     JSONL rows purely on CPU (no GPU required) from shipped NEON superopt wins and `mem64` crypto
     kernels (`cryptogate/repair.py` + `runs/superopt_catalog/apple_neon_superopt_wins.json`).
  2. Full Colab GPU run (L4 / T4 / A100):
     - Stage 1: LoRA SFT (`r=64, alpha=128`) on `Qwen2.5-Coder-0.5B-Instruct` (warm-merged from
       `exp60` NEON adapter when available) over the Z3-grounded CEGIS `PATCH` dataset.
     - Stage 2: Z3-Rewarded GRPO (`G=8`, anti-noop + static-CT bonus) rewarding completions that
       apply cleanly to `draft_words` and pass `prove_neon_equiv_z3` / `prove_mem64_equiv_z3` UNSAT.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.cegis_neon import (  # noqa: E402
    build_cegis_training_rows,
    raw_to_words_hex,
    words_to_raw,
)
from mlx_compiler.surgical_patch import (  # noqa: E402
    apply_surgical_patch,
    normalize_u32_words,
    parse_surgical_patch,
)
from verifier.mem_lifter import prove_mem64_equiv_z3  # noqa: E402
from verifier.neon_lifter import prove_neon_equiv_z3  # noqa: E402


# Curated seed `mem64` crypto kernels (paired baseline & verified optimal/CT ARM64 u32_words)
DEFAULT_MEM64_SEEDS: list[dict[str, Any]] = [
    {
        "name": "ct_verify16_neon",
        "abi": "mem64",
        "in_rw": False,
        "x2_is_buf": False,
        "baseline_words": "3dc00000 3dc00021 6e211c00 6eb0a800 1e260008 7100011f 1a9f17e0 d65f03c0",
        "target_words": "3dc00000 3dc00021 6e211c00 6eb0a800 1e260008 7100011f 1a9f17e0 d65f03c0",
    },
    {
        "name": "chacha20_qr_68b",
        "abi": "mem64",
        "in_rw": True,
        "x2_is_buf": False,
        "baseline_words": (
            "29402408 29412c0a 0b090108 4a08016b 138b416b 0b0b014a 4a0a0129 13895129 "
            "0b090108 4a08016b 138b616b 0b0b014a 4a0a0129 13896529 29002408 29012c0a d65f03c0"
        ),
        "target_words": (
            "29402408 29412c0a 0b090108 4a08016b 138b416b 0b0b014a 4a0a0129 13895129 "
            "0b090108 4a08016b 138b616b 0b0b014a 4a0a0129 13896529 29002408 29012c0a d65f03c0"
        ),
    },
    {
        "name": "u256_add_3buf",
        "abi": "mem64",
        "in_rw": True,
        "x2_is_buf": True,
        "baseline_words": (
            "a9402428 a9402c4a ab0a0108 ba0b0129 a9002408 "
            "a9412428 a9412c4a ba0a0108 ba0b0129 a9012408 9a9f37e0 d65f03c0"
        ),
        "target_words": (
            "a9402428 a9402c4a ab0a0108 ba0b0129 a9002408 "
            "a9412428 a9412c4a ba0a0108 ba0b0129 a9012408 9a9f37e0 d65f03c0"
        ),
    },
    {
        "name": "u256_sub_3buf",
        "abi": "mem64",
        "in_rw": True,
        "x2_is_buf": True,
        "baseline_words": (
            "a9402428 a9402c4a eb0a0108 fa0b0129 a9002408 "
            "a9412428 a9412c4a fa0a0108 fa0b0129 a9012408 9a9f27e0 d65f03c0"
        ),
        "target_words": (
            "a9402428 a9402c4a eb0a0108 fa0b0129 a9002408 "
            "a9412428 a9412c4a fa0a0108 fa0b0129 a9012408 9a9f27e0 d65f03c0"
        ),
    },
    {
        "name": "eddsa_trim_scalar_u64",
        "abi": "mem64",
        "in_rw": True,
        "x2_is_buf": False,
        "baseline_words": "a9402428 a9412c2a 927df108 9240f56b b242016b a9002408 a9012c0a d65f03c0",
        "target_words": "a9402428 a9412c2a 927df108 9240f56b b242016b a9002408 a9012c0a d65f03c0",
    },
    {
        "name": "aead_init_djb_neon",
        "abi": "mem64",
        "in_rw": True,
        "x2_is_buf": True,
        "baseline_words": "ad400420 f9400048 f900001f 3c808000 3c818001 f9001408 d65f03c0",
        "target_words": "ad400420 f9400048 f900001f 3c808000 3c818001 f9001408 d65f03c0",
    },
]


def load_neon_catalog_seeds(max_neon: int = 32) -> list[dict[str, Any]]:
    cat_path = ROOT / "runs" / "superopt_catalog" / "apple_neon_superopt_wins.json"
    if not cat_path.exists():
        return []
    data = json.loads(cat_path.read_text())
    seeds: list[dict[str, Any]] = []
    for w in data.get("wins", [])[:max_neon]:
        base_bhex = w.get("base_hex")
        cand_bhex = w.get("cand_hex")
        if not base_bhex or not cand_bhex:
            continue
        base_words = " ".join(raw_to_words_hex(bytes.fromhex(base_bhex)))
        cand_words = " ".join(raw_to_words_hex(bytes.fromhex(cand_bhex)))
        seeds.append(
            {
                "name": str(w.get("id", f"neon_{len(seeds)}")),
                "abi": "neon128",
                "baseline_words": base_words,
                "target_words": cand_words,
            }
        )
    return seeds


def score_neon_mem64_cegis_completion(completion: str, row: dict[str, Any], *, timeout_ms: int = 2000) -> float:
    """Z3-grounded GRPO reward in [-1.0, +1.5] for NEON/`mem64` surgical PATCH completions."""
    patch = parse_surgical_patch(completion)
    if patch is None:
        return -1.0
    draft_words = normalize_u32_words(row["draft_words"])
    try:
        cand_words = apply_surgical_patch(draft_words, patch)
    except ValueError:
        return -0.8
    if cand_words == draft_words:
        return -0.5  # Anti-noop guard
    if not cand_words or int(cand_words[-1], 16) != 0xD65F03C0:
        return -0.6

    base_raw = words_to_raw(row["baseline_words"])
    cand_raw = words_to_raw(cand_words)
    if row["abi"] == "neon128":
        res = prove_neon_equiv_z3(base_raw, cand_raw, timeout_ms=timeout_ms)
        if res.get("proved_equiv"):
            return 1.25
        return 0.1 if res.get("counterexample") else -0.2

    res = prove_mem64_equiv_z3(
        base_raw,
        cand_raw,
        timeout_ms=timeout_ms,
        in_rw=bool(row.get("in_rw", False)),
        x2_is_buf=bool(row.get("x2_is_buf", False)),
    )
    if res.get("proved_equiv") and res.get("bounds_proved", True):
        if res.get("cand_ct_static", False):
            return 1.5
        return 0.35  # Equivalent but not constant-time
    return 0.1 if res.get("counterexample") else -0.2


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 9 (`exp80`) NEON & mem64 CEGIS Dataset & Colab GPU Trainer")
    ap.add_argument("--build-dataset-only", action="store_true", help="Only synthesize Z3 CEGIS dataset JSONL on CPU")
    ap.add_argument(
        "--dry-run-reward",
        action="store_true",
        help="Validate Z3 GRPO reward oracle on val rows (gold pass, noop/bad rejected) on CPU and exit",
    )
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "round9_exp80_neon_cegis"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--warm-adapter", default="", help="Optional path to `exp60` NEON LoRA adapter to merge first")
    ap.add_argument("--mutations-per-kernel", type=int, default=6)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    seeds = DEFAULT_MEM64_SEEDS + load_neon_catalog_seeds(max_neon=24)
    rows = build_cegis_training_rows(seeds, mutations_per_kernel=args.mutations_per_kernel)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    n_val = max(4, len(rows) // 5) if len(rows) >= 10 else max(1, len(rows) // 4)
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    train_p = out_dir / "train_neon_mem64_cegis.jsonl"
    val_p = out_dir / "val_neon_mem64_cegis.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    val_p.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n")

    summary = {
        "schema": "finiteloop-exp80-neon-cegis-v1",
        "seed_kernels": len(seeds),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "neon128_rows": sum(1 for r in rows if r.get("abi") == "neon128"),
        "mem64_rows": sum(1 for r in rows if r.get("abi") == "mem64"),
        "dataset_build_s": round(time.perf_counter() - t0, 2),
        "mode": "dry_run_reward" if args.dry_run_reward else ("dataset_only" if args.build_dataset_only else "full_gpu_train"),
    }
    if args.dry_run_reward:
        sample_rows = val_rows[:12] if val_rows else train_rows[:12]
        gold_ok = noop_rej = bad_rej = 0
        for r in sample_rows:
            g_score = score_neon_mem64_cegis_completion(r["target_patch"], r)
            if g_score >= 1.25:
                gold_ok += 1
            n_score = score_neon_mem64_cegis_completion("PATCH 0 0\nEND", r)
            if n_score < 0:
                noop_rej += 1
            b_score = score_neon_mem64_cegis_completion("not a patch", r)
            if b_score < 0:
                bad_rej += 1
        summary["reward_dry_run"] = {
            "checked": len(sample_rows),
            "gold_pass": f"{gold_ok}/{len(sample_rows)}",
            "noop_rejected": f"{noop_rej}/{len(sample_rows)}",
            "malformed_rejected": f"{bad_rej}/{len(sample_rows)}",
            "all_ok": gold_ok == len(sample_rows) and noop_rej == len(sample_rows) and bad_rej == len(sample_rows),
        }
        (out_dir / "exp80_preflight.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 0 if summary["reward_dry_run"]["all_ok"] else 2
    if args.build_dataset_only:
        (out_dir / "exp80_preflight.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 0

    # Full GPU SFT + Z3-Rewarded GRPO (intended for Colab L4 / T4 / A100)
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    if args.warm_adapter and Path(args.warm_adapter).exists():
        model = PeftModel.from_pretrained(model, args.warm_adapter).merge_and_unload()

    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    sft_ds = Dataset.from_list(
        [{"text": tok.apply_chat_template(r["messages"], tokenize=False)} for r in train_rows]
    )
    sft_dir = out_dir / "sft_lora"
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=sft_ds,
        args=SFTConfig(
            output_dir=str(sft_dir),
            num_train_epochs=args.sft_epochs,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            bf16=torch.cuda.is_available(),
            logging_steps=10,
            save_strategy="no",
            max_length=1024,
        ),
    )
    sft_trainer.train()
    model.save_pretrained(str(sft_dir))

    # Stage 2: Z3-Rewarded GRPO
    grpo_prompts = [
        {
            "prompt": tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True),
            "row_json": json.dumps(r),
        }
        for r in train_rows
    ]
    grpo_ds = Dataset.from_list(grpo_prompts)

    def reward_fn(completions: list[str], row_json: list[str], **kwargs: Any) -> list[float]:
        return [score_neon_mem64_cegis_completion(c, json.loads(rj)) for c, rj in zip(completions, row_json)]

    grpo_dir = out_dir / "grpo_lora"
    grpo_trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=[reward_fn],
        train_dataset=grpo_ds,
        args=GRPOConfig(
            output_dir=str(grpo_dir),
            max_steps=args.grpo_steps,
            num_generations=8,
            per_device_train_batch_size=4,
            learning_rate=5e-6,
            beta=0.05,
            temperature=0.95,
            max_completion_length=128,
            bf16=torch.cuda.is_available(),
            logging_steps=5,
            save_strategy="no",
        ),
    )
    grpo_trainer.train()
    model.save_pretrained(str(grpo_dir))

    summary["sft_adapter"] = str(sft_dir)
    summary["grpo_adapter"] = str(grpo_dir)
    (out_dir / "exp80_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
