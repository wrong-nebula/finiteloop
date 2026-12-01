"""EDITABLE training script (Karpathy autoresearch `train.py` equivalent).

Every experiment runs within a fixed wall-clock `TIME_BUDGET_SEC` (default 300s on Colab):
  1. SFT warm-start (completion-only loss directly on ARM64 machine code tokens!)
  2. GRPO RLVR using live ARM64 execution rewards (Unicorn ARM64 on Colab OR Remote Mac M1 JIT!)
  3. Immutable evaluation via `autoresearch/prepare_eval.py` printing `val_score` (higher is better).

Override any knob via env vars or by editing the CFG block below (Karpathy autoresearch style!).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from autoresearch.grpo_shaping import shape_solved_only_grpo_rewards
from autoresearch.prepare_eval import (
    evaluate_predictions,
    format_prompt,
    get_target_text,
    load_split,
    verify_candidates,
)

# ==============================================================================
# AUTORESEARCH HYPERPARAMETERS (Edit these between experiments!)
# ==============================================================================
CFG: dict[str, Any] = {
    "model_name": os.environ.get("ANC_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
    "task": os.environ.get("ANC_TASK", "x86_to_arm64"),          # x86_to_arm64 | spec_to_arm64 | both
    "target_format": os.environ.get("ANC_FORMAT", "u32_words"),  # spaced_bytes | u32_words
    "time_budget_sec": int(os.environ.get("TIME_BUDGET_SEC", "240")),
    "sft_fraction": float(os.environ.get("ANC_SFT_FRAC", "0.65")),
    "curriculum_sort": os.environ.get("ANC_CURRICULUM", "true").lower() == "true",
    "completion_only_loss": os.environ.get("ANC_COMPLETION_ONLY", "true").lower() == "true",
    "lora_r": int(os.environ.get("ANC_LORA_R", "32")),
    "lora_alpha": int(os.environ.get("ANC_LORA_ALPHA", "64")),
    "sft_lr": float(os.environ.get("ANC_SFT_LR", "3e-4")),
    "sft_batch_size": int(os.environ.get("ANC_SFT_BS", "16")),
    "sft_grad_accum": int(os.environ.get("ANC_SFT_GA", "0")),
    "sft_epochs": float(os.environ.get("ANC_SFT_EPOCHS", "2.0")),
    "augment_paraphrase": os.environ.get("ANC_AUG_PARA", "false").lower() == "true",
    "dpo_data": os.environ.get("ANC_DPO_DATA", ""),
    "dpo_fraction": float(os.environ.get("ANC_DPO_FRAC", "0.0")),
    "dpo_beta": float(os.environ.get("ANC_DPO_BETA", "0.10")),
    "dpo_lr": float(os.environ.get("ANC_DPO_LR", "2e-5")),
    "dpo_epochs": float(os.environ.get("ANC_DPO_EPOCHS", "2.0")),
    "grpo_lr": float(os.environ.get("ANC_GRPO_LR", "4e-5")),
    "grpo_num_generations": int(os.environ.get("ANC_GRPO_G", "4")),
    "grpo_beta": float(os.environ.get("ANC_GRPO_BETA", "0.02")),
    "grpo_temperature": float(os.environ.get("ANC_GRPO_TEMP", "0.75")),
    "reward_size_weight": float(os.environ.get("ANC_W_SIZE", "0.15")),
    "reward_speed_weight": float(os.environ.get("ANC_W_SPEED", "0.50")),
    "reward_ct_weight": float(os.environ.get("ANC_W_CT", "0.10")),
    "reward_solved_brevity_weight": float(os.environ.get("ANC_W_SOLVED_BREVITY", "0.20")),
    "reward_beat_baseline_bonus": float(os.environ.get("ANC_W_BEAT_BASE", "0.10")),
    "reward_bloat_penalty_weight": float(os.environ.get("ANC_W_BLOAT_PEN", "0.08")),
    "max_completion_tokens": int(
        os.environ.get(
            "ANC_MAX_TOK",
            "200" if os.environ.get("ANC_FORMAT", "u32_words") == "asm_then_u32"
            else ("96" if os.environ.get("ANC_FORMAT", "u32_words") == "u32_words" else "144"),
        )
    ),
    "eval_batch_size": int(os.environ.get("ANC_EVAL_BS", "32")),
    "seed": int(os.environ.get("ANC_SEED", "42")),
}
# ==============================================================================


class WallClockStopCallback(TrainerCallback):
    def __init__(self, deadline: float):
        self.deadline = deadline

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() >= self.deadline:
            control.should_training_stop = True
        return control


def build_sft_dataset(
    rows: list[dict[str, Any]],
    tokenizer,
    task: str,
    target_format: str,
    curriculum: bool,
    completion_only: bool,
    augment_paraphrase: bool = False,
) -> Dataset:
    ordered = sorted(rows, key=lambda r: int(r["arm64_bytes"])) if curriculum else list(rows)
    expanded: list[tuple[dict[str, Any], str]] = []
    for r in ordered:
        expanded.append((r, task))
        # Augment spec_to_arm64 with paraphrase[1] ONLY; paraphrase[0] stays strictly unseen for test eval!
        if augment_paraphrase and task in ("spec_to_arm64", "both"):
            paras = json.loads(r.get("paraphrase_prompts_json", "[]") or "[]")
            if len(paras) >= 2 and paras[1]:
                r_aug = dict(r)
                r_aug["seen_prompt"] = paras[1]
                expanded.append((r_aug, "spec_to_arm64"))

    if completion_only:
        prompts: list[str] = []
        completions: list[str] = []
        eos = tokenizer.eos_token or ""
        for r, t in expanded:
            msgs = format_prompt(r, task=t, target_format=target_format)
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            completions.append(get_target_text(r, target_format) + eos)
        return Dataset.from_dict({"prompt": prompts, "completion": completions})

    texts = []
    for r, t in expanded:
        msgs = format_prompt(r, task=t, target_format=target_format)
        msgs.append({"role": "assistant", "content": get_target_text(r, target_format)})
        texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
    return Dataset.from_dict({"text": texts})


def build_dpo_dataset(dpo_path: Path, tokenizer, task_filter: str = "all") -> Dataset:
    """Load Z3-verified both-correct DPO pairs (`data/verified_brevity_dpo.jsonl`)."""
    prompts: list[str] = []
    chosens: list[str] = []
    rejecteds: list[str] = []
    eos = tokenizer.eos_token or ""
    for ln in dpo_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if task_filter not in ("all", "both") and r.get("task") != task_filter:
            continue
        if not r.get("z3_proved_both"):
            continue
        msgs = r.get("prompt")
        if not isinstance(msgs, list):
            continue
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        chosens.append(str(r["chosen"]).strip() + eos)
        rejecteds.append(str(r["rejected"]).strip() + eos)
    return Dataset.from_dict({"prompt": prompts, "chosen": chosens, "rejected": rejecteds})


def build_grpo_dataset(rows: list[dict[str, Any]], tokenizer, task: str, target_format: str) -> Dataset:
    # Shuffle deterministically for GRPO exploration across diverse functions
    shuffled = list(rows)
    random.Random(CFG["seed"] + 7).shuffle(shuffled)
    prompts = []
    row_jsons = []
    for r in shuffled:
        msgs = format_prompt(r, task=task, target_format=target_format)
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        row_jsons.append(json.dumps(r))
    return Dataset.from_dict({"prompt": prompts, "row_json": row_jsons})


@torch.inference_mode()
def generate_eval_predictions(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    task: str,
    target_format: str,
    max_new_tokens: int,
    use_paraphrase: bool = False,
    batch_size: int = 64,
) -> list[str]:
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            format_prompt(r, task=task, target_format=target_format, use_paraphrase=use_paraphrase),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    preds: list[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for seq in out:
            preds.append(tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip())
    tokenizer.padding_side = "right"
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/latest"))
    parser.add_argument("--verifier-mode", choices=["unicorn", "remote_mac"], default=os.environ.get("VERIFIER_MODE", "unicorn"))
    parser.add_argument("--remote-url", default=os.environ.get("REMOTE_VERIFIER_URL", ""))
    parser.add_argument("--remote-token", default=os.environ.get("REMOTE_VERIFIER_TOKEN", ""))
    parser.add_argument("--eval-split", default="val")
    parser.add_argument("--resume-adapter", type=Path, default=None, help="Warm-start LoRA adapter dir (e.g. for pure GRPO RLVR)")
    args = parser.parse_args()

    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_split(args.data_dir, "train", CFG["task"])
    val_rows = load_split(args.data_dir, args.eval_split, CFG["task"])
    print(f"[data] task={CFG['task']} format={CFG['target_format']} train={len(train_rows)} {args.eval_split}={len(val_rows)}", flush=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    is_large_model = any(tag in CFG["model_name"].lower() for tag in ("1.5b", "2b", "3b", "4b", "7b"))
    gpu_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 999.0
    use_grad_ckpt_env = os.environ.get("ANC_GRAD_CKPT", "").lower()
    if use_grad_ckpt_env in ("true", "1", "yes"):
        use_grad_ckpt = True
    elif use_grad_ckpt_env in ("false", "0", "no"):
        use_grad_ckpt = False
    else:
        use_grad_ckpt = is_large_model or gpu_gb < 14.0 or CFG["lora_r"] >= 64 or CFG["target_format"] == "asm_then_u32"

    tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            CFG["model_name"],
            dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            CFG["model_name"],
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )

    if args.resume_adapter and args.resume_adapter.exists():
        print(f"[init] Warm-starting trainable LoRA adapter from {args.resume_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(args.resume_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=CFG["lora_r"],
            lora_alpha=CFG["lora_alpha"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
    if use_grad_ckpt:
        model.config.use_cache = False
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    t_train_start = time.time()
    total_budget = CFG["time_budget_sec"]
    sft_deadline = t_train_start + total_budget * CFG["sft_fraction"]
    final_deadline = t_train_start + total_budget

    # ---------------- STAGE 2: SFT WARM-START ----------------
    if CFG["sft_fraction"] > 0.0:
        sft_ds = build_sft_dataset(
            train_rows, tokenizer, CFG["task"], CFG["target_format"],
            CFG["curriculum_sort"], CFG["completion_only_loss"], CFG["augment_paraphrase"]
        )
        sft_bs = CFG["sft_batch_size"] if not is_large_model else min(8, CFG["sft_batch_size"])
        sft_ga = CFG["sft_grad_accum"] if CFG["sft_grad_accum"] > 0 else (1 if not is_large_model else 2)
        sft_kwargs: dict[str, Any] = dict(
            output_dir=str(args.out_dir / "sft"),
            per_device_train_batch_size=sft_bs,
            gradient_accumulation_steps=sft_ga,
            learning_rate=CFG["sft_lr"],
            num_train_epochs=CFG["sft_epochs"],
            lr_scheduler_type="cosine",
            warmup_steps=15,
            bf16=use_bf16,
            fp16=not use_bf16 and torch.cuda.is_available(),
            gradient_checkpointing=use_grad_ckpt,
            logging_steps=15,
            save_strategy="no",
            report_to="none",
            seed=CFG["seed"],
            max_length=640 if CFG["target_format"] == "asm_then_u32" else 448,
        )
        if use_grad_ckpt:
            sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        if CFG["completion_only_loss"]:
            sft_kwargs["completion_only_loss"] = True
        else:
            sft_kwargs["dataset_text_field"] = "text"

        sft_args = SFTConfig(**sft_kwargs)
        sft_trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=sft_ds,
            args=sft_args,
            callbacks=[WallClockStopCallback(sft_deadline)],
        )
        print(f"TIMING start sft {time.perf_counter():.4f}", flush=True)
        print(f"[stage2] Running SFT (completion_only={CFG['completion_only_loss']}, bs={sft_bs}x{sft_ga}) until +{total_budget * CFG['sft_fraction']:.0f}s...", flush=True)
        sft_trainer.train()
        print(f"TIMING end sft {time.perf_counter():.4f}", flush=True)
        del sft_trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- STAGE 2.5: VERIFIED BOTH-CORRECT DPO ----------------
    dpo_path = Path(CFG["dpo_data"]) if CFG["dpo_data"] else None
    if dpo_path is not None and dpo_path.exists() and CFG["dpo_fraction"] > 0.0:
        dpo_deadline = min(final_deadline, time.time() + total_budget * CFG["dpo_fraction"])
        dpo_ds = build_dpo_dataset(dpo_path, tokenizer, task_filter=CFG["task"])
        if len(dpo_ds) > 0 and dpo_deadline - time.time() > 10.0:
            dpo_bs = 4 if not is_large_model else 2
            dpo_kwargs: dict[str, Any] = dict(
                output_dir=str(args.out_dir / "dpo"),
                per_device_train_batch_size=dpo_bs,
                gradient_accumulation_steps=2,
                learning_rate=CFG["dpo_lr"],
                beta=CFG["dpo_beta"],
                num_train_epochs=CFG["dpo_epochs"],
                lr_scheduler_type="cosine",
                bf16=use_bf16,
                fp16=not use_bf16 and torch.cuda.is_available(),
                gradient_checkpointing=use_grad_ckpt,
                logging_steps=10,
                save_strategy="no",
                report_to="none",
                seed=CFG["seed"],
                max_length=512,
                max_prompt_length=384,
            )
            if use_grad_ckpt:
                dpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
            dpo_trainer = DPOTrainer(
                model=model,
                ref_model=None,  # PEFT implicit frozen base reference
                args=DPOConfig(**dpo_kwargs),
                train_dataset=dpo_ds,
                processing_class=tokenizer,
                callbacks=[WallClockStopCallback(dpo_deadline)],
            )
            print(f"TIMING start dpo {time.perf_counter():.4f}", flush=True)
            print(f"[stage2.5] Running Verified-DPO ({len(dpo_ds)} Z3-proved pairs, beta={CFG['dpo_beta']})...", flush=True)
            dpo_trainer.train()
            print(f"TIMING end dpo {time.perf_counter():.4f}", flush=True)
            del dpo_trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---------------- STAGE 3: GRPO RLVR ----------------
    remaining = final_deadline - time.time()
    if remaining > 18.0 and CFG["sft_fraction"] < 1.0:
        grpo_ds = build_grpo_dataset(train_rows, tokenizer, CFG["task"], CFG["target_format"])
        reward_stats = {"calls": 0, "exact": 0, "total": 0}

        def execution_reward_fn(completions: list[Any], row_json: list[str], **kwargs) -> list[float]:
            norm_completions: list[str] = []
            for c in completions:
                if isinstance(c, list) and c and isinstance(c[0], dict):
                    norm_completions.append(str(c[0].get("content", "")))
                else:
                    norm_completions.append(str(c))
            rows_batch = [json.loads(rj) for rj in row_json]
            ver = verify_candidates(
                norm_completions,
                rows_batch,
                target_format=CFG["target_format"],
                verifier_mode=args.verifier_mode,
                remote_url=args.remote_url,
                remote_token=args.remote_token,
                size_weight=CFG["reward_size_weight"],
                speed_weight=CFG["reward_speed_weight"],
                ct_weight=CFG["reward_ct_weight"],
                max_workers=2,
            )
            reward_stats["calls"] += 1
            reward_stats["exact"] += sum(1 for v in ver if v["reason"] == "exact_pass")
            reward_stats["total"] += len(ver)
            return shape_solved_only_grpo_rewards(
                ver,
                rows_batch,
                group_size=int(CFG["grpo_num_generations"]),
                brevity_weight=float(CFG["reward_solved_brevity_weight"]),
                beat_baseline_bonus=float(CFG["reward_beat_baseline_bonus"]),
                bloat_penalty_weight=float(CFG["reward_bloat_penalty_weight"]),
            )

        num_gen = int(CFG["grpo_num_generations"])
        grpo_bs = min(4, num_gen) if (gpu_gb < 20.0 or is_large_model) else (num_gen if num_gen <= 8 else 4)
        grpo_ga = 1 if grpo_bs >= num_gen else max(1, (num_gen + grpo_bs - 1) // grpo_bs)

        grpo_kwargs: dict[str, Any] = dict(
            output_dir=str(args.out_dir / "grpo"),
            learning_rate=CFG["grpo_lr"],
            per_device_train_batch_size=grpo_bs,
            gradient_accumulation_steps=grpo_ga,
            generation_batch_size=num_gen,
            num_generations=num_gen,
            max_completion_length=CFG["max_completion_tokens"],
            beta=CFG["grpo_beta"],
            temperature=CFG["grpo_temperature"],
            num_train_epochs=2,
            bf16=use_bf16,
            fp16=not use_bf16 and torch.cuda.is_available(),
            gradient_checkpointing=use_grad_ckpt,
            logging_steps=5,
            save_strategy="no",
            report_to="none",
            seed=CFG["seed"],
        )
        if use_grad_ckpt:
            grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

        grpo_cfg = GRPOConfig(**grpo_kwargs)
        grpo_trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[execution_reward_fn],
            args=grpo_cfg,
            train_dataset=grpo_ds,
            callbacks=[WallClockStopCallback(final_deadline)],
        )
        print(f"TIMING start grpo {time.perf_counter():.4f}", flush=True)
        print(f"[stage3] Running GRPO RLVR ({args.verifier_mode}, G={num_gen}) for remaining {remaining:.0f}s...", flush=True)
        grpo_trainer.train()
        print(f"TIMING end grpo {time.perf_counter():.4f}", flush=True)
        print(f"[stage3] GRPO done: {reward_stats['exact']}/{reward_stats['total']} exact rollouts across {reward_stats['calls']} batches", flush=True)
        del grpo_trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    training_seconds = time.time() - t_train_start

    # Save LoRA adapter
    adapter_dir = args.out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # ---------------- IMMUTABLE EVALUATION ----------------
    print(f"TIMING start eval {time.perf_counter():.4f}", flush=True)
    t_eval = time.time()
    preds = generate_eval_predictions(
        model, tokenizer, val_rows, CFG["task"], CFG["target_format"],
        CFG["max_completion_tokens"], batch_size=CFG["eval_batch_size"]
    )
    metrics = evaluate_predictions(
        preds,
        val_rows,
        target_format=CFG["target_format"],
        verifier_mode=args.verifier_mode,
        remote_url=args.remote_url,
        remote_token=args.remote_token,
    )
    eval_seconds = time.time() - t_eval
    print(f"TIMING end eval {time.perf_counter():.4f}", flush=True)
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

    report = {
        "cfg": CFG,
        "metrics": metrics,
        "training_seconds": round(training_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))

    # Karpathy autoresearch standardized stdout block
    print("---", flush=True)
    print(f"val_score:            {metrics['val_score']:.6f}", flush=True)
    print(f"val_pass_at_1:        {metrics['val_pass_at_1']:.6f}", flush=True)
    print(f"val_valid_hex:        {metrics['val_valid_hex']:.6f}", flush=True)
    print(f"val_beat_bytes:       {metrics['val_beat_bytes']:.6f}", flush=True)
    print(f"val_beat_speed:       {metrics['val_beat_speed']:.6f}", flush=True)
    print(f"training_seconds:     {training_seconds:.1f}", flush=True)
    print(f"eval_seconds:         {eval_seconds:.1f}", flush=True)
    print(f"peak_vram_mb:         {peak_vram_mb:.1f}", flush=True)
    print(f"taxonomy:             {json.dumps(metrics['taxonomy'])}", flush=True)
    print(f"METRIC val_score={metrics['val_score']:.6f}", flush=True)
    print(f"METRIC val_pass_at_1={metrics['val_pass_at_1']:.6f}", flush=True)
    print(f"METRIC val_beat_bytes={metrics['val_beat_bytes']:.6f}", flush=True)
    print(f"METRIC val_beat_speed={metrics['val_beat_speed']:.6f}", flush=True)


if __name__ == "__main__":
    main()
