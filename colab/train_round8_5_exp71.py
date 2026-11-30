#!/usr/bin/env python3
"""Round 8.5 (`exp71`): Multi-Scale Surgical + Full-Rewrite PATCH with Null-Space Guard & Live Dark-Memory GRPO.

Direct empirical follow-up to Round 8 `exp70`:
  1. Stage 0 (Baseline Anchor Check): Measure warm-merged `exp52` on `eval_anchor_compile_100.jsonl`
     and extract 48-layer SVD anchor basis `U_bg` (`o_proj`, `down_proj`, `max_rank=64`) BEFORE
     attaching fresh LoRA (`r=64, alpha=128`).
  2. Stage 1 (Multi-Scale Null-Space SFT): Train on `train_patch_sft.jsonl` (4,700 rows spanning
     1-word CEGIS, no-hint multiword splices, 4..10-word midblock rewrites, and `PATCH 0 N` full
     rewrites) using `NullSpaceSFTTrainer(lambda_bg=0.15)` + `sink_hygiene` check.
  3. Stage 1.5 (Live On-Policy Dark-Memory Triage): Run `N=6` rollouts over 640 balanced training
     prompts and keep ONLY high-variance `DARK_MEMORY_VERIFIED` (`0 < k < 6` Z3 passes) prompts
     for Stage 2 GRPO — eliminating the `frac_reward_zero_std = 0.4..0.8` entropy collapse seen in `exp70`.
  4. Stage 2 (Dark-Memory-Triaged Z3 GRPO): 75 steps, `G=8`, `max_completion_length=192`,
     `lr=5e-6`, `beta=0.05`, `temperature=0.95`, anti-noop reward guard.
  5. Full 4-Suite Apples-to-Apples Eval (Stage 1 SFT vs Stage 2 Dark-Memory GRPO):
     `val_patch_240`, `onpolicy_exp52_333`, `upstream_crypto_9`, `anchor_compile_100`.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from colab.train_round8_exp70_grpo import (
    _load_jsonl,
    _merge_peft_pure_pytorch,
    score_surgical_patch_completion,
)
from mlx_compiler.surgical_patch import (
    SYSTEM_MSG_SURGICAL_PATCH,
    apply_surgical_patch,
    normalize_u32_words,
    parse_surgical_patch,
)
from verifier.arm64_lifter import prove_arm64_equiv_z3


def _u32_words_to_bytes(words: list[str]) -> bytes:
    return b"".join(int(w, 16).to_bytes(4, "little") for w in words)


def evaluate_anchor_compile(
    model,
    tok,
    rows: list[dict[str, Any]],
    *,
    label: str,
    batch_size: int = 24,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Greedy pass@1 Z3 equivalence evaluation on direct `x86 -> arm64` compilation anchors."""
    import torch

    t0 = time.time()
    model.eval()
    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
    preds: list[str] = []

    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for i in range(len(batch_p)):
                preds.append(tok.decode(gen[i, in_len:], skip_special_tokens=True).strip())

    proved = 0
    valid_hex = 0
    for r, txt in zip(rows, preds):
        try:
            cand_words = normalize_u32_words(txt)
            ref_words = normalize_u32_words(r["target_u32_words"])
        except ValueError:
            continue
        if not cand_words or len(cand_words) > 64 or cand_words[-1] != "d65f03c0":
            continue
        valid_hex += 1
        if cand_words == ref_words:
            proved += 1
            continue
        zr = prove_arm64_equiv_z3(_u32_words_to_bytes(ref_words), _u32_words_to_bytes(cand_words), timeout_ms=1000)
        if zr.get("proved_equiv"):
            proved += 1

    n = max(1, len(rows))
    summary = {
        "label": label,
        "n": len(rows),
        "valid_hex": valid_hex,
        "pass1_z3": proved,
        "pass1_pct": round(100.0 * proved / n, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[eval {label}] {json.dumps(summary)}", flush=True)
    return summary


def evaluate_patch_best_of_n(
    model,
    tok,
    rows: list[dict[str, Any]],
    *,
    label: str,
    n_samples: int = 8,
    batch_size: int = 24,
    max_new_tokens: int = 192,
    temperature: float = 0.85,
    out_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Batched Best-of-N generation (supporting full-rewrite `PATCH 0 N` up to 192 tokens) + Z3 verification."""
    import torch

    t0 = time.time()
    model.eval()
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH}, {"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]

    all_cands: list[list[str]] = [[] for _ in rows]
    with torch.inference_mode():
        # Sample 0: greedy pass@1
        for start in range(0, len(rows), batch_size):
            batch_p = prompts[start : start + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for i in range(len(batch_p)):
                all_cands[start + i].append(tok.decode(gen[i, in_len:], skip_special_tokens=True).strip())

        # Samples 1..N-1: sampled pass@N
        if n_samples > 1:
            n_samp = n_samples - 1
            samp_bs = max(1, batch_size // 2)
            for start in range(0, len(rows), samp_bs):
                batch_p = prompts[start : start + samp_bs]
                enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(model.device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    num_return_sequences=n_samp,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                for i in range(len(batch_p)):
                    for k in range(n_samp):
                        txt = tok.decode(gen[i * n_samp + k, in_len:], skip_special_tokens=True).strip()
                        all_cands[start + i].append(txt)

    records: list[dict[str, Any]] = []
    tot_valid_syn = 0
    tot_cands_all = 0
    for idx, r in enumerate(rows):
        cands = all_cands[idx]
        valid_syn_row = sum(1 for c in cands if parse_surgical_patch(c) is not None)
        tot_valid_syn += valid_syn_row
        tot_cands_all += len(cands)

        p1_pass = False
        pn_pass = False
        best_patched: str | None = None
        best_patch_text: str | None = None
        best_reward = -1.0
        seen_patched: set[str] = set()

        for ci, c_txt in enumerate(cands):
            patch = parse_surgical_patch(c_txt)
            patched_key: str | None = None
            if patch is not None:
                try:
                    pw = apply_surgical_patch(normalize_u32_words(r["draft_u32_words"]), patch)
                    patched_key = " ".join(pw)
                except ValueError:
                    patched_key = None

            if patched_key is not None and patched_key in seen_patched:
                continue
            if patched_key is not None:
                seen_patched.add(patched_key)

            sc = score_surgical_patch_completion(
                c_txt,
                draft_u32_words=r["draft_u32_words"],
                target_u32_words=r["target_u32_words"],
                abi=r.get("abi", "scalar"),
                in_rw=bool(r.get("in_rw", False)),
                secret_x2=bool(r.get("secret_x2", False)),
                z3_timeout_ms=1200,
            )
            if sc["reward"] > best_reward:
                best_reward = sc["reward"]
                best_patched = sc["patched_words"]
                best_patch_text = c_txt
            if sc["proved_equiv"]:
                if ci == 0:
                    p1_pass = True
                pn_pass = True
                break

        records.append(
            {
                "id": r["id"],
                "split": r.get("split", ""),
                "abi": r.get("abi", "scalar"),
                "p1_z3": p1_pass,
                "pn_z3": pn_pass,
                "valid_syntax_cands": valid_syn_row,
                "total_cands": len(cands),
                "best_reward": round(best_reward, 4),
                "best_patched_u32_words": best_patched,
                "best_patch_text": best_patch_text,
                "draft_u32_words": r["draft_u32_words"],
                "target_u32_words": r["target_u32_words"],
            }
        )

    n_tot = len(records)
    p1_cnt = sum(1 for x in records if x["p1_z3"])
    pn_cnt = sum(1 for x in records if x["pn_z3"])
    syn_rate = tot_valid_syn / max(1, tot_cands_all)

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("\n".join(json.dumps(x) for x in records) + "\n")

    summary = {
        "label": label,
        "n": n_tot,
        "n_samples": n_samples,
        "pass1_z3": p1_cnt,
        "pass1_pct": round(100.0 * p1_cnt / max(1, n_tot), 2),
        f"pass{n_samples}_z3": pn_cnt,
        f"pass{n_samples}_pct": round(100.0 * pn_cnt / max(1, n_tot), 2),
        "valid_patch_syntax_pct": round(100.0 * syn_rate, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[eval {label}] {json.dumps(summary)}", flush=True)
    return summary


def live_dark_memory_triage(
    model,
    tok,
    train_rows: list[dict[str, Any]],
    *,
    per_split_budget: int = 160,
    n_rollouts: int = 6,
    batch_size: int = 16,
    max_new_tokens: int = 192,
    temperature: float = 0.95,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """On-policy Dark-Memory triage right before Stage 2 GRPO.

    Filters out both `SOLVED_ALL` (`k == n_rollouts`) and `STRICTLY_ABSENT` (`k == 0`, zero variance)
    so Stage 2 GRPO allocates ~100% of rollout compute to verified Dark-Memory prompts (`0 < k < N`).
    """
    import torch

    t0 = time.time()
    rng = random.Random(7199)
    by_split: dict[str, list[dict[str, Any]]] = {}
    for r in train_rows:
        by_split.setdefault(str(r.get("split") or "train"), []).append(r)

    candidates: list[dict[str, Any]] = []
    for sp in sorted(by_split.keys()):
        bucket = list(by_split[sp])
        rng.shuffle(bucket)
        candidates.extend(bucket[:per_split_budget])

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH}, {"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in candidates
    ]

    model.eval()
    all_gens: list[list[str]] = [[] for _ in candidates]
    with torch.inference_mode():
        for start in range(0, len(candidates), batch_size):
            batch_p = prompts[start : start + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=n_rollouts,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for i in range(len(batch_p)):
                for k in range(n_rollouts):
                    all_gens[start + i].append(tok.decode(gen[i * n_rollouts + k, in_len:], skip_special_tokens=True).strip())

    solved_all: list[dict[str, Any]] = []
    dark_verified: list[dict[str, Any]] = []
    dark_near_miss: list[dict[str, Any]] = []
    strictly_absent: list[dict[str, Any]] = []

    for r, gens in zip(candidates, all_gens):
        z3_passes = 0
        rewards: list[float] = []
        cache: dict[str, dict[str, Any]] = {}
        for g in gens:
            if g in cache:
                sc = cache[g]
            else:
                sc = score_surgical_patch_completion(
                    g,
                    draft_u32_words=r["draft_u32_words"],
                    target_u32_words=r["target_u32_words"],
                    abi=r.get("abi", "scalar"),
                    z3_timeout_ms=800,
                )
                cache[g] = sc
            rewards.append(float(sc["reward"]))
            if sc["proved_equiv"]:
                z3_passes += 1

        r_spread = max(rewards) - min(rewards) if rewards else 0.0
        if z3_passes == n_rollouts:
            solved_all.append(r)
        elif 0 < z3_passes < n_rollouts:
            dark_verified.append({**r, "_triage_z3_passes": z3_passes})
        elif r_spread >= 0.12 and max(rewards) >= 0.25:
            dark_near_miss.append({**r, "_triage_z3_passes": 0})
        else:
            strictly_absent.append(r)

    # Prioritize verified dark memories (strictly intermediate 0 < k < N); top up with near-misses only if small
    selected = list(dark_verified)
    if len(selected) < 180 and dark_near_miss:
        rng.shuffle(dark_near_miss)
        selected.extend(dark_near_miss[: max(0, 220 - len(selected))])
    if not selected:
        selected = candidates[:200]
    rng.shuffle(selected)

    tot = max(1, len(candidates))
    wasted_avoided = len(solved_all) + len(strictly_absent)
    triage_stats = {
        "candidates_screened": len(candidates),
        "n_rollouts": n_rollouts,
        "SOLVED_ALL": len(solved_all),
        "DARK_MEMORY_VERIFIED": len(dark_verified),
        "DARK_MEMORY_NEAR_MISS": len(dark_near_miss),
        "STRICTLY_ABSENT": len(strictly_absent),
        "selected_for_grpo": len(selected),
        "selected_by_split": {
            sp: sum(1 for x in selected if x.get("split") == sp) for sp in sorted(by_split.keys())
        },
        "wasted_zero_variance_avoided_pct": round(100.0 * wasted_avoided / tot, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[exp71] LIVE DARK-MEMORY TRIAGE: {json.dumps(triage_stats)}", flush=True)
    return selected, triage_stats


def run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    from mlx_compiler.nullspace_guard import collect_anchor_bank_torch, make_nullspace_sft_trainer_cls
    from mlx_compiler.sink_hygiene import audit_prompt_sink_hygiene

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(data_dir / "train_patch_sft.jsonl")
    val_rows = _load_jsonl(data_dir / "val_patch_sft.jsonl")
    onp_rows = _load_jsonl(data_dir / "eval_onpolicy_exp52.jsonl")
    crypto_rows = _load_jsonl(data_dir / "eval_upstream_crypto_ct.jsonl")
    anchor_train_rows = _load_jsonl(data_dir / "anchors_exp52_z3.jsonl")
    anchor_eval_rows = _load_jsonl(data_dir / "eval_anchor_compile_100.jsonl")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[exp71] GPU={gpu_name} ({vram_gb:.1f} GB) dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    def _fmt_patch_prompt(user_prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=dtype, device_map="auto", trust_remote_code=True
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=dtype, device_map="auto", trust_remote_code=True
        )

    if args.warm_merge_adapter and Path(args.warm_merge_adapter).exists():
        _merge_peft_pure_pytorch(base_model, Path(args.warm_merge_adapter))

    report: dict[str, Any] = {
        "schema": "anc-round8-5-exp71-report-v1",
        "gpu": gpu_name,
        "base_model": args.base_model,
        "warm_merge_adapter": str(args.warm_merge_adapter) if args.warm_merge_adapter else None,
        "nullspace_lambda": args.nullspace_lambda,
        "stage0_base_eval": {},
        "stage1_sft_eval": {},
        "dark_memory_triage": {},
        "stage2_grpo_eval": {},
    }

    # -------------------------------------------------------------------------
    # STAGE 0: Baseline `exp52` Anchor Retention Eval & SVD Basis Collection
    #          (MUST run BEFORE `get_peft_model` so Linear `.weight` hooks match!)
    # -------------------------------------------------------------------------
    if anchor_eval_rows:
        report["stage0_base_eval"]["anchor_compile"] = evaluate_anchor_compile(
            base_model, tok, anchor_eval_rows, label="stage0_exp52_base/anchor_compile_100", batch_size=args.eval_batch_size
        )

    sft_dir = out_dir / "stage1_sft_adapter"
    if args.resume_stage1 and (sft_dir / "adapter_model.safetensors").exists():
        print(f"[exp71] Resuming existing Stage 1 SFT adapter from {sft_dir}", flush=True)
        sft_model = PeftModel.from_pretrained(base_model, str(sft_dir), is_trainable=True)
        sft_model.print_trainable_parameters()
        report["sft_elapsed_s"] = 0.0
    else:
        anchor_bank = None
        if args.nullspace_lambda > 0.0 and anchor_train_rows:
            anc_prompts = [
                tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                for r in anchor_train_rows[:384]
                if r.get("messages")
            ]
            t_anc = time.time()
            anchor_bank = collect_anchor_bank_torch(
                base_model, tok, anc_prompts, max_rank=64, batch_size=16, max_length=768
            )
            assert len(anchor_bank) > 0, "Failed to collect any anchor layers for NullSpaceSFTTrainer!"
            mean_energy = sum(v.explained_energy for v in anchor_bank.values()) / len(anchor_bank)
            print(
                f"[exp71] Collected SVD U_bg on {len(anchor_bank)} layers from {len(anc_prompts)} exp52 anchors "
                f"(mean_energy={mean_energy:.4f}, {time.time() - t_anc:.1f}s)",
                flush=True,
            )
            report["nullspace_anchor_layers"] = len(anchor_bank)
            report["nullspace_mean_energy"] = round(mean_energy, 5)

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()

        # Gentle curriculum: shuffle within length buckets so 1-word, midblock, and full-rewrite mix smoothly
        rng = random.Random(71)
        ordered = list(train_rows)
        rng.shuffle(ordered)
        ordered.sort(key=lambda r: (0 if r["patch_replacement_len"] <= 1 else (1 if r["patch_replacement_len"] <= 4 else 2)))

        eos = tok.eos_token or ""
        sft_prompts = [_fmt_patch_prompt(r["prompt"]) for r in ordered]
        sink_rep = audit_prompt_sink_hygiene(sft_prompts)
        print(f"[exp71] Qwen2.5 pos-0 sink hygiene: {json.dumps(sink_rep)}", flush=True)
        if not sink_rep["ok"]:
            raise RuntimeError(f"Qwen2.5 pos-0 sink hygiene failed: {sink_rep['issues']}")

        sft_ds = Dataset.from_dict(
            {
                "prompt": sft_prompts,
                "completion": [r["completion"].strip() + eos for r in ordered],
            }
        )
        sft_cfg = SFTConfig(
            output_dir=str(sft_dir),
            num_train_epochs=args.sft_epochs,
            per_device_train_batch_size=args.sft_batch_size,
            gradient_accumulation_steps=args.sft_grad_accum,
            learning_rate=args.sft_lr,
            lr_scheduler_type="cosine",
            warmup_steps=15,
            bf16=use_bf16,
            fp16=not use_bf16,
            logging_steps=25,
            save_strategy="no",
            completion_only_loss=True,
            max_length=1280,
            report_to="none",
        )
        t0 = time.time()
        if anchor_bank and args.nullspace_lambda > 0.0:
            NSSFTTrainer = make_nullspace_sft_trainer_cls()
            print(f"[exp71] Stage 1 NullSpaceSFTTrainer (lambda_bg={args.nullspace_lambda}, layers={len(anchor_bank)})", flush=True)
            sft_trainer = NSSFTTrainer(
                model=model,
                args=sft_cfg,
                train_dataset=sft_ds,
                processing_class=tok,
                anchor_bank=anchor_bank,
                lambda_bg=args.nullspace_lambda,
            )
        else:
            sft_trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=sft_ds, processing_class=tok)

        sft_trainer.train()
        sft_model = sft_trainer.model
        sft_model.save_pretrained(str(sft_dir))
        tok.save_pretrained(str(sft_dir))
        report["sft_elapsed_s"] = round(time.time() - t0, 1)
        print(f"[exp71] Stage 1 NullSpace SFT done in {report['sft_elapsed_s']}s -> {sft_dir}", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 1 EVALS (All 4 suites, max_new_tokens=192)
    # -------------------------------------------------------------------------
    report["stage1_sft_eval"]["val_patch"] = evaluate_patch_best_of_n(
        sft_model, tok, val_rows, label="stage1_sft/val_patch_240",
        n_samples=args.eval_n, batch_size=args.eval_batch_size, out_jsonl=out_dir / "eval_sft_val_patch.jsonl",
    )
    report["stage1_sft_eval"]["onpolicy_exp52"] = evaluate_patch_best_of_n(
        sft_model, tok, onp_rows, label="stage1_sft/onpolicy_exp52_333",
        n_samples=args.eval_n, batch_size=args.eval_batch_size, out_jsonl=out_dir / "eval_sft_onpolicy_exp52.jsonl",
    )
    report["stage1_sft_eval"]["upstream_crypto"] = evaluate_patch_best_of_n(
        sft_model, tok, crypto_rows, label="stage1_sft/upstream_crypto_9",
        n_samples=args.eval_n, batch_size=min(8, args.eval_batch_size), out_jsonl=out_dir / "eval_sft_upstream_crypto.jsonl",
    )
    if anchor_eval_rows:
        report["stage1_sft_eval"]["anchor_compile"] = evaluate_anchor_compile(
            sft_model, tok, anchor_eval_rows, label="stage1_sft/anchor_compile_100", batch_size=args.eval_batch_size
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STAGE 1.5 + STAGE 2: Live Dark-Memory Triage -> Triaged Z3 GRPO
    # -------------------------------------------------------------------------
    if args.grpo_steps > 0:
        triaged_pool, triage_stats = live_dark_memory_triage(
            sft_model,
            tok,
            train_rows,
            per_split_budget=args.triage_per_split,
            n_rollouts=args.triage_rollouts,
            batch_size=max(8, args.eval_batch_size // 2),
        )
        report["dark_memory_triage"] = triage_stats
        (out_dir / "triage_stage1_grpo_pool.json").write_text(json.dumps(triage_stats, indent=2) + "\n")

        grpo_ds = Dataset.from_dict(
            {
                "prompt": [_fmt_patch_prompt(r["prompt"]) for r in triaged_pool],
                "draft_u32_words": [r["draft_u32_words"] for r in triaged_pool],
                "target_u32_words": [r["target_u32_words"] for r in triaged_pool],
                "abi": [r.get("abi", "scalar") for r in triaged_pool],
            }
        )

        def z3_patch_reward_fn(
            completions: list[Any],
            draft_u32_words: list[str],
            target_u32_words: list[str],
            abi: list[str],
            **kwargs: Any,
        ) -> list[float]:
            out_r: list[float] = []
            for comp, d_w, t_w, a in zip(completions, draft_u32_words, target_u32_words, abi):
                res = score_surgical_patch_completion(
                    comp, draft_u32_words=d_w, target_u32_words=t_w, abi=a, z3_timeout_ms=900
                )
                out_r.append(float(res["reward"]))
            return out_r

        grpo_dir = out_dir / "stage2_grpo_ckpts"
        grpo_cfg = GRPOConfig(
            output_dir=str(grpo_dir),
            max_steps=args.grpo_steps,
            per_device_train_batch_size=args.grpo_batch_size,
            gradient_accumulation_steps=args.grpo_grad_accum,
            num_generations=args.grpo_num_generations,
            max_completion_length=192,
            temperature=0.95,
            learning_rate=args.grpo_lr,
            beta=args.grpo_beta,
            bf16=use_bf16,
            fp16=not use_bf16,
            logging_steps=5,
            save_strategy="no",
            report_to="none",
        )
        t1 = time.time()
        sft_model.train()
        grpo_trainer = GRPOTrainer(
            model=sft_model,
            reward_funcs=z3_patch_reward_fn,
            args=grpo_cfg,
            train_dataset=grpo_ds,
            processing_class=tok,
        )
        grpo_trainer.train()
        report["grpo_elapsed_s"] = round(time.time() - t1, 1)
        final_dir = out_dir / "exp71_r85_triaged_patch_grpo"
        grpo_trainer.model.save_pretrained(str(final_dir))
        tok.save_pretrained(str(final_dir))
        print(f"[exp71] Stage 2 Triaged GRPO ({args.grpo_steps} steps) done in {report['grpo_elapsed_s']}s -> {final_dir}", flush=True)

        report["stage2_grpo_eval"]["val_patch"] = evaluate_patch_best_of_n(
            grpo_trainer.model, tok, val_rows, label="stage2_grpo/val_patch_240",
            n_samples=args.eval_n, batch_size=args.eval_batch_size, out_jsonl=out_dir / "eval_grpo_val_patch.jsonl",
        )
        report["stage2_grpo_eval"]["onpolicy_exp52"] = evaluate_patch_best_of_n(
            grpo_trainer.model, tok, onp_rows, label="stage2_grpo/onpolicy_exp52_333",
            n_samples=args.eval_n, batch_size=args.eval_batch_size, out_jsonl=out_dir / "eval_grpo_onpolicy_exp52.jsonl",
        )
        report["stage2_grpo_eval"]["upstream_crypto"] = evaluate_patch_best_of_n(
            grpo_trainer.model, tok, crypto_rows, label="stage2_grpo/upstream_crypto_9",
            n_samples=args.eval_n, batch_size=min(8, args.eval_batch_size), out_jsonl=out_dir / "eval_grpo_upstream_crypto.jsonl",
        )
        if anchor_eval_rows:
            report["stage2_grpo_eval"]["anchor_compile"] = evaluate_anchor_compile(
                grpo_trainer.model, tok, anchor_eval_rows, label="stage2_grpo/anchor_compile_100", batch_size=args.eval_batch_size
            )

    rep_path = out_dir / "exp71_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[exp71] FINAL REPORT -> {rep_path}\n{json.dumps(report, indent=2)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 8.5 exp71 Multi-Scale Null-Space SFT + Live Dark-Memory GRPO")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "round8_5_exp71")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "round8_5_exp71")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--warm-merge-adapter", default=None)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--sft-epochs", type=float, default=2.0)
    ap.add_argument("--sft-batch-size", type=int, default=16)
    ap.add_argument("--sft-grad-accum", type=int, default=2)
    ap.add_argument("--sft-lr", type=float, default=2.0e-4)
    ap.add_argument("--nullspace-lambda", type=float, default=0.15)
    ap.add_argument("--triage-per-split", type=int, default=160)
    ap.add_argument("--triage-rollouts", type=int, default=6)
    ap.add_argument("--grpo-steps", type=int, default=75)
    ap.add_argument("--grpo-batch-size", type=int, default=4)
    ap.add_argument("--grpo-grad-accum", type=int, default=2)
    ap.add_argument("--grpo-num-generations", type=int, default=8)
    ap.add_argument("--grpo-lr", type=float, default=5e-6)
    ap.add_argument("--grpo-beta", type=float, default=0.05)
    ap.add_argument("--eval-n", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=24)
    ap.add_argument("--resume-stage1", action="store_true")
    args = ap.parse_args()
    run_training(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
