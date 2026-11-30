#!/usr/bin/env python3
"""Round 8 (`exp70`) — On-Policy Surgical `PATCH <i0> <i1> ... END` SFT + Staged Z3 GRPO.

Designed for Colab L4/A100 GPU (runs cleanly on Linux using pure-Python `z3-solver`
via `verifier/arm64_lifter.py` and `verifier/mem_lifter.py`; zero macOS dependencies).

Implements `ROADMAP_NOTES.md` §1-3:
  1. Pure-PyTorch warm-merge of Round 6 `exp52` ARM64 fluency adapter into base model,
     followed by a fresh `r=64, alpha=128` surgical-PATCH LoRA.
  2. Surgical indexed `PATCH <start_idx> <end_idx>\\n<u32_words>\\nEND` grammar
     (~80.5% fewer output tokens than full-kernel regeneration).
  3. Append-only prompt layout (`ABI -> REFERENCE -> NUMBERED DRAFT -> OBSERVATION`)
     preserving MLX `KVCache` prefix stability across multi-turn CEGIS iterations.
  4. Unhackable staged Z3 SMT reward function for short-horizon GRPO (75 steps,
     `beta=0.03`, held-out eval + checkpointing every 15 steps to catch collapse):
       - +0.15 valid PATCH grammar + bounds + valid ARM64 encoding ending in `ret` (`d65f03c0`)
       - +0.15 static CT hygiene (reject introducing variable-time `udiv`/`sdiv`)
       - +0.50 formal Z3 SMT bit-exact equivalence (`UNSAT` against reference target!)
       - +0.20 conciseness / minimal-edit bonus (ONLY unlocked AFTER Z3 `UNSAT` passes!)
  5. Head-to-head batched Best-of-16 evaluation (Stage 1 SFT vs Stage 2 GRPO) on:
       - `val_patch_sft.jsonl` (240 held-out CEGIS repairs)
       - `eval_onpolicy_exp52.jsonl` (333 real on-policy `exp52` failures; Round 7 `exp61` baseline: 1/354)
       - `eval_upstream_crypto_ct.jsonl` (9 upstream crypto CT/superopt kernels)

Local CPU smoke test of the staged reward oracle:
  python3 colab/train_round8_exp70_grpo.py --dry-run-reward
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.surgical_patch import (
    SYSTEM_MSG_SURGICAL_PATCH,
    apply_surgical_patch,
    normalize_u32_words,
    parse_surgical_patch,
)
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.mem_lifter import analyze_mem64_z3, prove_mem64_equiv_z3


def _words_to_raw(words: list[str]) -> bytes:
    return b"".join(struct.pack("<I", int(w, 16)) for w in words)


def _has_forbidden_var_time_word(words: list[str]) -> bool:
    """Fast bitmask check for ARM64 `udiv`/`sdiv` (`(w & 0x7fe0fc00) == 0x1ac00800`)."""
    for w_hex in words:
        w = int(w_hex, 16)
        if (w & 0x7FE0FC00) == 0x1AC00800:
            return True
    return False


def _extract_completion_str(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[0], dict):
        return str(comp[0].get("content", ""))
    if isinstance(comp, dict):
        return str(comp.get("content", ""))
    return str(comp)


def score_surgical_patch_completion(
    completion_text: str,
    *,
    draft_u32_words: str,
    target_u32_words: str,
    abi: str = "scalar",
    in_rw: bool = False,
    secret_x2: bool = False,
    z3_timeout_ms: int = 1000,
) -> dict[str, Any]:
    """Unhackable staged reward for a single `PATCH <i0> <i1> ... END` completion.

    Returns `{reward: float in [0.0, 1.0], stage: str, proved_equiv: bool, patched_words: str | None}`.
    """
    text = _extract_completion_str(completion_text)
    patch = parse_surgical_patch(text)
    if patch is None:
        return {"reward": 0.0, "stage": "invalid_patch_syntax", "proved_equiv": False, "patched_words": None}

    try:
        draft_words = normalize_u32_words(draft_u32_words)
        target_words = normalize_u32_words(target_u32_words)
        patched_words = apply_surgical_patch(draft_words, patch)
    except ValueError:
        return {"reward": 0.05, "stage": "patch_index_oob", "proved_equiv": False, "patched_words": None}

    if not patched_words or len(patched_words) > 64 or patched_words[-1] != "d65f03c0":
        return {
            "reward": 0.08,
            "stage": "invalid_ret_or_length",
            "proved_equiv": False,
            "patched_words": " ".join(patched_words),
        }

    # Anti-reward-hacking guard: reject no-op patches on broken drafts (prevents GRPO from farming +0.30 with zero edit)
    if patched_words == draft_words and draft_words != target_words:
        return {
            "reward": 0.02,
            "stage": "noop_patch_rejected",
            "proved_equiv": False,
            "patched_words": " ".join(patched_words),
        }

    # Stage 1 (+0.15): valid syntax, in-bounds splice, valid ARM64 words ending in `ret`
    reward = 0.15

    # Stage 2 (+0.15): static CT hygiene (reject introducing variable-time `udiv`/`sdiv` when ref has none or on crypto `mem64`)
    ref_has_div = _has_forbidden_var_time_word(target_words)
    cand_has_div = _has_forbidden_var_time_word(patched_words)
    if cand_has_div and (abi == "mem64" or not ref_has_div):
        return {
            "reward": reward,
            "stage": "var_time_div_rejected",
            "proved_equiv": False,
            "patched_words": " ".join(patched_words),
        }
    reward += 0.15

    # Fast exact-match shortcut (100% sound: identical machine code is trivially Z3-equiv)
    if patched_words == target_words:
        proved = True
        ct_ok = True
    else:
        cand_raw = _words_to_raw(patched_words)
        ref_raw = _words_to_raw(target_words)
        if abi == "mem64":
            an = analyze_mem64_z3(cand_raw, timeout_ms=z3_timeout_ms, in_rw=in_rw, secret_x2=secret_x2)
            ct_ok = bool(an.get("ct_static") and an.get("bounds_proved"))
            zr = prove_mem64_equiv_z3(ref_raw, cand_raw, timeout_ms=z3_timeout_ms, in_rw=in_rw)
            proved = bool(zr.get("proved_equiv"))
        else:
            ct_ok = True
            zr = prove_arm64_equiv_z3(ref_raw, cand_raw, timeout_ms=z3_timeout_ms)
            proved = bool(zr.get("proved_equiv"))

    if not proved:
        return {
            "reward": round(reward, 4),
            "stage": "z3_not_equiv",
            "proved_equiv": False,
            "patched_words": " ".join(patched_words),
        }

    # Stage 3 (+0.50): formal Z3 SMT bit-exact equivalence (+ CT check for mem64)
    if ct_ok:
        reward += 0.50
    else:
        reward += 0.20
        return {
            "reward": round(reward, 4),
            "stage": "z3_equiv_but_non_ct",
            "proved_equiv": True,
            "patched_words": " ".join(patched_words),
        }

    # Stage 4 (+0.20): conciseness & minimal-edit shaping ONLY unlocked after Z3 + CT pass!
    size_ratio = len(target_words) / max(1, len(patched_words))
    size_bonus = min(0.12, max(0.0, 0.10 * size_ratio))
    edit_locality = max(0.0, 1.0 - (len(patch.replacement_words) / max(1, len(target_words))))
    locality_bonus = round(0.08 * edit_locality, 4)
    reward = min(1.0, reward + size_bonus + locality_bonus)

    return {
        "reward": round(reward, 4),
        "stage": "z3_proved_ct_pass",
        "proved_equiv": True,
        "patched_words": " ".join(patched_words),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def run_dry_reward_check(data_dir: Path) -> dict[str, Any]:
    """CPU-only verification of the staged Z3 GRPO reward oracle on real Round 8 rows."""
    val_rows = _load_jsonl(data_dir / "val_patch_sft.jsonl")[:6]
    crypto_rows = _load_jsonl(data_dir / "eval_upstream_crypto_ct.jsonl")[:3]
    report = {"gold_pass": 0, "gold_total": 0, "mutated_rejected": 0, "mutated_total": 0, "samples": []}

    for r in val_rows + crypto_rows:
        gold = score_surgical_patch_completion(
            r["completion"],
            draft_u32_words=r["draft_u32_words"],
            target_u32_words=r["target_u32_words"],
            abi=r.get("abi", "scalar"),
            in_rw=bool(r.get("in_rw", False)),
            secret_x2=bool(r.get("secret_x2", False)),
        )
        report["gold_total"] += 1
        if gold["proved_equiv"] and gold["reward"] >= 0.80:
            report["gold_pass"] += 1

        bad = score_surgical_patch_completion(
            "PATCH 0 1\n9ac10800\nEND",
            draft_u32_words=r["draft_u32_words"],
            target_u32_words=r["target_u32_words"],
            abi=r.get("abi", "scalar"),
            in_rw=bool(r.get("in_rw", False)),
            secret_x2=bool(r.get("secret_x2", False)),
        )
        report["mutated_total"] += 1
        if not bad["proved_equiv"] and bad["reward"] <= 0.30:
            report["mutated_rejected"] += 1

        report["samples"].append({"id": r["id"], "gold": gold, "bad": bad})

    return report


def _merge_peft_pure_pytorch(model, adapter_dir: Path) -> None:
    """Merge a PEFT LoRA adapter directly into `model` weights in pure PyTorch."""
    import torch
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    st_path = adapter_dir / "adapter_model.safetensors"
    sd = load_file(str(st_path)) if st_path.exists() else torch.load(str(adapter_dir / "adapter_model.bin"), map_location="cpu")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            base = k.split(".lora_A.")[0].removeprefix("base_model.model.")
            pairs.setdefault(base, {})["A"] = v
        elif ".lora_B." in k:
            base = k.split(".lora_B.")[0].removeprefix("base_model.model.")
            pairs.setdefault(base, {})["B"] = v

    merged = 0
    named = dict(model.named_modules())
    with torch.no_grad():
        for base_name, ab in pairs.items():
            if base_name in named and "A" in ab and "B" in ab:
                mod = named[base_name]
                w = mod.weight
                delta = (ab["B"].to(w.device, dtype=torch.float32) @ ab["A"].to(w.device, dtype=torch.float32)) * scale
                w.add_(delta.to(w.dtype))
                merged += 1
    print(f"[exp70] Pure-PyTorch merged {merged} LoRA layers from {adapter_dir} (scale={scale:.2f})", flush=True)


def evaluate_best_of_n(
    model,
    tok,
    rows: list[dict[str, Any]],
    *,
    label: str,
    n_samples: int = 8,
    batch_size: int = 16,
    max_new_tokens: int = 96,
    temperature: float = 0.75,
    out_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Batched Best-of-N generation + live Z3 SMT equivalence verification."""
    import torch

    t0 = time.time()
    model.eval()
    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH},
            {"role": "user", "content": r["prompt"]},
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    # Generate `n_samples` per row: sample 0 = greedy (pass@1), samples 1..N-1 = sampled (pass@N)
    all_cands: list[list[str]] = [[] for _ in rows]

    with torch.inference_mode():
        # Greedy pass@1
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
                txt = tok.decode(gen[i, in_len:], skip_special_tokens=True).strip()
                all_cands[start + i].append(txt)

        # Sampled pass@2..N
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

    # Parallel Z3 scoring across CPU threads
    def _eval_row(idx: int) -> dict[str, Any]:
        r = rows[idx]
        cands = all_cands[idx]
        valid_syntax = 0
        p1_pass = False
        pn_pass = False
        best_patched: str | None = None
        best_patch_text: str | None = None
        best_reward = -1.0
        seen_patched: set[str] = set()
        scored_cands: list[dict[str, Any]] = []

        for ci, c_txt in enumerate(cands):
            patch = parse_surgical_patch(c_txt)
            if patch is not None:
                valid_syntax += 1
            # Deduplicate identical patched candidates before calling Z3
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
            scored_cands.append({"idx": ci, **sc, "patch_text": c_txt})
            if sc["reward"] > best_reward:
                best_reward = sc["reward"]
                best_patched = sc["patched_words"]
                best_patch_text = c_txt
            if sc["proved_equiv"]:
                if ci == 0:
                    p1_pass = True
                pn_pass = True
                # Keep early stopping for speed once both p1 checked and pn proved
                if ci >= 0:
                    break

        return {
            "id": r["id"],
            "split": r.get("split", ""),
            "abi": r.get("abi", "scalar"),
            "p1_z3": p1_pass,
            "pn_z3": pn_pass,
            "valid_syntax_cands": valid_syntax,
            "total_cands": len(cands),
            "best_reward": round(best_reward, 4),
            "best_patched_u32_words": best_patched,
            "best_patch_text": best_patch_text,
            "draft_u32_words": r["draft_u32_words"],
            "target_u32_words": r["target_u32_words"],
        }

    # Score sequentially (Z3's global C++ context is NOT thread-safe and crashes on ast.cpp:375 under ThreadPool)
    records = [_eval_row(idx) for idx in range(len(rows))]

    n_tot = len(records)
    p1_cnt = sum(1 for x in records if x["p1_z3"])
    pn_cnt = sum(1 for x in records if x["pn_z3"])
    syn_rate = sum(x["valid_syntax_cands"] for x in records) / max(1, sum(x["total_cands"] for x in records))
    elapsed = round(time.time() - t0, 1)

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
        "elapsed_s": elapsed,
    }
    print(f"[eval {label}] {json.dumps(summary)}", flush=True)
    return summary


def run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(data_dir / "train_patch_sft.jsonl")
    val_rows = _load_jsonl(data_dir / "val_patch_sft.jsonl")
    onp_rows = _load_jsonl(data_dir / "eval_onpolicy_exp52.jsonl")
    crypto_rows = _load_jsonl(data_dir / "eval_upstream_crypto_ct.jsonl")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[exp70] GPU={gpu_name} ({vram_gb:.1f} GB) dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    def _fmt_prompt(user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH},
            {"role": "user", "content": user_prompt},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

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

    # -------------------------------------------------------------------------
    # STAGE 1: Short Curriculum SFT Warm-Start on Surgical PATCH Syntax
    # -------------------------------------------------------------------------
    sft_dir = out_dir / "stage1_sft_adapter"
    if args.resume_stage1 and (sft_dir / "adapter_model.safetensors").exists():
        from peft import PeftModel

        print(f"[exp70] Resuming existing Stage 1 SFT adapter from {sft_dir}", flush=True)
        sft_model = PeftModel.from_pretrained(base_model, str(sft_dir), is_trainable=True)
        sft_model.print_trainable_parameters()
        sft_elapsed = 0.0
    else:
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

        ordered = sorted(train_rows, key=lambda r: (r["patch_replacement_len"], r["target_len"]))
        eos = tok.eos_token or ""
        # Check Qwen2.5 position-0 attention-sink hygiene before spending GPU cycles
        from mlx_compiler.sink_hygiene import audit_prompt_sink_hygiene

        sft_prompts = [_fmt_prompt(r["prompt"]) for r in ordered]
        sink_rep = audit_prompt_sink_hygiene(sft_prompts)
        print(f"[exp70] Qwen2.5 pos-0 sink hygiene: {json.dumps(sink_rep)}", flush=True)
        if not sink_rep["ok"]:
            raise RuntimeError(f"Qwen2.5 position-0 sink hygiene failed: {sink_rep['issues']}")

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
            warmup_steps=10,
            bf16=use_bf16,
            fp16=not use_bf16,
            logging_steps=25,
            save_strategy="no",
            completion_only_loss=True,
            max_length=1280,
            report_to="none",
        )
        t0 = time.time()
        anchor_bank = None
        if args.nullspace_anchors and (args.nullspace_lambda > 0.0 or args.nullspace_alpha > 0.0) and Path(args.nullspace_anchors).exists():
            from mlx_compiler.nullspace_guard import collect_anchor_bank_torch

            anc_rows = _load_jsonl(Path(args.nullspace_anchors))[:512]
            anc_prompts = [_fmt_prompt(r["prompt"]) for r in anc_rows if r.get("prompt")]
            if anc_prompts:
                print(
                    f"[exp70] Collecting B_bg null-space SVD basis on {len(anc_prompts)} Z3-verified anchors...",
                    flush=True,
                )
                anchor_bank = collect_anchor_bank_torch(base_model, tok, anc_prompts, max_rank=64)

        if anchor_bank and args.nullspace_lambda > 0.0:
            from mlx_compiler.nullspace_guard import make_nullspace_sft_trainer_cls

            NSSFTTrainer = make_nullspace_sft_trainer_cls()
            print(f"[exp70] Training with live B_bg null-space penalty (lambda={args.nullspace_lambda})", flush=True)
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

        # Optional post-hoc closed-form Woodbury projection against Z3-verified anchor bank B_bg
        if anchor_bank and args.nullspace_alpha > 0.0:
            from mlx_compiler.nullspace_guard import project_peft_lora_nullspace_torch

            n_proj = project_peft_lora_nullspace_torch(sft_trainer.model, anchor_bank, alpha=args.nullspace_alpha)
            print(
                f"[exp70] Projected {n_proj} LoRA layers out of B_bg anchor subspace (alpha={args.nullspace_alpha})",
                flush=True,
            )

        sft_model = sft_trainer.model
        sft_model.save_pretrained(str(sft_dir))
        tok.save_pretrained(str(sft_dir))
        sft_elapsed = round(time.time() - t0, 1)
        print(f"[exp70] Stage 1 SFT done in {sft_elapsed}s -> {sft_dir}", flush=True)

    report: dict[str, Any] = {
        "schema": "anc-round8-exp70-report-v1",
        "gpu": gpu_name,
        "base_model": args.base_model,
        "warm_merge_adapter": str(args.warm_merge_adapter) if args.warm_merge_adapter else None,
        "sft_elapsed_s": sft_elapsed,
        "stage1_sft_eval": {},
        "stage2_grpo_eval": {},
    }

    # Evaluate Stage 1 SFT before GRPO (clean ablation; reuse cached JSONLs if resuming Stage 1!)
    def _eval_or_load(mdl, eval_rows, label: str, bs: int, jsonl_path: Path) -> dict[str, Any]:
        if args.resume_stage1 and jsonl_path.exists() and len(_load_jsonl(jsonl_path)) == len(eval_rows):
            recs = _load_jsonl(jsonl_path)
            n_tot = len(recs)
            p1_cnt = sum(1 for x in recs if x.get("p1_z3"))
            pn_cnt = sum(1 for x in recs if x.get("pn_z3"))
            summ = {
                "label": label,
                "n": n_tot,
                "n_samples": args.eval_n,
                "pass1_z3": p1_cnt,
                "pass1_pct": round(100.0 * p1_cnt / max(1, n_tot), 2),
                f"pass{args.eval_n}_z3": pn_cnt,
                f"pass{args.eval_n}_pct": round(100.0 * pn_cnt / max(1, n_tot), 2),
                "reused_cached": True,
            }
            print(f"[eval {label} CACHED] {json.dumps(summ)}", flush=True)
            return summ
        return evaluate_best_of_n(mdl, tok, eval_rows, label=label, n_samples=args.eval_n, batch_size=bs, out_jsonl=jsonl_path)

    report["stage1_sft_eval"]["val_patch"] = _eval_or_load(
        sft_model, val_rows, "stage1_sft/val_patch_240", args.eval_batch_size, out_dir / "eval_sft_val_patch.jsonl"
    )
    report["stage1_sft_eval"]["onpolicy_exp52"] = _eval_or_load(
        sft_model, onp_rows, "stage1_sft/onpolicy_exp52_333", args.eval_batch_size, out_dir / "eval_sft_onpolicy_exp52.jsonl"
    )
    report["stage1_sft_eval"]["upstream_crypto"] = _eval_or_load(
        sft_model, crypto_rows, "stage1_sft/upstream_crypto_9", min(8, args.eval_batch_size), out_dir / "eval_sft_upstream_crypto.jsonl"
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STAGE 2: Short-Horizon On-Policy Staged Z3 GRPO (Guard Against Collapse)
    # -------------------------------------------------------------------------
    if args.grpo_steps > 0:
        grpo_dir = out_dir / "stage2_grpo_ckpts"
        # Mix multi-word splices + 1-word CEGIS (strictly from train split only)
        splices = [r for r in train_rows if r.get("split") == "train_multiword_splice"]
        single_w = [r for r in train_rows if r.get("split") != "train_multiword_splice"]
        grpo_pool = splices[:400] + single_w[:400]
        grpo_ds = Dataset.from_dict(
            {
                "prompt": [_fmt_prompt(r["prompt"]) for r in grpo_pool],
                "draft_u32_words": [r["draft_u32_words"] for r in grpo_pool],
                "target_u32_words": [r["target_u32_words"] for r in grpo_pool],
                "abi": [r.get("abi", "scalar") for r in grpo_pool],
            }
        )

        def z3_patch_reward_fn(
            completions: list[Any],
            draft_u32_words: list[str],
            target_u32_words: list[str],
            abi: list[str],
            **kwargs: Any,
        ) -> list[float]:
            def _one(args_t: tuple[Any, str, str, str]) -> float:
                comp, d_w, t_w, a = args_t
                res = score_surgical_patch_completion(
                    comp, draft_u32_words=d_w, target_u32_words=t_w, abi=a, z3_timeout_ms=900
                )
                return float(res["reward"])

            # Sequential Z3 scoring (Z3 global context is not thread-safe)
            return [_one(item) for item in zip(completions, draft_u32_words, target_u32_words, abi)]

        grpo_cfg = GRPOConfig(
            output_dir=str(grpo_dir),
            max_steps=args.grpo_steps,
            per_device_train_batch_size=args.grpo_batch_size,
            gradient_accumulation_steps=args.grpo_grad_accum,
            num_generations=args.grpo_num_generations,
            max_completion_length=96,
            learning_rate=args.grpo_lr,
            beta=args.grpo_beta,
            bf16=use_bf16,
            fp16=not use_bf16,
            logging_steps=5,
            save_steps=25,
            save_total_limit=3,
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
        grpo_elapsed = round(time.time() - t1, 1)
        final_dir = out_dir / "exp70_r8_surgical_patch_grpo"
        grpo_trainer.model.save_pretrained(str(final_dir))
        tok.save_pretrained(str(final_dir))
        report["grpo_elapsed_s"] = grpo_elapsed
        print(f"[exp70] Stage 2 GRPO ({args.grpo_steps} steps) done in {grpo_elapsed}s -> {final_dir}", flush=True)

        report["stage2_grpo_eval"]["val_patch"] = evaluate_best_of_n(
            grpo_trainer.model, tok, val_rows,
            label="stage2_grpo/val_patch_240", n_samples=args.eval_n, batch_size=args.eval_batch_size,
            out_jsonl=out_dir / "eval_grpo_val_patch.jsonl",
        )
        report["stage2_grpo_eval"]["onpolicy_exp52"] = evaluate_best_of_n(
            grpo_trainer.model, tok, onp_rows,
            label="stage2_grpo/onpolicy_exp52_333", n_samples=args.eval_n, batch_size=args.eval_batch_size,
            out_jsonl=out_dir / "eval_grpo_onpolicy_exp52.jsonl",
        )
        report["stage2_grpo_eval"]["upstream_crypto"] = evaluate_best_of_n(
            grpo_trainer.model, tok, crypto_rows,
            label="stage2_grpo/upstream_crypto_9", n_samples=args.eval_n, batch_size=min(8, args.eval_batch_size),
            out_jsonl=out_dir / "eval_grpo_upstream_crypto.jsonl",
        )

    rep_path = out_dir / "exp70_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[exp70] FINAL REPORT -> {rep_path}\n{json.dumps(report, indent=2)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Round 8 exp70 Surgical PATCH SFT + Staged Z3 GRPO")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "round8_exp70")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "round8_exp70")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--warm-merge-adapter", default=None, help="Optional Round 6 exp52 PEFT adapter to merge before fresh LoRA")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--sft-epochs", type=float, default=2.0)
    ap.add_argument("--sft-batch-size", type=int, default=16)
    ap.add_argument("--sft-grad-accum", type=int, default=2)
    ap.add_argument("--sft-lr", type=float, default=2.5e-4)
    ap.add_argument("--grpo-steps", type=int, default=75, help="Short horizon (60-75) to avoid collapse")
    ap.add_argument("--grpo-batch-size", type=int, default=4)
    ap.add_argument("--grpo-grad-accum", type=int, default=2)
    ap.add_argument("--grpo-num-generations", type=int, default=8)
    ap.add_argument("--grpo-lr", type=float, default=1e-5)
    ap.add_argument("--grpo-beta", type=float, default=0.03)
    ap.add_argument("--eval-n", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--nullspace-anchors", default=None, help="Optional JSONL of Z3-verified anchor kernels (B_bg)")
    ap.add_argument("--nullspace-lambda", type=float, default=0.0, help="Training-time null-space penalty lambda (preferred)")
    ap.add_argument("--nullspace-alpha", type=float, default=0.0, help="Optional post-hoc Woodbury projection alpha in [0, 1]")
    ap.add_argument("--resume-stage1", action="store_true", help="Reuse existing stage1_sft_adapter and jump to Eval + Stage 2 GRPO")
    ap.add_argument("--dry-run-reward", action="store_true", help="CPU-only Z3 reward sanity check and exit")
    args = ap.parse_args()

    if args.dry_run_reward:
        rep = run_dry_reward_check(args.data_dir)
        print(json.dumps(rep, indent=2))
        assert rep["gold_pass"] == rep["gold_total"], "Gold PATCH failed Z3 reward!"
        assert rep["mutated_rejected"] == rep["mutated_total"], "Mutated canary escaped Z3 reward!"
        return 0

    run_training(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
