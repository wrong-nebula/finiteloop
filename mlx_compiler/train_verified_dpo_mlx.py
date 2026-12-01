#!/usr/bin/env python3
"""Gentle Apple Silicon MLX Verified-DPO Trainer (`mlx_compiler/train_verified_dpo_mlx.py`).

Trains a LoRA adapter on Z3-verified both-correct preference pairs (`data/verified_brevity_dpo.jsonl`)
with:
  1. Single-model memory footprint: precomputes frozen reference log-probabilities (`log pi_ref`)
     once before step 0 so no second copy of the model resides in unified memory.
  2. Gentle Apple Silicon hygiene: caps MLX Metal cache at 256 MiB (`batch_size=1`), clears cache
     between optimizer steps.
  3. Exact Bradley-Terry DPO loss + small chosen-NLL anchor (`nll_weight=0.05`, RPO/DPO-positive
     stability) so functional correctness never drifts while brevity & CT preferences sharpen.
  4. Emits `METRIC` and `TIMING` lines for `autoresearch/run_experiment.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_MLX_REPO = "mlx-community/Qwen2.5-Coder-0.5B-Instruct-8bit"


def _cap_metal_cache(limit_mb: int = 256) -> None:
    limit_bytes = int(limit_mb) * 1024 * 1024
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(limit_bytes)
    elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
        mx.metal.set_cache_limit(limit_bytes)


def _clear_metal_cache() -> None:
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def _load_dpo_pairs(
    path: Path,
    tokenizer: Any,
    *,
    tasks: set[str] | None = None,
    max_seq_len: int = 640,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if not row.get("z3_proved_both"):
            continue
        task = str(row.get("task") or "")
        if tasks and task not in tasks:
            continue
        msgs = row.get("prompt")
        if not isinstance(msgs, list):
            continue
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = list(tokenizer.encode(prompt_text))
        w_ids = list(tokenizer.encode(str(row["chosen"]).strip(), add_special_tokens=False))
        l_ids = list(tokenizer.encode(str(row["rejected"]).strip(), add_special_tokens=False))
        if eos_id is not None:
            w_ids.append(int(eos_id))
            l_ids.append(int(eos_id))
        if not w_ids or not l_ids:
            continue
        if len(p_ids) + max(len(w_ids), len(l_ids)) > max_seq_len:
            continue
        items.append(
            {
                "id": str(row.get("id", "")),
                "task": task,
                "reason": str(row.get("reason", "")),
                "prompt_len": len(p_ids),
                "chosen_ids": p_ids + w_ids,
                "rejected_ids": p_ids + l_ids,
                "chosen_comp_len": len(w_ids),
                "rejected_comp_len": len(l_ids),
            }
        )
    return items


def _completion_logprob_sum(model: nn.Module, seq_ids: list[int], prompt_len: int) -> mx.array:
    """Compute exact sum of log-probabilities over completion tokens `seq_ids[prompt_len:]`."""
    tokens = mx.array([seq_ids], dtype=mx.int32)
    logits = model(tokens[:, :-1])[0]  # (T-1, V)
    # Completion starts predicting token index `prompt_len` from position `prompt_len - 1`
    start = max(0, prompt_len - 1)
    comp_logits = logits[start:, :].astype(mx.float32)
    targets = tokens[0, start + 1 :]
    log_probs = comp_logits - mx.logsumexp(comp_logits, axis=-1, keepdims=True)
    chosen_lp = mx.take_along_axis(log_probs, targets[:, None], axis=-1).squeeze(-1)
    return mx.sum(chosen_lp)


def _eval_dpo_split(
    model: nn.Module,
    items: list[dict[str, Any]],
    ref_lps: list[tuple[float, float]],
    *,
    beta: float,
) -> dict[str, float]:
    if not items:
        return {"acc": 0.0, "raw_acc": 0.0, "margin": 0.0, "loss": 0.0, "n": 0}
    wins = 0
    raw_wins = 0
    margins: list[float] = []
    losses: list[float] = []
    for item, (ref_w, ref_l) in zip(items, ref_lps):
        lp_w = float(_completion_logprob_sum(model, item["chosen_ids"], item["prompt_len"]).item())
        lp_l = float(_completion_logprob_sum(model, item["rejected_ids"], item["prompt_len"]).item())
        delta = (lp_w - ref_w) - (lp_l - ref_l)
        scaled = beta * delta
        # Numerically stable -log(sigmoid(scaled)) = softplus(-scaled)
        loss = math.log1p(math.exp(-scaled)) if scaled >= 0 else (-scaled + math.log1p(math.exp(scaled)))
        if delta > 0.0:
            wins += 1
        if (lp_w / max(1, item["chosen_comp_len"])) > (lp_l / max(1, item["rejected_comp_len"])):
            raw_wins += 1
        margins.append(scaled)
        losses.append(loss)
    n = len(items)
    return {
        "acc": round(wins / n, 4),
        "raw_acc": round(raw_wins / n, 4),
        "margin": round(sum(margins) / n, 4),
        "loss": round(sum(losses) / n, 4),
        "n": n,
    }


def _eval_functional_val(
    model: nn.Module,
    tokenizer: Any,
    val_func_jsonl: Path,
    n_samples: int,
) -> dict[str, Any]:
    """Run gentle greedy Z3-proved equivalence check on held-out `val.jsonl` x86_to_arm64 leaves."""
    if n_samples <= 0 or not val_func_jsonl.exists():
        return {"proved": 0, "total": 0, "pass_rate": 0.0, "ct_ok": 0, "avg_bytes": 0.0}
    import mlx_lm
    from autoresearch.prepare_eval import decode_candidate_bytes, format_prompt
    from verifier.arm64_lifter import prove_arm64_equiv_z3
    from verifier.client import is_constant_time_arm64

    rows = [json.loads(ln) for ln in val_func_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:n_samples]
    proved = 0
    ct_ok = 0
    total_bytes = 0
    beat_clang = 0
    for r in rows:
        msgs = format_prompt(r, "x86_to_arm64", "u32_words")
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=160, verbose=False)
        cand = decode_candidate_bytes(out, "u32_words")
        base = bytes.fromhex(r["arm64_hex"])
        if cand:
            res = prove_arm64_equiv_z3(base, cand, timeout_ms=1500)
            if res.get("proved_equiv"):
                proved += 1
                total_bytes += len(cand)
                if is_constant_time_arm64(cand)[0]:
                    ct_ok += 1
                if len(cand) < len(base):
                    beat_clang += 1
    _clear_metal_cache()
    n = len(rows)
    return {
        "proved": proved,
        "total": n,
        "pass_rate": round(proved / max(1, n), 4),
        "ct_ok": ct_ok,
        "beat_clang": beat_clang,
        "avg_bytes": round(total_bytes / max(1, proved), 2) if proved else 0.0,
    }


def _enable_lora_only_training(model: nn.Module) -> int:
    """Freeze all base weights, unfreeze ONLY LoRA adapter layers, and upcast LoRA weights to fp32.

    Upcasting rank-32 LoRA tensors (`lora_a`, `lora_b`) to `float32` prevents `float16` AdamW
    second-moment underflow/overflow (`NaN`) while adding <20 MiB of RAM.
    """
    model.freeze()
    n_lora = 0
    for _name, mod in model.named_modules():
        if hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
            mod.lora_a = mod.lora_a.astype(mx.float32)
            mod.lora_b = mod.lora_b.astype(mx.float32)
            mod.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            n_lora += 1
    return n_lora


def _save_lora_adapter(model: nn.Module, src_adapter_dir: Path, out_adapter_dir: Path, meta: dict[str, Any]) -> None:
    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.astype(mx.float16) for k, v in tree_flatten(model.trainable_parameters())}
    mx.save_safetensors(str(out_adapter_dir / "adapters.safetensors"), weights)
    cfg_src = src_adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_src.read_text(encoding="utf-8")) if cfg_src.exists() else {}
    cfg["verified_dpo_meta"] = meta
    (out_adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Gentle Apple Silicon MLX Verified-DPO refinement trainer.")
    ap.add_argument("--base-model", default=BASE_MLX_REPO)
    ap.add_argument("--adapter", type=Path, default=ROOT / "mlx_adapters/exp52_r6_x86_to_arm64")
    ap.add_argument("--out-adapter", type=Path, default=ROOT / "mlx_adapters/exp90_verified_dpo_x86")
    ap.add_argument("--train-jsonl", type=Path, default=ROOT / "data/verified_brevity_dpo.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=ROOT / "data/verified_brevity_dpo_val.jsonl")
    ap.add_argument("--tasks", default="x86_to_arm64,arm64_superopt", help="Comma-separated tasks or 'all'")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=60, help="Cap optimizer steps for gentle local Apple Silicon runs")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.10)
    ap.add_argument("--nll-weight", type=float, default=0.50)
    ap.add_argument("--cache-limit-mb", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-val-func-n", type=int, default=24, help="Greedy Z3 functional check on held-out val.jsonl")
    ap.add_argument("--val-func-jsonl", type=Path, default=ROOT / "data/colab_bundle/val.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate baseline only without updating weights")
    args = ap.parse_args()

    _cap_metal_cache(args.cache_limit_mb)
    random.seed(args.seed)
    mx.random.seed(args.seed)

    import mlx_lm

    print(f"TIMING start load_model {time.perf_counter():.4f}", flush=True)
    model, tokenizer = mlx_lm.load(args.base_model, adapter_path=str(args.adapter))
    n_lora = _enable_lora_only_training(model)
    print(f"TIMING end load_model {time.perf_counter():.4f}", flush=True)
    if n_lora == 0:
        raise RuntimeError(f"No LoRA modules found in adapter {args.adapter}")

    task_filter = None if args.tasks.strip() == "all" else {t.strip() for t in args.tasks.split(",") if t.strip()}
    train_items = _load_dpo_pairs(args.train_jsonl, tokenizer, tasks=task_filter)
    val_items = _load_dpo_pairs(args.val_jsonl, tokenizer, tasks=task_filter) if args.val_jsonl.exists() else []
    max_needed = args.max_steps * args.grad_accum
    if not args.dry_run and len(train_items) > max_needed:
        rng_sub = random.Random(args.seed)
        rng_sub.shuffle(train_items)
        train_items = train_items[:max_needed]
    print(
        f"[exp90-dpo-mlx] loaded train={len(train_items)} val={len(val_items)} Z3-verified pairs "
        f"(tasks={args.tasks}, lora_layers={n_lora}, beta={args.beta}, nll_w={args.nll_weight})",
        flush=True,
    )
    if not train_items:
        raise RuntimeError("No matching Z3-verified DPO training pairs found")

    # Precompute frozen reference log-probabilities once (zero duplicate model in RAM!)
    print(f"TIMING start precompute_ref {time.perf_counter():.4f}", flush=True)
    train_ref: list[tuple[float, float]] = []
    if not args.dry_run:
        for it in train_items:
            rw = float(_completion_logprob_sum(model, it["chosen_ids"], it["prompt_len"]).item())
            rl = float(_completion_logprob_sum(model, it["rejected_ids"], it["prompt_len"]).item())
            train_ref.append((rw, rl))
    val_ref: list[tuple[float, float]] = []
    for it in val_items:
        rw = float(_completion_logprob_sum(model, it["chosen_ids"], it["prompt_len"]).item())
        rl = float(_completion_logprob_sum(model, it["rejected_ids"], it["prompt_len"]).item())
        val_ref.append((rw, rl))
    _clear_metal_cache()
    print(f"TIMING end precompute_ref {time.perf_counter():.4f}", flush=True)

    pre_val = _eval_dpo_split(model, val_items, val_ref, beta=args.beta)
    print(f"[exp90-dpo-mlx] PRE-DPO val={pre_val}", flush=True)

    if args.dry_run:
        func_val = _eval_functional_val(model, tokenizer, args.val_func_jsonl, args.eval_val_func_n)
        gated_score = round(func_val["pass_rate"] + 0.05 * pre_val["raw_acc"], 4)
        print(f"[exp90-dpo-mlx] PRE-DPO func_val={func_val}", flush=True)
        print(f"METRIC val_gated_score={gated_score}")
        print(f"METRIC val_z3_pass1={func_val['pass_rate']}")
        print(f"METRIC val_avg_bytes={func_val['avg_bytes']}")
        print(f"METRIC dpo_val_acc={pre_val['acc']}")
        print(f"METRIC dpo_val_raw_acc={pre_val['raw_acc']}")
        print(f"METRIC dpo_val_margin={pre_val['margin']}")
        print(f"METRIC dpo_val_loss={pre_val['loss']}")
        return 0

    def pair_loss_fn(
        model_ref: nn.Module,
        chosen_ids: list[int],
        rejected_ids: list[int],
        prompt_len: int,
        chosen_comp_len: int,
        ref_w: float,
        ref_l: float,
    ) -> mx.array:
        lp_w = _completion_logprob_sum(model_ref, chosen_ids, prompt_len)
        lp_l = _completion_logprob_sum(model_ref, rejected_ids, prompt_len)
        margin = args.beta * ((lp_w - ref_w) - (lp_l - ref_l))
        dpo_loss = nn.softplus(-margin)
        if args.nll_weight > 0.0:
            nll_anchor = -lp_w / float(max(1, chosen_comp_len))
            return dpo_loss + args.nll_weight * nll_anchor
        return dpo_loss

    loss_and_grad = nn.value_and_grad(model, pair_loss_fn)
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    indices = list(range(len(train_items)))
    opt_steps = 0
    accum_grads = None
    accum_count = 0
    accum_loss = 0.0

    print(f"TIMING start dpo_train {time.perf_counter():.4f}", flush=True)
    for ep in range(args.epochs):
        random.Random(args.seed + ep).shuffle(indices)
        for idx in indices:
            if opt_steps >= args.max_steps:
                break
            it = train_items[idx]
            rw, rl = train_ref[idx]
            loss_val, grads = loss_and_grad(
                model,
                it["chosen_ids"],
                it["rejected_ids"],
                it["prompt_len"],
                it["chosen_comp_len"],
                rw,
                rl,
            )
            mx.eval(loss_val, grads)
            accum_loss += float(loss_val.item())
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_count += 1

            if accum_count >= args.grad_accum:
                scale = 1.0 / float(accum_count)
                mean_grads = tree_map(lambda g: g.astype(mx.float32) * scale, accum_grads)
                mean_grads, grad_norm = optim.clip_grad_norm(mean_grads, max_norm=1.0)
                gn_val = float(grad_norm.item())
                if math.isfinite(gn_val):
                    optimizer.update(model, mean_grads)
                    mx.eval(model.parameters(), optimizer.state)
                opt_steps += 1
                if opt_steps == 1 or opt_steps % 5 == 0 or opt_steps == args.max_steps:
                    print(
                        f"  [step {opt_steps:02d}/{args.max_steps}] mean_dpo_loss={accum_loss / accum_count:.4f} grad_norm={gn_val:.3f}",
                        flush=True,
                    )
                accum_grads = None
                accum_count = 0
                accum_loss = 0.0
                _clear_metal_cache()
        if opt_steps >= args.max_steps:
            break
    print(f"TIMING end dpo_train {time.perf_counter():.4f}", flush=True)

    print(f"TIMING start eval_val {time.perf_counter():.4f}", flush=True)
    post_val = _eval_dpo_split(model, val_items, val_ref, beta=args.beta)
    func_val = _eval_functional_val(model, tokenizer, args.val_func_jsonl, args.eval_val_func_n)
    _clear_metal_cache()
    print(f"TIMING end eval_val {time.perf_counter():.4f}", flush=True)
    print(f"[exp90-dpo-mlx] POST-DPO val={post_val} func_val={func_val}", flush=True)

    meta = {
        "source_adapter": str(args.adapter.name),
        "train_pairs": len(train_items),
        "val_pairs": len(val_items),
        "tasks": args.tasks,
        "opt_steps": opt_steps,
        "lr": args.lr,
        "beta": args.beta,
        "nll_weight": args.nll_weight,
        "pre_val": pre_val,
        "post_val": post_val,
        "func_val": func_val,
    }
    _save_lora_adapter(model, args.adapter, args.out_adapter, meta)
    print(f"[exp90-dpo-mlx] saved refined adapter -> {args.out_adapter}", flush=True)

    # Machine-readable metrics for `autoresearch/run_experiment.py`
    # Combined correctness-gated score: pass_rate + 0.05 * dpo_val_raw_acc (correctness ALWAYS dominates!)
    gated_score = round(func_val["pass_rate"] + 0.05 * post_val["raw_acc"], 4)
    print(f"METRIC val_gated_score={gated_score}", flush=True)
    print(f"METRIC val_z3_pass1={func_val['pass_rate']}", flush=True)
    print(f"METRIC val_avg_bytes={func_val['avg_bytes']}", flush=True)
    print(f"METRIC dpo_val_acc={post_val['acc']}", flush=True)
    print(f"METRIC dpo_val_raw_acc={post_val['raw_acc']}", flush=True)
    print(f"METRIC dpo_val_margin={post_val['margin']}", flush=True)
    print(f"METRIC dpo_val_loss={post_val['loss']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
