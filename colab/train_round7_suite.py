"""Round 7 Colab GPU Suite:
  1. `exp60_r7_sse_to_neon_05b`: 128-bit `SSE4.2/AVX -> Apple Silicon NEON` SIMD neural compiler (`v0..v3 -> v0`)
  2. `exp61_r7_cegis_repair_05b`: Neural CEGIS Z3-counterexample repair compiler (warm-started from Round 6 `exp52`!)
  3. `exp62_r7_x86_15b_dsc`: `Qwen/Qwen2.5-Coder-1.5B-Instruct` scale-up on expanded real Apple `dyld_shared_cache` corpus!

Uses the exact Qwen2.5-Coder chat template (`apply_chat_template` + `completion_only_loss=True` + `eos_token`)
aligned with Round 1-6 `autoresearch/prepare_eval.py` and offline `mlx-lm` adapters, plus pure-PyTorch LoRA merging
and length-sorted batched Best-of-16 generation for exact native Apple Silicon M1 + Z3 verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

SYSTEM_MSG_X86 = (
    "You are an Apple Silicon ARM64 machine-code compiler. "
    "Translate the given x86_64 leaf function (ABI: uint64_t fn(x0..x5)) into valid, "
    "fast, compact ARM64 machine code ending in `ret`. Output ONLY raw hex, no explanation."
)

SYSTEM_MSG_NEON = (
    "You are an Apple Silicon ARM64 NEON SIMD machine-code compiler. "
    "Translate the given x86_64 128-bit SSE/AVX SIMD leaf function (ABI: xmm0..xmm3 -> xmm0) "
    "directly into valid, fast, compact Apple Silicon ARM64 NEON machine code (ABI: v0..v3 -> v0, ending in `ret`). "
    "Output ONLY raw hex, no explanation."
)

SYSTEM_MSG_CEGIS = (
    "You are an Apple Silicon ARM64 CEGIS neural compiler repair engine. "
    "Given an x86_64 leaf function, a buggy ARM64 draft, and an exact Z3/M1 failing counterexample, "
    "emit the repaired, exact ARM64 machine code (ABI: x0..x5 -> x0, ending in `ret`). "
    "Output ONLY space-separated 8-hex-digit 32-bit ARM64 instruction words, no explanation."
)


class WallClockStopCallback(TrainerCallback):
    def __init__(self, deadline: float):
        self.deadline = deadline

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() >= self.deadline:
            control.should_training_stop = True
        return control


def format_messages(row: dict[str, Any], mode: str) -> list[dict[str, str]]:
    if mode == "neon":
        user = (
            "ABI: arm64-v128-reg (v0..v3 -> v0)\n"
            "Format: space-separated 8-hex-digit 32-bit ARM64 instruction words.\n"
            f"x86_64 bytes: {row.get('x86_64_spaced', '')}\n"
            f"x86_64 asm:\n{row.get('x86_64_asm', '')}"
        )
        return [{"role": "system", "content": SYSTEM_MSG_NEON}, {"role": "user", "content": user}]
    if mode == "cegis":
        return [{"role": "system", "content": SYSTEM_MSG_CEGIS}, {"role": "user", "content": str(row["prompt"]).strip()}]
    # Exact Round 1-6 `prepare_eval.py` format for `x86_to_arm64` (`u32_words`)
    user = (
        "ABI: arm64-u64-reg (x0..x5 -> x0)\n"
        "Format: space-separated 8-hex-digit 32-bit ARM64 instruction words.\n"
        f"x86_64 bytes: {row.get('x86_64_spaced', '')}\n"
        f"x86_64 asm:\n{row.get('x86_64_asm', '')}"
    )
    return [{"role": "system", "content": SYSTEM_MSG_X86}, {"role": "user", "content": user}]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def build_sft_dataset(rows: list[dict[str, Any]], tokenizer, mode: str, curriculum: bool = True) -> Dataset:
    ordered = list(rows)
    if curriculum and ordered:
        ordered.sort(key=lambda r: int(r.get("arm64_bytes", len(str(r.get("target_arm64_u32_words") or r.get("arm64_u32_words") or "").split()) * 4)))
    eos = tokenizer.eos_token or ""
    prompts: list[str] = []
    completions: list[str] = []
    for r in ordered:
        msgs = format_messages(r, mode)
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        target = str(r["target_arm64_u32_words"] if mode == "cegis" else r["arm64_u32_words"]).strip()
        completions.append(target + eos)
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def load_merged_pure_pytorch(model_id: str, adapter_dir: Path):
    """Merge PEFT LoRA weights directly into base model in pure PyTorch (immune to Colab peft/torchao quirks)."""
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True)

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    st_path = adapter_dir / "adapter_model.safetensors"
    sd = load_file(str(st_path)) if st_path.exists() else torch.load(str(adapter_dir / "adapter_model.bin"), map_location="cpu")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            base_k = k.replace("base_model.model.", "").split(".lora_A.")[0] + ".weight"
            pairs.setdefault(base_k, {})["A"] = v
        elif ".lora_B." in k:
            base_k = k.replace("base_model.model.", "").split(".lora_B.")[0] + ".weight"
            pairs.setdefault(base_k, {})["B"] = v

    params = dict(model.named_parameters())
    merged = 0
    with torch.no_grad():
        for wk, ab in pairs.items():
            if wk in params and "A" in ab and "B" in ab:
                w = params[wk]
                delta = (ab["B"].to(w.device, torch.float32) @ ab["A"].to(w.device, torch.float32)) * scale
                w.add_(delta.to(w.dtype))
                merged += 1
    print(f"[merge] Pure-PyTorch merged {merged} LoRA matrices from {adapter_dir.name}", flush=True)
    model.eval()
    return model, tok


@torch.inference_mode()
def generate_best_of_n(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    mode: str,
    out_path: Path,
    n_samples: int = 16,
    batch_size: int = 16,
    max_new_tokens: int = 88,
    temperature: float = 0.85,
) -> None:
    prompts = [
        tokenizer.apply_chat_template(format_messages(r, mode), tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    all_cands: list[list[str]] = [[] for _ in rows]

    t0 = time.perf_counter()
    # 1. Fast greedy pass@1
    bs_g = max(batch_size * 2, 16)
    for start in range(0, len(order), bs_g):
        idxs = order[start : start + bs_g]
        chunk = [prompts[i] for i in idxs]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for li, oi in enumerate(idxs):
            txt = tokenizer.decode(out[li][in_len:], skip_special_tokens=True).strip()
            all_cands[oi].append(txt.splitlines()[0].strip() if txt else "")

    # 2. Sampled N-1 candidates
    rem = max(0, n_samples - 1)
    if rem > 0:
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            chunk = [prompts[i] for i in idxs]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=rem,
                pad_token_id=tokenizer.pad_token_id,
            )
            for li, oi in enumerate(idxs):
                for k in range(rem):
                    txt = tokenizer.decode(out[li * rem + k][in_len:], skip_special_tokens=True).strip()
                    all_cands[oi].append(txt.splitlines()[0].strip() if txt else "")
            if (start // batch_size) % 4 == 0 or start + batch_size >= len(order):
                print(f"  [gen] {min(start + batch_size, len(order))}/{len(order)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    results = [
        {
            "id": r["id"],
            "parent_id": r.get("parent_id", r["id"]),
            "source": r.get("source") or r.get("source_binary") or r.get("source_kind") or "",
            "candidates": cands,
        }
        for r, cands in zip(rows, all_cands)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x) for x in results) + "\n")
    print(f"[gen] Wrote {len(results)} x Bo{n_samples} -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["neon", "cegis", "scalar15b"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--eval-jsonls", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume-adapter", type=Path, default=None)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--time-budget-sec", type=int, default=900)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=88)
    ap.add_argument("--temperature", type=float, default=0.85)
    args = ap.parse_args()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[r7] mode={args.mode} model={args.model} dtype={dtype} budget={args.time_budget_sec}s", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    base.config.use_cache = False

    if args.resume_adapter and args.resume_adapter.exists():
        print(f"[r7] Warm-starting LoRA from {args.resume_adapter}", flush=True)
        model = PeftModel.from_pretrained(base, str(args.resume_adapter), is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lcfg)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_rows = load_jsonl(args.train_jsonl)
    ds = build_sft_dataset(train_rows, tokenizer, mode=args.mode, curriculum=True)
    print(f"[r7] Loaded {len(ds)} training rows from {args.train_jsonl}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.time_budget_sec

    sft_cfg = SFTConfig(
        output_dir=str(args.out_dir / "ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=25,
        save_strategy="no",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        completion_only_loss=True,
        max_length=768,
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=sft_cfg,
        callbacks=[WallClockStopCallback(deadline)],
    )
    t0 = time.perf_counter()
    train_res = trainer.train()
    train_sec = round(time.perf_counter() - t0, 1)
    print(f"[r7] Training finished in {train_sec}s | loss={train_res.training_loss:.4f}", flush=True)

    adp_dir = args.out_dir / "adapter"
    model.save_pretrained(str(adp_dir))
    tokenizer.save_pretrained(str(adp_dir))
    print(f"[r7] Saved adapter -> {adp_dir}", flush=True)

    # Free training graph, then reload pure-PyTorch merged model for fast, clean Bo16 generation
    del trainer, model, base
    gc.collect()
    torch.cuda.empty_cache()

    if args.eval_jsonls:
        merged_model, merged_tok = load_merged_pure_pytorch(args.model, adp_dir)
        for ev_p in args.eval_jsonls:
            ev_rows = load_jsonl(ev_p)
            gen_out = args.out_dir / f"bon{args.n_samples}_{ev_p.stem}.jsonl"
            print(f"[r7] Generating Bo{args.n_samples} on {ev_p.name} ({len(ev_rows)} rows)...", flush=True)
            generate_best_of_n(
                merged_model,
                merged_tok,
                ev_rows,
                mode=args.mode,
                out_path=gen_out,
                n_samples=args.n_samples,
                batch_size=args.gen_batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
        del merged_model
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "mode": args.mode,
        "model": args.model,
        "train_rows": len(ds),
        "train_sec": train_sec,
        "training_loss": round(float(train_res.training_loss), 5),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("[r7] Done:", summary, flush=True)


if __name__ == "__main__":
    main()
