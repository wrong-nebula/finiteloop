"""Fast Colab T4 `Best-of-16` Candidate Generator (Zero Local Mac GPU Load, Zero PEFT/torchao deps).

Merges PEFT LoRA weights directly in pure PyTorch (`W += (alpha / r) * (B @ A)`), generates 16
candidates per held-out test function (sample 0 = greedy, samples 1..15 = T=0.85, top_p=0.95)
across all 3 flagship benchmarks on Colab T4, and saves `/content/best_of_16_candidates.json.gz`.
"""

from __future__ import annotations

import gc
import gzip
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK_DIR = Path("/content/anc")
BUNDLE_PATH = Path("/content/colab_bundle.tar.gz")
MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

WORK_DIR.mkdir(parents=True, exist_ok=True)
if BUNDLE_PATH.exists():
    with tarfile.open(BUNDLE_PATH, "r:gz") as tar:
        tar.extractall(WORK_DIR, filter="data")

for apt_tar in sorted(Path("/content").glob("adapter_*.tar.gz")):
    with tarfile.open(apt_tar, "r:gz") as tar:
        tar.extractall(WORK_DIR / "adapters", filter="data")

os.chdir(WORK_DIR)
sys.path.insert(0, str(WORK_DIR))

from autoresearch.prepare_eval import format_prompt, load_split  # noqa: E402


@torch.no_grad()
def merge_peft_lora_inplace(model, adapter_dir: Path) -> int:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    state = load_safetensors(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in state.items():
        clean = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
        if clean.endswith(".lora_A.weight"):
            pairs.setdefault(clean[: -len(".lora_A.weight")], {})["A"] = v
        elif clean.endswith(".lora_B.weight"):
            pairs.setdefault(clean[: -len(".lora_B.weight")], {})["B"] = v

    merged = 0
    for mod_path, ab in pairs.items():
        mod = model.get_submodule(mod_path)
        w = mod.weight
        dev = w.device
        delta = (ab["B"].to(dev, dtype=torch.float32) @ ab["A"].to(dev, dtype=torch.float32)) * scale
        w.data.add_(delta.to(dtype=w.dtype))
        merged += 1
    return merged


@torch.inference_mode()
def generate_best_of_n_for_task(
    base_model,
    tokenizer,
    adapter_dir: Path,
    task: str,
    use_paraphrase: bool = False,
    n_samples: int = 16,
    max_new_tokens: int = 64,
    temperature: float = 0.85,
    top_p: float = 0.95,
    batch_size: int = 64,
) -> dict:
    t0 = time.perf_counter()
    rows = load_split(WORK_DIR / "data", "test", task)
    prompts = [
        tokenizer.apply_chat_template(
            format_prompt(r, task=task, target_format="u32_words", use_paraphrase=use_paraphrase),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]

    n_merged = merge_peft_lora_inplace(base_model, adapter_dir)
    base_model.eval()
    print(f"[start] task={task} para={use_paraphrase} adapter={adapter_dir.name} merged={n_merged} layers", flush=True)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_cands: list[list[str]] = [[] for _ in rows]

    # Sample 0: deterministic greedy
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to(base_model.device)
        in_len = enc["input_ids"].shape[1]
        out = base_model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for j, txt in enumerate(gen):
            all_cands[start + j].append(txt.strip())

    # Samples 1..(n_samples-1): parallel diverse sampling
    n_sample_extra = n_samples - 1
    if n_sample_extra > 0:
        samp_bs = 8  # 8 * 15 = 120 parallel sequences on T4 (0.5B uses ~2.5 GB VRAM!)
        for start in range(0, len(prompts), samp_bs):
            chunk = prompts[start : start + samp_bs]
            enc = tokenizer(chunk, return_tensors="pt", padding=True).to(base_model.device)
            in_len = enc["input_ids"].shape[1]
            out = base_model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=n_sample_extra,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
            for j in range(len(chunk)):
                sl = gen[j * n_sample_extra : (j + 1) * n_sample_extra]
                all_cands[start + j].extend(t.strip() for t in sl)

    dt = time.perf_counter() - t0
    print(
        f"[done] task={task} para={use_paraphrase} adapter={adapter_dir.name} | "
        f"{len(rows)} funcs x {n_samples} samples in {dt:.1f}s",
        flush=True,
    )

    return {
        "task": task,
        "use_paraphrase": use_paraphrase,
        "adapter": adapter_dir.name,
        "n_samples": n_samples,
        "elapsed_sec": round(dt, 2),
        "items": [{"id": r["id"], "candidates": c} for r, c in zip(rows, all_cands)],
    }


def main() -> None:
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    jobs = [
        ("best_of_16_x86", WORK_DIR / "adapters" / "exp41_x86_finale_adapter", "x86_to_arm64", False),
        ("best_of_16_spec", WORK_DIR / "adapters" / "exp20_spec_to_arm64_adapter", "spec_to_arm64", False),
        ("best_of_16_spec_para", WORK_DIR / "adapters" / "exp40_spec_para_adapter", "spec_to_arm64", True),
    ]

    results: dict = {"model": MODEL_NAME, "n_samples": 16, "temperature": 0.85, "top_p": 0.95, "benchmarks": {}}
    for tag, adapter_dir, task, use_para in jobs:
        try:
            base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype, device_map="auto", trust_remote_code=True)
        except TypeError:
            base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
        results["benchmarks"][tag] = generate_best_of_n_for_task(
            base, tok, adapter_dir, task=task, use_paraphrase=use_para, n_samples=16
        )
        del base
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path("/content/best_of_16_candidates.json.gz")
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"SAVED {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
