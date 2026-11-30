"""Round 6 Scale-Up on Colab GPU: 9.1x Real Apple Mach-O (`dyld_shared_cache` + `neon_specs_v2`) + Constant-Time GRPO + Best-of-16!

Trains TWO flagship `Qwen/Qwen2.5-Coder-0.5B-Instruct` compilers (plugging straight into local 8-bit MLX `./anc` & `./anc-mcp`):
  1. `exp50_r6_x86_dsc_ct_grpo`:
     - `x86_to_arm64` on 5,351 verified functions (3,465 REAL Apple Mach-O incl. `dyld_shared_cache` `ANECompiler`, `WebCore`, `JavaScriptCore`, `libcorecrypto`!)
     - LoRA r=64, alpha=128; 80% cosine SFT -> 20% tight-KL GRPO (`β=0.05`, `ANC_W_CT=0.10` branchless constant-time superopt bonus!)
     - Evaluates Greedy + Best-of-16 on BOTH `test.parquet` (307 funcs, apples-to-apples with R1-R5) AND `test_dsc.parquet` (392 held-out `dyld_shared_cache` funcs!)
  2. `exp51_r6_spec_neonv2_para_grpo`:
     - `spec_to_arm64` on 2,567 verified specs (nearly 2x real Mach-O specs via Gemini 4 Neon v2!) + `ANC_AUG_PARA=true`
     - LoRA r=64, alpha=128; 82% cosine SFT -> 18% tight-KL GRPO (`β=0.05`, `ANC_W_CT=0.10`)
     - Evaluates Greedy + Best-of-16 on seen specs AND strictly unseen paraphrases!

Uses pure-PyTorch LoRA weight merging (`W += (alpha / r) * (B @ A)`) for Best-of-16 generation so it is
100% immune to Colab's `torchao`/`peft` import mismatch, and bundles compact adapter tarballs + JSONL candidates.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_DIR = Path("/content/anc")
BUNDLE_PATH = Path("/content/colab_bundle.tar.gz")
OUT_ROOT = WORK_DIR / "runs_r6"

WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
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
    out_dir = OUT_ROOT / exp_id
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


def load_merged_pure_pytorch(adapter_dir: Path):
    """Merge PEFT LoRA weights directly into base model in pure PyTorch (zero peft/torchao risk)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, device_map="auto", trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, device_map="auto", trust_remote_code=True)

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


def eval_greedy_and_bon(
    adapter_dir: Path,
    task: str,
    split: str,
    tag: str,
    use_paraphrase: bool = False,
    n_samples: int = 16,
    temperature: float = 0.85,
) -> dict:
    import torch
    from autoresearch.prepare_eval import evaluate_predictions, format_prompt, load_split

    t0 = time.time()
    model, tok = load_merged_pure_pytorch(adapter_dir)
    rows = load_split(WORK_DIR / "data", split, task)
    prompts = [
        tok.apply_chat_template(
            format_prompt(r, task=task, target_format="u32_words", use_paraphrase=use_paraphrase),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]

    # 1. Greedy pass@1 (length-sorted batching avoids wasting T4 compute on pad tokens)
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    greedy_preds: list[str] = [""] * len(prompts)
    bs_g = 64
    with torch.inference_mode():
        for i in range(0, len(order), bs_g):
            idxs = order[i : i + bs_g]
            chunk = [prompts[idx] for idx in idxs]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
            out = model.generate(**enc, max_new_tokens=88, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for local_i, orig_idx in enumerate(idxs):
                greedy_preds[orig_idx] = tok.decode(out[local_i][in_len:], skip_special_tokens=True).strip()
    print(f"[eval] {tag}: greedy done ({len(greedy_preds)} funcs, {time.time()-t0:.0f}s)", flush=True)

    out_metrics: dict = {
        "n_rows": len(rows),
        "greedy_all": evaluate_predictions(greedy_preds, rows, "u32_words", "unicorn"),
    }
    macho_pairs = [(p, r) for p, r in zip(greedy_preds, rows) if r.get("source_kind") == "apple_universal_macho"]
    if macho_pairs:
        mp, mr = zip(*macho_pairs)
        out_metrics["greedy_macho"] = evaluate_predictions(list(mp), list(mr), "u32_words", "unicorn")

    # 2. Best-of-N candidate generation (1 greedy + N-1 sampled, length-sorted adaptive batches)
    all_cands: list[list[str]] = [[g] for g in greedy_preds]
    n_sample_extra = max(0, n_samples - 1)
    if n_sample_extra > 0:
        with torch.inference_mode():
            i = 0
            step = 0
            while i < len(order):
                # Use larger batches for short prompts, smaller batches for long Mach-O prompts on T4
                max_chars = len(prompts[order[min(i + 15, len(order) - 1)]])
                bs_s = 16 if max_chars < 450 else (8 if max_chars < 900 else 4)
                idxs = order[i : i + bs_s]
                chunk = [prompts[idx] for idx in idxs]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
                out = model.generate(
                    **enc,
                    max_new_tokens=88,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    num_return_sequences=n_sample_extra,
                    pad_token_id=tok.pad_token_id,
                )
                in_len = enc["input_ids"].shape[1]
                for local_idx, orig_idx in enumerate(idxs):
                    base_o = local_idx * n_sample_extra
                    for k in range(n_sample_extra):
                        txt = tok.decode(out[base_o + k][in_len:], skip_special_tokens=True).strip()
                        all_cands[orig_idx].append(txt)
                i += bs_s
                step += 1
                if step % 5 == 0 or i >= len(order):
                    print(f"[eval] {tag}: bon16 {min(i, len(order))}/{len(order)} ({time.time()-t0:.0f}s)", flush=True)

    cand_path = OUT_ROOT / f"bon16_{tag}.jsonl"
    with cand_path.open("w") as f:
        for r, cs in zip(rows, all_cands):
            f.write(json.dumps({
                "id": r["id"],
                "symbol": r.get("symbol", ""),
                "source_kind": r.get("source_kind", ""),
                "source_binary": r.get("source_binary", ""),
                "candidates": cs,
            }) + "\n")

    out_metrics["bon16_file"] = str(cand_path.name)
    out_metrics["eval_elapsed_s"] = round(time.time() - t0, 1)
    ex_val = out_metrics["greedy_all"].get("val_exact_pass", out_metrics["greedy_all"].get("exact_pass_rate", 0.0))
    print(f"[eval] {tag}: greedy_exact={ex_val:.4f} ({out_metrics['eval_elapsed_s']}s) -> {cand_path.name}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_metrics


def pack_adapter_fp16(adp_dir: Path, tar_path: Path, arc_prefix: str) -> None:
    """Pack a PEFT adapter dir with fp16 safetensors (~32 MB) for fast, reliable Colab downloads."""
    import io
    import torch
    from safetensors.torch import load_file, save

    with tarfile.open(tar_path, "w:gz") as tar:
        for fp in sorted(adp_dir.rglob("*")):
            if not fp.is_file():
                continue
            arc = f"{arc_prefix}/{fp.relative_to(adp_dir)}"
            if fp.name == "adapter_model.safetensors":
                sd = {k: v.to(torch.float16) for k, v in load_file(str(fp)).items()}
                raw = save(sd)
                ti = tarfile.TarInfo(name=arc)
                ti.size = len(raw)
                tar.addfile(ti, io.BytesIO(raw))
            else:
                tar.add(fp, arcname=arc)
    print(f"[pack] {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)


def main() -> None:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    is_fast_gpu = any(k in gpu_name.upper() for k in ("A100", "H100", "L4"))
    stage = os.environ.get("R6_STAGE", "both").lower()
    print(f"[r6] GPU={gpu_name} fast={is_fast_gpu} stage={stage}", flush=True)

    # Extract any warm-start Round 5 fp16 adapters uploaded to /content/ and upcast to fp32 for AMP GradScaler
    from safetensors.torch import load_file as _st_load, save_file as _st_save
    for warm_tar in sorted(Path("/content").glob("*_adapter_fp16.tar.gz")):
        with tarfile.open(warm_tar, "r:gz") as tar:
            tar.extractall(WORK_DIR, filter="data")
    for warm_st in sorted((WORK_DIR / "warm").glob("*/adapter_model.safetensors")):
        sd = _st_load(str(warm_st))
        if any(v.dtype != torch.float32 for v in sd.values()):
            _st_save({k: v.to(torch.float32) for k, v in sd.items()}, str(warm_st))
            print(f"[warm] Upcast {warm_st.parent.name} weights to fp32 for T4 AMP", flush=True)

    summary_path = OUT_ROOT / "round6_summary.json"
    summary: dict = json.loads(summary_path.read_text()) if summary_path.exists() else {"model": MODEL, "gpu": gpu_name, "experiments": {}, "evals": {}}

    # 1. Flagship Round 6 x86 -> arm64 (warm-started from Round 5 exp41 if available!)
    if stage in ("both", "x86", "x86_warm"):
        warm_x86 = WORK_DIR / "warm" / "exp41_x86_finale_adapter"
        use_warm = (stage == "x86_warm") and warm_x86.exists()
        exp_name = "exp52_r6_x86_warm_dsc_ct_grpo" if use_warm else "exp50_r6_x86_dsc_ct_grpo"
        tag_prefix = "r6_x86_warm" if use_warm else "r6_x86"
        rep_x86 = run_train(
            exp_name,
            {
                "ANC_MODEL": MODEL,
                "ANC_TASK": "x86_to_arm64",
                "ANC_FORMAT": "u32_words",
                "TIME_BUDGET_SEC": "480" if is_fast_gpu else "660",
                "ANC_SFT_FRAC": "0.82",
                "ANC_SFT_EPOCHS": "3.0" if use_warm else "4.0",
                "ANC_SFT_BS": "16" if is_fast_gpu else "12",
                "ANC_SFT_GA": "1",
                "ANC_GRAD_CKPT": "false",
                "ANC_CURRICULUM": "false",
                "ANC_LORA_R": "32",
                "ANC_LORA_ALPHA": "64",
                "ANC_SFT_LR": "1.5e-4" if use_warm else "2.5e-4",
                "ANC_GRPO_LR": "2e-5",
                "ANC_GRPO_G": "4",
                "ANC_GRPO_BETA": "0.05",
                "ANC_GRPO_TEMP": "0.80",
                "ANC_W_CT": "0.10",
                "ANC_SEED": "52" if use_warm else "50",
            },
            resume_adapter=warm_x86 if use_warm else None,
        )
        summary["experiments"][exp_name] = rep_x86
        x86_adp = OUT_ROOT / exp_name / "adapter"
        if x86_adp.exists():
            summary["evals"][f"{tag_prefix}_test"] = eval_greedy_and_bon(x86_adp, "x86_to_arm64", "test", f"{tag_prefix}_test", False, 16)
            summary["evals"][f"{tag_prefix}_test_dsc"] = eval_greedy_and_bon(x86_adp, "x86_to_arm64", "test_dsc", f"{tag_prefix}_test_dsc", False, 16)
            pack_adapter_fp16(x86_adp, Path(f"/content/{exp_name}_adapter_fp16.tar.gz"), f"{exp_name}/adapter")
        summary_path.write_text(json.dumps(summary, indent=2))

    # 2. Flagship Round 6 spec -> arm64 (warm-started from Round 5 exp40 if available!)
    if stage in ("both", "spec", "spec_warm"):
        warm_spec = WORK_DIR / "warm" / "exp40_spec_para_adapter"
        use_warm = (stage == "spec_warm") and warm_spec.exists()
        exp_name = "exp51_r6_spec_neonv2_para_grpo"
        rep_spec = run_train(
            exp_name,
            {
                "ANC_MODEL": MODEL,
                "ANC_TASK": "spec_to_arm64",
                "ANC_FORMAT": "u32_words",
                "TIME_BUDGET_SEC": "420" if is_fast_gpu else "540",
                "ANC_SFT_FRAC": "0.82",
                "ANC_SFT_EPOCHS": "4.0" if use_warm else "5.0",
                "ANC_SFT_BS": "16" if is_fast_gpu else "12",
                "ANC_SFT_GA": "1",
                "ANC_GRAD_CKPT": "false",
                "ANC_AUG_PARA": "true",
                "ANC_CURRICULUM": "false",
                "ANC_LORA_R": "32",
                "ANC_LORA_ALPHA": "64",
                "ANC_SFT_LR": "1.5e-4" if use_warm else "2.5e-4",
                "ANC_GRPO_LR": "2e-5",
                "ANC_GRPO_G": "4",
                "ANC_GRPO_BETA": "0.05",
                "ANC_GRPO_TEMP": "0.80",
                "ANC_W_CT": "0.10",
                "ANC_SEED": "51",
            },
            resume_adapter=warm_spec if use_warm else None,
        )
        summary["experiments"][exp_name] = rep_spec
        spec_adp = OUT_ROOT / exp_name / "adapter"
        if spec_adp.exists():
            summary["evals"]["r6_spec_seen"] = eval_greedy_and_bon(spec_adp, "spec_to_arm64", "test", "r6_spec_seen", False, 16)
            summary["evals"]["r6_spec_para"] = eval_greedy_and_bon(spec_adp, "spec_to_arm64", "test", "r6_spec_para", True, 16)
            pack_adapter_fp16(spec_adp, Path(f"/content/{exp_name}_adapter_fp16.tar.gz"), f"{exp_name}/adapter")
        summary_path.write_text(json.dumps(summary, indent=2))

    cands_tar = Path("/content/r6_bon16_and_summary.tar.gz")
    with tarfile.open(cands_tar, "w:gz") as tar:
        for fp in sorted(OUT_ROOT.glob("bon16_*.jsonl")) + [summary_path]:
            if fp.exists():
                tar.add(fp, arcname=fp.name)
    print(f"[pack] {cands_tar} ({cands_tar.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    print(f"\nROUND6_STAGE_{stage.upper()}_DONE", flush=True)


if __name__ == "__main__":
    main()
