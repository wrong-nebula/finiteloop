#!/usr/bin/env python3
"""1-Week Kill-Test Benchmark: `Ouro-1.4B` (+ Floodgates `arXiv:2611.33896`) vs `Qwen2.5-Coder-0.5B` (`exp90`).

Evaluates on Apple Silicon MLX (with gentle Metal cache cap <=256 MiB):
  1. `Qwen2.5-Coder-0.5B-Instruct-8bit + exp90_verified_dpo_x86` (`u32_words` baseline).
  2. `Qwen2.5-Coder-0.5B-Instruct-8bit` (base) with Direction #10 Split `<asm>` + Deterministic Encoder
     (+ optional Z3 `xor_diff` CEGIS repair round).
  3. `ByteDance/Ouro-1.4B` (8-bit or bfloat16 MLX) Plain (`R=4`) vs Lossless Floodgates (`k=8`, `k=12`)
     on the exact same held-out `val.jsonl` leaf functions with Direction #10 Split `<asm>` +
     Deterministic Encoder (+ Z3 `xor_diff` CEGIS repair and optional test-time loop scaling `R=4 -> R=6`).
  4. Sampling-regime check (`T=0.75, top_p=0.95`, matching GRPO/CEGIS sampling).

Every candidate is verified deterministically via `verifier/arm64_lifter.py` (`prove_arm64_equiv_z3`)
and `verifier/client.py` (`is_constant_time_arm64`) — neural models remain strictly untrusted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx
from transformers import PreTrainedTokenizerFast

from autoresearch.prepare_eval import decode_candidate_bytes, format_prompt
from mlx_compiler.arm64_asm_encoder import (
    encode_arm64_asm,
    format_split_asm_prompt,
    format_z3_xor_diff_repair_prompt,
)
from mlx_compiler.ouro_floodgates_mlx import (
    FloodgatesDrafterMLX,
    cap_metal_cache,
    clear_metal_cache,
    generate_floodgates_ouro,
    generate_plain_ouro,
    load_ouro_mlx,
)
from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.client import is_constant_time_arm64


FEWSHOT_X86_TO_ASM = [
    (
        "ABI: arm64-u64-reg (x0..x5 -> x0)\nx86_64 asm:\npushq %rbp\nmovq %rsp, %rbp\nxorq %rsi, %rdi\nleaq 7(%rdi), %rax\npopq %rbp\nretq\nEmit <asm>...</asm>:",
        "<asm>\neor x8, x0, x1\nadd x0, x8, #7\nret\n</asm>",
    ),
    (
        "ABI: arm64-u64-reg (x0..x5 -> x0)\nx86_64 asm:\npushq %rbp\nmovq %rsp, %rbp\nshrl $3, %edi\nandl $0xff, %edi\nmovl %edi, %eax\npopq %rbp\nretq\nEmit <asm>...</asm>:",
        "<asm>\nlsr w8, w0, #3\nand w0, w8, #0xff\nret\n</asm>",
    ),
    (
        "ABI: arm64-u64-reg (x0..x5 -> x0)\nx86_64 asm:\npushq %rbp\nmovq %rsp, %rbp\ncmpq %rsi, %rdi\ncmovbq %rsi, %rdi\nmovq %rdi, %rax\npopq %rbp\nretq\nEmit <asm>...</asm>:",
        "<asm>\ncmp x0, x1\ncsel x0, x1, x0, lo\nret\n</asm>",
    ),
]


def _build_split_prompt_text(tokenizer: Any, row: dict[str, Any], *, fewshot: bool = True) -> str:
    """Format a split canonical `<asm>` prompt compatible with both chat and base models."""
    msgs = format_split_asm_prompt(row, task="x86_to_arm64")
    has_chat = bool(getattr(tokenizer, "chat_template", None))
    if has_chat:
        full_msgs = [msgs[0]]
        if fewshot:
            for u, a in FEWSHOT_X86_TO_ASM:
                full_msgs.append({"role": "user", "content": u})
                full_msgs.append({"role": "assistant", "content": a})
        full_msgs.append(msgs[1])
        return tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=True)

    # Base model (e.g. ByteDance/Ouro-1.4B without chat template): clean few-shot completion prompt
    parts = [
        "Translate x86_64 leaf functions (SysV ABI rdi,rsi,rdx,rcx,r8,r9 -> rax) into compact "
        "Apple Silicon ARM64 assembly (x0..x5 -> x0) ending in `ret` inside <asm>...</asm>.\n"
    ]
    if fewshot:
        for u, a in FEWSHOT_X86_TO_ASM:
            parts.append(f"### Input\n{u}\n### Output\n{a}\n")
    parts.append(f"### Input\n{msgs[1]['content']}\n### Output\n")
    return "\n".join(parts)


def _build_repair_prompt_text(
    tokenizer: Any,
    row: dict[str, Any],
    prev_lines: list[str],
    z3_res: dict[str, Any],
    encode_err: str | None,
) -> str:
    msgs = format_z3_xor_diff_repair_prompt(row, prev_lines, z3_res, encode_error=encode_err)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return (
        "Fix the ARM64 assembly using the exact Z3 counterexample and output ONLY corrected ARM64 "
        "assembly inside <asm>...</asm>.\n\n"
        f"### Problem\n{msgs[1]['content']}\n### Fixed Output\n"
    )


def _trim_at_close_asm(text: str, *, prefixed_open: bool) -> str:
    full = ("<asm>\n" + text) if prefixed_open else text
    idx = full.lower().find("</asm>")
    if idx != -1:
        return full[: idx + len("</asm>")]
    # Stop at next few-shot marker if base model keeps going
    for marker in ("### Input", "### Problem", "\n\n\n"):
        mi = full.find(marker)
        if mi != -1:
            full = full[:mi]
    return full


def _eval_candidate(base_raw: bytes, cand_raw: bytes | None, timeout_ms: int = 1500) -> dict[str, Any]:
    if not cand_raw:
        return {"proved_equiv": False, "ct_ok": False, "beat_clang": False, "bytes": 0, "z3": {"status": "decode_failed"}}
    z3_res = prove_arm64_equiv_z3(base_raw, cand_raw, timeout_ms=timeout_ms)
    proved = bool(z3_res.get("proved_equiv"))
    ct_ok = bool(is_constant_time_arm64(cand_raw)[0]) if proved else False
    beat = (len(cand_raw) < len(base_raw)) if proved else False
    return {
        "proved_equiv": proved,
        "ct_ok": ct_ok,
        "beat_clang": beat,
        "bytes": len(cand_raw),
        "z3": z3_res,
    }


def _find_cached_snapshot(repo_id: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, "config.json", local_files_only=True)).parent


def _find_cached_file(repo_id: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, local_files_only=True))


def bench_qwen_exp90(rows: list[dict[str, Any]], *, max_tokens: int, adapter_path: Path) -> dict[str, Any]:
    import mlx_lm

    base_repo = "mlx-community/Qwen2.5-Coder-0.5B-Instruct-8bit"
    print(f"\n[1/3] Loading Qwen2.5-Coder-0.5B-8bit + {adapter_path.name}...", flush=True)
    t_load = time.perf_counter()
    model, tokenizer = mlx_lm.load(base_repo, adapter_path=str(adapter_path))
    load_s = time.perf_counter() - t_load

    # Warmup 1 step
    _ = mlx_lm.generate(model, tokenizer, prompt="hi", max_tokens=4, verbose=False)

    proved = ct_ok = beat = decode_ok = 0
    total_bytes = total_toks = 0
    total_gen_s = 0.0
    per_row = []
    for r in rows:
        msgs = format_prompt(r, "x86_to_arm64", "u32_words")
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        out = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
        dt = time.perf_counter() - t0
        n_tok = len(tokenizer.encode(out, add_special_tokens=False))
        total_toks += n_tok
        total_gen_s += dt
        cand = decode_candidate_bytes(out, "u32_words")
        if cand is not None:
            decode_ok += 1
        ev = _eval_candidate(bytes.fromhex(r["arm64_hex"]), cand)
        if ev["proved_equiv"]:
            proved += 1
            total_bytes += ev["bytes"]
            if ev["ct_ok"]:
                ct_ok += 1
            if ev["beat_clang"]:
                beat += 1
        per_row.append({"id": r["id"], "proved": ev["proved_equiv"], "toks": n_tok, "s": round(dt, 4)})

    del model
    clear_metal_cache()
    n = len(rows)
    return {
        "name": f"Qwen2.5-Coder-0.5B-8bit + {adapter_path.name} (u32_words)",
        "load_s": round(load_s, 2),
        "n": n,
        "decode_ok": decode_ok,
        "proved": proved,
        "pass_rate": round(proved / max(1, n), 4),
        "ct_ok": ct_ok,
        "beat_clang": beat,
        "avg_bytes": round(total_bytes / max(1, proved), 2) if proved else 0.0,
        "total_toks": total_toks,
        "total_gen_s": round(total_gen_s, 3),
        "wall_tok_per_s": round(total_toks / max(1e-6, total_gen_s), 2),
        "per_row": per_row,
    }


def bench_qwen_split_asm(rows: list[dict[str, Any]], *, max_tokens: int, cegis_repair: bool) -> dict[str, Any]:
    import mlx_lm

    base_repo = "mlx-community/Qwen2.5-Coder-0.5B-Instruct-8bit"
    print("\n[2/3] Loading base Qwen2.5-Coder-0.5B-8bit (Split <asm> + deterministic encoder)...", flush=True)
    model, tokenizer = mlx_lm.load(base_repo)
    _ = mlx_lm.generate(model, tokenizer, prompt="hi", max_tokens=4, verbose=False)

    proved_r1 = proved_r2 = encode_ok = ct_ok = beat = 0
    total_bytes = total_toks = 0
    total_gen_s = 0.0
    for r in rows:
        prompt = _build_split_prompt_text(tokenizer, r, fewshot=True)
        t0 = time.perf_counter()
        out = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
        dt = time.perf_counter() - t0
        total_toks += len(tokenizer.encode(out, add_special_tokens=False))
        total_gen_s += dt
        enc = encode_arm64_asm(_trim_at_close_asm(out, prefixed_open=False), require_ret=True)
        if enc.ok:
            encode_ok += 1
        base_raw = bytes.fromhex(r["arm64_hex"])
        ev = _eval_candidate(base_raw, enc.raw if enc.ok else None)
        if ev["proved_equiv"]:
            proved_r1 += 1
            proved_r2 += 1
            total_bytes += ev["bytes"]
            ct_ok += int(ev["ct_ok"])
            beat += int(ev["beat_clang"])
        elif cegis_repair:
            rep_prompt = _build_repair_prompt_text(tokenizer, r, enc.lines, ev["z3"], enc.error if not enc.ok else None)
            t1 = time.perf_counter()
            out2 = mlx_lm.generate(model, tokenizer, prompt=rep_prompt, max_tokens=max_tokens, verbose=False)
            total_gen_s += time.perf_counter() - t1
            total_toks += len(tokenizer.encode(out2, add_special_tokens=False))
            enc2 = encode_arm64_asm(_trim_at_close_asm(out2, prefixed_open=False), require_ret=True)
            ev2 = _eval_candidate(base_raw, enc2.raw if enc2.ok else None)
            if ev2["proved_equiv"]:
                proved_r2 += 1
                total_bytes += ev2["bytes"]
                ct_ok += int(ev2["ct_ok"])
                beat += int(ev2["beat_clang"])

    del model
    clear_metal_cache()
    n = len(rows)
    return {
        "name": "Qwen2.5-Coder-0.5B-8bit base (Split <asm> + #10 encoder)",
        "n": n,
        "encode_ok": encode_ok,
        "proved_r1": proved_r1,
        "proved_r2": proved_r2,
        "pass_r1": round(proved_r1 / max(1, n), 4),
        "pass_r2": round(proved_r2 / max(1, n), 4),
        "ct_ok": ct_ok,
        "beat_clang": beat,
        "avg_bytes": round(total_bytes / max(1, proved_r2), 2) if proved_r2 else 0.0,
        "total_toks": total_toks,
        "wall_tok_per_s": round(total_toks / max(1e-6, total_gen_s), 2),
    }


def bench_ouro_floodgates(
    rows: list[dict[str, Any]],
    *,
    max_tokens: int,
    quant_bits: int | None,
    k_values: list[int],
    plain_n: int,
    sample_n: int,
    cegis_repair: bool,
    repair_loops: int,
) -> dict[str, Any]:
    ouro_dir = _find_cached_snapshot("ByteDance/Ouro-1.4B")
    drafter_pt = _find_cached_file("MisakiTaro0414/floodgates", "floodgates-Ouro-1.4B/drafter.pt")
    args_json = _find_cached_file("MisakiTaro0414/floodgates", "floodgates-Ouro-1.4B/args.json")

    q_label = f"{quant_bits}bit" if quant_bits else "bf16"
    print(f"\n[3/3] Loading ByteDance/Ouro-1.4B ({q_label}) + Floodgates drafter...", flush=True)
    t0 = time.perf_counter()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(ouro_dir))
    model = load_ouro_mlx(ouro_dir, quant_bits=quant_bits, dtype=mx.bfloat16)
    drafter = FloodgatesDrafterMLX.from_checkpoint(drafter_pt, args_json, num_layers=model.cfg.num_hidden_layers, dtype=mx.bfloat16)
    load_s = time.perf_counter() - t0
    print(f"Loaded Ouro-1.4B ({q_label}) + Floodgates (k={drafter.k}) in {load_s:.2f}s", flush=True)

    stop_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    stop_seqs = [
        tokenizer.encode("</asm>", add_special_tokens=False),
        tokenizer.encode("\n</asm>", add_special_tokens=False),
    ]
    # Warmup both plain & floodgates kernels on Metal
    warm_ids = tokenizer.encode("mov x0, x1\nret\n", add_special_tokens=False)
    _ = generate_plain_ouro(model, warm_ids, max_tokens=6, stop_ids=stop_ids)
    _ = generate_floodgates_ouro(model, drafter, warm_ids, max_tokens=6, k_active=8, stop_ids=stop_ids)

    prompts_ids = [tokenizer.encode(_build_split_prompt_text(tokenizer, r, fewshot=True), add_special_tokens=True) for r in rows]

    # A. Plain Ouro-1.4B baseline (on first `plain_n` prompts for exact lossless check + speed baseline)
    plain_toks = 0
    plain_dec_s = 0.0
    plain_wall_s = 0.0
    plain_outputs: list[list[int]] = []
    for idx in range(min(plain_n, len(rows))):
        st = generate_plain_ouro(model, prompts_ids[idx], max_tokens=max_tokens, stop_ids=stop_ids, stop_sequences=stop_seqs)
        plain_outputs.append(st.token_ids)
        plain_toks += max(0, st.n_tokens - 1)
        plain_dec_s += st.decode_s
        plain_wall_s += st.prefill_s + st.decode_s
    plain_tps = plain_toks / max(1e-6, plain_dec_s)
    print(f"  Plain Ouro-1.4B ({q_label}, n={len(plain_outputs)}): {plain_tps:.2f} dec tok/s", flush=True)

    # B. Floodgates sweep over k in k_values (full N rows on primary k_values[-1], plain_n on others)
    fg_results: dict[str, Any] = {}
    primary_k = k_values[len(k_values) // 2] if len(k_values) >= 2 else k_values[0]
    primary_texts: list[str] = []

    for k_val in k_values:
        run_n = len(rows) if k_val == primary_k else min(plain_n, len(rows))
        tot_toks = tot_cycles = 0
        tot_dec_s = tot_draft_s = tot_verify_s = tot_wall_s = 0.0
        acc_rates: list[float] = []
        lossless_matches = 0
        lossless_checked = 0
        texts: list[str] = []
        for idx in range(run_n):
            st = generate_floodgates_ouro(
                model, drafter, prompts_ids[idx], max_tokens=max_tokens, k_active=k_val,
                stop_ids=stop_ids, stop_sequences=stop_seqs,
            )
            tot_toks += max(0, st.n_tokens - 1)
            tot_cycles += st.n_cycles
            tot_dec_s += st.decode_s
            tot_draft_s += st.draft_s
            tot_verify_s += st.verify_s
            tot_wall_s += st.prefill_s + st.decode_s
            acc_rates.append(st.draft_accept_rate)
            if idx < len(plain_outputs):
                lossless_checked += 1
                if st.token_ids == plain_outputs[idx]:
                    lossless_matches += 1
            texts.append(tokenizer.decode(st.token_ids, skip_special_tokens=True))
        fg_tps = tot_toks / max(1e-6, tot_dec_s)
        mean_tau = tot_toks / max(1, tot_cycles)
        speedup = fg_tps / max(1e-6, plain_tps)
        fg_results[f"k={k_val}"] = {
            "n": run_n,
            "decode_tok_per_s": round(fg_tps, 2),
            "speedup_vs_plain": round(speedup, 2),
            "mean_accepted_tau": round(mean_tau, 2),
            "draft_accept_rate": round(sum(acc_rates) / max(1, len(acc_rates)), 4),
            "draft_time_frac": round(tot_draft_s / max(1e-6, tot_draft_s + tot_verify_s), 3),
            "lossless_exact": f"{lossless_matches}/{lossless_checked}",
        }
        print(
            f"  Floodgates k={k_val} ({q_label}, n={run_n}): {fg_tps:.2f} tok/s "
            f"({speedup:.2f}x vs plain), tau={mean_tau:.2f}, lossless={lossless_matches}/{lossless_checked}",
            flush=True,
        )
        if k_val == primary_k:
            primary_texts = texts

    # C. Stochastic sampling check (T=0.75, top_p=0.95 — matching GRPO/CEGIS sampling)
    samp_summary: dict[str, Any] = {}
    if sample_n > 0:
        s_n = min(sample_n, len(rows))
        stoks = scyc = 0
        sdec = 0.0
        for idx in range(s_n):
            mx.random.seed(100 + idx)
            st = generate_floodgates_ouro(
                model, drafter, prompts_ids[idx], max_tokens=max_tokens, k_active=primary_k,
                stop_ids=stop_ids, stop_sequences=stop_seqs, temperature=0.75, top_p=0.95,
            )
            stoks += max(0, st.n_tokens - 1)
            scyc += st.n_cycles
            sdec += st.decode_s
        s_tps = stoks / max(1e-6, sdec)
        samp_summary = {
            "n": s_n,
            "temperature": 0.75,
            "top_p": 0.95,
            "decode_tok_per_s": round(s_tps, 2),
            "speedup_vs_plain": round(s_tps / max(1e-6, plain_tps), 2),
            "mean_accepted_tau": round(stoks / max(1, scyc), 2),
        }
        print(
            f"  Floodgates sampling (T=0.75, k={primary_k}, n={s_n}): "
            f"{s_tps:.2f} tok/s ({samp_summary['speedup_vs_plain']:.2f}x), tau={samp_summary['mean_accepted_tau']:.2f}",
            flush=True,
        )

    # D. Deterministic Split Encoder (#10) + Z3 Verification + Round-2 CEGIS (`xor_diff` + loop scaling R=4 -> repair_loops)
    proved_r1 = proved_r2 = encode_ok = ct_ok = beat = 0
    total_bytes = 0
    per_row = []
    for r, raw_txt in zip(rows, primary_texts):
        trimmed = _trim_at_close_asm(raw_txt, prefixed_open=False)
        enc = encode_arm64_asm(trimmed, require_ret=True)
        if enc.ok:
            encode_ok += 1
        base_raw = bytes.fromhex(r["arm64_hex"])
        ev = _eval_candidate(base_raw, enc.raw if enc.ok else None)
        if ev["proved_equiv"]:
            proved_r1 += 1
            proved_r2 += 1
            total_bytes += ev["bytes"]
            ct_ok += int(ev["ct_ok"])
            beat += int(ev["beat_clang"])
            per_row.append({"id": r["id"], "r1": True, "r2": True, "enc": enc.backend, "bytes": ev["bytes"]})
        else:
            r2_ok = False
            if cegis_repair:
                rep_txt = _build_repair_prompt_text(tokenizer, r, enc.lines, ev["z3"], enc.error if not enc.ok else None)
                rep_ids = tokenizer.encode(rep_txt, add_special_tokens=True)
                st2 = generate_floodgates_ouro(
                    model, drafter, rep_ids, max_tokens=max_tokens, k_active=primary_k,
                    stop_ids=stop_ids, stop_sequences=stop_seqs, num_loops=repair_loops,
                )
                txt2 = tokenizer.decode(st2.token_ids, skip_special_tokens=True)
                enc2 = encode_arm64_asm(_trim_at_close_asm(txt2, prefixed_open=False), require_ret=True)
                ev2 = _eval_candidate(base_raw, enc2.raw if enc2.ok else None)
                if ev2["proved_equiv"]:
                    r2_ok = True
                    proved_r2 += 1
                    total_bytes += ev2["bytes"]
                    ct_ok += int(ev2["ct_ok"])
                    beat += int(ev2["beat_clang"])
            per_row.append({
                "id": r["id"], "r1": False, "r2": r2_ok,
                "enc": enc.backend if enc.ok else f"err:{(enc.error or '')[:40]}",
                "z3": ev["z3"].get("status"),
            })

    del model, drafter
    clear_metal_cache()
    n = len(rows)
    return {
        "name": f"ByteDance/Ouro-1.4B ({q_label}) + Floodgates + #10 Split <asm>",
        "load_s": round(load_s, 2),
        "n": n,
        "plain_decode_tok_per_s": round(plain_tps, 2),
        "floodgates": fg_results,
        "sampling": samp_summary,
        "encode_ok": encode_ok,
        "proved_r1": proved_r1,
        "proved_r2": proved_r2,
        "pass_r1": round(proved_r1 / max(1, n), 4),
        "pass_r2": round(proved_r2 / max(1, n), 4),
        "repair_loops": repair_loops,
        "ct_ok": ct_ok,
        "beat_clang": beat,
        "avg_bytes": round(total_bytes / max(1, proved_r2), 2) if proved_r2 else 0.0,
        "per_row": per_row,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="1-Week Kill-Test: Ouro-1.4B (+ Floodgates) vs Qwen2.5-Coder-0.5B (exp90)")
    ap.add_argument("--val-jsonl", type=Path, default=ROOT / "data/colab_bundle/val.jsonl")
    ap.add_argument("--n", type=int, default=24, help="Number of held-out val.jsonl rows (default: 24, matching exp90)")
    ap.add_argument("--plain-n", type=int, default=8, help="Number of rows for plain Ouro baseline & lossless check")
    ap.add_argument("--sample-n", type=int, default=6, help="Number of rows for T=0.75 sampling speed check")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--quant-bits", type=int, default=8, choices=[0, 4, 8], help="0=bf16, 4=4bit, 8=8bit")
    ap.add_argument("--k-values", default="8,12")
    ap.add_argument("--repair-loops", type=int, default=4, help="Ouro UT loops on CEGIS round-2 repair")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--skip-qwen", action="store_true")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/ouro_floodgates_killtest.json")
    args = ap.parse_args()

    cap_metal_cache(256)
    rows = [json.loads(ln) for ln in args.val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][: args.n]
    k_vals = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    qbits = None if args.quant_bits == 0 else args.quant_bits

    report: dict[str, Any] = {"n": len(rows), "max_tokens": args.max_tokens, "quant_bits": qbits}
    if not args.skip_qwen:
        report["qwen_exp90_u32"] = bench_qwen_exp90(
            rows, max_tokens=args.max_tokens, adapter_path=ROOT / "mlx_adapters/exp90_verified_dpo_x86"
        )
        report["qwen_base_split_asm"] = bench_qwen_split_asm(
            rows, max_tokens=args.max_tokens, cegis_repair=not args.no_repair
        )

    report["ouro_floodgates_split_asm"] = bench_ouro_floodgates(
        rows,
        max_tokens=args.max_tokens,
        quant_bits=qbits,
        k_values=k_vals,
        plain_n=args.plain_n,
        sample_n=args.sample_n,
        cegis_repair=not args.no_repair,
        repair_loops=args.repair_loops,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full kill-test report to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
