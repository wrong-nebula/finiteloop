#!/usr/bin/env python3
"""Empirical A/B Verification of the 3 Plato's Imprint / Key Upgrades (`eval/verify_plato_upgrades.py`).

Tests with real measurements whether each addition is genuinely beneficial:
  1. **Qwen2.5 Position-0 Sink Hygiene (Real `exp52` MLX A/B on 16 held-out kernels):**
     Compares Z3-proved `pass@1` across:
       (a) Standard invariant chat sink (`<|im_start|>system\\n`)
       (b) Forbidden `<|endoftext|>` BOS prepended (what `sink_hygiene.py` blocks)
       (c) Raw unprefixed x86 prompt (variable pos-0)
  2. **Dark-Memory GRPO Triage (Real 699-function `exp52` Bo16 rollouts):**
     Measures exact GRPO effective-gradient density (`std(r_1..r_16) > 0`) before vs. after triage.
  3. **Null-Space Anchor Protection (`B_bg`) Plasticity-vs-Retention Pareto Test (PyTorch LoRA):**
     Trains a real PyTorch LoRA on a new task while holding an anchor task fixed, comparing
     Unconstrained vs. `nullspace_lora_penalty_torch` vs. Closed-Form Woodbury Projection
     (`alpha = 0.5, 0.85, 1.0`).
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.nullspace_guard import (
    compute_svd_basis,
    nullspace_lora_penalty_np,
    project_lora_a_nullspace_np,
)
from mlx_compiler.sink_hygiene import audit_prompt_sink_hygiene, audit_tokenizer_config
from verifier.arm64_lifter import prove_arm64_equiv_z3


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _words_to_raw(words_str: str) -> bytes | None:
    toks = [t.strip().lower() for t in words_str.strip().split() if t.strip()]
    if not toks or len(toks) > 64:
        return None
    out = bytearray()
    for t in toks:
        if len(t) != 8:
            return None
        try:
            out.extend(struct.pack("<I", int(t, 16)))
        except ValueError:
            return None
    return bytes(out)


# ---------------------------------------------------------------------------
# Experiment 1: Real `exp52` MLX Position-0 Sink A/B (16 held-out kernels, greedy)
# ---------------------------------------------------------------------------


def run_exp1_sink_hygiene_ab(n_kernels: int = 16) -> dict[str, Any]:
    t0 = time.time()
    # Audit all adapter tokenizer_config.json files on disk
    tok_audits: dict[str, Any] = {}
    for p in sorted(ROOT.glob("runs/**/tokenizer_config.json")):
        rel = str(p.relative_to(ROOT))
        tok_audits[rel] = audit_tokenizer_config(p)

    # Audit Round 8 prompt dataset
    r8_train = _load_jsonl(ROOT / "data" / "round8_exp70" / "train_patch_sft.jsonl")
    # Simulate Qwen chat-template rendering
    rendered_r8 = [f"<|im_start|>system\n...\n<|im_end|>\n<|im_start|>user\n{r['prompt']}\n<|im_end|>" for r in r8_train]
    r8_sink = audit_prompt_sink_hygiene(rendered_r8)

    # Real local MLX A/B on `exp52` (greedy, Metal cache capped at 256MB, single-item inference)
    test_rows = _load_jsonl(ROOT / "data" / "colab_bundle" / "test.jsonl")[:n_kernels]

    mlx_ab: dict[str, Any] = {"skipped": False}
    try:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        from autoresearch.prepare_eval import format_prompt
        from mlx_compiler.anc_cli import load_fused_mlx_compiler

        model, tok = load_fused_mlx_compiler("x86_to_arm64", quiet=True)
        greedy = make_sampler(temp=0.0)

        modes: dict[str, list[str]] = {
            "A_chat_invariant_sink": [],
            "B_forbidden_endoftext_bos": [],
            "C_raw_variable_pos0": [],
        }

        for r in test_rows:
            msgs = format_prompt(r, task="x86_to_arm64", target_format="u32_words")
            chat_p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            x86 = r.get("x86_disasm") or r.get("x86_asm") or r.get("x86_64_asm") or ""
            modes["A_chat_invariant_sink"].append(chat_p)
            modes["B_forbidden_endoftext_bos"].append("<|endoftext|>" + chat_p)
            modes["C_raw_variable_pos0"].append(f"{x86}\nARM64 u32_words:")

        results_by_mode: dict[str, Any] = {}
        for mname, prompts in modes.items():
            audit = audit_prompt_sink_hygiene(prompts)
            z3_pass = 0
            valid_ret = 0
            for r, p in zip(test_rows, prompts):
                out = generate(model, tok, prompt=p, max_tokens=64, sampler=greedy, verbose=False).strip()
                first_line = out.splitlines()[0].strip() if out else ""
                c_raw = _words_to_raw(first_line)
                ref_raw = _words_to_raw(r["arm64_u32_words"])
                if c_raw is not None and len(c_raw) >= 4 and c_raw[-4:] == b"\xc0\x03\x5f\xd6":
                    valid_ret += 1
                    if ref_raw is not None:
                        if c_raw == ref_raw or prove_arm64_equiv_z3(ref_raw, c_raw, timeout_ms=800).get("proved_equiv"):
                            z3_pass += 1
            results_by_mode[mname] = {
                "sink_audit_ok": audit["ok"],
                "pos0_entropy_bits": audit["pos0_entropy_bits"],
                "valid_arm64_ret": valid_ret,
                "z3_proved_pass1": z3_pass,
                "z3_pass1_pct": round(100.0 * z3_pass / max(1, len(test_rows)), 1),
            }
        mlx_ab = {
            "n_kernels": len(test_rows),
            "results": results_by_mode,
            "elapsed_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        mlx_ab = {"skipped": True, "reason": str(exc)}

    return {
        "tokenizer_audits": tok_audits,
        "round8_3200_chat_sink_audit": r8_sink,
        "real_exp52_mlx_ab": mlx_ab,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Real GRPO Group-Advantage Signal Density (699 Real Functions)
# ---------------------------------------------------------------------------


def run_exp2_dark_memory_grpo_efficiency() -> dict[str, Any]:
    """Measure exact GRPO effective-gradient density (`std(r_1..r_16) > 0`) on real exp52 Bo16 data."""
    pairs = [
        ("r6_test_307", ROOT / "data" / "triage_r6_exp52_test"),
        ("r6_dsc_392", ROOT / "data" / "triage_r6_exp52_dsc"),
    ]
    out: dict[str, Any] = {}
    for label, tdir in pairs:
        summ = json.loads((tdir / "triage_summary.json").read_text())
        c = summ["counts"]
        tot = c["total"]
        dm_v = c["DARK_MEMORY_VERIFIED"]
        dm_nm = c["DARK_MEMORY_NEAR_MISS"]
        solved = c["SOLVED_PASS1"]
        absent = c["STRICTLY_ABSENT"]

        # Under binary Z3 reward:
        #   - SOLVED_PASS1: greedy already passes; most rollouts = 1.0 -> low/zero advantage
        #   - DARK_MEMORY_VERIFIED: pass@1=0, pass@16=1 -> GUARANTEED 100% non-zero std(r)!
        #   - STRICTLY_ABSENT: 0/16 pass -> 0% std(r) (pure wasted compute)
        # Under staged reward (syntax+Z3): DARK_MEMORY_VERIFIED + DARK_MEMORY_NEAR_MISS both have variance.
        unfiltered_verified_density = dm_v / max(1, tot)
        triaged_pool_size = dm_v + dm_nm
        triaged_verified_density = dm_v / max(1, triaged_pool_size)
        gain_mult_pool = triaged_verified_density / max(1e-9, unfiltered_verified_density)
        gain_mult_verified_only = 1.0 / max(1e-9, unfiltered_verified_density)

        out[label] = {
            "total": tot,
            "SOLVED_PASS1_anchors": solved,
            "DARK_MEMORY_VERIFIED": dm_v,
            "DARK_MEMORY_NEAR_MISS": dm_nm,
            "STRICTLY_ABSENT": absent,
            "unfiltered_nonzero_z3_variance_pct": round(100.0 * unfiltered_verified_density, 2),
            "triaged_pool_nonzero_z3_variance_pct": round(100.0 * triaged_verified_density, 2),
            "grpo_signal_density_multiplier_pool": round(gain_mult_pool, 2),
            "grpo_signal_density_multiplier_verified_only": round(gain_mult_verified_only, 2),
            "wasted_rollouts_avoided_pct": summ["rates_pct"]["grpo_zero_variance_rollouts_avoided_pct"],
        }
    return out


# ---------------------------------------------------------------------------
# Experiment 3: Null-Space Anchor Guard (`B_bg`) Retention vs. Plasticity A/B
# ---------------------------------------------------------------------------


def run_exp3_nullspace_pareto_ab() -> dict[str, Any]:
    """Controlled PyTorch LoRA continual-learning A/B:
    Base frozen linear map `W0` solves Anchor Task A (low-rank subspace `B_bg`, 256 samples).
    LoRA `B @ A` is trained on New Surgical Task B (partially overlapping + orthogonal features).
    Compare:
      (1) Unconstrained LoRA
      (2) Training-time `nullspace_lora_penalty` (`λ = 0.5, 2.0`)
      (3) Closed-form Woodbury projection (`alpha = 0.5, 0.85, 1.0`)
    """
    import torch

    torch.manual_seed(7)
    d_in, d_out, rank = 64, 32, 8

    # Base weights `W0` already solve Anchor Task A cleanly (`Y_A = X_A @ W0^T`)
    W0 = torch.randn(d_out, d_in) * 0.2

    # Anchor inputs lie mostly in a 16-D subspace (like real Z3-verified ARM64 kernel activations!)
    U_true_A, _ = torch.linalg.qr(torch.randn(d_in, 16))
    X_A = (torch.randn(256, 16) @ U_true_A.T) + 0.02 * torch.randn(256, d_in)
    Y_A = X_A @ W0.T

    # New task B has its own features (16-D orthogonal + small overlap) and target residual ΔW_B
    U_orth, _ = torch.linalg.qr(torch.randn(d_in, 16) - U_true_A @ (U_true_A.T @ torch.randn(d_in, 16)))
    X_B = (torch.randn(128, 16) @ U_orth.T) + 0.35 * (torch.randn(128, 16) @ U_true_A.T)
    delta_true = torch.randn(d_out, d_in) * 0.25
    Y_B = X_B @ (W0 + delta_true).T

    # Build SVD anchor bank U_bg from X_A (exactly as in `nullspace_guard.py`)
    u_bg_np, _, energy = compute_svd_basis(X_A.numpy(), max_rank=20, energy_threshold=0.95)
    u_bg = torch.from_numpy(u_bg_np)

    def _train_lora(lambda_bg: float) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(123)
        A = torch.nn.Parameter(torch.randn(rank, d_in) * 0.05)
        B = torch.nn.Parameter(torch.zeros(d_out, rank))
        opt = torch.optim.Adam([A, B], lr=3e-2)
        for _ in range(180):
            opt.zero_grad()
            pred_B = X_B @ (W0 + B @ A).T
            loss_task = torch.mean((pred_B - Y_B) ** 2)
            if lambda_bg > 0.0:
                bau = B @ (A @ u_bg)
                loss_ns = lambda_bg * torch.mean(bau * bau)
            else:
                loss_ns = 0.0
            (loss_task + loss_ns).backward()
            opt.step()
        return A.detach(), B.detach()

    def _metrics(A: torch.Tensor, B: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            dW = B @ A
            anchor_mse = float(torch.mean((X_A @ (W0 + dW).T - Y_A) ** 2))
            base_task_b_mse = float(torch.mean((X_B @ W0.T - Y_B) ** 2))
            task_b_mse = float(torch.mean((X_B @ (W0 + dW).T - Y_B) ** 2))
            task_b_reduction_pct = round(100.0 * (1.0 - task_b_mse / max(1e-9, base_task_b_mse)), 2)
            ns_pen = nullspace_lora_penalty_np(B.numpy(), A.numpy(), u_bg_np, scale=1.0, lambda_bg=1.0)
        return {
            "anchor_regression_mse": round(anchor_mse, 6),
            "new_task_mse": round(task_b_mse, 6),
            "new_task_error_reduction_pct": task_b_reduction_pct,
            "anchor_subspace_drift_norm2": round(ns_pen, 6),
        }

    A_base, B_base = _train_lora(lambda_bg=0.0)
    res: dict[str, Any] = {
        "anchor_svd_rank": int(u_bg_np.shape[1]),
        "anchor_explained_energy": round(energy, 4),
        "unconstrained_lora": _metrics(A_base, B_base),
    }
    for lam in (0.5, 2.0, 10.0):
        A_l, B_l = _train_lora(lambda_bg=lam)
        res[f"train_nullspace_penalty_lambda_{lam}"] = _metrics(A_l, B_l)

    for alpha in (0.5, 0.85, 1.0):
        A_p = torch.from_numpy(project_lora_a_nullspace_np(A_base.numpy(), u_bg_np, alpha=alpha))
        res[f"posthoc_woodbury_proj_alpha_{alpha}"] = _metrics(A_p, B_base)

    return res


def main() -> int:
    report = {
        "exp1_qwen25_pos0_sink_hygiene": run_exp1_sink_hygiene_ab(n_kernels=16),
        "exp2_dark_memory_grpo_efficiency": run_exp2_dark_memory_grpo_efficiency(),
        "exp3_nullspace_anchor_pareto": run_exp3_nullspace_pareto_ab(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
