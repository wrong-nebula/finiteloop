#!/usr/bin/env python3
"""Qwen2.5 Position-0 Attention-Sink Hygiene Audit & Guard (`mlx_compiler/sink_hygiene.py`).

Grounded in Divergent Labs' *Plato's Imprint* (`Qwen2.5` position-0 attention-sink ablation):
  - `Qwen2.5` has `bos_token = null` (`add_bos_token = false`) and `pad_token = <|endoftext|>`.
  - Raw prompts starting with variable content at position 0 suffer severe position-0
    activation anisotropy (`118–380x`, effective rank `PR ≈ 1.01`), degrading both downstream
    representation geometry and 4-bit group-wise WebGPU ONNX quantization.
  - Injecting `<|endoftext|>` as BOS actively breaks `Qwen2.5` geometry (`PR 66.7 -> 12.8`).
  - Locking an invariant benign non-special sink prefix (`<|im_start|>system\\n` for chat
    prompts, or plain `"\\n"` for raw prompts — NEVER `<|endoftext|>`) pins the attention sink
    to a constant position-0 token across SFT, GRPO, MLX, and 4-bit WebGPU ONNX.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

FORBIDDEN_BOS_TOKENS = ("<|endoftext|>", "<|im_end|>")
CHAT_SINK_PREFIX = "<|im_start|>system\n"
RAW_SINK_PREFIX = "\n"


def ensure_qwen25_sink_prefix(text: str, *, mode: str = "raw") -> str:
    """Guarantee a safe, constant position-0 attention-sink prefix for `Qwen2.5`.

    - Strips any forbidden leading `<|endoftext|>` or `<|im_end|>`.
    - For `mode="chat"`: validates/preserves `<|im_start|>` header without prepending `<|endoftext|>`.
    - For `mode="raw"`: ensures the string begins with a plain `"\\n"` (`nl_bos`) sink token.
    """
    cleaned = text
    while any(cleaned.startswith(tok) for tok in FORBIDDEN_BOS_TOKENS):
        for tok in FORBIDDEN_BOS_TOKENS:
            if cleaned.startswith(tok):
                cleaned = cleaned[len(tok) :]

    if mode == "chat":
        if cleaned.startswith("<|im_start|>"):
            return cleaned
        return f"{CHAT_SINK_PREFIX}{cleaned}"
    if mode == "raw":
        if cleaned.startswith(RAW_SINK_PREFIX):
            return cleaned
        return f"{RAW_SINK_PREFIX}{cleaned}"
    raise ValueError(f"Unsupported sink mode: {mode!r} (expected 'chat' or 'raw')")


def _first_unit(prompt: str) -> str:
    """Extract the leading token/prefix unit at position 0."""
    if not prompt:
        return "<EMPTY>"
    for special in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"):
        if prompt.startswith(special):
            return special
    if prompt.startswith("\n"):
        return "\\n"
    first_tok = prompt.split()[0] if prompt.split() else prompt[:8]
    return first_tok[:24]


def audit_prompt_sink_hygiene(prompts: list[str]) -> dict[str, Any]:
    """Audit a batch of rendered prompts for Qwen2.5 position-0 attention-sink hygiene.

    Returns pass/fail verdict, position-0 entropy (bits), forbidden `<|endoftext|>` count,
    and dominant position-0 sink unit.
    """
    if not prompts:
        return {
            "ok": False,
            "n_prompts": 0,
            "pos0_entropy_bits": 0.0,
            "forbidden_pos0_count": 0,
            "dominant_pos0": None,
            "unique_pos0_units": 0,
            "issues": ["Empty prompt list"],
        }

    counts = Counter(_first_unit(p) for p in prompts)
    n = len(prompts)
    entropy = 0.0
    for c in counts.values():
        prob = c / n
        if prob > 0:
            entropy -= prob * math.log2(prob)

    forbidden_cnt = sum(
        1 for p in prompts if any(p.startswith(tok) for tok in FORBIDDEN_BOS_TOKENS)
    )
    dominant, dom_cnt = counts.most_common(1)[0]

    issues: list[str] = []
    if forbidden_cnt > 0:
        issues.append(
            f"{forbidden_cnt}/{n} prompts start with forbidden `<|endoftext|>`/`<|im_end|>` at pos-0 "
            "(collapses Qwen2.5 effective rank)."
        )
    if len(counts) > 1 or entropy > 1e-6:
        issues.append(
            f"Variable position-0 tokens detected ({len(counts)} unique units, entropy={entropy:.3f} bits); "
            "lock a constant benign prefix (`<|im_start|>system\\n` or `\\n`)."
        )
    if dominant == "<EMPTY>":
        issues.append("Empty prompts present at position 0.")

    return {
        "ok": len(issues) == 0,
        "n_prompts": n,
        "pos0_entropy_bits": round(entropy, 6),
        "forbidden_pos0_count": forbidden_cnt,
        "dominant_pos0": dominant,
        "dominant_pos0_ratio": round(dom_cnt / n, 4),
        "unique_pos0_units": len(counts),
        "issues": issues,
    }


def audit_tokenizer_config(tokenizer_config_path: Path) -> dict[str, Any]:
    """Check `tokenizer_config.json` for Qwen2.5 BOS / pad pitfalls."""
    if not tokenizer_config_path.exists():
        return {"ok": False, "path": str(tokenizer_config_path), "issues": ["tokenizer_config.json not found"]}

    cfg = json.loads(tokenizer_config_path.read_text())
    bos = cfg.get("bos_token")
    pad = cfg.get("pad_token")
    add_bos = bool(cfg.get("add_bos_token", False))
    issues: list[str] = []

    if bos in FORBIDDEN_BOS_TOKENS:
        issues.append(f"bos_token is set to forbidden {bos!r} (breaks Qwen2.5 pos-0 geometry).")
    if add_bos and (bos is None or bos in FORBIDDEN_BOS_TOKENS):
        issues.append("add_bos_token=true with null/forbidden bos_token.")

    return {
        "ok": len(issues) == 0,
        "tokenizer_class": cfg.get("tokenizer_class"),
        "bos_token": bos,
        "pad_token": pad,
        "add_bos_token": add_bos,
        "recommended_chat_prefix": CHAT_SINK_PREFIX,
        "recommended_raw_prefix": "\\n",
        "issues": issues,
    }


def webgpu_sink_contract() -> dict[str, Any]:
    """Return the canonical position-0 attention-sink contract embedded in WebGPU ONNX manifests."""
    return {
        "family": "Qwen2.5-Coder",
        "forbid_endoftext_bos": True,
        "required_chat_pos0_prefix": CHAT_SINK_PREFIX,
        "fallback_raw_pos0_prefix": "\\n",
        "rationale": (
            "Locks Qwen2.5 position-0 attention sink onto an invariant benign token to prevent "
            "118-380x activation anisotropy spikes during 4-bit group-wise WebGPU ONNX inference."
        ),
    }
