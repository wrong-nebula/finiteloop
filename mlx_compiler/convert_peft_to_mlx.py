"""Convert HuggingFace PEFT LoRA adapters into native Apple Silicon `mlx-lm` LoRA adapters.

Preserves exact mathematical equivalence:
  - PEFT `base_model.model.<path>.lora_A.weight` (r, in_dim) -> MLX `<path>.lora_a` (in_dim, r)
  - PEFT `base_model.model.<path>.lora_B.weight` (out_dim, r) -> MLX `<path>.lora_b` (r, out_dim)
  - MLX `scale = lora_alpha / r`
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
LAYER_RE = re.compile(r"\.layers\.(\d+)\.(.+?)\.lora_([AB])\.weight$")


def convert_adapter(peft_dir: Path, out_dir: Path) -> dict:
    cfg_path = peft_dir / "adapter_config.json"
    weights_path = peft_dir / "adapter_model.safetensors"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Expected PEFT adapter files in {peft_dir}")

    peft_cfg = json.loads(cfg_path.read_text())
    rank = int(peft_cfg["r"])
    alpha = float(peft_cfg["lora_alpha"])
    scale = alpha / float(rank)

    mlx_weights: dict[str, mx.array] = {}
    max_layer = -1
    module_keys: set[str] = set()

    with safe_open(str(weights_path), framework="numpy") as f:
        for k in f.keys():
            arr = f.get_tensor(k)
            if arr.dtype != np.float16 and arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            # Strip PEFT prefix: `base_model.model.model.layers.0...` -> `model.layers.0...`
            clean = k
            if clean.startswith("base_model.model."):
                clean = clean[len("base_model.model."):]

            m = LAYER_RE.search(clean)
            if m:
                max_layer = max(max_layer, int(m.group(1)))
                module_keys.add(m.group(2))

            if clean.endswith(".lora_A.weight"):
                mlx_key = clean[: -len(".lora_A.weight")] + ".lora_a"
                mlx_weights[mlx_key] = mx.array(arr.T.astype(np.float16))
            elif clean.endswith(".lora_B.weight"):
                mlx_key = clean[: -len(".lora_B.weight")] + ".lora_b"
                mlx_weights[mlx_key] = mx.array(arr.T.astype(np.float16))
            else:
                raise ValueError(f"Unexpected PEFT tensor key: {k}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), mlx_weights)

    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": max_layer + 1,
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(module_keys),
        },
        "source_peft_dir": str(peft_dir),
        "base_model": peft_cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2))
    print(
        f"[converted] {peft_dir.name} -> {out_dir} | tensors={len(mlx_weights)} | "
        f"layers={max_layer + 1} | r={rank}, scale={scale:.2f} | keys={sorted(module_keys)}"
    )
    return mlx_cfg


def convert_stacked_adapters(base_peft_dir: Path, delta_peft_dir: Path, out_dir: Path) -> dict:
    """Mathematically exact stacking of two PEFT LoRAs (`W + s1*B1@A1 + s2*B2@A2`) into one MLX LoRA.

    Uses `[s1*B1, s2*B2] @ [A1; A2] == s1*B1@A1 + s2*B2@A2` (zero approximation error) with `scale = 1.0`
    (or common `scale = s1` when `s1 == s2`), avoiding duplicate base model weights on disk.
    """
    cfg1 = json.loads((base_peft_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((delta_peft_dir / "adapter_config.json").read_text())
    r1, s1 = int(cfg1["r"]), float(cfg1["lora_alpha"]) / float(cfg1["r"])
    r2, s2 = int(cfg2["r"]), float(cfg2["lora_alpha"]) / float(cfg2["r"])
    out_scale = s1 if abs(s1 - s2) < 1e-6 else 1.0
    m1 = 1.0 if abs(s1 - out_scale) < 1e-6 else (s1 / out_scale)
    m2 = 1.0 if abs(s2 - out_scale) < 1e-6 else (s2 / out_scale)

    def _read_clean(p: Path) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with safe_open(str(p / "adapter_model.safetensors"), framework="numpy") as f:
            for k in f.keys():
                arr = f.get_tensor(k)
                if arr.dtype != np.float32:
                    arr = arr.astype(np.float32)
                clean = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
                out[clean] = arr
        return out

    w1 = _read_clean(base_peft_dir)
    w2 = _read_clean(delta_peft_dir)
    keys = sorted(set(w1.keys()) | set(w2.keys()))

    mlx_weights: dict[str, mx.array] = {}
    max_layer = -1
    module_keys: set[str] = set()

    for clean in keys:
        m = LAYER_RE.search(clean)
        if m:
            max_layer = max(max_layer, int(m.group(1)))
            module_keys.add(m.group(2))
        a1 = w1.get(clean)
        a2 = w2.get(clean)
        if clean.endswith(".lora_A.weight"):
            # PEFT A: [r, in_dim] -> vstack -> [r1+r2, in_dim] -> transpose to MLX [in_dim, r1+r2]
            if a1 is None:
                a1 = np.zeros((r1, a2.shape[1]), dtype=np.float32)
            if a2 is None:
                a2 = np.zeros((r2, a1.shape[1]), dtype=np.float32)
            comb = np.concatenate([a1, a2], axis=0)
            mlx_key = clean[: -len(".lora_A.weight")] + ".lora_a"
            mlx_weights[mlx_key] = mx.array(comb.T.astype(np.float16))
        elif clean.endswith(".lora_B.weight"):
            # PEFT B: [out_dim, r] -> hstack -> [out_dim, r1+r2] -> transpose to MLX [r1+r2, out_dim]
            if a1 is None:
                a1 = np.zeros((a2.shape[0], r1), dtype=np.float32)
            if a2 is None:
                a2 = np.zeros((a1.shape[0], r2), dtype=np.float32)
            comb = np.concatenate([a1 * m1, a2 * m2], axis=1)
            mlx_key = clean[: -len(".lora_B.weight")] + ".lora_b"
            mlx_weights[mlx_key] = mx.array(comb.T.astype(np.float16))
        else:
            raise ValueError(f"Unexpected PEFT tensor key: {clean}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), mlx_weights)
    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": max_layer + 1,
        "lora_parameters": {
            "rank": r1 + r2,
            "scale": out_scale,
            "dropout": 0.0,
            "keys": sorted(module_keys),
        },
        "source_base_peft_dir": str(base_peft_dir.name),
        "source_delta_peft_dir": str(delta_peft_dir.name),
        "base_model": cfg2.get("base_model_name_or_path", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2))
    print(
        f"[stacked] {base_peft_dir.name} + {delta_peft_dir.name} -> {out_dir} | "
        f"tensors={len(mlx_weights)} | layers={max_layer + 1} | r={r1 + r2}, scale={out_scale:.2f}"
    )
    return mlx_cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--peft-dir", type=Path, default=None)
    parser.add_argument("--base-peft-dir", type=Path, default=None, help="Optional warm-merged base PEFT adapter to stack exactly")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.peft_dir and args.out_dir:
        if args.base_peft_dir:
            convert_stacked_adapters(args.base_peft_dir, args.peft_dir, args.out_dir)
        else:
            convert_adapter(args.peft_dir, args.out_dir)
        return

    defaults = [
        (
            ROOT / "runs/round6_t4/exp52_r6_x86_warm_dsc_ct_grpo/adapter",
            ROOT / "mlx_adapters/exp52_r6_x86_to_arm64",
        ),
        (
            ROOT / "runs/round6_t4/exp51_r6_spec_neonv2_para_grpo/adapter",
            ROOT / "mlx_adapters/exp51_r6_spec_to_arm64",
        ),
        (
            ROOT / "runs/round7_colab/exp60_r7_sse_to_neon_05b/adapter",
            ROOT / "mlx_adapters/exp60_r7_sse_to_neon",
        ),
        (
            ROOT / "runs/round7_colab/exp61_r7_cegis_repair_05b/adapter",
            ROOT / "mlx_adapters/exp61_r7_cegis_repair",
        ),
        (
            ROOT / "runs/round7_colab/exp62_r7_x86_15b_dsc/adapter",
            ROOT / "mlx_adapters/exp62_r7_x86_15b_dsc",
        ),
    ]
    for src, dst in defaults:
        if src.exists():
            convert_adapter(src, dst)


if __name__ == "__main__":
    main()
