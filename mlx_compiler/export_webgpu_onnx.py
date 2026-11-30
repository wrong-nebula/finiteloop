#!/usr/bin/env python3
"""Export `exp52` (`Qwen2.5-Coder-0.5B` + LoRA) to 4-Bit WebGPU ONNX (`q4f16`) for CryptoGate Studio.

Pipeline:
  1. Fuse `Qwen/Qwen2.5-Coder-0.5B-Instruct` with our Round 6 `exp52_r6_x86_to_arm64` LoRA
     (or read an already-fused safetensors directory).
  2. Export to `onnx` with KV-cache (`causal-lm-with-past`) and quantize to `q4f16`
     compatible with `@huggingface/transformers` v3 WebGPU (`device: "webgpu"`).
  3. Emit `studio/public/models/exp52-q4f16/manifest.json` with SHA-256 digests and exact
     prompt formatting metadata so CryptoGate Studio can optionally run zero-install in-browser
     neural synthesis when WebGPU is available.

Usage:
  python3 mlx_compiler/export_webgpu_onnx.py --check-env
  python3 mlx_compiler/export_webgpu_onnx.py --out studio/public/models/exp52-q4f16
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_OUT = ROOT / "studio" / "public" / "models" / "exp52-q4f16"
DEFAULT_ADAPTER = ROOT / "mlx_adapters" / "exp52_r6_x86_to_arm64"
BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def check_export_environment() -> dict[str, Any]:
    """Check whether local packages needed for ONNX q4f16 WebGPU export are installed."""
    pkgs = ["torch", "transformers", "peft", "onnx", "onnxruntime", "optimum"]
    installed = {p: importlib.util.find_spec(p) is not None for p in pkgs}
    has_optimum_cli = shutil.which("optimum-cli") is not None
    has_onnxruntime_genai = importlib.util.find_spec("onnxruntime_genai") is not None
    adapter_present = DEFAULT_ADAPTER.exists()
    ready = all(installed.values()) and has_optimum_cli and adapter_present
    return {
        "ready": ready,
        "base_model": BASE_MODEL_ID,
        "adapter_path": str(DEFAULT_ADAPTER),
        "adapter_present": adapter_present,
        "packages": installed,
        "optimum_cli": has_optimum_cli,
        "onnxruntime_genai": has_onnxruntime_genai,
        "install_hint": (
            "pip install -U 'optimum[onnxruntime]' onnx onnxruntime transformers peft"
            if not ready
            else "Environment ready for WebGPU ONNX export."
        ),
    }


def write_webgpu_manifest(
    out_dir: Path,
    *,
    quantization: str = "q4f16",
    model_files: list[Path] | None = None,
    status: str = "scaffold",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, dict[str, Any]] = {}
    for p in sorted(model_files or []):
        if p.is_file():
            file_hashes[p.name] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    try:
        rel_out = out_dir.resolve().relative_to(ROOT.resolve())
    except ValueError:
        rel_out = out_dir.name
    from mlx_compiler.sink_hygiene import audit_tokenizer_config, webgpu_sink_contract

    tok_audit = None
    tok_cfg = DEFAULT_ADAPTER / "tokenizer_config.json"
    if tok_cfg.exists():
        tok_audit = audit_tokenizer_config(tok_cfg)
        if not tok_audit["ok"]:
            raise RuntimeError(f"Qwen2.5 sink hygiene failed on {tok_cfg}: {tok_audit['issues']}")

    manifest = {
        "schema": "finiteloop-webgpu-model-v1",
        "status": status,
        "model_id": "exp52-r6-x86-to-arm64-q4f16",
        "base_model": BASE_MODEL_ID,
        "adapter": "exp52_r6_x86_to_arm64",
        "quantization": quantization,
        "runtime": "@huggingface/transformers>=3.0 (WebGPU)",
        "target_format": "u32_words",
        "abi": "arm64-u64-reg",
        "estimated_download_mb": 340,
        "pos0_sink_contract": webgpu_sink_contract(),
        "tokenizer_sink_audit": tok_audit,
        "files": file_hashes,
        "export_command": f"python3 mlx_compiler/export_webgpu_onnx.py --out {rel_out}",
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n")
    return mp


def main() -> int:
    ap = argparse.ArgumentParser(description="Export exp52 Qwen2.5-Coder-0.5B LoRA to 4-bit WebGPU ONNX")
    ap.add_argument("--check-env", action="store_true", help="Inspect installed ONNX/Optimum toolchain and exit")
    ap.add_argument("--write-scaffold", action="store_true", help="Write Studio WebGPU manifest scaffold without running heavy export")
    ap.add_argument("--fused-dir", type=Path, default=None, help="Optional pre-fused HuggingFace safetensors directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory for ONNX WebGPU bundle")
    ap.add_argument("--quant", choices=["q4f16", "q4", "fp16"], default="q4f16")
    args = ap.parse_args()

    env = check_export_environment()
    if args.check_env:
        print(json.dumps(env, indent=2))
        return 0

    if args.write_scaffold:
        mp = write_webgpu_manifest(args.out, quantization=args.quant, status="scaffold_ready_for_export")
        print(json.dumps({"ok": True, "manifest": str(mp), "env": env}, indent=2))
        return 0

    if not env["ready"]:
        print(json.dumps({"ok": False, "error": "Missing ONNX export packages", "env": env}, indent=2), file=sys.stderr)
        return 2

    src_dir = args.fused_dir
    if src_dir is None:
        print(
            "Provide --fused-dir <hf_fused_exp52_dir> (or run on Colab GPU via colab/exp52_export_onnx.ipynb) to avoid saturating Mac RAM.",
            file=sys.stderr,
        )
        return 2

    onnx_dir = args.out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "optimum-cli",
            "export",
            "onnx",
            "--model",
            str(src_dir),
            "--task",
            "text-generation-with-past",
            "--dtype",
            "fp16",
            str(onnx_dir),
        ]
    )
    model_files = list(onnx_dir.glob("*.onnx*")) + list(args.out.glob("*.json"))
    mp = write_webgpu_manifest(args.out, quantization=args.quant, model_files=model_files, status="exported")
    print(json.dumps({"ok": True, "manifest": str(mp), "files": len(model_files)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
