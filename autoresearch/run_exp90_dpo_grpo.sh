#!/usr/bin/env bash
# exp90: Z3-Verified Both-Correct DPO + Solved-Only GRPO RLVR launcher
# Usage:
#   # Local Apple Silicon gentle MLX Verified-DPO refinement (via atomic run_experiment.py):
#   bash autoresearch/run_exp90_dpo_grpo.sh mlx
#
#   # Remote GPU (Colab / CUDA) full Verified-DPO + Solved-Only GRPO round (exp90):
#   bash autoresearch/run_exp90_dpo_grpo.sh gpu
set -euo pipefail

MODE="${1:-mlx}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ "$MODE" == "mlx" ]]; then
  echo "[exp90] Building zero-leakage Z3-verified DPO dataset..."
  nice -n 10 python3 pipeline/build_verified_dpo.py --max-train-diff 6000 --json

  echo "[exp90] Recording exp52 baseline + running task-pure RPO-anchored Verified-DPO under atomic harness..."
  nice -n 10 python3 autoresearch/run_experiment.py \
    --state-dir .autoresearch/exp90 \
    --metric val_gated_score \
    --measure-cmd "nice -n 10 python3 mlx_compiler/train_verified_dpo_mlx.py --tasks x86_to_arm64 --eval-val-func-n 24 --dry-run" \
    --checks-cmd "python3 -m pytest -q tests/test_eval_harness_and_dpo.py" \
    --hypothesis "exp52 baseline (x86_to_arm64) before Verified-DPO" \
    --json

  nice -n 10 python3 autoresearch/run_experiment.py \
    --state-dir .autoresearch/exp90 \
    --metric val_gated_score \
    --measure-cmd "nice -n 10 python3 mlx_compiler/train_verified_dpo_mlx.py --tasks x86_to_arm64 --max-steps 16 --grad-accum 4 --lr 5e-6 --beta 0.25 --nll-weight 0.50 --eval-val-func-n 24 --out-adapter mlx_adapters/exp90_verified_dpo_x86" \
    --checks-cmd "python3 -m pytest -q tests/test_eval_harness_and_dpo.py" \
    --hypothesis "exp90: task-pure x86_to_arm64 RPO-anchored Verified-DPO (lr=5e-6, beta=0.25, nll_w=0.50, fp32 LoRA, zero held-out overlap)" \
    --json
elif [[ "$MODE" == "gpu" ]]; then
  echo "[exp90] Launching GPU Verified-DPO (Stage 2.5) + Solved-Only GRPO RLVR (Stage 3)..."
  ANC_MODEL="${ANC_MODEL:-Qwen/Qwen2.5-Coder-0.5B-Instruct}" \
  ANC_TASK="${ANC_TASK:-x86_to_arm64}" \
  ANC_FORMAT="u32_words" \
  TIME_BUDGET_SEC="${TIME_BUDGET_SEC:-900}" \
  ANC_SFT_FRAC="${ANC_SFT_FRAC:-0.0}" \
  ANC_DPO_DATA="data/verified_brevity_dpo.jsonl" \
  ANC_DPO_FRAC="${ANC_DPO_FRAC:-0.35}" \
  ANC_DPO_BETA="${ANC_DPO_BETA:-0.10}" \
  ANC_DPO_LR="${ANC_DPO_LR:-2e-5}" \
  ANC_GRPO_LR="${ANC_GRPO_LR:-3e-5}" \
  ANC_GRPO_G="${ANC_GRPO_G:-4}" \
  ANC_W_SOLVED_BREVITY="0.20" \
  ANC_W_BEAT_BASE="0.10" \
  ANC_W_BLOAT_PEN="0.08" \
  python3 autoresearch/run_experiment.py \
    --metric val_score \
    --measure-cmd "python3 autoresearch/train.py --data-dir data/colab_bundle --out-dir runs/exp90_dpo_grpo --resume-adapter runs/round6_t4/exp52_r6_x86_warm_dsc_ct_grpo/adapter" \
    --checks-cmd "python3 -m pytest -q tests/test_eval_harness_and_dpo.py" \
    --hypothesis "exp90: Stage 2.5 Verified-DPO (514 Z3 pairs) + Stage 3 Solved-Only GRPO RLVR"
else
  echo "Usage: $0 [mlx|gpu]" >&2
  exit 2
fi
