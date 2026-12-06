#!/usr/bin/env bash
set -euo pipefail

cd ~/llm-math-posttrain
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=1
export CUDA_HOME="$HOME/llm-math-posttrain/.venv/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

echo "[TTC-4096] $(date) - Evaluating v2_sft on MATH-500 with max_tokens=4096..."
python -m src.eval.eval_math \
  --model-path checkpoints/v2_sft_merged \
  --tag v2_sft_4096 \
  --out-file results/v2_eval_sft_4096.json \
  --gsm8k-limit 1 \
  --max-tokens 4096 \
  --max-model-len 5120 \
  --gpu-memory-utilization 0.85

echo "[TTC-4096] $(date) - Evaluating v2_grpo_dapo on MATH-500 with max_tokens=4096..."
python -m src.eval.eval_math \
  --model-path checkpoints/v2_grpo_dapo_merged \
  --tag v2_grpo_dapo_4096 \
  --out-file results/v2_eval_grpo_dapo_4096.json \
  --gsm8k-limit 1 \
  --max-tokens 4096 \
  --max-model-len 5120 \
  --gpu-memory-utilization 0.85

echo "[TTC-4096] $(date) - TTC4096_DONE"
