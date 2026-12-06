#!/usr/bin/env bash
# v2 Upgrade Pipeline: DeepSeek-R1 Long-CoT SFT + DAPO Boundary-Filtered GRPO
set -euo pipefail

cd ~/llm-math-posttrain
mkdir -p logs results checkpoints
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export CUDA_HOME="$HOME/llm-math-posttrain/.venv/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

echo "[v2] $(date) - Checking GPU availability..."
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES}"

if [ ! -f data/v2_sft_train.jsonl ]; then
  echo "[v2] $(date) - Building v2 Long-CoT dataset..."
  python -m src.data.build_v2_data
fi

if [ ! -f results/v2_eval_base_2048.json ]; then
  echo "[v2] $(date) - Evaluating Base Qwen2.5-7B at max_tokens=2048 (apples-to-apples Long-CoT baseline)..."
  python -m src.eval.eval_math \
    --model-path models/Qwen2.5-7B \
    --tag v2_base_2048 \
    --out-file results/v2_eval_base_2048.json \
    --max-tokens 2048 \
    --max-model-len 3072 \
    --gpu-memory-utilization 0.85
fi

if [ ! -d checkpoints/v2_sft_lora/final_adapter ]; then
  echo "[v2] $(date) - Training v2 Long-CoT QLoRA SFT..."
  python -m src.train.train_sft \
    --config configs/v2_sft_longcot.yaml \
    --history-out results/v2_sft_history.json
fi

if [ ! -f checkpoints/v2_sft_merged/config.json ]; then
  echo "[v2] $(date) - Merging v2 SFT LoRA adapter..."
  python -m src.train.merge_lora \
    --base-model models/Qwen2.5-7B \
    --adapter-path checkpoints/v2_sft_lora/final_adapter \
    --output-dir checkpoints/v2_sft_merged
fi

if [ ! -f results/v2_eval_sft.json ]; then
  echo "[v2] $(date) - Evaluating v2 Long-CoT SFT on GSM8K & MATH-500 (max_tokens=2048)..."
  python -m src.eval.eval_math \
    --model-path checkpoints/v2_sft_merged \
    --tag v2_sft \
    --out-file results/v2_eval_sft.json \
    --max-tokens 2048 \
    --max-model-len 3072 \
    --gpu-memory-utilization 0.85
fi

if [ ! -f data/v2_dapo_grpo_prompts.jsonl ]; then
  echo "[v2] $(date) - Mining DAPO boundary-difficulty prompts (1 <= pass <= 3)..."
  python -m src.data.mine_dapo_prompts \
    --model-path checkpoints/v2_sft_merged \
    --in-file data/v2_rl_candidates.jsonl \
    --out-file data/v2_dapo_grpo_prompts.jsonl \
    --stats-file results/v2_dapo_filter_stats.json \
    --num-samples 4 \
    --max-tokens 1792 \
    --gpu-memory-utilization 0.85
fi

if [ ! -d checkpoints/v2_grpo_dapo_lora/final_adapter ]; then
  echo "[v2] $(date) - Training v2 DAPO-Filtered GRPO (max_completion_length=1536)..."
  python -m src.train.train_grpo \
    --config configs/v2_grpo_dapo.yaml \
    --history-out results/v2_grpo_dapo_history.json
fi

if [ ! -f checkpoints/v2_grpo_dapo_merged/config.json ]; then
  echo "[v2] $(date) - Merging v2 DAPO-GRPO LoRA adapter..."
  python -m src.train.merge_lora \
    --base-model checkpoints/v2_sft_merged \
    --adapter-path checkpoints/v2_grpo_dapo_lora/final_adapter \
    --output-dir checkpoints/v2_grpo_dapo_merged
fi

if [ ! -f results/v2_eval_grpo_dapo.json ]; then
  echo "[v2] $(date) - Evaluating v2 DAPO-GRPO on GSM8K & MATH-500 (max_tokens=2048)..."
  python -m src.eval.eval_math \
    --model-path checkpoints/v2_grpo_dapo_merged \
    --tag v2_grpo_dapo \
    --out-file results/v2_eval_grpo_dapo.json \
    --max-tokens 2048 \
    --max-model-len 3072 \
    --gpu-memory-utilization 0.85
fi

echo "[v2] $(date) - V2_ALL_DONE"
