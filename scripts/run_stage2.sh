#!/usr/bin/env bash
set -euo pipefail

cd ~/llm-math-posttrain
mkdir -p logs results checkpoints
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=1
export CUDA_HOME="$HOME/llm-math-posttrain/.venv/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

if [ ! -f data/dpo_train.jsonl ]; then
  echo "[Stage2] $(date) - Mining On-Policy DPO preference pairs via vLLM SFT rollouts..."
  python -m src.data.build_dpo_data \
    --model-path checkpoints/qwen7b_sft_merged \
    --prompts-file data/rl_prompts.jsonl \
    --out-file data/dpo_train.jsonl \
    --stats-file results/dpo_data_stats.json \
    --num-samples 4 \
    --max-tokens 768 \
    --gpu-memory-utilization 0.85
fi

if [ ! -d checkpoints/qwen7b_dpo_lora/final_adapter ]; then
  echo "[Stage2] $(date) - Training Stage 2A: On-Policy QLoRA DPO..."
  python -m src.train.train_dpo \
    --config configs/dpo_qwen7b.yaml \
    --history-out results/dpo_history.json
fi

if [ ! -f checkpoints/qwen7b_dpo_merged/config.json ]; then
  echo "[Stage2] $(date) - Merging DPO LoRA adapter..."
  python -m src.train.merge_lora \
    --base-model checkpoints/qwen7b_sft_merged \
    --adapter-path checkpoints/qwen7b_dpo_lora/final_adapter \
    --output-dir checkpoints/qwen7b_dpo_merged
fi

if [ ! -f results/eval_dpo.json ]; then
  echo "[Stage2] $(date) - Evaluating SFT+DPO model on GSM8K & MATH-500..."
  python -m src.eval.eval_math \
    --model-path checkpoints/qwen7b_dpo_merged \
    --tag dpo \
    --out-file results/eval_dpo.json \
    --max-tokens 768 \
    --gpu-memory-utilization 0.85
fi

if [ ! -d checkpoints/qwen7b_grpo_lora/final_adapter ]; then
  echo "[Stage2] $(date) - Training Stage 2B: QLoRA GRPO Verifiable-Reward RL..."
  python -m src.train.train_grpo \
    --config configs/grpo_qwen7b.yaml \
    --history-out results/grpo_history.json
fi

if [ ! -f checkpoints/qwen7b_grpo_merged/config.json ]; then
  echo "[Stage2] $(date) - Merging GRPO LoRA adapter..."
  python -m src.train.merge_lora \
    --base-model checkpoints/qwen7b_sft_merged \
    --adapter-path checkpoints/qwen7b_grpo_lora/final_adapter \
    --output-dir checkpoints/qwen7b_grpo_merged
fi

if [ ! -f results/eval_grpo.json ]; then
  echo "[Stage2] $(date) - Evaluating SFT+GRPO model on GSM8K & MATH-500..."
  python -m src.eval.eval_math \
    --model-path checkpoints/qwen7b_grpo_merged \
    --tag grpo \
    --out-file results/eval_grpo.json \
    --max-tokens 768 \
    --gpu-memory-utilization 0.85
fi

echo "[Stage2] $(date) - STAGE2_ALL_DONE"
