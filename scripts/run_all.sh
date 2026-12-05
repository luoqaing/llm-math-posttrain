#!/usr/bin/env bash
# Full end-to-end reproduction script for Qwen2.5-7B Math Post-Training & AWQ vLLM Deployment
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONPATH=.

source .venv/bin/activate

echo "=== [1/8] Build cleaned & MinHash-deduplicated SFT + RL datasets ==="
python -m src.data.build_sft_data

echo "=== [2/8] Evaluate Base Qwen2.5-7B on GSM8K & MATH-500 ==="
python -m src.eval.eval_math \
  --model-path Qwen/Qwen2.5-7B \
  --tag base \
  --out-file results/eval_base.json

echo "=== [3/8] Stage 1: QLoRA SFT Training ==="
python -m src.train.train_sft --config configs/sft_qwen7b.yaml
python -m src.train.merge_lora \
  --base-model Qwen/Qwen2.5-7B \
  --adapter-path checkpoints/qwen7b_sft_lora/final_adapter \
  --output-dir checkpoints/qwen7b_sft_merged
python -m src.eval.eval_math \
  --model-path checkpoints/qwen7b_sft_merged \
  --tag sft \
  --out-file results/eval_sft.json

echo "=== [4/8] Mine On-Policy DPO Preference Pairs from SFT Rollouts ==="
python -m src.data.build_dpo_data \
  --model-path checkpoints/qwen7b_sft_merged \
  --prompts-file data/rl_prompts.jsonl \
  --out-file data/dpo_train.jsonl

echo "=== [5/8] Stage 2A: On-Policy QLoRA DPO Training & Eval ==="
python -m src.train.train_dpo --config configs/dpo_qwen7b.yaml
python -m src.train.merge_lora \
  --base-model checkpoints/qwen7b_sft_merged \
  --adapter-path checkpoints/qwen7b_dpo_lora/final_adapter \
  --output-dir checkpoints/qwen7b_dpo_merged
python -m src.eval.eval_math \
  --model-path checkpoints/qwen7b_dpo_merged \
  --tag dpo \
  --out-file results/eval_dpo.json

echo "=== [6/8] Stage 2B: QLoRA GRPO Verifiable-Reward RL & Eval ==="
python -m src.train.train_grpo --config configs/grpo_qwen7b.yaml
python -m src.train.merge_lora \
  --base-model checkpoints/qwen7b_sft_merged \
  --adapter-path checkpoints/qwen7b_grpo_lora/final_adapter \
  --output-dir checkpoints/qwen7b_grpo_merged
python -m src.eval.eval_math \
  --model-path checkpoints/qwen7b_grpo_merged \
  --tag grpo \
  --out-file results/eval_grpo.json

echo "=== [7/8] AWQ W4A16 4-bit Quantization & vLLM Benchmark (BF16 vs AWQ) ==="
BEST_MODEL=${BEST_MODEL:-checkpoints/qwen7b_dpo_merged}
python -m src.deploy.quantize_awq \
  --model-path "${BEST_MODEL}" \
  --output-dir checkpoints/qwen7b_best_awq4
python -m src.eval.eval_math \
  --model-path checkpoints/qwen7b_best_awq4 \
  --tag awq \
  --out-file results/eval_awq.json
python -m src.deploy.bench_vllm \
  --model-path "${BEST_MODEL}" \
  --tag bf16 \
  --out-file results/bench_vllm_bf16.json \
  --port 8011
python -m src.deploy.bench_vllm \
  --model-path checkpoints/qwen7b_best_awq4 \
  --tag awq4 \
  --out-file results/bench_vllm_awq.json \
  --port 8012

echo "=== [8/8] Generate Charts ==="
python -m src.analysis.generate_charts
echo "ALL DONE!"
