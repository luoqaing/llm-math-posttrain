#!/usr/bin/env bash
set -euo pipefail

cd ~/llm-math-posttrain
mkdir -p logs results checkpoints models
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=1
export CUDA_HOME="$HOME/llm-math-posttrain/.venv/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

if [ ! -f models/Qwen2.5-7B/model.safetensors.index.json ]; then
  echo "[Stage1] $(date) - Downloading Qwen/Qwen2.5-7B via ModelScope..."
  python -c "
from modelscope import snapshot_download
p = snapshot_download('Qwen/Qwen2.5-7B', local_dir='models/Qwen2.5-7B')
print('ModelScope download complete:', p)
"
fi

if [ ! -f results/eval_base.json ]; then
  echo "[Stage1] $(date) - Evaluating Base Qwen2.5-7B on GSM8K & MATH-500..."
  python -m src.eval.eval_math \
    --model-path models/Qwen2.5-7B \
    --tag base \
    --out-file results/eval_base.json \
    --max-tokens 768 \
    --gpu-memory-utilization 0.85
fi

if [ ! -d checkpoints/qwen7b_sft_lora/final_adapter ]; then
  echo "[Stage1] $(date) - Training Stage 1 QLoRA SFT..."
  python -m src.train.train_sft \
    --config configs/sft_qwen7b.yaml \
    --history-out results/sft_history.json
fi

if [ ! -f checkpoints/qwen7b_sft_merged/config.json ]; then
  echo "[Stage1] $(date) - Merging SFT LoRA adapter into BF16..."
  python -m src.train.merge_lora \
    --base-model models/Qwen2.5-7B \
    --adapter-path checkpoints/qwen7b_sft_lora/final_adapter \
    --output-dir checkpoints/qwen7b_sft_merged
fi

if [ ! -f results/eval_sft.json ]; then
  echo "[Stage1] $(date) - Evaluating SFT model on GSM8K & MATH-500..."
  python -m src.eval.eval_math \
    --model-path checkpoints/qwen7b_sft_merged \
    --tag sft \
    --out-file results/eval_sft.json \
    --max-tokens 768 \
    --gpu-memory-utilization 0.85
fi

echo "[Stage1] $(date) - STAGE1_ALL_DONE"
