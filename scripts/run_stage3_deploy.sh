#!/usr/bin/env bash
set -euo pipefail

cd ~/llm-math-posttrain
mkdir -p logs results checkpoints
export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES=1
export CUDA_HOME="$HOME/llm-math-posttrain/.venv/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

# Pick the best merged Stage-2 model automatically based on GSM8K+MATH-500 average accuracy
source .venv/bin/activate
BEST_MODEL=$(python -c "
import json, pathlib
cands = [
    ('checkpoints/qwen7b_sft_merged', 'results/eval_sft.json'),
    ('checkpoints/qwen7b_dpo_merged', 'results/eval_dpo.json'),
    ('checkpoints/qwen7b_grpo_merged', 'results/eval_grpo.json'),
]
best_path, best_score = 'checkpoints/qwen7b_sft_merged', -1.0
for mpath, epath in cands:
    p = pathlib.Path(epath)
    if p.exists() and pathlib.Path(mpath, 'config.json').exists():
        d = json.loads(p.read_text())
        b = d.get('benchmarks', {})
        score = b.get('gsm8k', {}).get('accuracy_pct', 0.0) + b.get('math500', {}).get('accuracy_pct', 0.0)
        if score > best_score:
            best_score = score
            best_path = mpath
print(best_path)
")
echo "[Stage3] $(date) - Selected best BF16 model for deployment: ${BEST_MODEL}"
echo "${BEST_MODEL}" > results/best_model_path.txt

# Quantize to AWQ W4A16 4-bit using an isolated .venv-quant (transformers<5 compatible with llmcompressor)
if [ ! -f checkpoints/qwen7b_best_awq4/config.json ]; then
  echo "[Stage3] $(date) - Preparing isolated .venv-quant for llmcompressor AWQ W4A16..."
  if [ ! -d ".venv-quant" ]; then
    uv venv --python 3.11 .venv-quant
  fi
  UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv pip install --python .venv-quant/bin/python \
    "transformers>=4.48,<5.0" "llmcompressor>=0.5" torch accelerate datasets safetensors

  echo "[Stage3] $(date) - Running AWQ W4A16 4-bit quantization..."
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-quant/bin/python -m src.deploy.quantize_awq \
    --model-path "${BEST_MODEL}" \
    --calib-file data/sft_val.jsonl \
    --output-dir checkpoints/qwen7b_best_awq4 \
    --num-calib-samples 128 \
    --max-seq-length 512 \
    --stats-out results/quant_stats.json
fi

# Evaluate AWQ 4-bit accuracy retention in main vLLM .venv
source .venv/bin/activate
if [ ! -f results/eval_awq.json ]; then
  echo "[Stage3] $(date) - Evaluating AWQ 4-bit accuracy on GSM8K & MATH-500..."
  python -m src.eval.eval_math \
    --model-path checkpoints/qwen7b_best_awq4 \
    --tag awq \
    --out-file results/eval_awq.json \
    --dtype auto \
    --max-tokens 768 \
    --gpu-memory-utilization 0.85
fi

# Benchmark vLLM serving: BF16 vs AWQ 4-bit across concurrencies 1, 4, 8, 16
if [ ! -f results/bench_vllm_bf16.json ]; then
  echo "[Stage3] $(date) - Benchmarking vLLM BF16 online serving..."
  python -m src.deploy.bench_vllm \
    --model-path "${BEST_MODEL}" \
    --tag bf16 \
    --out-file results/bench_vllm_bf16.json \
    --dtype bfloat16 \
    --port 8011 \
    --max-tokens 384 \
    --concurrencies 1 4 8 16
fi

if [ ! -f results/bench_vllm_awq.json ]; then
  echo "[Stage3] $(date) - Benchmarking vLLM AWQ 4-bit online serving..."
  python -m src.deploy.bench_vllm \
    --model-path checkpoints/qwen7b_best_awq4 \
    --tag awq4 \
    --out-file results/bench_vllm_awq.json \
    --dtype auto \
    --port 8012 \
    --max-tokens 384 \
    --concurrencies 1 4 8 16
fi

echo "[Stage3] $(date) - Generating visualization charts..."
python -m src.analysis.generate_charts

echo "[Stage3] $(date) - STAGE3_ALL_DONE"
