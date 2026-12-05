"""AWQ W4A16 4-bit Post-Training Quantization via llmcompressor (vLLM native Marlin kernels)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True, help="Merged BF16 model directory")
    parser.add_argument("--tokenizer-path", type=str, default="models/Qwen2.5-7B")
    parser.add_argument("--calib-file", type=str, default="data/sft_val.jsonl")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--num-calib-samples", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--stats-out", type=str, default="results/quant_stats.json")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)

    tok_src = args.tokenizer_path if Path(args.tokenizer_path).exists() else args.model_path
    print(f"[AWQ] Loading model from {args.model_path} and tokenizer from {tok_src}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    texts = []
    with open(args.calib_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                texts.append({"text": row["text"]})
            if len(texts) >= args.num_calib_samples:
                break

    calib_ds = Dataset.from_list(texts)
    print(f"[AWQ] Running AWQ W4A16 (group_size=128) calibration on {len(calib_ds)} math samples...")

    recipe = [
        AWQModifier(
            ignore=["lm_head"],
            scheme="W4A16_ASYM",
            targets=["Linear"],
        )
    ]

    oneshot(
        model=model,
        processor=tokenizer,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=args.max_seq_length,
        num_calibration_samples=len(calib_ds),
    )

    print(f"[AWQ] Saving compressed W4A16 checkpoint to {out_dir}...")
    model.save_pretrained(str(out_dir), save_compressed=True)
    tokenizer.save_pretrained(str(out_dir))
    elapsed = time.perf_counter() - t0

    def dir_size_gb(p: Path) -> float:
        total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return round(total / (1024**3), 2)

    stats = {
        "source_model": args.model_path,
        "quantized_model": str(out_dir),
        "method": "AWQ W4A16_ASYM (llmcompressor, compressed-tensors)",
        "num_calib_samples": len(calib_ds),
        "quantization_time_sec": round(elapsed, 2),
        "bf16_disk_gb": dir_size_gb(Path(args.model_path)),
        "awq_4bit_disk_gb": dir_size_gb(out_dir),
    }
    stats["disk_compression_ratio"] = round(
        stats["bf16_disk_gb"] / max(0.01, stats["awq_4bit_disk_gb"]), 2
    )

    with open(args.stats_out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
