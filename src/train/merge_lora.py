"""Merge a PEFT LoRA adapter back into a BF16 base model for vLLM serving & AWQ quantization."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Merge] Loading BF16 base model: {args.base_model}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    print(f"[Merge] Applying LoRA adapter: {args.adapter_path}")
    model = PeftModel.from_pretrained(base, args.adapter_path)
    merged = model.merge_and_unload()

    print(f"[Merge] Saving merged BF16 model to: {out_dir}")
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(out_dir))
    print("[Merge] Complete!")


if __name__ == "__main__":
    main()
