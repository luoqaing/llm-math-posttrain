"""DAPO-style boundary-difficulty filtering for GRPO prompts.

Eliminates zero-variance groups (`frac_reward_zero_std`) BEFORE GRPO training:
- Run vLLM n=4 rollouts (T=0.7) with the merged v2 SFT model on `data/v2_rl_candidates.jsonl`.
- Keep ONLY boundary-difficulty prompts where `1 <= num_correct <= n - 1` (neither trivial 4/4
  nor impossible 0/4), maximizing non-zero intra-group advantage signal per GPU step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from vllm import LLM, SamplingParams

from src.utils.math_grader import extract_answer, is_equiv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--in-file", type=str, default="data/v2_rl_candidates.jsonl")
    parser.add_argument("--out-file", type=str, default="data/v2_dapo_grpo_prompts.jsonl")
    parser.add_argument("--stats-file", type=str, default="results/v2_dapo_filter_stats.json")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1792)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    rows: List[Dict] = []
    with open(args.in_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    print(f"[DAPO Filter] Evaluating {len(rows)} candidate prompts x {args.num_samples} samples with {args.model_path}...")
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=3072,
        trust_remote_code=True,
    )
    sp = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
        stop=["<|im_end|>", "<|endoftext|>"],
    )

    outputs = llm.generate([r["prompt"] for r in rows], sp)

    kept: List[Dict] = []
    hist = {k: 0 for k in range(args.num_samples + 1)}

    for row, out in zip(rows, outputs):
        gold = row["gold_answer"]
        n_ok = 0
        for comp in out.outputs:
            if is_equiv(extract_answer(comp.text.strip()), gold):
                n_ok += 1
        hist[n_ok] += 1
        if 1 <= n_ok <= args.num_samples - 1:
            row["sft_pass_rate"] = round(n_ok / args.num_samples, 3)
            kept.append(row)

    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_candidates": len(rows),
        "num_samples": args.num_samples,
        "correct_count_histogram": hist,
        "dropped_all_wrong_zero_var": hist[0],
        "dropped_all_correct_zero_var": hist[args.num_samples],
        "kept_boundary_prompts": len(kept),
        "kept_ratio_pct": round(100.0 * len(kept) / max(1, len(rows)), 2),
    }
    Path(args.stats_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
