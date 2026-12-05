"""Construct genuine On-Policy DPO preference pairs using the SFT model via vLLM rollouts.

For each problem in data/rl_prompts.jsonl:
- Sample `num_samples` responses from the merged SFT model at temperature > 0.
- Grade each sampled response with SymPy-backed math_grader + format checker.
- Keep pairs where we have a genuinely wrong (or malformed) SFT rollout as `rejected`,
  paired with either a verified correct self-sampled CoT (preferred on-policy!) or the
  verified distilled CoT as `chosen`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from vllm import LLM, SamplingParams

from src.utils.math_grader import extract_answer, has_valid_format, is_equiv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True, help="Merged SFT model path")
    parser.add_argument("--prompts-file", type=str, default="data/rl_prompts.jsonl")
    parser.add_argument("--out-file", type=str, default="data/dpo_train.jsonl")
    parser.add_argument("--stats-file", type=str, default="results/dpo_data_stats.json")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    args = parser.parse_args()

    rows: List[Dict] = []
    with open(args.prompts_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    print(f"[DPO Data] Loaded {len(rows)} prompts. Launching vLLM with {args.model_path}...")
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=2048,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
        stop=["<|im_end|>", "<|endoftext|>"],
    )

    prompts = [r["prompt"] for r in rows]
    outputs = llm.generate(prompts, sampling_params)

    pairs: List[Dict] = []
    stats = {
        "total_prompts": len(rows),
        "num_samples_per_prompt": args.num_samples,
        "all_correct_skipped": 0,
        "pairs_from_self_chosen": 0,
        "pairs_from_distilled_chosen": 0,
        "rejected_wrong_answer": 0,
        "rejected_bad_format": 0,
    }

    for row, out in zip(rows, outputs):
        gold = row["gold_answer"]
        correct_valid: List[str] = []
        wrong_cands: List[tuple[str, str]] = []

        for comp in out.outputs:
            text = comp.text.strip()
            pred = extract_answer(text)
            ok_ans = is_equiv(pred, gold)
            ok_fmt = has_valid_format(text)
            if ok_ans and ok_fmt:
                correct_valid.append(text)
            else:
                reason = "wrong_answer" if not ok_ans else "bad_format"
                wrong_cands.append((text, reason))

        if not wrong_cands:
            stats["all_correct_skipped"] += 1
            continue

        # Prefer wrong-answer rollouts over mere formatting glitches for stronger DPO signal
        wrong_cands.sort(key=lambda x: 0 if x[1] == "wrong_answer" else 1)
        rejected_text, rej_reason = wrong_cands[0]
        if rej_reason == "wrong_answer":
            stats["rejected_wrong_answer"] += 1
        else:
            stats["rejected_bad_format"] += 1

        if correct_valid:
            # Prefer concise self-generated correct reasoning (on-policy)
            correct_valid.sort(key=len)
            chosen_text = correct_valid[0]
            stats["pairs_from_self_chosen"] += 1
            chosen_src = "on_policy_sft"
        else:
            chosen_text = row["gold_response"]
            stats["pairs_from_distilled_chosen"] += 1
            chosen_src = "distilled_gold"

        pairs.append(
            {
                "prompt": row["prompt"],
                "chosen": chosen_text + "<|im_end|>",
                "rejected": rejected_text + "<|im_end|>",
                "gold_answer": gold,
                "chosen_source": chosen_src,
                "rejected_reason": rej_reason,
                "difficulty": row.get("difficulty", "unknown"),
            }
        )

    stats["total_dpo_pairs"] = len(pairs)
    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    Path(args.stats_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
