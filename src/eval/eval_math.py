"""Fast batched mathematical reasoning evaluation via vLLM on GSM8K and MATH-500.

Records:
- Accuracy (SymPy-backed mathematical equivalence)
- Format adherence rate (<think>...</think><answer>#### ...</answer>)
- Average output tokens & end-to-end eval throughput
- Categorized bad cases saved to JSONL for error analysis
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from datasets import load_dataset
from vllm import LLM, SamplingParams

from src.utils.math_grader import extract_answer, has_valid_format, is_equiv
from src.utils.prompts import format_prompt


def load_gsm8k_test(limit: Optional[int] = None) -> List[Dict]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for i, r in enumerate(ds):
        if limit and i >= limit:
            break
        gold = r["answer"].rsplit("####", 1)[-1].strip()
        rows.append(
            {
                "id": f"gsm8k_{i}",
                "question": r["question"].strip(),
                "gold_answer": gold,
            }
        )
    return rows


def load_math500_test(limit: Optional[int] = None) -> List[Dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = []
    for i, r in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "id": f"math500_{i}",
                "question": r["problem"].strip(),
                "gold_answer": str(r["answer"]).strip(),
                "subject": r.get("subject", ""),
                "level": r.get("level", ""),
            }
        )
    return rows


def evaluate_dataset(
    llm: LLM,
    rows: List[Dict],
    max_tokens: int,
    dataset_name: str,
    badcase_path: Path,
) -> Dict:
    prompts = [format_prompt(r["question"]) for r in rows]
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        stop=["<|im_end|>", "<|endoftext|>"],
    )

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.perf_counter() - t0

    correct = 0
    valid_fmt = 0
    total_out_tokens = 0
    err_counts = {"wrong_answer": 0, "truncated": 0, "parse_failure": 0}
    badcases = []

    for row, out in zip(rows, outputs):
        comp = out.outputs[0]
        text = comp.text.strip()
        n_toks = len(comp.token_ids)
        total_out_tokens += n_toks

        pred = extract_answer(text)
        ok_ans = is_equiv(pred, row["gold_answer"])
        ok_fmt = has_valid_format(text)

        if ok_fmt:
            valid_fmt += 1
        if ok_ans:
            correct += 1
        else:
            if comp.finish_reason == "length":
                cat = "truncated"
            elif pred is None:
                cat = "parse_failure"
            else:
                cat = "wrong_answer"
            err_counts[cat] += 1
            badcases.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "pred_answer": pred,
                    "error_category": cat,
                    "has_valid_format": ok_fmt,
                    "output_tokens": n_toks,
                    "response": text[:1500],
                }
            )

    badcase_path.parent.mkdir(parents=True, exist_ok=True)
    with badcase_path.open("w", encoding="utf-8") as f:
        for b in badcases:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")

    n = len(rows)
    return {
        "dataset": dataset_name,
        "num_samples": n,
        "correct": correct,
        "accuracy": round(correct / max(1, n), 4),
        "accuracy_pct": round(100.0 * correct / max(1, n), 2),
        "format_adherence_pct": round(100.0 * valid_fmt / max(1, n), 2),
        "avg_output_tokens": round(total_out_tokens / max(1, n), 1),
        "elapsed_sec": round(elapsed, 2),
        "throughput_tok_s": round(total_out_tokens / max(1e-6, elapsed), 1),
        "error_breakdown": err_counts,
        "badcase_file": str(badcase_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True, help="Experiment tag e.g. base/sft/dpo/grpo/awq")
    parser.add_argument("--out-file", type=str, required=True)
    parser.add_argument("--badcase-dir", type=str, default="results/badcases")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--quantization", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--gsm8k-limit", type=int, default=None)
    parser.add_argument("--math500-limit", type=int, default=None)
    args = parser.parse_args()

    print(f"[Eval:{args.tag}] Loading {args.model_path} (dtype={args.dtype}, quant={args.quantization})...")
    llm_kwargs = {
        "model": args.model_path,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "trust_remote_code": True,
    }
    if args.quantization:
        llm_kwargs["quantization"] = args.quantization

    llm = LLM(**llm_kwargs)

    results = {
        "tag": args.tag,
        "model_path": args.model_path,
        "dtype": args.dtype,
        "quantization": args.quantization,
        "benchmarks": {},
    }

    gsm_rows = load_gsm8k_test(args.gsm8k_limit)
    results["benchmarks"]["gsm8k"] = evaluate_dataset(
        llm,
        gsm_rows,
        max_tokens=args.max_tokens,
        dataset_name="gsm8k",
        badcase_path=Path(args.badcase_dir) / f"{args.tag}_gsm8k_badcases.jsonl",
    )

    try:
        math_rows = load_math500_test(args.math500_limit)
        results["benchmarks"]["math500"] = evaluate_dataset(
            llm,
            math_rows,
            max_tokens=args.max_tokens,
            dataset_name="math500",
            badcase_path=Path(args.badcase_dir) / f"{args.tag}_math500_badcases.jsonl",
        )
    except Exception as e:
        print(f"[WARN] MATH-500 evaluation skipped due to load error: {e}")

    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
