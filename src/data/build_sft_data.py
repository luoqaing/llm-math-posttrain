"""Build cleaned, MinHash-deduplicated, and benchmark-decontaminated math SFT & RL datasets.

Pipeline:
1. Load open-source distilled CoT math datasets (GSM8K train + MetaMathQA GPT-distilled CoT).
2. Load benchmark test sets (GSM8K test + MATH-500) solely for strict decontamination.
3. Rule-based cleaning: length bounds, non-empty reasoning, valid answer extraction & verification.
4. MinHash LSH near-duplicate removal (128 permutations, Jaccard threshold 0.85) + test-set decontamination.
5. Split into:
   - data/sft_train.jsonl (Stage 1 QLoRA SFT)
   - data/sft_val.jsonl   (SFT validation)
   - data/rl_prompts.jsonl (Disjoint harder prompts reserved for Stage 2 DPO / GRPO)
   - results/data_stats.json (Detailed funnel statistics for report)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

from datasketch import MinHash, MinHashLSH
from datasets import load_dataset
from tqdm import tqdm

from src.utils.math_grader import extract_answer, is_equiv
from src.utils.prompts import format_prompt, format_response, format_sft_example


def normalize_text_for_hash(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    tokens = re.findall(r"[a-z0-9]+", text)
    # 3-word shingles (fallback to unigrams for very short strings)
    if len(tokens) < 3:
        return tokens if tokens else [text]
    return [" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)]


def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for shingle in normalize_text_for_hash(text):
        m.update(shingle.encode("utf-8"))
    return m


def parse_gsm8k_answer(raw_answer: str) -> Tuple[str, str]:
    if "####" in raw_answer:
        reasoning, ans = raw_answer.rsplit("####", 1)
        # Remove <<calc>> inline calculator annotations for cleaner natural CoT
        reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
        return reasoning, ans.strip()
    return raw_answer.strip(), ""


def parse_metamath_answer(raw_response: str) -> Tuple[str, str]:
    # MetaMathQA typically ends with "The answer is: X"
    m = re.search(r"The answer is:\s*(.+)$", raw_response.strip(), flags=re.IGNORECASE | re.DOTALL)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        reasoning = raw_response[: m.start()].strip()
        return reasoning, ans
    ans = extract_answer(raw_response) or ""
    return raw_response.strip(), ans


def load_benchmark_questions() -> Tuple[List[str], Dict[str, int]]:
    """Load GSM8K test and MATH-500 test questions for strict decontamination."""
    test_qs: List[str] = []
    counts: Dict[str, int] = {}

    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    for row in gsm_test:
        test_qs.append(row["question"])
    counts["gsm8k_test"] = len(gsm_test)

    try:
        math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for row in math500:
            test_qs.append(row["problem"])
        counts["math500_test"] = len(math500)
    except Exception as e:
        print(f"[WARN] Could not load HuggingFaceH4/MATH-500 for decontamination: {e}")
        counts["math500_test"] = 0

    return test_qs, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--stats-path", type=str, default="results/data_stats.json")
    parser.add_argument("--metamath-sample", type=int, default=20000)
    parser.add_argument("--sft-train-size", type=int, default=6000)
    parser.add_argument("--sft-val-size", type=int, default=300)
    parser.add_argument("--rl-prompt-size", type=int, default=2000)
    parser.add_argument("--lsh-threshold", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.stats_path).parent.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading benchmark test sets for decontamination...")
    test_questions, bench_counts = load_benchmark_questions()
    decontam_lsh = MinHashLSH(threshold=0.80, num_perm=128)
    test_exact = set()
    for idx, q in enumerate(test_questions):
        norm_q = re.sub(r"\s+", " ", q.lower()).strip()
        test_exact.add(hashlib.md5(norm_q.encode("utf-8")).hexdigest())
        decontam_lsh.insert(f"test_{idx}", make_minhash(q))

    print("[2/5] Loading GSM8K train + MetaMathQA distilled CoT data...")
    raw_items: List[Dict] = []

    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    for row in gsm_train:
        reasoning, ans = parse_gsm8k_answer(row["answer"])
        raw_items.append(
            {
                "source": "gsm8k_train",
                "difficulty": "standard",
                "question": row["question"].strip(),
                "reasoning": reasoning,
                "answer": ans,
            }
        )

    metamath = load_dataset("meta-math/MetaMathQA", split="train")
    # Prioritize MATH-type distilled items and diverse GSM-type distilled items
    mm_indices = list(range(len(metamath)))
    random.shuffle(mm_indices)
    mm_math_items = []
    mm_gsm_items = []
    for idx in mm_indices:
        row = metamath[idx]
        qtype = str(row.get("type", ""))
        reasoning, ans = parse_metamath_answer(row["response"])
        item = {
            "source": f"metamath_{qtype}",
            "difficulty": "hard" if "MATH" in qtype.upper() else "standard",
            "question": row["query"].strip(),
            "reasoning": reasoning,
            "answer": ans,
        }
        if "MATH" in qtype.upper():
            if len(mm_math_items) < args.metamath_sample // 2:
                mm_math_items.append(item)
        else:
            if len(mm_gsm_items) < args.metamath_sample // 2:
                mm_gsm_items.append(item)
        if (
            len(mm_math_items) >= args.metamath_sample // 2
            and len(mm_gsm_items) >= args.metamath_sample // 2
        ):
            break

    raw_items.extend(mm_math_items)
    raw_items.extend(mm_gsm_items)
    random.shuffle(raw_items)

    stats = {
        "raw_total": len(raw_items),
        "raw_gsm8k_train": len(gsm_train),
        "raw_metamath_math": len(mm_math_items),
        "raw_metamath_gsm": len(mm_gsm_items),
        "benchmark_decontam_pool": bench_counts,
        "dropped_rule_clean": 0,
        "dropped_answer_invalid": 0,
        "dropped_contaminated": 0,
        "dropped_exact_dup": 0,
        "dropped_minhash_dup": 0,
    }

    print(f"[3/5] Rule-based cleaning, answer check, decontamination & MinHash LSH dedup on {len(raw_items)} items...")
    dedup_lsh = MinHashLSH(threshold=args.lsh_threshold, num_perm=128)
    seen_exact = set()
    cleaned_items: List[Dict] = []

    for i, item in enumerate(tqdm(raw_items, desc="Cleaning & Dedup")):
        q = item["question"]
        r = item["reasoning"]
        a = item["answer"]

        # Rule-based length & quality filters
        if len(q) < 15 or len(q) > 1500 or len(r) < 30 or len(r) > 3500:
            stats["dropped_rule_clean"] += 1
            continue
        if not a or len(a) > 80:
            stats["dropped_answer_invalid"] += 1
            continue
        # Ensure formatted response parses back to an equivalent answer
        formatted = format_response(r, a)
        reparsed = extract_answer(formatted)
        if not is_equiv(reparsed, a):
            stats["dropped_answer_invalid"] += 1
            continue

        # Exact hash dedup + test contamination check
        norm_q = re.sub(r"\s+", " ", q.lower()).strip()
        q_hash = hashlib.md5(norm_q.encode("utf-8")).hexdigest()
        if q_hash in test_exact:
            stats["dropped_contaminated"] += 1
            continue
        if q_hash in seen_exact:
            stats["dropped_exact_dup"] += 1
            continue

        mh = make_minhash(q)
        if decontam_lsh.query(mh):
            stats["dropped_contaminated"] += 1
            continue
        if dedup_lsh.query(mh):
            stats["dropped_minhash_dup"] += 1
            continue

        seen_exact.add(q_hash)
        dedup_lsh.insert(f"item_{i}", mh)
        cleaned_items.append(item)

    stats["cleaned_total"] = len(cleaned_items)
    print(f"[4/5] Kept {len(cleaned_items)} clean unique examples out of {len(raw_items)}.")

    # Separate hard vs standard so RL prompts have rich challenging problems
    hard_items = [x for x in cleaned_items if x["difficulty"] == "hard"]
    std_items = [x for x in cleaned_items if x["difficulty"] != "hard"]
    random.shuffle(hard_items)
    random.shuffle(std_items)

    # Reserve RL prompts (60% hard MATH + 40% standard GSM8K/MetaMath)
    rl_hard_n = min(len(hard_items) // 3, int(args.rl_prompt_size * 0.6))
    rl_std_n = min(len(std_items) // 4, args.rl_prompt_size - rl_hard_n)
    rl_pool = hard_items[:rl_hard_n] + std_items[:rl_std_n]
    random.shuffle(rl_pool)

    sft_pool = hard_items[rl_hard_n:] + std_items[rl_std_n:]
    random.shuffle(sft_pool)

    sft_val = sft_pool[: args.sft_val_size]
    sft_train = sft_pool[args.sft_val_size : args.sft_val_size + args.sft_train_size]

    def write_sft(path: Path, rows: List[Dict]):
        with path.open("w", encoding="utf-8") as f:
            for x in rows:
                ex = format_sft_example(x["question"], x["reasoning"], x["answer"])
                ex["question"] = x["question"]
                ex["gold_answer"] = x["answer"]
                ex["source"] = x["source"]
                ex["difficulty"] = x["difficulty"]
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    def write_rl(path: Path, rows: List[Dict]):
        with path.open("w", encoding="utf-8") as f:
            for x in rows:
                rec = {
                    "prompt": format_prompt(x["question"]),
                    "question": x["question"],
                    "gold_answer": x["answer"],
                    "gold_response": format_response(x["reasoning"], x["answer"]),
                    "source": x["source"],
                    "difficulty": x["difficulty"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("[5/5] Writing output JSONL files and statistics...")
    write_sft(out_dir / "sft_train.jsonl", sft_train)
    write_sft(out_dir / "sft_val.jsonl", sft_val)
    write_rl(out_dir / "rl_prompts.jsonl", rl_pool)

    # Compute token-length proxy stats (chars)
    train_lens = [len(x["reasoning"]) for x in sft_train]
    stats["splits"] = {
        "sft_train": len(sft_train),
        "sft_train_hard_ratio": round(
            sum(1 for x in sft_train if x["difficulty"] == "hard") / max(1, len(sft_train)), 4
        ),
        "sft_val": len(sft_val),
        "rl_prompts": len(rl_pool),
        "rl_prompts_hard_ratio": round(
            sum(1 for x in rl_pool if x["difficulty"] == "hard") / max(1, len(rl_pool)), 4
        ),
        "avg_reasoning_chars": round(sum(train_lens) / max(1, len(train_lens)), 1),
    }

    with open(args.stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
