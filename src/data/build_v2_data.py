"""Build v2 Long-CoT math reasoning dataset from DeepSeek-R1 distilled OpenR1-Math-220k + GSM8K.

Upgrades over v1:
1. Replaces short GPT-3.5 MetaMathQA chains with verified DeepSeek-R1 long-CoT reasoning
   from `open-r1/OpenR1-Math-220k` (filtered for `correctness_math_verify == True` & `finish_reasons == 'stop'`).
2. Applies calibrated reasoning-length bounds (150..6500 chars) so traces contain genuine
   multi-step competition math & self-verification without blowing past 2560-token context.
3. Strict benchmark decontamination (MD5 + MinHash LSH 0.80 against GSM8K test & MATH-500)
   plus intra-dataset MinHash LSH (0.85) deduplication.
4. Splits strictly disjoint sets:
   - data/v2_sft_train.jsonl (4,500 Long-CoT OpenR1-Math + 1,500 GSM8K = 6,000)
   - data/v2_sft_val.jsonl   (300)
   - data/v2_rl_candidates.jsonl (1,500 hard OpenR1-Math problems for DAPO boundary filtering)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from datasketch import MinHash, MinHashLSH
from datasets import load_dataset
from tqdm import tqdm

from src.utils.math_grader import extract_answer, is_equiv
from src.utils.prompts import format_prompt, format_response, format_sft_example


def normalize_shingles(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    tokens = re.findall(r"[a-z0-9]+", text)
    if len(tokens) < 3:
        return tokens if tokens else [text]
    return [" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)]


def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for sh in normalize_shingles(text):
        m.update(sh.encode("utf-8"))
    return m


def parse_gsm8k_answer(raw_answer: str) -> Tuple[str, str]:
    if "####" in raw_answer:
        reasoning, ans = raw_answer.rsplit("####", 1)
        reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
        return reasoning, ans.strip()
    return raw_answer.strip(), ""


def extract_openr1_cot(row: Dict) -> Optional[Tuple[str, str]]:
    """Extract the shortest verified complete DeepSeek-R1 reasoning trace within length budget."""
    gens = row.get("generations") or []
    verifs = row.get("correctness_math_verify") or []
    finishes = row.get("finish_reasons") or []
    gold = str(row.get("answer", "")).strip()
    if not gold or len(gold) > 100:
        return None

    candidates: List[str] = []
    for i, gen in enumerate(gens):
        if not isinstance(gen, str):
            continue
        ok_v = bool(verifs[i]) if i < len(verifs) else False
        ok_f = (finishes[i] == "stop") if i < len(finishes) else True
        if not (ok_v and ok_f):
            continue
        # Extract <think>...</think> if present, else full reasoning
        m = re.search(r"<think>(.*?)</think>", gen, flags=re.DOTALL)
        reasoning = m.group(1).strip() if m else gen.strip()
        if 150 <= len(reasoning) <= 6500:
            candidates.append(reasoning)

    if not candidates:
        return None
    # Pick a clean mid-length/concise verified trace so it fits 2560 tokens reliably
    candidates.sort(key=len)
    return candidates[0], gold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--stats-path", type=str, default="results/v2_data_stats.json")
    parser.add_argument("--openr1-scan-limit", type=int, default=30000)
    parser.add_argument("--openr1-target-clean", type=int, default=6500)
    parser.add_argument("--sft-openr1-size", type=int, default=4500)
    parser.add_argument("--sft-gsm8k-size", type=int, default=1500)
    parser.add_argument("--sft-val-size", type=int, default=300)
    parser.add_argument("--rl-cand-size", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.stats_path).parent.mkdir(parents=True, exist_ok=True)

    print("[1/4] Building benchmark decontamination index (GSM8K test + MATH-500)...")
    decontam_lsh = MinHashLSH(threshold=0.80, num_perm=128)
    test_exact = set()
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    all_test_qs = [r["question"] for r in gsm_test] + [r["problem"] for r in math500]
    for idx, q in enumerate(all_test_qs):
        norm_q = re.sub(r"\s+", " ", q.lower()).strip()
        test_exact.add(hashlib.md5(norm_q.encode("utf-8")).hexdigest())
        decontam_lsh.insert(f"test_{idx}", make_minhash(q))

    dedup_lsh = MinHashLSH(threshold=0.85, num_perm=128)
    seen_exact = set()

    stats = {
        "openr1_scanned": 0,
        "openr1_no_verified_in_budget": 0,
        "dropped_contaminated": 0,
        "dropped_exact_dup": 0,
        "dropped_minhash_dup": 0,
        "dropped_answer_check": 0,
        "openr1_kept": 0,
        "gsm8k_kept": 0,
    }

    def check_and_register(uid: str, question: str, reasoning: str, answer: str) -> bool:
        if len(question) < 15 or len(question) > 1800:
            return False
        formatted = format_response(reasoning, answer)
        if not is_equiv(extract_answer(formatted), answer):
            stats["dropped_answer_check"] += 1
            return False
        norm_q = re.sub(r"\s+", " ", question.lower()).strip()
        qh = hashlib.md5(norm_q.encode("utf-8")).hexdigest()
        if qh in test_exact:
            stats["dropped_contaminated"] += 1
            return False
        if qh in seen_exact:
            stats["dropped_exact_dup"] += 1
            return False
        mh = make_minhash(question)
        if decontam_lsh.query(mh):
            stats["dropped_contaminated"] += 1
            return False
        if dedup_lsh.query(mh):
            stats["dropped_minhash_dup"] += 1
            return False
        seen_exact.add(qh)
        dedup_lsh.insert(uid, mh)
        return True

    print(f"[2/4] Streaming open-r1/OpenR1-Math-220k (up to {args.openr1_scan_limit} rows -> target {args.openr1_target_clean} clean Long-CoT)...")
    openr1_stream = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
    openr1_items: List[Dict] = []

    pbar = tqdm(total=args.openr1_target_clean, desc="OpenR1-Math Long-CoT")
    for idx, row in enumerate(openr1_stream):
        if idx >= args.openr1_scan_limit or len(openr1_items) >= args.openr1_target_clean:
            break
        stats["openr1_scanned"] += 1
        extracted = extract_openr1_cot(row)
        if extracted is None:
            stats["openr1_no_verified_in_budget"] += 1
            continue
        reasoning, ans = extracted
        q = str(row["problem"]).strip()
        if check_and_register(f"or1_{idx}", q, reasoning, ans):
            openr1_items.append(
                {
                    "source": f"openr1_{row.get('source', 'math')}",
                    "difficulty": "hard",
                    "question": q,
                    "reasoning": reasoning,
                    "answer": ans,
                }
            )
            pbar.update(1)
    pbar.close()
    stats["openr1_kept"] = len(openr1_items)

    print("[3/4] Adding clean GSM8K train samples to preserve arithmetic conciseness...")
    gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    random.shuffle(gsm_train)
    gsm_items: List[Dict] = []
    for idx, row in enumerate(gsm_train):
        if len(gsm_items) >= args.sft_gsm8k_size + 100:
            break
        q = row["question"].strip()
        r, a = parse_gsm8k_answer(row["answer"])
        if len(r) < 30:
            continue
        if check_and_register(f"gsm_{idx}", q, r, a):
            gsm_items.append(
                {
                    "source": "gsm8k_train",
                    "difficulty": "standard",
                    "question": q,
                    "reasoning": r,
                    "answer": a,
                }
            )
    stats["gsm8k_kept"] = len(gsm_items)

    print("[4/4] Splitting disjoint v2 SFT train/val and RL candidate pool...")
    random.shuffle(openr1_items)
    random.shuffle(gsm_items)

    rl_cands = openr1_items[: args.rl_cand_size]
    rem_openr1 = openr1_items[args.rl_cand_size :]

    val_openr1_n = int(args.sft_val_size * 0.75)
    val_gsm_n = args.sft_val_size - val_openr1_n
    sft_val = rem_openr1[:val_openr1_n] + gsm_items[:val_gsm_n]
    sft_train = rem_openr1[val_openr1_n : val_openr1_n + args.sft_openr1_size] + gsm_items[val_gsm_n : val_gsm_n + args.sft_gsm8k_size]
    random.shuffle(sft_train)
    random.shuffle(sft_val)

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
                    "source": x["source"],
                    "difficulty": x["difficulty"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_sft(out_dir / "v2_sft_train.jsonl", sft_train)
    write_sft(out_dir / "v2_sft_val.jsonl", sft_val)
    write_rl(out_dir / "v2_rl_candidates.jsonl", rl_cands)

    or1_lens = [len(x["reasoning"]) for x in sft_train if x["difficulty"] == "hard"]
    stats["splits"] = {
        "v2_sft_train": len(sft_train),
        "v2_sft_train_openr1_count": sum(1 for x in sft_train if x["difficulty"] == "hard"),
        "v2_sft_train_gsm8k_count": sum(1 for x in sft_train if x["difficulty"] == "standard"),
        "v2_sft_val": len(sft_val),
        "v2_rl_candidates": len(rl_cands),
        "avg_openr1_reasoning_chars": round(sum(or1_lens) / max(1, len(or1_lens)), 1),
    }

    with open(args.stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
