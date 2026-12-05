"""Optional async teacher-model distillation script (OpenAI-compatible API).

Use this script if you have an OpenAI / DeepSeek / QwQ API key and want to synthesize
custom reasoning chains from a strong teacher model with automatic answer verification.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Dict, List

import aiohttp

from src.utils.math_grader import extract_answer, is_equiv
from src.utils.prompts import SYSTEM_PROMPT, format_response


async def distill_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    base_url: str,
    api_key: str,
    model: str,
    item: Dict,
) -> Dict | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]},
        ],
        "temperature": 0.6,
        "max_tokens": 1536,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with sem:
        try:
            async with session.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                text = data["choices"][0]["message"]["content"]
                pred = extract_answer(text)
                if is_equiv(pred, item["gold_answer"]):
                    return {
                        "question": item["question"],
                        "gold_answer": item["gold_answer"],
                        "distilled_response": text,
                        "teacher_model": model,
                    }
        except Exception:
            return None
    return None


async def run_distillation(args):
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Please set OPENAI_API_KEY before running teacher distillation.")

    items: List[Dict] = []
    with open(args.input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    items = items[: args.limit]

    sem = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession() as session:
        tasks = [
            distill_one(session, sem, args.base_url, api_key, args.teacher_model, it)
            for it in items
        ]
        results = await asyncio.gather(*tasks)

    kept = [r for r in results if r is not None]
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Distilled {len(kept)}/{len(items)} verified samples -> {args.output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, default="data/teacher_distilled.jsonl")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com/v1")
    parser.add_argument("--teacher-model", type=str, default="deepseek-reasoner")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    asyncio.run(run_distillation(args))


if __name__ == "__main__":
    main()
