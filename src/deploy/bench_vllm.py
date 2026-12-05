"""Benchmark vLLM serving performance (FP16/BF16 vs AWQ 4-bit) across concurrency levels.

Measures real online streaming metrics:
- GPU VRAM allocated by vLLM (via nvidia-smi)
- TTFT (Time To First Token): mean, p50, p95 (ms)
- TPOT (Time Per Output Token): mean (ms/token)
- QPS (Requests / sec)
- Output Throughput (Output Tokens / sec)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import aiohttp
import numpy as np


def query_gpu_mem_mb(gpu_index: int) -> float:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu_index),
        ],
        text=True,
    )
    return float(out.strip().splitlines()[0])


async def wait_for_server(base_url: str, timeout_sec: int = 240):
    t0 = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        while time.perf_counter() - t0 < timeout_sec:
            try:
                async with session.get(f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(2)
    raise TimeoutError(f"vLLM server at {base_url} did not become healthy within {timeout_sec}s.")


async def send_one_stream(
    session: aiohttp.ClientSession,
    url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
) -> Dict:
    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }
    t_start = time.perf_counter()
    ttft = None
    chunks = 0

    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=180)) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices", [])
            if choices and choices[0].get("text"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t_start
                chunks += 1

    t_end = time.perf_counter()
    total_lat = t_end - t_start
    if ttft is None:
        ttft = total_lat
    decode_time = max(1e-6, total_lat - ttft)
    tpot = decode_time / max(1, chunks - 1) if chunks > 1 else decode_time
    return {
        "ttft_ms": ttft * 1000.0,
        "tpot_ms": tpot * 1000.0,
        "total_latency_ms": total_lat * 1000.0,
        "output_tokens": chunks,
    }


async def run_concurrency_level(
    base_url: str,
    model_id: str,
    prompts: List[str],
    concurrency: int,
    num_requests: int,
    max_tokens: int,
) -> Dict:
    url = f"{base_url}/v1/completions"
    sem = asyncio.Semaphore(concurrency)

    async def bounded(p: str):
        async with sem:
            return await send_one_stream(session, url, model_id, p, max_tokens)

    selected = [prompts[i % len(prompts)] for i in range(num_requests)]
    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Warmup
        await send_one_stream(session, url, model_id, prompts[0], min(64, max_tokens))
        t0 = time.perf_counter()
        res_list = await asyncio.gather(*[bounded(p) for p in selected])
        wall_sec = time.perf_counter() - t0

    ttfts = [r["ttft_ms"] for r in res_list]
    tpots = [r["tpot_ms"] for r in res_list]
    total_toks = sum(r["output_tokens"] for r in res_list)

    return {
        "concurrency": concurrency,
        "num_requests": num_requests,
        "wall_time_sec": round(wall_sec, 2),
        "qps": round(num_requests / max(1e-6, wall_sec), 2),
        "output_tokens_per_sec": round(total_toks / max(1e-6, wall_sec), 1),
        "avg_output_tokens": round(total_toks / max(1, num_requests), 1),
        "ttft_mean_ms": round(float(np.mean(ttfts)), 1),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 1),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 1),
        "tpot_mean_ms": round(float(np.mean(tpots)), 2),
    }


async def main_async(args):
    prompts = []
    with open(args.prompts_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line)["prompt"])
    prompts = prompts[:64]

    gpu_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "1").split(",")[0])
    vram_before = query_gpu_mem_mb(gpu_id)

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model_path,
        "--served-model-name",
        args.tag,
        "--dtype",
        args.dtype,
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--trust-remote-code",
    ]
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])

    log_path = Path(args.out_file).with_suffix(".vllm.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Bench:{args.tag}] Starting vLLM server on port {args.port} (GPU {gpu_id})...")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

    base_url = f"http://127.0.0.1:{args.port}"
    try:
        await wait_for_server(base_url, timeout_sec=300)
        await asyncio.sleep(2)
        vram_loaded = query_gpu_mem_mb(gpu_id)
        print(f"[Bench:{args.tag}] Server ready! GPU VRAM used: {vram_loaded:.0f} MiB (delta {vram_loaded - vram_before:.0f} MiB)")

        # Parse real model weights memory from vLLM startup log if logged
        weight_mem_gb = None
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="ignore")
            for line in log_text.splitlines():
                if "Model loading took" in line and "GiB" in line:
                    part = line.split("Model loading took")[1].split("GiB")[0].strip()
                    weight_mem_gb = round(float(part), 2)
        except Exception:
            pass

        levels = []
        peak_vram = vram_loaded
        for c in args.concurrencies:
            n_req = max(c * 3, 16)
            print(f"[Bench:{args.tag}] Running concurrency={c}, requests={n_req}...")
            metrics = await run_concurrency_level(
                base_url, args.tag, prompts, c, n_req, args.max_tokens
            )
            cur_vram = query_gpu_mem_mb(gpu_id)
            peak_vram = max(peak_vram, cur_vram)
            metrics["gpu_vram_mib"] = round(cur_vram, 1)
            levels.append(metrics)
            print(f"  -> QPS={metrics['qps']}, tok/s={metrics['output_tokens_per_sec']}, TTFT_p50={metrics['ttft_p50_ms']}ms, TPOT={metrics['tpot_mean_ms']}ms")

        result = {
            "tag": args.tag,
            "model_path": args.model_path,
            "dtype": args.dtype,
            "quantization": args.quantization,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "model_weights_vram_gib": weight_mem_gb,
            "vram_before_mib": round(vram_before, 1),
            "vram_loaded_mib": round(vram_loaded, 1),
            "vram_peak_mib": round(peak_vram, 1),
            "vram_peak_gib": round(peak_vram / 1024.0, 2),
            "benchmarks": levels,
        }
        with open(args.out_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"[Bench:{args.tag}] Saved results to {args.out_file}")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--out-file", type=str, required=True)
    parser.add_argument("--prompts-file", type=str, default="data/rl_prompts.jsonl")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--quantization", type=str, default=None)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
