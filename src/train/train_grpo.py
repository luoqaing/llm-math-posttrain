"""Stage 2B: QLoRA GRPO (Group Relative Policy Optimization) with verifiable math rewards.

Implements DeepSeek-R1 style rule-based verifiable rewards:
1. accuracy_reward: +1.0 if extracted answer is SymPy-equivalent to gold_answer, else 0.0
2. format_reward:   +0.25 if response strictly adheres to <think>...</think><answer>#### ...</answer>,
                    +0.10 if partial tags exist, else 0.0
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path
from typing import List

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from src.utils.math_grader import extract_answer, has_valid_format, is_equiv


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _completion_to_text(comp) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp:
        return str(comp[-1].get("content", ""))
    return str(comp)


def accuracy_reward_func(completions, gold_answer, **kwargs) -> List[float]:
    rewards = []
    for comp, gold in zip(completions, gold_answer):
        text = _completion_to_text(comp)
        pred = extract_answer(text)
        rewards.append(1.0 if is_equiv(pred, gold) else 0.0)
    return rewards


def format_reward_func(completions, **kwargs) -> List[float]:
    rewards = []
    for comp in completions:
        text = _completion_to_text(comp)
        if has_valid_format(text):
            rewards.append(0.25)
        elif re.search(r"<think>.*?</think>", text, flags=re.DOTALL) or "####" in text:
            rewards.append(0.10)
        else:
            rewards.append(0.0)
    return rewards


def build_grpo_config(cfg: dict, out_dir: str) -> GRPOConfig:
    sig = inspect.signature(GRPOConfig.__init__).parameters
    kwargs = {
        "output_dir": out_dir,
        "max_steps": int(cfg.get("max_steps", 120)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 4)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 4)),
        "num_generations": int(cfg.get("num_generations", 4)),
        "max_prompt_length": int(cfg.get("max_prompt_length", 384)),
        "max_completion_length": int(cfg.get("max_completion_length", 640)),
        "learning_rate": float(cfg.get("learning_rate", 2e-5)),
        "lr_scheduler_type": cfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.1)),
        "beta": float(cfg.get("beta", 0.04)),
        "temperature": float(cfg.get("temperature", 0.8)),
        "bf16": True,
        "logging_steps": int(cfg.get("logging_steps", 5)),
        "save_strategy": "steps",
        "save_steps": int(cfg.get("save_steps", 60)),
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "use_vllm": False,
        "report_to": "none",
        "seed": int(cfg.get("seed", 42)),
    }
    valid = {k: v for k, v in kwargs.items() if k in sig}
    return GRPOConfig(**valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/grpo_qwen7b.yaml")
    parser.add_argument("--history-out", type=str, default="results/grpo_history.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_path = cfg["model_name"]
    out_dir = cfg["output_dir"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.history_out).parent.mkdir(parents=True, exist_ok=True)

    print(f"[GRPO] Loading merged SFT model in 4-bit NF4: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    keep = {"prompt", "gold_answer"}
    ds = ds.remove_columns([c for c in ds.column_names if c not in keep])

    grpo_config = build_grpo_config(cfg, out_dir)
    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "reward_funcs": [accuracy_reward_func, format_reward_func],
        "args": grpo_config,
        "train_dataset": ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    print(f"[GRPO] Starting GRPO verifiable-reward RL on {len(ds)} prompts (max_steps={grpo_config.max_steps})...")
    train_result = trainer.train()

    adapter_dir = Path(out_dir) / "final_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    history = {
        "config": cfg,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
    }
    with open(args.history_out, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[GRPO] Done! Adapter saved to {adapter_dir}, logs -> {args.history_out}")


if __name__ == "__main__":
    main()
