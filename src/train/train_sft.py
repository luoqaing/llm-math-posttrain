"""Stage 1: QLoRA SFT training on cleaned & MinHash-deduplicated distilled math CoT data."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_sft_config(cfg: dict, out_dir: str) -> SFTConfig:
    sig = inspect.signature(SFTConfig.__init__).parameters
    kwargs = {
        "output_dir": out_dir,
        "num_train_epochs": cfg.get("num_train_epochs", 2),
        "max_steps": cfg.get("max_steps", -1),
        "per_device_train_batch_size": cfg.get("per_device_train_batch_size", 2),
        "per_device_eval_batch_size": cfg.get("per_device_eval_batch_size", 2),
        "gradient_accumulation_steps": cfg.get("gradient_accumulation_steps", 8),
        "learning_rate": float(cfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": cfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.05)),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "bf16": True,
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "eval_strategy": "steps",
        "eval_steps": int(cfg.get("eval_steps", 50)),
        "save_strategy": "steps",
        "save_steps": int(cfg.get("save_steps", 100)),
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "report_to": "none",
        "seed": int(cfg.get("seed", 42)),
    }
    max_len = int(cfg.get("max_seq_length", 1280))
    if "max_length" in sig:
        kwargs["max_length"] = max_len
    elif "max_seq_length" in sig:
        kwargs["max_seq_length"] = max_len
    if "dataset_text_field" in sig:
        kwargs["dataset_text_field"] = "text"
    if "packing" in sig:
        kwargs["packing"] = False
    if "completion_only_loss" in sig:
        # We pass prompt + completion fields so TRL can mask prompt loss if supported
        kwargs["completion_only_loss"] = True
        kwargs.pop("dataset_text_field", None)
    # Filter to valid parameters only
    valid = {k: v for k, v in kwargs.items() if k in sig}
    return SFTConfig(**valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sft_qwen7b.yaml")
    parser.add_argument("--history-out", type=str, default="results/sft_history.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_name = cfg["model_name"]
    out_dir = cfg["output_dir"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.history_out).parent.mkdir(parents=True, exist_ok=True)

    print(f"[SFT] Loading tokenizer & 4-bit NF4 model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    train_ds = load_dataset("json", data_files=cfg["train_file"], split="train")
    val_ds = load_dataset("json", data_files=cfg["val_file"], split="train")

    sft_config = build_sft_config(cfg, out_dir)
    if getattr(sft_config, "completion_only_loss", False):
        # Keep only prompt & completion columns so TRL masks prompt tokens
        keep = {"prompt", "completion"}
        train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep])
        val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep])

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    print(f"[SFT] Starting training on {len(train_ds)} train / {len(val_ds)} val examples...")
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
    print(f"[SFT] Done! Adapter saved to {adapter_dir}, logs -> {args.history_out}")


if __name__ == "__main__":
    main()
