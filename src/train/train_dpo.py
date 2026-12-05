"""Stage 2A: On-Policy QLoRA DPO preference alignment starting from merged SFT checkpoint."""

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
from trl import DPOConfig, DPOTrainer


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dpo_config(cfg: dict, out_dir: str) -> DPOConfig:
    sig = inspect.signature(DPOConfig.__init__).parameters
    kwargs = {
        "output_dir": out_dir,
        "beta": float(cfg.get("beta", 0.1)),
        "num_train_epochs": cfg.get("num_train_epochs", 1),
        "max_steps": cfg.get("max_steps", -1),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(cfg.get("learning_rate", 5e-5)),
        "lr_scheduler_type": cfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.1)),
        "bf16": True,
        "logging_steps": int(cfg.get("logging_steps", 5)),
        "save_strategy": "steps",
        "save_steps": int(cfg.get("save_steps", 100)),
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "max_length": int(cfg.get("max_length", 1280)),
        "max_prompt_length": int(cfg.get("max_prompt_length", 512)),
        "report_to": "none",
        "seed": int(cfg.get("seed", 42)),
    }
    valid = {k: v for k, v in kwargs.items() if k in sig}
    return DPOConfig(**valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/dpo_qwen7b.yaml")
    parser.add_argument("--history-out", type=str, default="results/dpo_history.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_path = cfg["model_name"]
    out_dir = cfg["output_dir"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.history_out).parent.mkdir(parents=True, exist_ok=True)

    print(f"[DPO] Loading merged SFT model in 4-bit NF4: {model_path}")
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
    keep = {"prompt", "chosen", "rejected"}
    ds = ds.remove_columns([c for c in ds.column_names if c not in keep])

    dpo_config = build_dpo_config(cfg, out_dir)
    trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "ref_model": None,  # PEFT adapter disabled implicitly acts as reference model (zero extra VRAM!)
        "args": dpo_config,
        "train_dataset": ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    print(f"[DPO] Starting On-Policy DPO training on {len(ds)} preference pairs...")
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
    print(f"[DPO] Done! Adapter saved to {adapter_dir}, logs -> {args.history_out}")


if __name__ == "__main__":
    main()
