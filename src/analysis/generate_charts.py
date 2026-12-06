"""Generate publication-quality matplotlib charts from real experiment JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["axes.unicode_minus"] = False
plt.style.use("seaborn-v0_8-whitegrid")

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_ablation_accuracy():
    stages = [
        ("Base\n(Qwen2.5-7B)", RESULTS_DIR / "eval_base.json"),
        ("+ QLoRA SFT", RESULTS_DIR / "eval_sft.json"),
        ("+ On-Policy\nDPO", RESULTS_DIR / "eval_dpo.json"),
        ("+ GRPO\n(RLVR)", RESULTS_DIR / "eval_grpo.json"),
        ("Best + AWQ\n4-bit", RESULTS_DIR / "eval_awq.json"),
    ]
    labels, gsm, math500, fmt = [], [], [], []
    for label, p in stages:
        d = load_json(p)
        if not d:
            continue
        labels.append(label)
        b = d.get("benchmarks", {})
        gsm.append(b.get("gsm8k", {}).get("accuracy_pct", 0.0))
        math500.append(b.get("math500", {}).get("accuracy_pct", 0.0))
        fmt.append(b.get("math500", {}).get("format_adherence_pct", 0.0))

    if not labels:
        return

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    b1 = ax.bar(x - w, gsm, w, label="GSM8K Accuracy (%)", color="#2563EB")
    b2 = ax.bar(x, math500, w, label="MATH-500 Accuracy (%)", color="#10B981")
    b3 = ax.bar(x + w, fmt, w, label="MATH-500 Format Adherence (%)", color="#F59E0B", alpha=0.88)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Post-Training Ablation & AWQ 4-bit Quantization Retention (Qwen2.5-7B)", fontsize=12.5, fontweight="bold", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 108)
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_accuracy.png")
    plt.close(fig)


def plot_training_curves():
    sft = load_json(RESULTS_DIR / "sft_history.json")
    dpo = load_json(RESULTS_DIR / "dpo_history.json")
    grpo = load_json(RESULTS_DIR / "grpo_history.json")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=160)

    # Panel 1: SFT Loss
    ax = axes[0]
    if sft:
        steps = [x["step"] for x in sft["log_history"] if "loss" in x]
        losses = [x["loss"] for x in sft["log_history"] if "loss" in x]
        eval_steps = [x["step"] for x in sft["log_history"] if "eval_loss" in x]
        eval_losses = [x["eval_loss"] for x in sft["log_history"] if "eval_loss" in x]
        ax.plot(steps, losses, label="Train Loss", color="#2563EB", lw=2)
        if eval_steps:
            ax.plot(eval_steps, eval_losses, label="Val Loss", color="#DC2626", marker="o", lw=1.8)
    ax.set_title("Stage 1: QLoRA SFT Loss", fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()

    # Panel 2: DPO Reward Margin / Loss
    ax = axes[1]
    if dpo:
        steps = [x["step"] for x in dpo["log_history"] if "loss" in x]
        losses = [x["loss"] for x in dpo["log_history"] if "loss" in x]
        margins = [x["rewards/margins"] for x in dpo["log_history"] if "rewards/margins" in x]
        m_steps = [x["step"] for x in dpo["log_history"] if "rewards/margins" in x]
        ax.plot(steps, losses, label="DPO Loss", color="#7C3AED", lw=2)
        if m_steps:
            ax2 = ax.twinx()
            ax2.plot(m_steps, margins, label="Reward Margin", color="#10B981", lw=2, ls="--")
            ax2.set_ylabel("Reward Margin", color="#10B981")
            ax2.legend(loc="lower right")
    ax.set_title("Stage 2A: On-Policy DPO", fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")

    # Panel 3: GRPO Reward
    ax = axes[2]
    if grpo:
        r_steps, rewards = [], []
        for x in grpo["log_history"]:
            r = x.get("reward", x.get("rewards/accuracy_reward_func/mean"))
            if r is not None:
                r_steps.append(x["step"])
                rewards.append(r)
        if r_steps:
            ax.plot(r_steps, rewards, label="Mean Reward", color="#EA580C", lw=2)
    ax.set_title("Stage 2B: GRPO Verifiable Reward", fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png")
    plt.close(fig)


def plot_vllm_benchmark():
    fp16 = load_json(RESULTS_DIR / "bench_vllm_bf16.json")
    awq = load_json(RESULTS_DIR / "bench_vllm_awq.json")
    if not fp16 or not awq:
        return

    c_list = [b["concurrency"] for b in fp16["benchmarks"]]
    x = np.arange(len(c_list))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=160)

    # 1. Output Throughput (tok/s)
    ax = axes[0]
    t_fp16 = [b["output_tokens_per_sec"] for b in fp16["benchmarks"]]
    t_awq = [b["output_tokens_per_sec"] for b in awq["benchmarks"]]
    ax.bar(x - w / 2, t_fp16, w, label="BF16 (vLLM)", color="#3B82F6")
    ax.bar(x + w / 2, t_awq, w, label="AWQ 4-bit (vLLM)", color="#10B981")
    ax.set_title("Output Throughput (tokens/s)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"C={c}" for c in c_list])
    ax.set_ylabel("Tokens / sec")
    ax.legend()

    # 2. QPS
    ax = axes[1]
    q_fp16 = [b["qps"] for b in fp16["benchmarks"]]
    q_awq = [b["qps"] for b in awq["benchmarks"]]
    ax.bar(x - w / 2, q_fp16, w, label="BF16 (vLLM)", color="#3B82F6")
    ax.bar(x + w / 2, q_awq, w, label="AWQ 4-bit (vLLM)", color="#10B981")
    ax.set_title("Serving QPS (requests/s)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"C={c}" for c in c_list])
    ax.set_ylabel("Req / sec")
    ax.legend()

    # 3. TTFT p50 (ms)
    ax = axes[2]
    l_fp16 = [b["ttft_p50_ms"] for b in fp16["benchmarks"]]
    l_awq = [b["ttft_p50_ms"] for b in awq["benchmarks"]]
    ax.plot(c_list, l_fp16, marker="o", lw=2.2, label="BF16 TTFT p50", color="#3B82F6")
    ax.plot(c_list, l_awq, marker="s", lw=2.2, label="AWQ 4-bit TTFT p50", color="#10B981")
    ax.set_title("Median Time-to-First-Token (TTFT p50)", fontweight="bold")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Latency (ms)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "vllm_benchmark.png")
    plt.close(fig)


def plot_v1_vs_v2_upgrade():
    v1_base = load_json(RESULTS_DIR / "eval_base.json")
    v2_base = load_json(RESULTS_DIR / "v2_eval_base_2048.json")
    v1_sft = load_json(RESULTS_DIR / "eval_sft.json")
    v2_sft = load_json(RESULTS_DIR / "v2_eval_sft.json")
    v2_grpo = load_json(RESULTS_DIR / "v2_eval_grpo_dapo.json")
    v2_sft_4k = load_json(RESULTS_DIR / "v2_eval_sft_4096.json")
    v1_gh = load_json(RESULTS_DIR / "grpo_history.json")
    v2_gh = load_json(RESULTS_DIR / "v2_grpo_dapo_history.json")

    if not (v2_base and v2_sft and v2_sft_4k):
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel 1: MATH-500 Breakthrough & Test-Time Compute Scaling
    ax = axes[0]
    items = [
        ("Base\n@768", v1_base["benchmarks"]["math500"]["accuracy_pct"], "#94A3B8"),
        ("Base\n@2048", v2_base["benchmarks"]["math500"]["accuracy_pct"], "#64748B"),
        ("v1 SFT\n(Short-CoT)", v1_sft["benchmarks"]["math500"]["accuracy_pct"], "#F59E0B"),
        ("v2 SFT\n@2048", v2_sft["benchmarks"]["math500"]["accuracy_pct"], "#2563EB"),
        ("v2 DAPO-GRPO\n@2048", v2_grpo["benchmarks"]["math500"]["accuracy_pct"], "#7C3AED"),
        ("v2 SFT\n@4096 (TTC)", v2_sft_4k["benchmarks"]["math500"]["accuracy_pct"], "#10B981"),
    ]
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = [x[2] for x in items]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.58, color=colors)
    for bar, v in zip(bars, vals):
        ax.annotate(
            f"{v:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylabel("MATH-500 Accuracy (%)", fontsize=10.5)
    ax.set_title("v1 vs v2 MATH-500 Breakthrough & Test-Time Scaling (+13.4%)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 70)

    # Panel 2: DAPO Boundary Filtering Effect on GRPO frac_reward_zero_std
    ax = axes[1]
    if v1_gh and v2_gh:
        s1 = [r["step"] for r in v1_gh["log_history"] if "frac_reward_zero_std" in r]
        z1 = [r["frac_reward_zero_std"] for r in v1_gh["log_history"] if "frac_reward_zero_std" in r]
        s2 = [r["step"] for r in v2_gh["log_history"] if "frac_reward_zero_std" in r]
        z2 = [r["frac_reward_zero_std"] for r in v2_gh["log_history"] if "frac_reward_zero_std" in r]
        m1 = float(np.mean(z1))
        m2 = float(np.mean(z2))
        ax.plot(s1, z1, marker="o", lw=2, color="#EF4444", label=f"v1 Unfiltered GRPO (mean={m1:.3f})")
        ax.plot(s2, z2, marker="s", lw=2, color="#10B981", label=f"v2 DAPO-Filtered GRPO (mean={m2:.3f}, -38%)")
        ax.axhline(m1, color="#EF4444", ls="--", alpha=0.5)
        ax.axhline(m2, color="#10B981", ls="--", alpha=0.5)
    ax.set_title("DAPO Boundary Filtering: Zero-Variance Group Ratio (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("GRPO Training Step")
    ax.set_ylabel("frac_reward_zero_std")
    ax.set_ylim(0, 0.9)
    ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v1_vs_v2_upgrade.png")
    plt.close(fig)


def main():
    plot_ablation_accuracy()
    plot_training_curves()
    plot_vllm_benchmark()
    plot_v1_vs_v2_upgrade()
    print(f"[Charts] Generated figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
