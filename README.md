# LLM-Math-PostTrain: 面向数学推理的 7B 大模型后训练与 AWQ 4-bit 量化部署

[![Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B-blue)](https://huggingface.co/Qwen/Qwen2.5-7B)
[![Training](https://img.shields.io/badge/Post--Training-QLoRA%20SFT%20%7C%20On--Policy%20DPO%20%7C%20GRPO-green)]()
[![Serving](https://img.shields.io/badge/Serving-AWQ%20W4A16%20%2B%20vLLM-orange)]()

面向单卡 **RTX 4090 (24GB)** 的端到端大模型后训练与推理加速工程项目，完整覆盖：**强模型蒸馏数据清洗与 MinHash 去重/防污染 → Stage 1 QLoRA SFT → Stage 2 On-Policy DPO 与 GRPO 可验证奖励强化学习消融对比 → AWQ W4A16 4-bit 校准量化 → vLLM 在线多并发压测**。

---

## 核心实验结果一览

### 1. 后训练消融与量化精度保留（Qwen2.5-7B）

| 模型阶段 | GSM8K Acc (1,319题) | GSM8K 格式率 | GSM8K 均长 (tok) | MATH-500 Acc (500题) | MATH-500 格式率 | MATH-500 截断数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen2.5-7B`, BF16)** | 75.51% (996/1319) | 99.39% | 167.8 | 46.60% (233/500) | 87.20% | 57 |
| **+ Stage 1: QLoRA SFT** | 82.26% (**+6.75%**) | **99.47%** | 127.4 | 46.00% | 93.00% (+5.80%) | 36 (-37%) |
| **+ Stage 2A: On-Policy DPO** | **82.41% (+6.90%)** | 99.39% | **125.3** | 44.00% | **93.60%** (+6.40%) | **32 (-44%)** |
| **+ Stage 2B: GRPO (RLVR)** | 82.11% (+6.60%) | 99.39% | 127.7 | 44.80% | 92.60% | 37 |
| **Best SFT + AWQ W4A16 4-bit** | 79.76% (保留97.0%) | 98.86% | 130.0 | 41.80% | 88.40% | 51 |

![Ablation Accuracy](results/figures/ablation_accuracy.png)

### 2. v2 迭代突破：DeepSeek-R1 长思维链蒸馏（OpenR1-Math）+ DAPO 零方差过滤 GRPO

针对 v1 中 MATH-500 竞赛难题未显著涨点以及 GRPO 零方差组比例过高（`frac_reward_zero_std = 0.553`）的诊断，我们在 v2 实施了三项定向升级：
1. **长思维链蒸馏数据**：从 `open-r1/OpenR1-Math-220k` 筛选并防污染去重出 4,500 条经 Math-Verify 校验的 DeepSeek-R1 长推理链（均长 **4,377 字符**，约为 v1 的 10 倍）混合 1,500 条 GSM8K，开启 `max_seq_length=2560` 做 QLoRA SFT。
2. **DAPO 边界难度过滤**：对 1,500 道独立难题做 `n=4` 在线采样，剔除 497 道全错与 302 道全对的零方差题（合计 **53.27%**），仅保留 **701 道边界题（1~3/4 对）** 训练 100 步 `max_completion_length=1536` GRPO，将训练期零方差组比例均值由 `0.553` 压降至 **`0.343`（-38.0%）**。
3. **Test-Time Compute Scaling 验证**：将 MATH-500 推理预算从 `2048` 放宽至 `4096 tokens`，准确率进一步跃升至 **`59.40%`**（297/500）。

| 实验版本与阶段 | 评测预算 | GSM8K Acc (1,319题) | MATH-500 Acc (500题) | 较 Base 提升 (MATH-500) | 较 v1 SFT 提升 (MATH-500) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen2.5-7B`) | `max_tokens=2048` | 74.98% | 47.60% (238/500) | — | — |
| v1 短 CoT SFT (MetaMathQA) | `max_tokens=768` | **82.26%** | 46.00% (230/500) | -1.60% | — |
| **v2 长 CoT SFT (OpenR1-Math)** | `max_tokens=2048` | 79.23% (格式率 99.7%) | **57.40% (287/500)** | **+9.80%** | **+11.40%** |
| **v2 DAPO-GRPO (100步)** | `max_tokens=2048` | 79.83% (+0.60% vs v2 SFT) | 56.20% (281/500) | +8.60% | +10.20% |
| **v2 长 CoT SFT (TTC 扩展)** | **`max_tokens=4096`** | — | **59.40% (297/500)** | **+11.80%** | **+13.40%** |

![v1 vs v2 Upgrade](results/figures/v1_vs_v2_upgrade.png)

### 3. vLLM 在线推理压测对比（BF16 vs AWQ 4-bit，单卡 RTX 4090）

* **模型磁盘体积**：`14.2 GB` → **`5.2 GB`（2.73× 压缩，-63.4%）**
* **vLLM 权重显存占用**：`14.32 GiB` → **`5.31 GiB`（-62.9%，单卡额外释放 9.01 GiB 给 KV Cache）**

| 并发数 (C) | BF16 吞吐 (tok/s) | AWQ 4-bit 吞吐 (tok/s) | 吞吐加速比 | BF16 QPS | AWQ 4-bit QPS | BF16 TTFT p50 | AWQ TTFT p50 | BF16 TPOT | AWQ TPOT |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 61.5 | **164.2** | **2.67×** | 0.35 | **0.92** | 105.1 ms | **58.1 ms** (-44.7%) | 15.77 ms | **5.79 ms** (2.72×) |
| **C=4** | 217.5 | **584.8** | **2.69×** | 1.22 | **3.28** | 113.5 ms | **58.6 ms** (-48.4%) | 16.09 ms | **6.05 ms** (2.66×) |
| **C=8** | 432.8 | **1,009.4** | **2.33×** | 2.75 | **5.86** | 114.9 ms | **58.3 ms** (-49.3%) | 16.14 ms | **6.14 ms** (2.63×) |
| **C=16** | 732.9 | **1,714.2** | **2.34×** | 4.55 | **9.94** | 120.7 ms | **70.1 ms** (-41.9%) | 16.47 ms | **6.63 ms** (2.48×) |

![vLLM Serving Benchmark](results/figures/vllm_benchmark.png)

### 4. 训练过程监控曲线（SFT / DPO / GRPO）

![Training Curves](results/figures/training_curves.png)

---

## 项目架构

```text
llm-math-posttrain/
├── configs/
│   ├── sft_qwen7b.yaml           # v1 QLoRA SFT 超参配置 (NF4, r=32, alpha=64, cosine LR)
│   ├── dpo_qwen7b.yaml           # v1 On-Policy DPO 超参配置 (beta=0.1, ref_model=None)
│   ├── grpo_qwen7b.yaml          # v1 GRPO 可验证奖励强化学习配置 (G=4, beta=0.04)
│   ├── v2_sft_longcot.yaml       # v2 DeepSeek-R1 长思维链 SFT 配置 (max_seq_length=2560)
│   └── v2_grpo_dapo.yaml         # v2 DAPO 边界过滤 GRPO 配置 (max_completion_length=1536)
├── src/
│   ├── utils/
│   │   ├── prompts.py            # 统一 <think>...</think><answer>#### ...</answer> 格式模板
│   │   └── math_grader.py        # 答案提取 + SymPy 符号等价性验证器
│   ├── data/
│   │   ├── build_sft_data.py     # v1 规则清洗 + SymPy 校验 + 测试集防污染 + MinHash LSH 去重
│   │   ├── build_dpo_data.py     # v1 基于 SFT 模型 vLLM 在线采样的 On-Policy 错题偏好对挖掘
│   │   ├── build_v2_data.py      # v2 OpenR1-Math DeepSeek-R1 长思维链流式筛选与防污染去重
│   │   ├── mine_dapo_prompts.py  # v2 DAPO 边界难度过滤器（剔除 0/4 与 4/4 零方差题）
│   │   └── distill_teacher.py    # 兼容 OpenAI API 的强模型异步知识蒸馏脚本（可扩展）
│   ├── train/
│   │   ├── train_sft.py          # Stage 1 QLoRA SFT (TRL SFTTrainer, completion-only loss)
│   │   ├── train_dpo.py          # Stage 2A On-Policy QLoRA DPO (TRL DPOTrainer)
│   │   ├── train_grpo.py         # Stage 2B QLoRA GRPO (TRL GRPOTrainer + 双重可验证奖励)
│   │   └── merge_lora.py         # LoRA 适配器合并回 BF16 模型
│   ├── eval/
│   │   └── eval_math.py          # vLLM 批量评测 (GSM8K + MATH-500) + Bad Case 分类归档
│   ├── deploy/
│   │   ├── quantize_awq.py       # llmcompressor 逐层显存卸载 AWQ W4A16 校准量化
│   │   └── bench_vllm.py         # vLLM 在线流式并发压测 (TTFT / TPOT / QPS / VRAM)
│   └── analysis/
│       └── generate_charts.py    # 自动化生成消融、训练曲线、压测对比图表
├── scripts/
│   ├── run_stage1.sh             # Stage 1 自动化脚本 (Base 评测 -> SFT -> 合并 -> SFT 评测)
│   ├── run_stage2.sh             # Stage 2 自动化脚本 (DPO 挖掘 -> DPO -> GRPO -> 消融评测)
│   ├── run_stage3_deploy.sh      # Stage 3 自动化脚本 (AWQ 量化 -> 评测 -> vLLM 压测 -> 绘图)
│   └── run_all.sh                # 完整一键复现脚本
├── results/                      # 全部真实 JSON 实验日志、Bad Cases 与高清图表
└── REPORT.md                     # 详细技术实验报告与 Bad Case / 失败现象深度分析
```

---

## 快速复现

```bash
# 1. 创建隔离环境并安装依赖
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 2. 数据构建（清洗、防污染与 MinHash 去重）
export CUDA_VISIBLE_DEVICES=1 HF_ENDPOINT=https://hf-mirror.com PYTHONPATH=.
python -m src.data.build_sft_data

# 3. 分阶段或一键运行全流程
bash scripts/run_stage1.sh
bash scripts/run_stage2.sh
bash scripts/run_stage3_deploy.sh
```

更多实验设计细节、DPO vs GRPO 现象剖析与工程踩坑复盘请见 [REPORT.md](REPORT.md)。
